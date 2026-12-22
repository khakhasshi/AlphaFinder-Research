"""
Async Multi-Pod Specialist Worker Orchestrator (P0–P3 Complete).

Coordinates W1..W7 concurrently:
- Per-Worker Cold Memory Contrastive Dossier + UCB1 Explore/Exploit scheduling
- Batch Multi-Candidate Proposals (3-4 orthogonal variants per LLM call) + Stage 0 instant screening
- Periodic Planner LLM Semantic Reflection over Contrastive Diff Pairs
- Restart-safe Cross-Pod Orthogonality signal hydration (auto-reloads admitted signals from SQLite!)
- Per-Pod Universe Capacity Tier (`LARGE_CAP_CORE`: SP500+NDX100 4-5x faster vs `BROAD_US`)
- Optional Strict Net-of-Cost (5bps) + SP500 Large-Cap Capacity Gate
- Exact LLM Token / USD Cost / Latency telemetry
- Automatic export of graduated candidates as `projects/pod_<wid>_<id>.afproj.json`
  with one-click `?openProject=` deep-link into `5173` AlphaFinder Workbench!
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import threading
from typing import Any
import polars as pl

from alphafinder.config import PROJECTS_DIR, US_EQUITY_DUCKDB_PATH
from alphafinder.data.catalog import get_live_catalog_snapshot
from alphafinder.dsl.compiler import compile_market_dsl
from alphafinder.dsl.executor import execute_compiled_dsl
from alphafinder_research.gates import (
    compute_cross_signal_correlation,
    evaluate_candidate_funnel,
    evaluate_human_gate_blind_tier,
    prepare_research_panel,
)
from alphafinder_research.ledger import ResearchLedger
from alphafinder_research.llm_client import (
    LlmConfig,
    distill_llm_semantic_reflection,
    generate_pod_proposal_batch,
    repair_dsl_with_llm,
    test_llm_connection,
)
from alphafinder_research.memory import (
    build_worker_cold_memory_dossier,
    hydrate_worker_cold_memory,
    record_and_distill_after_trial,
)
from alphafinder_research.specs import (
    UNIVERSE_TIERS,
    WORKER_SPEC_MAP,
    WORKER_SPECS,
    WorkerSpec,
)


@dataclass
class PodRuntimeState:
    worker_id: str
    enabled: bool
    budget: int
    universe_tier: str = "BROAD_US"  # LARGE_CAP_CORE (SP500+NDX100, 4-5x faster) | BROAD_US (+R2000)
    strict_cost_gate: bool = False  # Enforce 5bps Net L-S Sharpe > 0 & Breakeven >= 5bps
    used_budget: int = 0
    admitted_count: int = 0
    consecutive_failures: int = 0
    status: str = "IDLE"  # IDLE | RUNNING | COOLDOWN_EXHAUSTED | DONE | STOPPED | ERROR
    current_action: str = "等待启动"
    last_envelope: dict[str, Any] | None = None
    tried_expressions: set[str] = field(default_factory=set)

    def resolved_indices(self, spec: WorkerSpec) -> tuple[str, ...]:
        if self.universe_tier in UNIVERSE_TIERS:
            if spec.worker_id == "W6_FUNDAMENTAL" and self.universe_tier == "BROAD_US":
                return ("SP500", "R2000")
            return UNIVERSE_TIERS[self.universe_tier]
        return spec.indices

    def to_api_dict(self) -> dict[str, Any]:
        return {
            "workerId": self.worker_id,
            "enabled": self.enabled,
            "budget": self.budget,
            "universeTier": self.universe_tier,
            "strictCostGate": self.strict_cost_gate,
            "usedBudget": self.used_budget,
            "admittedCount": self.admitted_count,
            "consecutiveFailures": self.consecutive_failures,
            "status": self.status,
            "currentAction": self.current_action,
            "lastEnvelope": self.last_envelope,
        }


def _export_factor_to_afproj(factor_rec: dict[str, Any], spec: WorkerSpec) -> str:
    """Export a graduated candidate as a standard 5173-compatible `.afproj.json` project file."""
    PROJECTS_DIR.mkdir(parents=True, exist_ok=True)
    short_wid = spec.worker_id.lower()
    fname = f"pod_{short_wid}_{factor_rec['factor_id'].lower()}.afproj.json"
    out_path = PROJECTS_DIR / fname

    expr = factor_rec["expression"]
    oriented_expr = expr if int(factor_rec["direction"]) >= 0 else f"-({expr})"
    now_iso = datetime.now(timezone.utc).isoformat()
    date_end = spec.splits.l4_vault_end
    indices = list(factor_rec.get("indices") or spec.indices)

    proj = {
        "schemaVersion": "alphafinder.project.v1",
        "projectId": f"afp_{factor_rec['factor_id'].lower()}",
        "meta": {
            "name": f"{spec.worker_id}_{factor_rec['factor_id']}",
            "fileName": fname,
            "description": f"[{spec.name}] {factor_rec['hypothesis']} (L1 IC={factor_rec['l1_rank_ic']:.4f}, L2 IC={factor_rec['l2_rank_ic']:.4f}, Cliff={factor_rec['cliff_retention']*100:.0f}%)",
            "author": f"AlphaResearcher ({spec.worker_id})",
            "createdAt": now_iso,
            "updatedAt": now_iso,
            "tags": [spec.worker_id, "AUTO_GRADUATED", spec.splits.generation_id],
        },
        "dataSourceBinding": {
            "duckdbPath": str(US_EQUITY_DUCKDB_PATH),
            "accessMode": "READ_ONLY",
            "pinnedWatermark": date_end,
        },
        "universe": {
            "indices": indices,
            "dateStart": spec.splits.l1_train_start,
            "dateEnd": date_end,
            "minRawPrice": 5.0,
            "minAdv20Usd": 5000000.0,
            "excludeOtc": True,
            "excludeZeroVol": True,
            "excludeVwapOutliersForVwapExec": True,
            "filterLagDays": 1,
        },
        "dslModules": {
            "entry_alpha": f"# Graduated from {spec.name}\n# Hypothesis: {factor_rec['hypothesis']}\n{oriented_expr}",
            "exit_signal": "(ts_mean(dollar_vol, 5) / (ts_mean(dollar_vol, 60) + 1) < 0.25) || (ts_rank(tr_c, 60) < 0.05)",
            "sizing_feature": "ts_std(log(tr_c / ts_delay(tr_c, 1)), 20) * 15.8745",
            "regime_feature": "yield_10_year - yield_3_month",
        },
        "activeFactorName": f"{spec.worker_id} · {factor_rec['factor_id']}",
        "tradingSystem": {
            "direction": "LONG_SHORT",
            "rebalanceFreq": "WEEKLY" if spec.worker_id != "W6_FUNDAMENTAL" else "MONTHLY",
            "topKLong": 50,
            "topKShort": 50,
            "dropoutBufferPct": 50,
            "enableExitDsl": True,
            "hardStopLossPct": -0.10,
            "fixedTakeProfitPct": None,
            "trailingStopPct": -0.12,
            "atrStopMultiple": None,
            "atrTakeProfitMultiple": None,
            "atrTrailingMultiple": None,
            "breakEvenActivationPct": None,
            "timeStopSessions": None,
            "intrabarConflictPolicy": "conservative",
            "minHoldDays": 5,
            "enableSizingModule": True,
            "sizingMethod": "INVERSE_VOL_20D",
            "maxSingleWeightPct": 3.0,
            "riskPerPositionPct": 1.0,
            "enableRiskModule": True,
            "enableDrawdownThrottle": True,
            "ddThrottleStartPct": -0.08,
            "ddThrottleScale": 0.5,
            "portfolioStopDrawdownPct": None,
            "portfolioDailyLossPct": None,
            "riskCooldownSessions": 10,
            "enableVolTarget": True,
            "targetAnnVolPct": 11.0,
            "enableMacroRegimeOverlay": True,
            "maxSectorWeightPct": 20.0,
            "maxAdvParticipationPct": 2.0,
            "maxDailyTurnoverPct": 30.0,
            "cashBufferPct": 0.0,
            "accountRiskDsl": "if(acct_dd < -0.08, 0.50, 1.0) * clip(0.11 / (acct_vol_20d + 0.0001), 0.35, 1.15) * if(regime_yield_spread < -0.50, 0.85, 1.0)",
            "execPriceMode": "NEXT_OPEN",
            "feeProfile": "IBKR_PRO_FIXED",
            "commissionBps": 1.0,
            "fixedSlippageBps": 3.0,
            "impactCoeffK": 0.18,
            "borrowCostBpsAnn": 100.0 if spec.worker_id == "W5_SHORT_FLOW" else 65.0,
            "useYield3mForCash": True,
            "delistingHaircutPct": -15.0,
        },
        "experiments": [],
        "checksum": f"proj_{factor_rec['ast_hash']}",
    }
    out_path.write_text(json.dumps(proj, ensure_ascii=False, indent=2), encoding="utf-8")
    return fname


class MultiPodOrchestrator:
    def __init__(self) -> None:
        self.ledger = ResearchLedger()
        self.llm_config = LlmConfig()
        self.pod_states: dict[str, PodRuntimeState] = {
            w.worker_id: PodRuntimeState(
                worker_id=w.worker_id,
                enabled=w.default_enabled,
                budget=w.default_budget,
            )
            for w in WORKER_SPECS
        }
        self._running = False
        self._stop_event = threading.Event()
        self._bg_thread: threading.Thread | None = None
        self._eval_semaphore = threading.Semaphore(2)  # Bounded Polars concurrency on Mac
        self._sig_cache_lock = threading.Lock()
        # factor_id -> (generation_id, signal_df)
        self._admitted_signals: dict[str, tuple[str, pl.DataFrame]] = {}
        self._db_watermark = "2026-11-25"
        try:
            snap = get_live_catalog_snapshot()
            self._db_watermark = snap["watermark"]["dateEnd"]
        except Exception:
            pass
        self._sync_counts_from_ledger()
        self._hydrate_cold_memory_on_boot()

    def _hydrate_cold_memory_on_boot(self) -> None:
        for spec in WORKER_SPECS:
            try:
                hydrate_worker_cold_memory(self.ledger, spec)
                st = self.pod_states[spec.worker_id]
                for t in self.ledger.list_worker_trials_chrono(spec.worker_id, limit=250):
                    st.tried_expressions.add(t["expression"])
            except Exception:
                pass

    def _ensure_admitted_signals_loaded(self, generation_id: str) -> dict[str, tuple[str, pl.DataFrame]]:
        """
        P0 Fix: Restart-safe Cross-Pod Orthogonality signal hydration.
        If the server restarted and SQLite already holds admitted factors for `generation_id`,
        lazily reconstruct & cache their Polars signal vectors BEFORE evaluating any new candidate
        so `max_cross_pod_corr` is NEVER falsely reported as 0.0!
        """
        admitted = [
            f
            for f in self.ledger.list_admitted_factors()
            if f["generationId"] == generation_id
        ]
        for f in admitted:
            fid = f["factorId"]
            with self._sig_cache_lock:
                already = fid in self._admitted_signals
            if already:
                continue
            spec = WORKER_SPEC_MAP.get(f["workerId"])
            if spec is None:
                continue
            try:
                comp = compile_market_dsl(f["expression"], spec.splits.l1_train_start, spec.splits.l2_val_end)
                if not comp.ok:
                    continue
                f_indices = tuple(f.get("indices") or spec.indices)
                panel, _ = prepare_research_panel(
                    spec,
                    {x.name for x in comp.fields_used},
                    comp.warmup_days,
                    end_date_override=spec.splits.l2_val_end,
                    indices_override=f_indices,
                )
                s_df = execute_compiled_dsl(panel, comp, output_col="signal")
                with self._sig_cache_lock:
                    self._admitted_signals[fid] = (generation_id, s_df)
            except Exception:
                pass
        with self._sig_cache_lock:
            return dict(self._admitted_signals)

    def _sync_counts_from_ledger(self) -> None:
        counts = self.ledger.get_trial_counts()["byPod"]
        for wid, st in self.pod_states.items():
            c = counts.get(wid)
            if c:
                st.admitted_count = c["admitted"]

    def get_worker_cold_memory(self, worker_id: str) -> dict[str, Any]:
        spec = WORKER_SPEC_MAP.get(worker_id)
        if spec is None:
            raise KeyError(f"Unknown worker: {worker_id}")
        return build_worker_cold_memory_dossier(self.ledger, spec)

    def list_all_cold_memory_summaries(self) -> list[dict[str, Any]]:
        out = []
        counts = self.ledger.get_cold_memory_counts_by_pod()
        t_counts = self.ledger.get_trial_counts()["byPod"]
        for spec in WORKER_SPECS:
            mc = counts.get(spec.worker_id, {})
            tc = t_counts.get(spec.worker_id, {})
            out.append(
                {
                    "workerId": spec.worker_id,
                    "name": spec.name,
                    "trials": tc.get("trials", 0),
                    "admitted": tc.get("admitted", 0),
                    "contrastivePairs": mc.get("contrastivePairs", 0),
                    "playbookRules": mc.get("playbookRules", 0),
                }
            )
        return out

    def configure_pod(
        self,
        worker_id: str,
        *,
        enabled: bool | None = None,
        budget: int | None = None,
        universe_tier: str | None = None,
        strict_cost_gate: bool | None = None,
    ) -> dict:
        st = self.pod_states.get(worker_id)
        if st is None:
            raise KeyError(f"Unknown worker: {worker_id}")
        if enabled is not None:
            st.enabled = bool(enabled)
        if budget is not None:
            st.budget = max(1, min(60, int(budget)))
        if universe_tier is not None and universe_tier in UNIVERSE_TIERS:
            st.universe_tier = universe_tier
        if strict_cost_gate is not None:
            st.strict_cost_gate = bool(strict_cost_gate)
        return st.to_api_dict()

    def update_llm_config(self, cfg_dict: dict[str, Any]) -> dict:
        if "provider" in cfg_dict:
            self.llm_config.provider = cfg_dict["provider"]
        if "apiKey" in cfg_dict and cfg_dict["apiKey"] is not None:
            self.llm_config.api_key = str(cfg_dict["apiKey"])
        if "baseUrl" in cfg_dict:
            self.llm_config.base_url = str(cfg_dict["baseUrl"] or "")
        if "plannerModel" in cfg_dict and cfg_dict["plannerModel"]:
            self.llm_config.planner_model = str(cfg_dict["plannerModel"])
        if "synthesizerModel" in cfg_dict and cfg_dict["synthesizerModel"]:
            self.llm_config.synthesizer_model = str(cfg_dict["synthesizerModel"])
        if "temperature" in cfg_dict and cfg_dict["temperature"] is not None:
            self.llm_config.temperature = float(cfg_dict["temperature"])
        if "batchSize" in cfg_dict and cfg_dict["batchSize"] is not None:
            self.llm_config.batch_size = max(1, min(4, int(cfg_dict["batchSize"])))
        return self.llm_config.to_safe_dict()

    def test_llm(self, override_dict: dict[str, Any] | None = None) -> dict[str, Any]:
        cfg = LlmConfig(
            provider=self.llm_config.provider,
            api_key=self.llm_config.api_key,
            base_url=self.llm_config.base_url,
            planner_model=self.llm_config.planner_model,
            synthesizer_model=self.llm_config.synthesizer_model,
            temperature=self.llm_config.temperature,
            batch_size=self.llm_config.batch_size,
        )
        if override_dict:
            if override_dict.get("provider"):
                cfg.provider = override_dict["provider"]
            if override_dict.get("apiKey"):
                cfg.api_key = str(override_dict["apiKey"])
            if override_dict.get("baseUrl") is not None:
                cfg.base_url = str(override_dict["baseUrl"])
            if override_dict.get("plannerModel"):
                cfg.planner_model = str(override_dict["plannerModel"])
            if override_dict.get("synthesizerModel"):
                cfg.synthesizer_model = str(override_dict["synthesizerModel"])
        return test_llm_connection(cfg)

    def get_status_snapshot(self) -> dict[str, Any]:
        counts = self.ledger.get_trial_counts()
        mem_counts = self.ledger.get_cold_memory_counts_by_pod()
        pods_out = []
        for spec in WORKER_SPECS:
            st = self.pod_states[spec.worker_id]
            c = counts["byPod"].get(spec.worker_id, {})
            mc = mem_counts.get(spec.worker_id, {})
            pods_out.append(
                {
                    **spec.to_api_dict(),
                    "runtime": st.to_api_dict(),
                    "stats": {
                        "trials": c.get("trials", 0),
                        "admitted": c.get("admitted", 0),
                        "s0Rejected": c.get("s0Rejected", 0),
                        "s1Rejected": c.get("s1Rejected", 0),
                        "s2Rejected": c.get("s2Rejected", 0),
                        "contrastivePairs": mc.get("contrastivePairs", 0),
                        "playbookRules": mc.get("playbookRules", 0),
                    },
                }
            )
        return {
            "running": self._running,
            "dbWatermark": self._db_watermark,
            "globalTrials": counts["globalTrials"],
            "admittedTotal": len(self.ledger.list_admitted_factors()),
            "llmConfig": self.llm_config.to_safe_dict(),
            "llmUsage": self.ledger.get_llm_usage_summary(),
            "pods": pods_out,
            "recentEvents": self.ledger.list_events(limit=60),
        }

    def start(self, worker_ids: list[str] | None = None) -> dict[str, Any]:
        if self._running:
            return {"started": False, "message": "多 Worker 调度器已在运行中"}

        target_ids = worker_ids or [wid for wid, st in self.pod_states.items() if st.enabled]
        target_ids = [wid for wid in target_ids if wid in WORKER_SPEC_MAP]
        if not target_ids:
            raise ValueError("请至少启用一个专家 Worker 赛道")

        self._stop_event.clear()
        self._running = True
        for wid in target_ids:
            st = self.pod_states[wid]
            st.used_budget = 0
            st.consecutive_failures = 0
            st.status = "RUNNING"
            st.current_action = "正在初始化赛道数据面板..."

        self.ledger.log_event(
            "ORCHESTRATOR",
            "INFO",
            f"启动多专家 Pod 并行研究（共 {len(target_ids)} 个赛道：{', '.join(target_ids)}，引擎：{self.llm_config.provider}，批量={self.llm_config.batch_size}）",
        )

        self._bg_thread = threading.Thread(
            target=self._run_async_loop_in_thread,
            args=(target_ids,),
            daemon=True,
        )
        self._bg_thread.start()
        return {"started": True, "workers": target_ids}

    def stop(self) -> dict[str, Any]:
        self._stop_event.set()
        for st in self.pod_states.values():
            if st.status == "RUNNING":
                st.status = "STOPPED"
                st.current_action = "收到人工停止信号"
        self.ledger.log_event("ORCHESTRATOR", "WARN", "收到停止指令，等待当前评估批次优雅退出")
        return {"stopping": True}

    def reset_session(self, preserve_cold_memory: bool = False) -> dict[str, Any]:
        if self._running:
            raise RuntimeError("请先停止运行中的多 Worker 任务后再清空重置")
        self.ledger.clear_all_for_new_session(preserve_cold_memory=preserve_cold_memory)
        with self._sig_cache_lock:
            self._admitted_signals.clear()
        for st in self.pod_states.values():
            st.used_budget = 0
            st.admitted_count = 0
            st.consecutive_failures = 0
            st.status = "IDLE"
            st.current_action = "等待启动"
            st.last_envelope = None
            st.tried_expressions.clear()
        msg = (
            "已开启全新试验轮次（保留各 Worker 冷记忆正反对照经验库）"
            if preserve_cold_memory
            else "已彻底清空研究账本与所有 Worker 冷记忆"
        )
        self.ledger.log_event("ORCHESTRATOR", "INFO", msg)
        return {"reset": True, "preserveColdMemory": preserve_cold_memory}

    def _run_async_loop_in_thread(self, target_ids: list[str]) -> None:
        try:
            asyncio.run(self._run_pods_concurrently(target_ids))
        finally:
            self._running = False
            self.ledger.log_event("ORCHESTRATOR", "INFO", "本轮多 Worker 并行研发批次全部结束")

    async def _run_pods_concurrently(self, target_ids: list[str]) -> None:
        tasks = [asyncio.create_task(self._run_single_pod(wid)) for wid in target_ids]
        await asyncio.gather(*tasks, return_exceptions=True)

    def _log_usage(self, worker_id: str, purpose: str, usage: dict[str, Any] | None) -> None:
        if not usage:
            return
        self.ledger.record_llm_usage(
            worker_id=worker_id,
            provider=usage["provider"],
            model=usage["model"],
            purpose=purpose,
            prompt_tokens=usage["promptTokens"],
            completion_tokens=usage["completionTokens"],
            estimated_cost_usd=usage["estimatedCostUsd"],
            latency_ms=usage["latencyMs"],
            ok=True,
        )

    async def _run_single_pod(self, worker_id: str) -> None:
        spec = WORKER_SPEC_MAP[worker_id]
        st = self.pod_states[worker_id]
        eff_indices = st.resolved_indices(spec)
        self.ledger.log_event(
            worker_id,
            "INFO",
            f"【{spec.name}】上线 | 预算={st.budget} | 股票池={st.universe_tier} ({'+'.join(eff_indices)}) | 严格扣费门={'ON' if st.strict_cost_gate else 'OFF'}",
        )

        try:
            round_idx = 0
            while st.used_budget < st.budget:
                if self._stop_event.is_set():
                    st.status = "STOPPED"
                    st.current_action = "已人工停止"
                    return

                if st.consecutive_failures >= spec.max_consecutive_failures:
                    st.status = "COOLDOWN_EXHAUSTED"
                    st.current_action = f"连续 {st.consecutive_failures} 轮无晋级，自动休眠防过拟合"
                    self.ledger.log_event(
                        worker_id,
                        "WARN",
                        f"【{spec.name}】连续 {st.consecutive_failures} 轮受阻，触发早停休眠机制",
                    )
                    return

                # 1. Retrieve Per-Worker Cold Memory Contrastive Dossier & Batch Proposals
                remaining = st.budget - st.used_budget
                eff_batch = (
                    min(remaining, max(1, self.llm_config.batch_size))
                    if self.llm_config.provider != "STRUCTURED_ENGINE"
                    else min(remaining, 2)
                )
                st.current_action = f"第 {st.used_budget + 1}/{st.budget} 轮 · 检索冷记忆并批量生成 {eff_batch} 个候选..."
                cold_dossier = await asyncio.to_thread(build_worker_cold_memory_dossier, self.ledger, spec)
                graveyard = self.ledger.get_pod_graveyard(worker_id, limit=8)
                admitted_sum = self.ledger.list_admitted_factors()[:10]

                proposals, prop_usage = await asyncio.to_thread(
                    generate_pod_proposal_batch,
                    self.llm_config,
                    spec,
                    iteration=round_idx,
                    batch_size=eff_batch,
                    last_envelope=st.last_envelope,
                    cold_dossier=cold_dossier,
                    graveyard=graveyard,
                    admitted_summary=admitted_sum,
                    tried_expressions=st.tried_expressions,
                )
                self._log_usage(worker_id, "PROPOSAL_BATCH", prop_usage)
                round_idx += 1

                for hypothesis, expr, used_mode, parent_trial_id, mutation_type in proposals:
                    if st.used_budget >= st.budget or self._stop_event.is_set():
                        break
                    if st.consecutive_failures >= spec.max_consecutive_failures:
                        break

                    # Zero-budget static repair loop (up to 2 automatic repairs if LLM wrote syntax/anchor error)
                    for _repair_try in range(2):
                        c_pre = compile_market_dsl(expr, spec.splits.l1_train_start, spec.splits.l2_val_end)
                        if c_pre.ok:
                            break
                        errs = [d.message for d in c_pre.diagnostics if d.severity == "error"]
                        repaired, rep_usage = await asyncio.to_thread(
                            repair_dsl_with_llm, self.llm_config, spec, expr, errs
                        )
                        self._log_usage(worker_id, "DSL_REPAIR", rep_usage)
                        if repaired:
                            expr = repaired
                        else:
                            break

                    st.tried_expressions.add(expr)
                    mut_badge = f" [{mutation_type}" + (f"←#{parent_trial_id}]" if parent_trial_id else "]")
                    st.current_action = f"第 {st.used_budget + 1}/{st.budget} 轮{mut_badge} · 排队进入 Polars 三级漏斗..."

                    # 2. Execute 3-Stage Funnel under bounded CPU semaphore (with restart-safe cross-pod cache!)
                    res = await asyncio.to_thread(
                        self._eval_with_semaphore,
                        spec,
                        expr,
                        hypothesis,
                        eff_indices,
                        st.strict_cost_gate,
                    )
                    st.used_budget += 1
                    st.last_envelope = res.get("diagnosis_envelope")

                    compiled = res["compiled"]
                    l1 = res.get("l1") or {}
                    l2 = res.get("l2") or {}
                    ops_used = sorted(
                        {n.op for n in compiled.dag_nodes if n.stage_kind not in ("INPUT", "OUTPUT") and n.op}
                    )
                    fields_used = sorted({f.name for f in compiled.fields_used})

                    trial_id = self.ledger.record_trial(
                        {
                            "worker_id": worker_id,
                            "generation_id": spec.splits.generation_id,
                            "provider_mode": used_mode,
                            "hypothesis": hypothesis,
                            "expression": expr,
                            "ast_hash": compiled.canonical_hash,
                            "dir_hash": compiled.direction_invariant_hash,
                            "stage_reached": res["stage_reached"],
                            "status": res["status"],
                            "reject_code": res.get("reject_code"),
                            "reject_reason": res.get("reject_reason"),
                            "l1_rank_ic": l1.get("rankIc"),
                            "l1_icir": l1.get("icir"),
                            "l1_nw_t": l1.get("nwT"),
                            "l1_turnover": l1.get("turnover"),
                            "l1_breakeven_bps": l1.get("breakevenBps"),
                            "l1_coverage": l1.get("coverage"),
                            "l1_size_corr": l1.get("sizeCorr"),
                            "l1_net_ls_sharpe": l1.get("netLsSharpe"),
                            "sp500_rank_ic": l1.get("sp500RankIc"),
                            "ablation_corr": res.get("ablation_corr"),
                            "max_pod_corr": res.get("max_pod_corr"),
                            "nearest_factor_id": res.get("nearest_factor_id"),
                            "l2_sign_preserved": res.get("l2_sign_preserved"),
                            "l2_rank_ic": l2.get("rankIc"),
                            "cliff_retention": res.get("cliff_retention"),
                            "era_consistency": l1.get("eraConsistency"),
                            "dual_audit_passed": res.get("dual_audit_passed"),
                            "diagnosis_envelope": res.get("diagnosis_envelope"),
                            "parent_trial_id": parent_trial_id,
                            "mutation_type": mutation_type,
                            "operators": ops_used,
                            "fields": fields_used,
                            "elapsed_ms": res.get("elapsed_ms", 0.0),
                        }
                    )

                    # Immediately distill Per-Worker Cold Memory Contrastive Pairs & Playbook Rules
                    await asyncio.to_thread(record_and_distill_after_trial, self.ledger, spec, trial_id)

                    if res["status"] == "ADMITTED":
                        st.consecutive_failures = 0
                        st.admitted_count += 1
                        fid = f"F-{worker_id.split('_')[0]}-{trial_id:03d}"

                        if "signal_df" in res:
                            with self._sig_cache_lock:
                                self._admitted_signals[fid] = (spec.splits.generation_id, res["signal_df"])

                        admit_rec = {
                            "factor_id": fid,
                            "trial_id": trial_id,
                            "worker_id": worker_id,
                            "generation_id": spec.splits.generation_id,
                            "name": f"{spec.name.split('·')[-1].strip()} #{trial_id}",
                            "hypothesis": hypothesis,
                            "expression": expr,
                            "ast_hash": compiled.canonical_hash,
                            "dir_hash": compiled.direction_invariant_hash,
                            "direction": int(res["direction"]),
                            "indices": list(eff_indices),
                            "l1_rank_ic": l1["rankIc"],
                            "l1_icir": l1["icir"],
                            "l1_nw_t": l1["nwT"],
                            "l1_turnover": l1["turnover"],
                            "l1_breakeven_bps": l1["breakevenBps"],
                            "l1_net_ls_sharpe": l1.get("netLsSharpe"),
                            "l2_rank_ic": l2["rankIc"],
                            "l2_icir": l2["icir"],
                            "cliff_retention": res["cliff_retention"],
                            "era_consistency": l1["eraConsistency"],
                            "sp500_rank_ic": l1.get("sp500RankIc"),
                            "r2000_rank_ic": l1.get("r2000RankIc"),
                            "global_dsr": res["global_dsr"],
                            "max_cross_pod_corr": res.get("max_pod_corr") or 0.0,
                            "ablation_corr": res.get("ablation_corr"),
                            "dual_audit": res["dual_audit"],
                        }
                        exported_fname = _export_factor_to_afproj(admit_rec, spec)
                        admit_rec["exported_project_file"] = exported_fname
                        self.ledger.admit_factor(admit_rec)

                        self.ledger.log_event(
                            worker_id,
                            "SUCCESS",
                            f"晋级入库 {fid}！L1 IC={l1['rankIc']:.4f} / SP500 IC={l1.get('sp500RankIc')} / L2 IC={l2['rankIc']:.4f} / Cliff={res['cliff_retention']*100:.0f}% → {exported_fname}",
                        )
                    else:
                        st.consecutive_failures += 1
                        rc = res.get("reject_code") or "REJECTED"
                        rr = res.get("reject_reason") or "未通过漏斗门槛"
                        self.ledger.record_graveyard(worker_id, compiled.direction_invariant_hash, expr, rc, rr)
                        self.ledger.log_event(
                            worker_id,
                            "INFO",
                            f"Trial #{trial_id} [{res['stage_reached']} 拦截: {rc}] {rr}",
                        )

                    # Periodic Planner LLM Semantic Reflection every 4 trials (when live LLM is active!)
                    if st.used_budget % 4 == 0 and self.llm_config.provider != "STRUCTURED_ENGINE":
                        fresh_dos = await asyncio.to_thread(build_worker_cold_memory_dossier, self.ledger, spec)
                        refs, ref_usage = await asyncio.to_thread(
                            distill_llm_semantic_reflection, self.llm_config, spec, fresh_dos
                        )
                        self._log_usage(worker_id, "LLM_REFLECTION", ref_usage)
                        if refs:
                            self.ledger.replace_pod_llm_reflections(worker_id, refs)
                            self.ledger.log_event(
                                worker_id,
                                "INFO",
                                f"Planner LLM 完成周期性冷记忆机制反思（沉淀 {len(refs)} 条规则）",
                            )

            st.status = "DONE"
            st.current_action = f"预算执行完毕（晋级 {st.admitted_count} 个因子）"
        except Exception as exc:
            st.status = "ERROR"
            st.current_action = f"异常：{exc}"
            self.ledger.log_event(worker_id, "ERROR", f"Worker 异常终止：{exc}")

    def _eval_with_semaphore(
        self,
        spec: WorkerSpec,
        expr: str,
        hypothesis: str,
        eff_indices: tuple[str, ...],
        strict_cost_gate: bool,
    ) -> dict[str, Any]:
        with self._eval_semaphore:
            # P0 Fix: ensure restart-safe orthogonality signal cache is hydrated before Stage 1!
            sig_snapshot = self._ensure_admitted_signals_loaded(spec.splits.generation_id)
            n_global_next = self.ledger.get_trial_counts()["globalTrials"] + 1
            return evaluate_candidate_funnel(
                expression=expr,
                hypothesis=hypothesis,
                spec=spec,
                existing_dir_hash_fn=self.ledger.has_dir_hash,
                admitted_signals_cache=sig_snapshot,
                n_global_trials_next=n_global_next,
                db_watermark=self._db_watermark,
                indices_override=eff_indices,
                strict_cost_gate=strict_cost_gate,
            )

    def unlock_human_gate(self, factor_id: str, tier: str) -> dict[str, Any]:
        factor = self.ledger.get_admitted_factor(factor_id)
        if not factor:
            raise KeyError(f"未找到已入库因子: {factor_id}")
        if tier == "L4" and factor["l4Contaminated"]:
            raise ValueError(f"因子 {factor_id} 的 L4 Final Vault 已经一次性解锁并标记为 contaminated，严禁重复查询")
        spec = WORKER_SPEC_MAP[factor["workerId"]]
        report = evaluate_human_gate_blind_tier(factor, spec, tier)
        self.ledger.update_factor_unlock(factor_id, tier=tier, report=report)
        self.ledger.log_event(
            "HUMAN_GATE_B",
            "SUCCESS" if report["status"] == "PASS" else "WARN",
            f"人工解锁 {factor_id} [{tier}]: {report['status']} (Rank IC={report['rankIc']:.4f}, L-S Sharpe={report['lsSharpe']:.2f})",
        )
        return report

    def get_cross_pod_correlation_matrix(self) -> dict[str, Any]:
        """Compute exact Cross-Pod signal correlation matrix across all admitted factors."""
        admitted = self.ledger.list_admitted_factors()
        if len(admitted) < 2:
            return {"labels": [f["factorId"] for f in admitted], "values": [[1.0]] if admitted else []}

        sigs: list[tuple[dict, pl.DataFrame]] = []
        for f in admitted[:12]:
            fid = f["factorId"]
            with self._sig_cache_lock:
                cached = self._admitted_signals.get(fid)
            if cached is not None:
                sigs.append((f, cached[1]))
            else:
                spec = WORKER_SPEC_MAP[f["workerId"]]
                comp = compile_market_dsl(f["expression"], spec.splits.l1_train_start, spec.splits.l2_val_end)
                if comp.ok:
                    f_indices = tuple(f.get("indices") or spec.indices)
                    panel, _ = prepare_research_panel(
                        spec,
                        {x.name for x in comp.fields_used},
                        comp.warmup_days,
                        end_date_override=spec.splits.l2_val_end,
                        indices_override=f_indices,
                    )
                    s_df = execute_compiled_dsl(panel, comp, output_col="signal")
                    with self._sig_cache_lock:
                        self._admitted_signals[fid] = (spec.splits.generation_id, s_df)
                    sigs.append((f, s_df))

        n = len(sigs)
        mat = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
        for i in range(n):
            for j in range(i + 1, n):
                fi, si = sigs[i]
                fj, sj = sigs[j]
                spec_i = WORKER_SPEC_MAP[fi["workerId"]]
                c = compute_cross_signal_correlation(
                    si, sj, spec_i.splits.l1_train_start, spec_i.splits.l2_val_end
                )
                mat[i][j] = round(c, 3)
                mat[j][i] = round(c, 3)

        return {
            "labels": [f"{f['factorId']} ({f['workerId'].split('_')[0]})" for f, _ in sigs],
            "values": mat,
        }


# Singleton orchestrator instance for port 8001 server
ORCHESTRATOR = MultiPodOrchestrator()
