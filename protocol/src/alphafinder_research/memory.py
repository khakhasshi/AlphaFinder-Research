"""
Per-Worker Cold Memory & Contrastive Reflection Engine (单 Worker 冷记忆对照引擎).

Separates:
- Hot Memory (short working trajectory: last 3 iterations of THIS worker)
- Cold Memory (persistent per-worker SQLite knowledge across iterations & restarts):
  1. Positive Anchors (Top proven winners in THIS worker's domain)
  2. Near-Miss Repair Queue (promising rejected trials with actionable repair targets)
  3. Contrastive Diff Pairs (Anchor vs Contrast & Parent -> Child structural AST/metric diffs
     with deterministic causal attribution — zero LLM hallucination!)
  4. Per-Worker Operator Scoreboard (real mean L1 IC, NW-t & win-rate by operator)
  5. Distilled Playbook Rules (KEEP / AVOID / NEAR_MISS_FIX)
  6. Grouped Failure Zones (deduplicated graveyard by reject_code)

STRICT 4-TIER DATA FIREWALL:
- Cold Memory NEVER ingests or emits any L3 (Blind Holdout) or L4 (Final Vault) numbers!
- Only L1 diagnostic metrics + sanitized L2 sign-preservation booleans are allowed.
"""

from __future__ import annotations

from collections import defaultdict
import math
from typing import Any

from alphafinder.dsl.compiler import compile_market_dsl
from alphafinder_research.ledger import ResearchLedger
from alphafinder_research.specs import WorkerSpec

# Wrapper / boilerplate ops kept in full stats but deprioritized when highlighting core structural diffs
_WRAPPER_OPS = {"winsor_mad", "group_zscore", "rank", "add", "sub", "mul", "div", "neg", "abs", "log", "returns"}


def _is_semantic_op(op: str) -> bool:
    return bool(op) and op not in _WRAPPER_OPS and not op.startswith(("BIN(", "UNARY(", "CMP("))


def _sf(v: Any, digits: int = 4, default: float = 0.0) -> float:
    if v is None:
        return default
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return default
    return round(fv, digits) if math.isfinite(fv) else default


def extract_ast_signature(expression: str, date_start: str, date_end: str) -> tuple[list[str], list[str]]:
    """Extract sorted unique operator names and field names from a DSL expression via compiler AST."""
    comp = compile_market_dsl(expression, date_start, date_end)
    if not comp.ok:
        return [], []
    ops = sorted(
        {
            n.op
            for n in comp.dag_nodes
            if n.stage_kind not in ("INPUT", "OUTPUT") and n.op
        }
    )
    fields = sorted({f.name for f in comp.fields_used})
    return ops, fields


def _ensure_trial_ops_fields(trial: dict[str, Any], spec: WorkerSpec) -> tuple[list[str], list[str]]:
    ops = list(trial.get("operators") or [])
    fields = list(trial.get("fields") or [])
    if not ops and trial.get("expression"):
        ops, fields = extract_ast_signature(
            trial["expression"], spec.splits.l1_train_start, spec.splits.l2_val_end
        )
    return ops, fields


def _sanitize_trial_metrics(t: dict[str, Any]) -> dict[str, Any]:
    """Firewall-safe metric snapshot: L1 metrics + L2 boolean ONLY (ZERO L3/L4 data!)."""
    return {
        "trialId": t["trialId"],
        "podTrialNo": t["podTrialNo"],
        "status": t["status"],
        "stage": t["stageReached"],
        "rejectCode": t.get("rejectCode"),
        "l1RankIc": t.get("l1RankIc"),
        "l1NwT": t.get("l1NwT"),
        "l1Icir": t.get("l1Icir"),
        "l1Turnover": t.get("l1Turnover"),
        "l1BreakevenBps": t.get("l1BreakevenBps"),
        "l1SizeCorr": t.get("l1SizeCorr"),
        "eraConsistency": t.get("eraConsistency"),
        "cliffRetention": t.get("cliffRetention"),
        "l2SignPreserved": t.get("l2SignPreserved"),
    }


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union > 0 else 0.0


def _build_contrastive_pair_record(
    spec: WorkerSpec,
    pair_kind: str,
    anchor: dict[str, Any],
    contrast: dict[str, Any],
) -> dict[str, Any]:
    """Construct a structured, deterministic Anchor-vs-Contrast diff record with causal attribution."""
    ops_a, fields_a = _ensure_trial_ops_fields(anchor, spec)
    ops_b, fields_b = _ensure_trial_ops_fields(contrast, spec)

    set_ops_a, set_ops_b = set(ops_a), set(ops_b)
    added_ops = sorted(op for op in (set_ops_a - set_ops_b) if _is_semantic_op(op))
    removed_ops = sorted(op for op in (set_ops_b - set_ops_a) if _is_semantic_op(op))
    added_fields = sorted(set(fields_a) - set(fields_b))
    removed_fields = sorted(set(fields_b) - set(fields_a))

    ic_a = _sf(anchor.get("l1RankIc"), 4, 0.0)
    ic_b = _sf(contrast.get("l1RankIc"), 4, 0.0)
    t_a = _sf(anchor.get("l1NwT"), 2, 0.0)
    t_b = _sf(contrast.get("l1NwT"), 2, 0.0)
    turn_a = _sf(anchor.get("l1Turnover"), 3, 0.0)
    turn_b = _sf(contrast.get("l1Turnover"), 3, 0.0)
    be_a = _sf(anchor.get("l1BreakevenBps"), 1, 0.0)
    be_b = _sf(contrast.get("l1BreakevenBps"), 1, 0.0)

    delta_ic = round(ic_a - ic_b, 4)
    delta_t = round(t_a - t_b, 2)
    delta_turn = round(turn_a - turn_b, 3)
    delta_be = round(be_a - be_b, 1)

    # Deterministic causal attribution narrative (grounded 100% in real diff + real numbers)
    struct_parts: list[str] = []
    if added_ops:
        struct_parts.append(f"引入 {', '.join(added_ops[:3])}")
    if removed_ops:
        struct_parts.append(f"舍弃 {', '.join(removed_ops[:3])}")
    if added_fields:
        struct_parts.append(f"增加字段 {', '.join(added_fields[:2])}")
    if not struct_parts:
        struct_parts.append("调整窗口/权重结构")
    struct_desc = "并".join(struct_parts)

    perf_parts = [f"L1 IC {ic_b:.4f}→{ic_a:.4f} ({delta_ic:+.4f})", f"NW-t {t_b:.2f}→{t_a:.2f} ({delta_t:+.2f})"]
    if abs(delta_be) >= 0.3:
        perf_parts.append(f"盈亏平衡 {be_b:.1f}→{be_a:.1f}bps")
    if abs(delta_turn) >= 0.01:
        perf_parts.append(f"日换手 {turn_b*100:.1f}%→{turn_a*100:.1f}%")

    if pair_kind == "EVOLUTION_UPGRADE":
        prefix = f"【谱系正向进化】子代 P{anchor['podTrialNo']} 相对父代 P{contrast['podTrialNo']} {struct_desc}后显著改善："
    elif pair_kind == "EVOLUTION_REGRESSION":
        prefix = f"【谱系退化警示】保留父代 P{anchor['podTrialNo']} 优于子代 P{contrast['podTrialNo']}（反例改动反而削弱信号）："
    elif pair_kind == "POSITIVE_VS_NEGATIVE":
        fail_tag = contrast.get("rejectCode") or "REJECTED"
        prefix = f"【正反标杆对照】胜出因子 P{anchor['podTrialNo']} 相对失败样本 P{contrast['podTrialNo']}({fail_tag}) {struct_desc}："
    else:
        prefix = f"【梯度探索对照】较优候选 P{anchor['podTrialNo']} 相对弱基线 P{contrast['podTrialNo']} {struct_desc}："

    lesson = f"{prefix}{'，'.join(perf_parts)}。"
    if anchor["status"] == "ADMITTED" and anchor.get("cliffRetention") is not None:
        lesson += f" 且通过 L2 方向验证与参数悬崖 ({anchor['cliffRetention']*100:.0f}%)。"

    # Confidence score prioritizes admitted winners, lineage pairs, and large NW-t / IC lift
    base_conf = 0.0
    if pair_kind in ("EVOLUTION_UPGRADE", "EVOLUTION_REGRESSION"):
        base_conf += 2.5
    if anchor["status"] == "ADMITTED":
        base_conf += 3.0
    base_conf += max(0.0, delta_t) * 0.8 + max(0.0, delta_ic) * 200.0
    sim = _jaccard(set_ops_a | set(fields_a), set_ops_b | set(fields_b))
    base_conf += sim * 1.2  # Structurally closer pairs have cleaner causal attribution!

    return {
        "worker_id": spec.worker_id,
        "pair_kind": pair_kind,
        "anchor_trial_id": anchor["trialId"],
        "contrast_trial_id": contrast["trialId"],
        "anchor_expr": anchor["expression"],
        "contrast_expr": contrast["expression"],
        "anchor_metrics": _sanitize_trial_metrics(anchor),
        "contrast_metrics": _sanitize_trial_metrics(contrast),
        "delta_summary": {
            "deltaIc": delta_ic,
            "deltaNwT": delta_t,
            "deltaTurnover": delta_turn,
            "deltaBreakevenBps": delta_be,
            "addedOps": added_ops,
            "removedOps": removed_ops,
            "addedFields": added_fields,
            "removedFields": removed_fields,
            "structuralSimilarity": round(sim, 3),
        },
        "attribution_lesson": lesson,
        "confidence_score": round(base_conf, 3),
    }


def _trial_quality_key(t: dict[str, Any]) -> tuple[int, float, float]:
    admitted = 1 if t["status"] == "ADMITTED" else 0
    nw_t = float(t.get("l1NwT") or -99.0)
    ic = float(t.get("l1RankIc") or -99.0)
    return (admitted, nw_t, ic)


def _distill_playbook_and_scoreboard(
    spec: WorkerSpec,
    trials: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Compute deterministic:
    - operator_scoreboard: per-operator real win-rate & mean L1 IC
    - near_miss_queue: promising rejected trials eligible for targeted repair
    - playbook_rules: compact KEEP / AVOID / NEAR_MISS_FIX distilled lessons
    """
    s12_trials = [t for t in trials if t["stageReached"] in ("STAGE_1", "STAGE_2") and t.get("l1RankIc") is not None]
    op_stats: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"trials": 0, "admitted": 0, "ics": [], "nw_ts": [], "rejects": defaultdict(int)}
    )

    # Track which parent trial IDs already spawned an admitted child (so we don't keep repairing solved ones)
    solved_parents = {
        t["parentTrialId"]
        for t in trials
        if t["status"] == "ADMITTED" and t.get("parentTrialId") is not None
    }
    attempted_repairs: dict[int, int] = defaultdict(int)
    for t in trials:
        if t.get("parentTrialId") is not None:
            attempted_repairs[int(t["parentTrialId"])] += 1

    near_misses: list[dict[str, Any]] = []

    for t in s12_trials:
        ops, _ = _ensure_trial_ops_fields(t, spec)
        core_ops = [op for op in ops if _is_semantic_op(op)] or [op for op in ops if not op.startswith(("BIN(", "UNARY("))]
        ic = float(t.get("l1RankIc") or 0.0)
        nw_t = float(t.get("l1NwT") or 0.0)
        is_adm = t["status"] == "ADMITTED"
        rc = t.get("rejectCode")

        for op in core_ops:
            st = op_stats[op]
            st["trials"] += 1
            if is_adm:
                st["admitted"] += 1
            st["ics"].append(ic)
            st["nw_ts"].append(nw_t)
            if rc:
                st["rejects"][rc] += 1

        # Identify high-potential Near-Miss candidates for targeted repair
        if not is_adm and t["trialId"] not in solved_parents and attempted_repairs[t["trialId"]] < 2:
            promising = (
                t["stageReached"] == "STAGE_2"
                or (ic >= max(0.0018, spec.min_l1_abs_ic * 0.85))
                or (nw_t >= max(0.80, spec.min_l1_abs_tstat * 0.55))
            )
            if promising:
                if rc == "HIGH_TURNOVER_OR_LOW_BREAKEVEN":
                    rx = "REDUCE_TURNOVER"
                    rx_hint = "套用 3-5 日 ts_ewm 或更长平滑核压低换手、提升盈亏平衡 bps"
                elif rc == "EXCESSIVE_SIZE_EXPOSURE":
                    rx = "NEUTRALIZE_SIZE"
                    rx_hint = "用 cs_residual 对 log(ts_mean(dollar_vol, 20)+1) 做截面规模正交剥离"
                elif rc == "PARAMETER_CLIFF_FRAGILE":
                    rx = "STABILIZE_WINDOWS"
                    rx_hint = "用指数衰减 ts_ewm/ts_decay_linear 替换硬截断窗口以消除参数悬崖"
                elif rc == "L2_VAL_SIGN_FLIP":
                    rx = "SIMPLIFY_AND_REGIME_CHECK"
                    rx_hint = "简化公式并加入行业/规模中性化，防止 L1 过拟合"
                elif rc == "CROSS_POD_REDUNDANT":
                    rx = "ORTHOGONAL_RESIDUAL"
                    rx_hint = "保留有效结构但对已有因子核心特征做截面正交残差"
                else:
                    rx = "QUALITY_CONDITIONING"
                    rx_hint = "保留基础信号骨架，叠加趋势拟合度 ts_rsquare / 波动倒数 / 规模正交过滤噪声"
                near_misses.append(
                    {
                        "trialId": t["trialId"],
                        "podTrialNo": t["podTrialNo"],
                        "stageReached": t["stageReached"],
                        "rejectCode": rc,
                        "expression": t["expression"],
                        "hypothesis": t["hypothesis"],
                        "l1RankIc": t.get("l1RankIc"),
                        "l1NwT": t.get("l1NwT"),
                        "l1Turnover": t.get("l1Turnover"),
                        "l1BreakevenBps": t.get("l1BreakevenBps"),
                        "l1SizeCorr": t.get("l1SizeCorr"),
                        "repairAction": rx,
                        "repairHint": rx_hint,
                        "repairAttempts": attempted_repairs[t["trialId"]],
                    }
                )

    near_misses.sort(key=lambda x: (1 if x["stageReached"] == "STAGE_2" else 0, float(x["l1NwT"] or 0.0), float(x["l1RankIc"] or 0.0)), reverse=True)

    scoreboard: list[dict[str, Any]] = []
    for op, st in op_stats.items():
        n = st["trials"]
        win_rate = st["admitted"] / n if n > 0 else 0.0
        mean_ic = sum(st["ics"]) / n if n > 0 else 0.0
        mean_t = sum(st["nw_ts"]) / n if n > 0 else 0.0
        top_reject = max(st["rejects"].items(), key=lambda kv: kv[1])[0] if st["rejects"] else None
        scoreboard.append(
            {
                "operator": op,
                "trials": n,
                "admitted": st["admitted"],
                "winRate": round(win_rate, 3),
                "meanL1Ic": round(mean_ic, 4),
                "meanNwT": round(mean_t, 2),
                "topRejectCode": top_reject,
            }
        )
    scoreboard.sort(key=lambda x: (x["admitted"], x["meanNwT"], x["meanL1Ic"]), reverse=True)

    # Distill compact Playbook Rules (grounded in real scoreboard & near-misses)
    rules: list[dict[str, Any]] = []
    winners = [s for s in scoreboard if s["admitted"] > 0]
    if winners:
        top_w = winners[:3]
        names = ", ".join(f"{w['operator']}(均值IC={w['meanL1Ic']:.4f}, t={w['meanNwT']:.2f})" for w in top_w)
        rules.append(
            {
                "ruleKind": "KEEP_PATTERN",
                "ruleText": f"本赛道已实证高胜率核心算子：{names}，优先沿此类结构衍生正交分支。",
                "evidence": {"operators": [w["operator"] for w in top_w]},
                "winRate": top_w[0]["winRate"],
                "meanIc": top_w[0]["meanL1Ic"],
            }
        )

    weak_ops = [s for s in scoreboard if s["admitted"] == 0 and s["meanNwT"] < 0.85 and s["meanL1Ic"] < 0.002]
    if weak_ops:
        bot = sorted(weak_ops, key=lambda x: (x["meanNwT"], x["meanL1Ic"]))[:3]
        names = ", ".join(f"{w['operator']}(均值IC={w['meanL1Ic']:.4f}, 死因={w['topRejectCode']})" for w in bot)
        rules.append(
            {
                "ruleKind": "AVOID_PATTERN",
                "ruleText": f"本赛道低效/易被 S1 淘汰结构：{names}，避免单独裸用而不加质量或规模正交过滤。",
                "evidence": {"operators": [w["operator"] for w in bot]},
                "winRate": 0.0,
                "meanIc": bot[0]["meanL1Ic"],
            }
        )

    if near_misses:
        nm = near_misses[0]
        rules.append(
            {
                "ruleKind": "NEAR_MISS_FIX",
                "ruleText": f"优先修复潜力父节点 P{nm['podTrialNo']}（IC={_sf(nm['l1RankIc'],4):.4f}, NW-t={_sf(nm['l1NwT'],2):.2f}, 拦截={nm['rejectCode']}）：{nm['repairHint']}。",
                "evidence": {"trialId": nm["trialId"], "repairAction": nm["repairAction"]},
                "winRate": None,
                "meanIc": nm["l1RankIc"],
            }
        )

    return scoreboard, near_misses[:4], rules


def record_and_distill_after_trial(
    ledger: ResearchLedger,
    spec: WorkerSpec,
    new_trial_id: int,
) -> None:
    """
    Called immediately after EVERY Stage 1 / Stage 2 trial of a Worker.
    1. Builds lineage contrastive pair if parent_trial_id is present
    2. Builds closest structural Positive-vs-Negative (or Near-Miss-vs-Baseline) pair
    3. Re-distills this worker's Cold Memory playbook rules into SQLite
    """
    trials = ledger.list_worker_trials_chrono(spec.worker_id, limit=250)
    trial_map = {t["trialId"]: t for t in trials}
    cur = trial_map.get(new_trial_id)
    if not cur or cur["stageReached"] == "STAGE_0" or cur.get("l1RankIc") is None:
        return

    s12_others = [
        t for t in trials
        if t["trialId"] != new_trial_id and t["stageReached"] in ("STAGE_1", "STAGE_2") and t.get("l1RankIc") is not None
    ]

    # 1. Direct evolutionary lineage contrast (Parent -> Child)
    parent_id = cur.get("parentTrialId")
    if parent_id is not None and parent_id in trial_map:
        parent = trial_map[parent_id]
        if parent.get("l1RankIc") is not None:
            if _trial_quality_key(cur) >= _trial_quality_key(parent):
                pair = _build_contrastive_pair_record(spec, "EVOLUTION_UPGRADE", cur, parent)
            else:
                pair = _build_contrastive_pair_record(spec, "EVOLUTION_REGRESSION", parent, cur)
            ledger.upsert_contrastive_pair(pair)

    # 2. Structural sibling contrast within THIS worker
    cur_ops, cur_fields = _ensure_trial_ops_fields(cur, spec)
    cur_sig = set(cur_ops) | set(cur_fields)

    if cur["status"] == "ADMITTED":
        rejected_others = [t for t in s12_others if t["status"] != "ADMITTED"]
        if rejected_others:
            # Pick structurally closest rejected sibling (best causal diff!), tie-break by largest IC gap
            def _contrast_rank(cand: dict) -> tuple[float, float]:
                c_ops, c_fields = _ensure_trial_ops_fields(cand, spec)
                sim = _jaccard(cur_sig, set(c_ops) | set(c_fields))
                ic_gap = float(cur.get("l1RankIc") or 0.0) - float(cand.get("l1RankIc") or 0.0)
                return (sim + max(0.0, ic_gap) * 60.0, ic_gap)

            best_contrast = max(rejected_others, key=_contrast_rank)
            ledger.upsert_contrastive_pair(
                _build_contrastive_pair_record(spec, "POSITIVE_VS_NEGATIVE", cur, best_contrast)
            )
    else:
        # New trial rejected -> contrast against closest admitted winner if available
        admitted_others = [t for t in s12_others if t["status"] == "ADMITTED"]
        if admitted_others:
            def _anchor_rank(cand: dict) -> float:
                c_ops, c_fields = _ensure_trial_ops_fields(cand, spec)
                return _jaccard(cur_sig, set(c_ops) | set(c_fields))

            best_anchor = max(admitted_others, key=_anchor_rank)
            ledger.upsert_contrastive_pair(
                _build_contrastive_pair_record(spec, "POSITIVE_VS_NEGATIVE", best_anchor, cur)
            )
        elif s12_others:
            # No admitted winner yet -> build directional gradient pair (strongest vs weakest so far!)
            all_s12 = s12_others + [cur]
            best_t = max(all_s12, key=_trial_quality_key)
            worst_t = min(all_s12, key=_trial_quality_key)
            if best_t["trialId"] != worst_t["trialId"]:
                gap = float(best_t.get("l1RankIc") or 0.0) - float(worst_t.get("l1RankIc") or 0.0)
                if gap >= 0.0005:
                    ledger.upsert_contrastive_pair(
                        _build_contrastive_pair_record(spec, "GRADIENT_CONTRAST", best_t, worst_t)
                    )

    # 3. Re-distill this worker's deterministic playbook rules into Cold Memory
    _, _, rules = _distill_playbook_and_scoreboard(spec, trials)
    ledger.replace_pod_playbook_rules(spec.worker_id, rules)


def hydrate_worker_cold_memory(ledger: ResearchLedger, spec: WorkerSpec) -> None:
    """Idempotently backfill Cold Memory pairs & playbook rules from any existing historical trials."""
    trials = ledger.list_worker_trials_chrono(spec.worker_id, limit=250)
    if not trials:
        return
    existing_pairs = ledger.list_contrastive_pairs(spec.worker_id, limit=1)
    existing_rules = ledger.list_pod_playbook_rules(spec.worker_id)
    if existing_pairs and existing_rules:
        return
    for t in trials:
        if t["stageReached"] in ("STAGE_1", "STAGE_2") and t.get("l1RankIc") is not None:
            record_and_distill_after_trial(ledger, spec, t["trialId"])


def compute_ucb_strategy(
    trials: list[dict[str, Any]],
    has_near_miss: bool,
    has_anchor: bool,
) -> dict[str, Any]:
    """
    Explore vs Exploit Upper Confidence Bound (UCB1) scheduler per Worker.
    Prevents endlessly hammering a single dead-end Near-Miss OR blind random exploration.
    """
    arm_map = {
        "EXPLORE_FRESH": ("EXPLORE", "ORTHOGONAL_BRANCH"),
        "EXPLOIT_NEAR_MISS": ("NEAR_MISS_REPAIR",),
        "REFINE_ANCHOR": ("CONTRASTIVE_REFINE",),
    }
    stats: dict[str, dict[str, Any]] = {
        k: {"pulls": 0, "rewards": []} for k in arm_map
    }
    for t in trials:
        if t["stageReached"] not in ("STAGE_1", "STAGE_2"):
            continue
        mt = (t.get("mutationType") or "EXPLORE").upper()
        # Normalized reward in [0, 2]: admitted gets +1.2 bonus + NW-t scaled
        nw = max(0.0, float(t.get("l1NwT") or 0.0))
        rew = min(2.0, (1.1 if t["status"] == "ADMITTED" else 0.0) + nw / 3.0)
        for arm, mtypes in arm_map.items():
            if mt in mtypes:
                stats[arm]["pulls"] += 1
                stats[arm]["rewards"].append(rew)
                break

    total_pulls = max(1, sum(v["pulls"] for v in stats.values()))
    c_explore = 0.85
    arms_out: list[dict[str, Any]] = []
    for arm, st in stats.items():
        pulls = st["pulls"]
        mean_r = (sum(st["rewards"]) / pulls) if pulls > 0 else 0.45
        eligible = (
            True
            if arm == "EXPLORE_FRESH"
            else (has_near_miss if arm == "EXPLOIT_NEAR_MISS" else has_anchor)
        )
        ucb = mean_r + c_explore * math.sqrt(math.log(total_pulls + 2.0) / (pulls + 1.0))
        arms_out.append(
            {
                "arm": arm,
                "pulls": pulls,
                "meanReward": round(mean_r, 3),
                "ucbScore": round(ucb, 3),
                "eligible": eligible,
            }
        )

    eligible_arms = [a for a in arms_out if a["eligible"]]
    best = max(eligible_arms, key=lambda a: a["ucbScore"]) if eligible_arms else arms_out[0]
    return {
        "recommendedArm": best["arm"],
        "totalPulls": total_pulls,
        "arms": arms_out,
    }


def build_worker_cold_memory_dossier(ledger: ResearchLedger, spec: WorkerSpec) -> dict[str, Any]:
    """
    Assemble the complete, firewall-sanitized Per-Worker Cold Memory Contrastive Dossier
    used BOTH for LLM/Structured iteration prompting AND for the 5174 UI audit lab.
    """
    hydrate_worker_cold_memory(ledger, spec)
    trials = ledger.list_worker_trials_chrono(spec.worker_id, limit=250)
    s12_trials = [t for t in trials if t["stageReached"] in ("STAGE_1", "STAGE_2") and t.get("l1RankIc") is not None]

    # 1. Hot Working Trajectory (last 3 trials of THIS worker)
    hot_trajectory = [
        {
            "trialId": t["trialId"],
            "podTrialNo": t["podTrialNo"],
            "parentTrialId": t.get("parentTrialId"),
            "mutationType": t.get("mutationType", "EXPLORE"),
            "stageReached": t["stageReached"],
            "status": t["status"],
            "rejectCode": t.get("rejectCode"),
            "expression": t["expression"],
            "hypothesis": t["hypothesis"],
            "l1RankIc": t.get("l1RankIc"),
            "l1NwT": t.get("l1NwT"),
            "l1Turnover": t.get("l1Turnover"),
            "l1BreakevenBps": t.get("l1BreakevenBps"),
            "l2SignPreserved": t.get("l2SignPreserved"),
        }
        for t in trials[-3:]
    ]

    # 2. Positive Anchors (Top-3 proven winners / best signals of THIS worker)
    sorted_best = sorted(s12_trials, key=_trial_quality_key, reverse=True)
    positive_anchors = [
        {
            "trialId": t["trialId"],
            "podTrialNo": t["podTrialNo"],
            "status": t["status"],
            "expression": t["expression"],
            "hypothesis": t["hypothesis"],
            "l1RankIc": t.get("l1RankIc"),
            "l1NwT": t.get("l1NwT"),
            "l1Icir": t.get("l1Icir"),
            "l1Turnover": t.get("l1Turnover"),
            "l1BreakevenBps": t.get("l1BreakevenBps"),
            "cliffRetention": t.get("cliffRetention"),
            "eraConsistency": t.get("eraConsistency"),
            "l2SignPreserved": t.get("l2SignPreserved"),
        }
        for t in sorted_best[:3]
        if t["status"] == "ADMITTED" or float(t.get("l1RankIc") or 0.0) >= spec.min_l1_abs_ic
    ]

    # 3. Deterministic Scoreboard + Near-Miss Repair Queue + Distilled Rules
    scoreboard, near_miss_queue, _ = _distill_playbook_and_scoreboard(spec, trials)
    playbook_rules = ledger.list_pod_playbook_rules(spec.worker_id)

    # 4. Persisted Contrastive Diff Pairs
    contrastive_pairs = ledger.list_contrastive_pairs(spec.worker_id, limit=8)

    # 5. Grouped Failure Zones (deduplicated graveyard by reject_code)
    grave = ledger.get_pod_graveyard(spec.worker_id, limit=50)
    grp_map: dict[str, dict[str, Any]] = {}
    for g in grave:
        cat = g["category"]
        if cat not in grp_map:
            grp_map[cat] = {
                "category": cat,
                "count": 0,
                "latestLesson": g["lesson"],
                "sampleExpr": g["expression"],
            }
        grp_map[cat]["count"] += 1
    grouped_failures = sorted(grp_map.values(), key=lambda x: x["count"], reverse=True)

    ucb_strategy = compute_ucb_strategy(
        trials,
        has_near_miss=bool(near_miss_queue),
        has_anchor=bool(positive_anchors),
    )

    dossier = {
        "workerId": spec.worker_id,
        "workerName": spec.name,
        "totalTrials": len(trials),
        "admittedCount": sum(1 for t in trials if t["status"] == "ADMITTED"),
        "firewallAudit": {
            "containsL3": False,
            "containsL4": False,
            "tierScope": "L1_DIAGNOSTICS_AND_L2_BOOLEAN_ONLY",
        },
        "ucbStrategy": ucb_strategy,
        "hotTrajectory": hot_trajectory,
        "positiveAnchors": positive_anchors,
        "nearMissQueue": near_miss_queue,
        "contrastivePairs": contrastive_pairs,
        "operatorScoreboard": scoreboard[:10],
        "playbookRules": playbook_rules,
        "groupedFailureZones": grouped_failures[:6],
    }
    dossier["promptPreview"] = format_dossier_for_prompt(dossier, spec)
    return dossier


def format_dossier_for_prompt(dossier: dict[str, Any], spec: WorkerSpec) -> str:
    """Format compact, high-signal Chinese Cold Memory Contrastive briefing for LLM prompt injection."""
    lines: list[str] = [
        f"=== 【{spec.name}】专属冷记忆对照档案（严格隔离 L3/L4，仅含 L1 指标 + L2 方向布尔） ===",
    ]

    # Explore / Exploit UCB Recommendation
    ucb = dossier.get("ucbStrategy") or {}
    if ucb.get("recommendedArm"):
        lines.append(
            f"\n[0] 本轮 Explore/Exploit UCB 策略建议: {ucb['recommendedArm']} "
            "(在探索新机制、定向修复 Near-Miss、和标杆正交进化之间动态平衡)"
        )

    # Playbook Rules
    rules = dossier.get("playbookRules") or []
    if rules:
        lines.append("\n[1] 本赛道沉淀铁律 (Distilled Playbook):")
        for r in rules:
            lines.append(f"- [{r['ruleKind']}] {r['ruleText']}")

    # Positive Anchors
    anchors = dossier.get("positiveAnchors") or []
    if anchors:
        lines.append("\n[2] 本赛道标杆正样本 (Positive Anchors):")
        for a in anchors[:3]:
            cliff_s = f", Cliff={a['cliffRetention']*100:.0f}%" if a.get("cliffRetention") is not None else ""
            lines.append(
                f"- Trial #{a['trialId']} (P{a['podTrialNo']}, {a['status']}): "
                f"L1_IC={_sf(a['l1RankIc'],4):.4f}, NW-t={_sf(a['l1NwT'],2):.2f}, "
                f"BE={_sf(a['l1BreakevenBps'],1):.1f}bps{cliff_s} | expr={a['expression']}"
            )

    # Top Contrastive Diff Pairs (The Core of Cold-Memory Iteration!)
    pairs = dossier.get("contrastivePairs") or []
    if pairs:
        lines.append("\n[3] 核心正反对照演化对 (Contrastive A vs B Diffs — 请务必吸收成败归因):")
        for i, p in enumerate(pairs[:4], 1):
            d = p["deltaSummary"]
            lines.append(f"  对照 #{i} [{p['pairKind']}]: {p['attributionLesson']}")
            lines.append(f"    + 胜出/锚点 (#{p['anchorTrialId']}): {p['anchorExpr']}")
            lines.append(f"    - 对照/反例 (#{p['contrastTrialId']}): {p['contrastExpr']}")
            lines.append(
                f"    Δ 差分: ΔIC={d['deltaIc']:+.4f}, ΔNW-t={d['deltaNwT']:+.2f}, "
                f"新增算子={d['addedOps'] or '无'}, 舍弃算子={d['removedOps'] or '无'}"
            )

    # Near-Miss Repair Queue
    nms = dossier.get("nearMissQueue") or []
    if nms:
        lines.append("\n[4] 高潜力 Near-Miss 修复队列 (可直接指定 parent_trial_id 定向修复):")
        for nm in nms[:2]:
            lines.append(
                f"- parent_trial_id={nm['trialId']} (P{nm['podTrialNo']}, 拦截={nm['rejectCode']}, "
                f"L1_IC={_sf(nm['l1RankIc'],4):.4f}, NW-t={_sf(nm['l1NwT'],2):.2f}): "
                f"建议={nm['repairHint']} | expr={nm['expression']}"
            )

    # Operator Scoreboard
    sb = dossier.get("operatorScoreboard") or []
    if sb:
        top_sb = ", ".join(
            f"{x['operator']}(胜率{x['winRate']*100:.0f}%/IC={x['meanL1Ic']:.4f}/n={x['trials']})"
            for x in sb[:6]
        )
        lines.append(f"\n[5] 本赛道算子实测计分板: {top_sb}")

    # Grouped Failure Zones
    gf = dossier.get("groupedFailureZones") or []
    if gf:
        lines.append("\n[6] 本赛道聚类雷区 (严禁重复撞墙):")
        for g in gf[:4]:
            lines.append(f"- [{g['category']} ×{g['count']}] {g['latestLesson']}")

    # Hot Working Context (Last 3 rounds)
    hot = dossier.get("hotTrajectory") or []
    if hot:
        lines.append("\n[7] 最近热轨迹 (Hot Working Context, 最近 3 轮):")
        for h in hot:
            lines.append(
                f"- P{h['podTrialNo']} (#{h['trialId']}, {h['mutationType']}, {h['status']}/{h.get('rejectCode') or 'OK'}): "
                f"IC={_sf(h['l1RankIc'],4):.4f}, t={_sf(h['l1NwT'],2):.2f}"
            )

    return "\n".join(lines)
