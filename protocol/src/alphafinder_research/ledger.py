"""
Immutable SQLite Research Ledger for Multi-Pod Factor Mining.

Stores:
- Global Trial Ledger (`trials`): tracks BOTH N_pod and N_global for honest DSR/PBO accounting
- Admitted Factor Library (`admitted_factors`): graduated candidates with full provenance,
  L1/L2 metrics, Dual Audit certificates, Parameter Cliff & Era scores, exported `.afproj.json` path,
  and Human Gate B one-shot Blind Holdout (L3) / Final Vault (L4) unlock & contamination tracking!
- Failure Graveyard (`failure_graveyard`): per-Pod dead-end patterns injected into Planner context
- Live Orchestrator Events (`events`): audit trail of pod lifecycle & gate interceptions
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import threading
from typing import Any

from alphafinder.config import WORKSPACE_ROOT

RESEARCH_DB_PATH = WORKSPACE_ROOT / "var" / "research_ledger.sqlite"


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


class ResearchLedger:
    def __init__(self, db_path: Path = RESEARCH_DB_PATH) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _conn(self) -> sqlite3.Connection:
        con = sqlite3.connect(str(self.db_path), timeout=30.0)
        con.row_factory = sqlite3.Row
        return con

    def _init_schema(self) -> None:
        with self._lock:
            con = self._conn()
            try:
                con.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS trials (
                        trial_id INTEGER PRIMARY KEY AUTOINCREMENT,
                        global_trial_no INTEGER NOT NULL,
                        pod_trial_no INTEGER NOT NULL,
                        worker_id TEXT NOT NULL,
                        generation_id TEXT NOT NULL,
                        provider_mode TEXT NOT NULL,
                        hypothesis TEXT NOT NULL,
                        expression TEXT NOT NULL,
                        ast_hash TEXT NOT NULL,
                        dir_hash TEXT NOT NULL,
                        stage_reached TEXT NOT NULL,
                        status TEXT NOT NULL,
                        reject_code TEXT,
                        reject_reason TEXT,
                        l1_rank_ic REAL,
                        l1_icir REAL,
                        l1_nw_t REAL,
                        l1_turnover REAL,
                        l1_breakeven_bps REAL,
                        l1_coverage REAL,
                        ablation_corr REAL,
                        max_pod_corr REAL,
                        nearest_factor_id TEXT,
                        l2_sign_preserved INTEGER,
                        l2_rank_ic REAL,
                        cliff_retention REAL,
                        era_consistency REAL,
                        dual_audit_passed INTEGER,
                        diagnosis_envelope_json TEXT,
                        elapsed_ms REAL,
                        created_at TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS admitted_factors (
                        factor_id TEXT PRIMARY KEY,
                        trial_id INTEGER NOT NULL,
                        worker_id TEXT NOT NULL,
                        generation_id TEXT NOT NULL,
                        name TEXT NOT NULL,
                        hypothesis TEXT NOT NULL,
                        expression TEXT NOT NULL,
                        ast_hash TEXT NOT NULL,
                        dir_hash TEXT NOT NULL,
                        direction INTEGER NOT NULL,
                        indices_json TEXT NOT NULL,
                        l1_rank_ic REAL NOT NULL,
                        l1_icir REAL NOT NULL,
                        l1_nw_t REAL NOT NULL,
                        l1_turnover REAL NOT NULL,
                        l1_breakeven_bps REAL NOT NULL,
                        l2_rank_ic REAL NOT NULL,
                        l2_icir REAL NOT NULL,
                        cliff_retention REAL NOT NULL,
                        era_consistency REAL NOT NULL,
                        sp500_rank_ic REAL,
                        r2000_rank_ic REAL,
                        global_dsr REAL NOT NULL,
                        max_cross_pod_corr REAL NOT NULL,
                        ablation_corr REAL,
                        dual_audit_json TEXT NOT NULL,
                        exported_project_file TEXT,
                        l3_unlocked INTEGER NOT NULL DEFAULT 0,
                        l3_report_json TEXT,
                        l4_unlocked INTEGER NOT NULL DEFAULT 0,
                        l4_contaminated INTEGER NOT NULL DEFAULT 0,
                        l4_report_json TEXT,
                        created_at TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS failure_graveyard (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        worker_id TEXT NOT NULL,
                        dir_hash TEXT NOT NULL,
                        expression TEXT NOT NULL,
                        failure_category TEXT NOT NULL,
                        lesson TEXT NOT NULL,
                        created_at TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS events (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        worker_id TEXT NOT NULL,
                        level TEXT NOT NULL,
                        message TEXT NOT NULL,
                        created_at TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS pod_contrastive_memory (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        worker_id TEXT NOT NULL,
                        pair_kind TEXT NOT NULL,
                        anchor_trial_id INTEGER NOT NULL,
                        contrast_trial_id INTEGER NOT NULL,
                        anchor_expr TEXT NOT NULL,
                        contrast_expr TEXT NOT NULL,
                        anchor_metrics_json TEXT NOT NULL,
                        contrast_metrics_json TEXT NOT NULL,
                        delta_summary_json TEXT NOT NULL,
                        attribution_lesson TEXT NOT NULL,
                        confidence_score REAL NOT NULL,
                        created_at TEXT NOT NULL,
                        UNIQUE(worker_id, anchor_trial_id, contrast_trial_id)
                    );

                    CREATE TABLE IF NOT EXISTS pod_playbook_rules (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        worker_id TEXT NOT NULL,
                        rule_kind TEXT NOT NULL,
                        rule_text TEXT NOT NULL,
                        evidence_json TEXT NOT NULL,
                        win_rate REAL,
                        mean_ic REAL,
                        updated_at TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS llm_usage_log (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        worker_id TEXT NOT NULL,
                        provider TEXT NOT NULL,
                        model TEXT NOT NULL,
                        purpose TEXT NOT NULL,
                        prompt_tokens INTEGER NOT NULL DEFAULT 0,
                        completion_tokens INTEGER NOT NULL DEFAULT 0,
                        estimated_cost_usd REAL NOT NULL DEFAULT 0.0,
                        latency_ms REAL NOT NULL DEFAULT 0.0,
                        ok INTEGER NOT NULL DEFAULT 1,
                        created_at TEXT NOT NULL
                    );
                    """
                )
                # Idempotent column migrations for evolutionary lineage, AST tracking & net-of-cost/SP500 metrics
                existing_cols = {
                    r["name"] for r in con.execute("PRAGMA table_info(trials)").fetchall()
                }
                migrations = [
                    ("parent_trial_id", "INTEGER"),
                    ("mutation_type", "TEXT DEFAULT 'EXPLORE'"),
                    ("operators_json", "TEXT DEFAULT '[]'"),
                    ("fields_json", "TEXT DEFAULT '[]'"),
                    ("l1_size_corr", "REAL"),
                    ("l1_net_ls_sharpe", "REAL"),
                    ("sp500_rank_ic", "REAL"),
                ]
                for col_name, col_type in migrations:
                    if col_name not in existing_cols:
                        con.execute(f"ALTER TABLE trials ADD COLUMN {col_name} {col_type}")

                existing_adm_cols = {
                    r["name"] for r in con.execute("PRAGMA table_info(admitted_factors)").fetchall()
                }
                if "l1_net_ls_sharpe" not in existing_adm_cols:
                    con.execute("ALTER TABLE admitted_factors ADD COLUMN l1_net_ls_sharpe REAL")
                con.commit()
            finally:
                con.close()

    def log_event(self, worker_id: str, level: str, message: str) -> dict:
        ts = _now_iso()
        with self._lock:
            con = self._conn()
            try:
                cur = con.execute(
                    "INSERT INTO events (worker_id, level, message, created_at) VALUES (?, ?, ?, ?)",
                    (worker_id, level, message, ts),
                )
                con.commit()
                return {"id": cur.lastrowid, "workerId": worker_id, "level": level, "message": message, "createdAt": ts}
            finally:
                con.close()

    def get_trial_counts(self) -> dict[str, Any]:
        with self._lock:
            con = self._conn()
            try:
                total = con.execute("SELECT COUNT(*) FROM trials").fetchone()[0]
                rows = con.execute(
                    """
                    SELECT worker_id,
                           COUNT(*) AS n_trials,
                           SUM(CASE WHEN status = 'ADMITTED' THEN 1 ELSE 0 END) AS n_admitted,
                           SUM(CASE WHEN stage_reached = 'STAGE_0' THEN 1 ELSE 0 END) AS n_s0_reject,
                           SUM(CASE WHEN stage_reached = 'STAGE_1' THEN 1 ELSE 0 END) AS n_s1_reject,
                           SUM(CASE WHEN stage_reached = 'STAGE_2' AND status != 'ADMITTED' THEN 1 ELSE 0 END) AS n_s2_reject
                    FROM trials
                    GROUP BY worker_id
                    """
                ).fetchall()
                by_pod = {
                    r["worker_id"]: {
                        "trials": int(r["n_trials"]),
                        "admitted": int(r["n_admitted"] or 0),
                        "s0Rejected": int(r["n_s0_reject"] or 0),
                        "s1Rejected": int(r["n_s1_reject"] or 0),
                        "s2Rejected": int(r["n_s2_reject"] or 0),
                    }
                    for r in rows
                }
                return {"globalTrials": int(total), "byPod": by_pod}
            finally:
                con.close()

    def has_dir_hash(self, dir_hash: str) -> bool:
        with self._lock:
            con = self._conn()
            try:
                r = con.execute("SELECT 1 FROM trials WHERE dir_hash = ? LIMIT 1", (dir_hash,)).fetchone()
                return r is not None
            finally:
                con.close()

    def record_trial(self, payload: dict[str, Any]) -> int:
        ts = _now_iso()
        with self._lock:
            con = self._conn()
            try:
                # Only count trials that touched L1 data (STAGE_1 / STAGE_2) in global DSR trial budget
                n_global = con.execute(
                    "SELECT COUNT(*) FROM trials WHERE stage_reached IN ('STAGE_1', 'STAGE_2')"
                ).fetchone()[0]
                n_pod = con.execute(
                    "SELECT COUNT(*) FROM trials WHERE worker_id = ? AND stage_reached IN ('STAGE_1', 'STAGE_2')",
                    (payload["worker_id"],),
                ).fetchone()[0]
                inc = 1 if payload["stage_reached"] in ("STAGE_1", "STAGE_2") else 0
                cur = con.execute(
                    """
                    INSERT INTO trials (
                        global_trial_no, pod_trial_no, worker_id, generation_id, provider_mode,
                        hypothesis, expression, ast_hash, dir_hash, stage_reached, status,
                        reject_code, reject_reason, l1_rank_ic, l1_icir, l1_nw_t, l1_turnover,
                        l1_breakeven_bps, l1_coverage, l1_size_corr, l1_net_ls_sharpe, sp500_rank_ic,
                        ablation_corr, max_pod_corr, nearest_factor_id,
                        l2_sign_preserved, l2_rank_ic, cliff_retention, era_consistency,
                        dual_audit_passed, diagnosis_envelope_json, parent_trial_id, mutation_type,
                        operators_json, fields_json, elapsed_ms, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        n_global + inc,
                        n_pod + inc,
                        payload["worker_id"],
                        payload["generation_id"],
                        payload.get("provider_mode", "STRUCTURED"),
                        payload["hypothesis"],
                        payload["expression"],
                        payload["ast_hash"],
                        payload["dir_hash"],
                        payload["stage_reached"],
                        payload["status"],
                        payload.get("reject_code"),
                        payload.get("reject_reason"),
                        payload.get("l1_rank_ic"),
                        payload.get("l1_icir"),
                        payload.get("l1_nw_t"),
                        payload.get("l1_turnover"),
                        payload.get("l1_breakeven_bps"),
                        payload.get("l1_coverage"),
                        payload.get("l1_size_corr"),
                        payload.get("l1_net_ls_sharpe"),
                        payload.get("sp500_rank_ic"),
                        payload.get("ablation_corr"),
                        payload.get("max_pod_corr"),
                        payload.get("nearest_factor_id"),
                        1 if payload.get("l2_sign_preserved") else (0 if payload.get("l2_sign_preserved") is False else None),
                        payload.get("l2_rank_ic"),
                        payload.get("cliff_retention"),
                        payload.get("era_consistency"),
                        1 if payload.get("dual_audit_passed") else (0 if payload.get("dual_audit_passed") is False else None),
                        json.dumps(payload.get("diagnosis_envelope") or {}, ensure_ascii=False),
                        payload.get("parent_trial_id"),
                        payload.get("mutation_type", "EXPLORE"),
                        json.dumps(payload.get("operators") or [], ensure_ascii=False),
                        json.dumps(payload.get("fields") or [], ensure_ascii=False),
                        payload.get("elapsed_ms", 0.0),
                        ts,
                    ),
                )
                con.commit()
                return int(cur.lastrowid)
            finally:
                con.close()

    def record_graveyard(self, worker_id: str, dir_hash: str, expression: str, category: str, lesson: str) -> None:
        ts = _now_iso()
        with self._lock:
            con = self._conn()
            try:
                con.execute(
                    """
                    INSERT INTO failure_graveyard (worker_id, dir_hash, expression, failure_category, lesson, created_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (worker_id, dir_hash, expression, category, lesson, ts),
                )
                con.commit()
            finally:
                con.close()

    def get_pod_graveyard(self, worker_id: str, limit: int = 12) -> list[dict]:
        with self._lock:
            con = self._conn()
            try:
                rows = con.execute(
                    """
                    SELECT id, worker_id, dir_hash, expression, failure_category, lesson, created_at
                    FROM failure_graveyard
                    WHERE worker_id = ?
                    ORDER BY id DESC LIMIT ?
                    """,
                    (worker_id, limit),
                ).fetchall()
                return [
                    {
                        "id": r["id"],
                        "workerId": r["worker_id"],
                        "dirHash": r["dir_hash"],
                        "expression": r["expression"],
                        "category": r["failure_category"],
                        "lesson": r["lesson"],
                        "createdAt": r["created_at"],
                    }
                    for r in rows
                ]
            finally:
                con.close()

    def list_all_graveyard(self, limit: int = 80) -> list[dict]:
        with self._lock:
            con = self._conn()
            try:
                rows = con.execute(
                    """
                    SELECT id, worker_id, dir_hash, expression, failure_category, lesson, created_at
                    FROM failure_graveyard
                    ORDER BY id DESC LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
                return [
                    {
                        "id": r["id"],
                        "workerId": r["worker_id"],
                        "dirHash": r["dir_hash"],
                        "expression": r["expression"],
                        "category": r["failure_category"],
                        "lesson": r["lesson"],
                        "createdAt": r["created_at"],
                    }
                    for r in rows
                ]
            finally:
                con.close()

    def admit_factor(self, rec: dict[str, Any]) -> None:
        ts = _now_iso()
        with self._lock:
            con = self._conn()
            try:
                con.execute(
                    """
                    INSERT OR REPLACE INTO admitted_factors (
                        factor_id, trial_id, worker_id, generation_id, name, hypothesis,
                        expression, ast_hash, dir_hash, direction, indices_json,
                        l1_rank_ic, l1_icir, l1_nw_t, l1_turnover, l1_breakeven_bps, l1_net_ls_sharpe,
                        l2_rank_ic, l2_icir, cliff_retention, era_consistency,
                        sp500_rank_ic, r2000_rank_ic, global_dsr, max_cross_pod_corr,
                        ablation_corr, dual_audit_json, exported_project_file, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        rec["factor_id"],
                        rec["trial_id"],
                        rec["worker_id"],
                        rec["generation_id"],
                        rec["name"],
                        rec["hypothesis"],
                        rec["expression"],
                        rec["ast_hash"],
                        rec["dir_hash"],
                        rec["direction"],
                        json.dumps(rec["indices"]),
                        rec["l1_rank_ic"],
                        rec["l1_icir"],
                        rec["l1_nw_t"],
                        rec["l1_turnover"],
                        rec["l1_breakeven_bps"],
                        rec.get("l1_net_ls_sharpe"),
                        rec["l2_rank_ic"],
                        rec["l2_icir"],
                        rec["cliff_retention"],
                        rec["era_consistency"],
                        rec.get("sp500_rank_ic"),
                        rec.get("r2000_rank_ic"),
                        rec["global_dsr"],
                        rec["max_cross_pod_corr"],
                        rec.get("ablation_corr"),
                        json.dumps(rec["dual_audit"], ensure_ascii=False),
                        rec.get("exported_project_file"),
                        ts,
                    ),
                )
                con.commit()
            finally:
                con.close()

    def update_factor_unlock(
        self,
        factor_id: str,
        *,
        tier: str,
        report: dict[str, Any],
    ) -> None:
        with self._lock:
            con = self._conn()
            try:
                if tier == "L3":
                    con.execute(
                        "UPDATE admitted_factors SET l3_unlocked = 1, l3_report_json = ? WHERE factor_id = ?",
                        (json.dumps(report, ensure_ascii=False), factor_id),
                    )
                elif tier == "L4":
                    con.execute(
                        "UPDATE admitted_factors SET l4_unlocked = 1, l4_contaminated = 1, l4_report_json = ? WHERE factor_id = ?",
                        (json.dumps(report, ensure_ascii=False), factor_id),
                    )
                con.commit()
            finally:
                con.close()

    def list_admitted_factors(self) -> list[dict]:
        with self._lock:
            con = self._conn()
            try:
                rows = con.execute("SELECT * FROM admitted_factors ORDER BY created_at DESC").fetchall()
                return [self._row_to_factor_dict(r) for r in rows]
            finally:
                con.close()

    def get_admitted_factor(self, factor_id: str) -> dict | None:
        with self._lock:
            con = self._conn()
            try:
                r = con.execute("SELECT * FROM admitted_factors WHERE factor_id = ?", (factor_id,)).fetchone()
                return self._row_to_factor_dict(r) if r else None
            finally:
                con.close()

    def _row_to_factor_dict(self, r: sqlite3.Row) -> dict:
        return {
            "factorId": r["factor_id"],
            "trialId": r["trial_id"],
            "workerId": r["worker_id"],
            "generationId": r["generation_id"],
            "name": r["name"],
            "hypothesis": r["hypothesis"],
            "expression": r["expression"],
            "astHash": r["ast_hash"],
            "dirHash": r["dir_hash"],
            "direction": r["direction"],
            "indices": json.loads(r["indices_json"]),
            "l1RankIc": r["l1_rank_ic"],
            "l1Icir": r["l1_icir"],
            "l1NwT": r["l1_nw_t"],
            "l1Turnover": r["l1_turnover"],
            "l1BreakevenBps": r["l1_breakeven_bps"],
            "l1NetLsSharpe": r["l1_net_ls_sharpe"] if "l1_net_ls_sharpe" in set(r.keys()) else None,
            "l2RankIc": r["l2_rank_ic"],
            "l2Icir": r["l2_icir"],
            "cliffRetention": r["cliff_retention"],
            "eraConsistency": r["era_consistency"],
            "sp500RankIc": r["sp500_rank_ic"],
            "r2000RankIc": r["r2000_rank_ic"],
            "globalDsr": r["global_dsr"],
            "maxCrossPodCorr": r["max_cross_pod_corr"],
            "ablationCorr": r["ablation_corr"],
            "dualAudit": json.loads(r["dual_audit_json"]),
            "exportedProjectFile": r["exported_project_file"],
            "l3Unlocked": bool(r["l3_unlocked"]),
            "l3Report": json.loads(r["l3_report_json"]) if r["l3_report_json"] else None,
            "l4Unlocked": bool(r["l4_unlocked"]),
            "l4Contaminated": bool(r["l4_contaminated"]),
            "l4Report": json.loads(r["l4_report_json"]) if r["l4_report_json"] else None,
            "createdAt": r["created_at"],
        }

    def _row_to_trial_dict(self, r: sqlite3.Row) -> dict:
        keys = set(r.keys())
        return {
            "trialId": r["trial_id"],
            "globalTrialNo": r["global_trial_no"],
            "podTrialNo": r["pod_trial_no"],
            "workerId": r["worker_id"],
            "generationId": r["generation_id"],
            "providerMode": r["provider_mode"],
            "hypothesis": r["hypothesis"],
            "expression": r["expression"],
            "astHash": r["ast_hash"],
            "dirHash": r["dir_hash"],
            "stageReached": r["stage_reached"],
            "status": r["status"],
            "rejectCode": r["reject_code"],
            "rejectReason": r["reject_reason"],
            "l1RankIc": r["l1_rank_ic"],
            "l1Icir": r["l1_icir"],
            "l1NwT": r["l1_nw_t"],
            "l1Turnover": r["l1_turnover"],
            "l1BreakevenBps": r["l1_breakeven_bps"],
            "l1Coverage": r["l1_coverage"],
            "l1SizeCorr": r["l1_size_corr"] if "l1_size_corr" in keys else None,
            "l1NetLsSharpe": r["l1_net_ls_sharpe"] if "l1_net_ls_sharpe" in keys else None,
            "sp500RankIc": r["sp500_rank_ic"] if "sp500_rank_ic" in keys else None,
            "ablationCorr": r["ablation_corr"],
            "maxPodCorr": r["max_pod_corr"],
            "nearestFactorId": r["nearest_factor_id"],
            "l2SignPreserved": None if r["l2_sign_preserved"] is None else bool(r["l2_sign_preserved"]),
            "l2RankIc": r["l2_rank_ic"],
            "cliffRetention": r["cliff_retention"],
            "eraConsistency": r["era_consistency"],
            "dualAuditPassed": None if r["dual_audit_passed"] is None else bool(r["dual_audit_passed"]),
            "diagnosisEnvelope": json.loads(r["diagnosis_envelope_json"] or "{}"),
            "parentTrialId": r["parent_trial_id"] if "parent_trial_id" in keys else None,
            "mutationType": (r["mutation_type"] if "mutation_type" in keys else None) or "EXPLORE",
            "operators": json.loads(r["operators_json"] or "[]") if "operators_json" in keys else [],
            "fields": json.loads(r["fields_json"] or "[]") if "fields_json" in keys else [],
            "elapsedMs": r["elapsed_ms"],
            "createdAt": r["created_at"],
        }

    def get_trial_by_id(self, trial_id: int) -> dict | None:
        with self._lock:
            con = self._conn()
            try:
                r = con.execute("SELECT * FROM trials WHERE trial_id = ?", (trial_id,)).fetchone()
                return self._row_to_trial_dict(r) if r else None
            finally:
                con.close()

    def list_trials(self, limit: int = 120, worker_id: str | None = None) -> list[dict]:
        with self._lock:
            con = self._conn()
            try:
                if worker_id:
                    rows = con.execute(
                        "SELECT * FROM trials WHERE worker_id = ? ORDER BY trial_id DESC LIMIT ?",
                        (worker_id, limit),
                    ).fetchall()
                else:
                    rows = con.execute(
                        "SELECT * FROM trials ORDER BY trial_id DESC LIMIT ?",
                        (limit,),
                    ).fetchall()
                return [self._row_to_trial_dict(r) for r in rows]
            finally:
                con.close()

    def list_worker_trials_chrono(self, worker_id: str, limit: int = 250) -> list[dict]:
        with self._lock:
            con = self._conn()
            try:
                rows = con.execute(
                    "SELECT * FROM trials WHERE worker_id = ? ORDER BY trial_id ASC LIMIT ?",
                    (worker_id, limit),
                ).fetchall()
                return [self._row_to_trial_dict(r) for r in rows]
            finally:
                con.close()

    # ------------------------------------------------------------------
    # Per-Worker Cold Memory (Contrastive Pairs + Distilled Playbook)
    # ------------------------------------------------------------------

    def upsert_contrastive_pair(self, rec: dict[str, Any]) -> None:
        ts = _now_iso()
        with self._lock:
            con = self._conn()
            try:
                con.execute(
                    """
                    INSERT OR REPLACE INTO pod_contrastive_memory (
                        worker_id, pair_kind, anchor_trial_id, contrast_trial_id,
                        anchor_expr, contrast_expr, anchor_metrics_json, contrast_metrics_json,
                        delta_summary_json, attribution_lesson, confidence_score, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        rec["worker_id"],
                        rec["pair_kind"],
                        int(rec["anchor_trial_id"]),
                        int(rec["contrast_trial_id"]),
                        rec["anchor_expr"],
                        rec["contrast_expr"],
                        json.dumps(rec["anchor_metrics"], ensure_ascii=False),
                        json.dumps(rec["contrast_metrics"], ensure_ascii=False),
                        json.dumps(rec["delta_summary"], ensure_ascii=False),
                        rec["attribution_lesson"],
                        float(rec["confidence_score"]),
                        ts,
                    ),
                )
                con.commit()
            finally:
                con.close()

    def list_contrastive_pairs(self, worker_id: str, limit: int = 12) -> list[dict]:
        with self._lock:
            con = self._conn()
            try:
                rows = con.execute(
                    """
                    SELECT * FROM pod_contrastive_memory
                    WHERE worker_id = ?
                    ORDER BY confidence_score DESC, id DESC
                    LIMIT ?
                    """,
                    (worker_id, limit),
                ).fetchall()
                return [
                    {
                        "id": r["id"],
                        "workerId": r["worker_id"],
                        "pairKind": r["pair_kind"],
                        "anchorTrialId": r["anchor_trial_id"],
                        "contrastTrialId": r["contrast_trial_id"],
                        "anchorExpr": r["anchor_expr"],
                        "contrastExpr": r["contrast_expr"],
                        "anchorMetrics": json.loads(r["anchor_metrics_json"]),
                        "contrastMetrics": json.loads(r["contrast_metrics_json"]),
                        "deltaSummary": json.loads(r["delta_summary_json"]),
                        "attributionLesson": r["attribution_lesson"],
                        "confidenceScore": r["confidence_score"],
                        "createdAt": r["created_at"],
                    }
                    for r in rows
                ]
            finally:
                con.close()

    def replace_pod_playbook_rules(
        self,
        worker_id: str,
        rules: list[dict[str, Any]],
        *,
        preserve_kinds: tuple[str, ...] = ("LLM_REFLECTION",),
    ) -> None:
        ts = _now_iso()
        with self._lock:
            con = self._conn()
            try:
                if preserve_kinds:
                    ph = ",".join("?" for _ in preserve_kinds)
                    con.execute(
                        f"DELETE FROM pod_playbook_rules WHERE worker_id = ? AND rule_kind NOT IN ({ph})",
                        (worker_id, *preserve_kinds),
                    )
                else:
                    con.execute("DELETE FROM pod_playbook_rules WHERE worker_id = ?", (worker_id,))
                for rule in rules:
                    con.execute(
                        """
                        INSERT INTO pod_playbook_rules (
                            worker_id, rule_kind, rule_text, evidence_json, win_rate, mean_ic, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            worker_id,
                            rule["ruleKind"],
                            rule["ruleText"],
                            json.dumps(rule.get("evidence") or {}, ensure_ascii=False),
                            rule.get("winRate"),
                            rule.get("meanIc"),
                            ts,
                        ),
                    )
                con.commit()
            finally:
                con.close()

    def replace_pod_llm_reflections(self, worker_id: str, reflections: list[str]) -> None:
        ts = _now_iso()
        with self._lock:
            con = self._conn()
            try:
                con.execute(
                    "DELETE FROM pod_playbook_rules WHERE worker_id = ? AND rule_kind = 'LLM_REFLECTION'",
                    (worker_id,),
                )
                for text in reflections[:3]:
                    con.execute(
                        """
                        INSERT INTO pod_playbook_rules (
                            worker_id, rule_kind, rule_text, evidence_json, win_rate, mean_ic, updated_at
                        ) VALUES (?, 'LLM_REFLECTION', ?, '{}', NULL, NULL, ?)
                        """,
                        (worker_id, text.strip(), ts),
                    )
                con.commit()
            finally:
                con.close()

    def record_llm_usage(
        self,
        *,
        worker_id: str,
        provider: str,
        model: str,
        purpose: str,
        prompt_tokens: int,
        completion_tokens: int,
        estimated_cost_usd: float,
        latency_ms: float,
        ok: bool = True,
    ) -> None:
        ts = _now_iso()
        with self._lock:
            con = self._conn()
            try:
                con.execute(
                    """
                    INSERT INTO llm_usage_log (
                        worker_id, provider, model, purpose,
                        prompt_tokens, completion_tokens, estimated_cost_usd, latency_ms, ok, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        worker_id,
                        provider,
                        model,
                        purpose,
                        int(prompt_tokens),
                        int(completion_tokens),
                        float(estimated_cost_usd),
                        float(latency_ms),
                        1 if ok else 0,
                        ts,
                    ),
                )
                con.commit()
            finally:
                con.close()

    def get_llm_usage_summary(self) -> dict[str, Any]:
        with self._lock:
            con = self._conn()
            try:
                r = con.execute(
                    """
                    SELECT COUNT(*) AS calls,
                           COALESCE(SUM(prompt_tokens), 0) AS pt,
                           COALESCE(SUM(completion_tokens), 0) AS ct,
                           COALESCE(SUM(estimated_cost_usd), 0.0) AS cost,
                           COALESCE(AVG(latency_ms), 0.0) AS avg_lat
                    FROM llm_usage_log
                    """
                ).fetchone()
                admitted = con.execute("SELECT COUNT(*) FROM admitted_factors").fetchone()[0]
                cost = float(r["cost"] or 0.0)
                return {
                    "totalCalls": int(r["calls"] or 0),
                    "promptTokens": int(r["pt"] or 0),
                    "completionTokens": int(r["ct"] or 0),
                    "totalTokens": int((r["pt"] or 0) + (r["ct"] or 0)),
                    "estimatedCostUsd": round(cost, 4),
                    "costPerAdmittedUsd": round(cost / max(1, int(admitted)), 4) if cost > 0 else 0.0,
                    "avgLatencyMs": round(float(r["avg_lat"] or 0.0), 1),
                }
            finally:
                con.close()

    def list_pod_playbook_rules(self, worker_id: str) -> list[dict]:
        with self._lock:
            con = self._conn()
            try:
                rows = con.execute(
                    "SELECT * FROM pod_playbook_rules WHERE worker_id = ? ORDER BY id ASC",
                    (worker_id,),
                ).fetchall()
                return [
                    {
                        "id": r["id"],
                        "workerId": r["worker_id"],
                        "ruleKind": r["rule_kind"],
                        "ruleText": r["rule_text"],
                        "evidence": json.loads(r["evidence_json"] or "{}"),
                        "winRate": r["win_rate"],
                        "meanIc": r["mean_ic"],
                        "updatedAt": r["updated_at"],
                    }
                    for r in rows
                ]
            finally:
                con.close()

    def get_cold_memory_counts_by_pod(self) -> dict[str, dict[str, int]]:
        with self._lock:
            con = self._conn()
            try:
                p_rows = con.execute(
                    "SELECT worker_id, COUNT(*) AS cnt FROM pod_contrastive_memory GROUP BY worker_id"
                ).fetchall()
                r_rows = con.execute(
                    "SELECT worker_id, COUNT(*) AS cnt FROM pod_playbook_rules GROUP BY worker_id"
                ).fetchall()
                out: dict[str, dict[str, int]] = {}
                for r in p_rows:
                    out.setdefault(r["worker_id"], {"contrastivePairs": 0, "playbookRules": 0})[
                        "contrastivePairs"
                    ] = int(r["cnt"])
                for r in r_rows:
                    out.setdefault(r["worker_id"], {"contrastivePairs": 0, "playbookRules": 0})[
                        "playbookRules"
                    ] = int(r["cnt"])
                return out
            finally:
                con.close()

    def list_events(self, limit: int = 80) -> list[dict]:
        with self._lock:
            con = self._conn()
            try:
                rows = con.execute(
                    "SELECT id, worker_id, level, message, created_at FROM events ORDER BY id DESC LIMIT ?",
                    (limit,),
                ).fetchall()
                return [
                    {
                        "id": r["id"],
                        "workerId": r["worker_id"],
                        "level": r["level"],
                        "message": r["message"],
                        "createdAt": r["created_at"],
                    }
                    for r in rows
                ]
            finally:
                con.close()

    def clear_all_for_new_session(self, preserve_cold_memory: bool = False) -> None:
        with self._lock:
            con = self._conn()
            try:
                if preserve_cold_memory:
                    con.executescript(
                        "DELETE FROM trials; DELETE FROM admitted_factors; DELETE FROM failure_graveyard; DELETE FROM events;"
                    )
                else:
                    con.executescript(
                        """
                        DELETE FROM trials;
                        DELETE FROM admitted_factors;
                        DELETE FROM failure_graveyard;
                        DELETE FROM events;
                        DELETE FROM pod_contrastive_memory;
                        DELETE FROM pod_playbook_rules;
                        """
                    )
                con.commit()
            finally:
                con.close()
