"""
3-Stage Cascading Funnel, Gate 5 Domain Scope & Anti-Fake Ablation Check,
Cross-Pod Orthogonality Gate, Parameter Cliff Audit (±20%), Era Consistency,
and SP500 vs R2000 Capacity Split Check.

Strictly enforces the 4-Tier Data Firewall:
- LLM workers NEVER receive L3 (Blind Holdout) or L4 (Final Vault) numbers!
- Diagnosis Envelopes contain ONLY sanitized L1/L2 diagnostic summaries.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
import threading
import time
from typing import Any
import numpy as np
import polars as pl
from scipy.stats import norm

from alphafinder.audit.causality import run_dual_causality_audit
from alphafinder.data.catalog import open_readonly_connection
from alphafinder.data.loader import UniverseSpec, load_pit_panel
from alphafinder.dsl.compiler import CompiledDsl, compile_market_dsl
from alphafinder.dsl.executor import execute_compiled_dsl
from alphafinder_research.specs import WorkerSpec

_PANEL_CACHE_LOCK = threading.Lock()
_PANEL_CACHE: dict[tuple, tuple[pl.DataFrame, dict]] = {}


def _worker_horizon_days(spec: WorkerSpec) -> int:
    """Match evaluation holding horizon to worker trading frequency (weekly 5D vs monthly 20D)."""
    return 20 if spec.worker_id == "W6_FUNDAMENTAL" else 5


def _sf(v: object, digits: int = 4, default: float = 0.0) -> float:
    if v is None:
        return default
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return default
    return round(fv, digits) if math.isfinite(fv) else default


def _newey_west_tstat(x: np.ndarray, lags: int = 5) -> float:
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 10:
        return 0.0
    mu = float(np.mean(x))
    xc = x - mu
    var = float(np.dot(xc, xc) / n)
    max_l = min(lags, n - 2)
    for l in range(1, max_l + 1):
        w = 1.0 - l / (max_l + 1.0)
        var += 2.0 * w * float(np.dot(xc[l:], xc[:-l]) / n)
    return float(mu / math.sqrt(var / n)) if var > 1e-16 else 0.0


def _global_dsr(daily_ics: np.ndarray, n_global_trials: int) -> float:
    """Deflated Sharpe Ratio proxy computed on daily Rank IC series under global N_trials."""
    r = daily_ics[np.isfinite(daily_ics)]
    n = len(r)
    if n < 20:
        return 0.5
    mu = float(np.mean(r))
    sd = float(np.std(r, ddof=1))
    if sd <= 1e-12:
        return 0.5
    sr = abs(mu) / sd
    z = (r - mu) / sd
    skew = float(np.mean(z ** 3))
    kurt = float(np.mean(z ** 4))
    nt = max(1, int(n_global_trials))
    if nt == 1:
        sr0 = 0.0
    else:
        euler = 0.5772156649
        z1 = float(norm.ppf(1.0 - 1.0 / nt))
        z2 = float(norm.ppf(1.0 - 1.0 / (nt * math.e)))
        sr0 = ((1.0 - euler) * z1 + euler * z2) / math.sqrt(n)
    denom_sq = max(1e-8, 1.0 - skew * sr + ((kurt - 1.0) / 4.0) * (sr ** 2))
    stat = (sr - sr0) * math.sqrt(n - 1.0) / math.sqrt(denom_sq)
    return float(np.clip(norm.cdf(stat), 0.0, 1.0))


# ---------------------------------------------------------------------------
# Stage 0 (<5ms): 4 Static Anti-Leakage Gates + Gate 5 Domain Scope + Complexity + Dedup
# ---------------------------------------------------------------------------

@dataclass
class Stage0Result:
    ok: bool
    compiled: CompiledDsl
    reject_code: str | None = None
    reject_reason: str | None = None
    operator_count: int = 0


def run_stage0_static_and_domain_gate(
    expression: str,
    spec: WorkerSpec,
    existing_dir_hash_fn,
) -> Stage0Result:
    compiled = compile_market_dsl(expression, spec.splits.l1_train_start, spec.splits.l2_val_end)
    if not compiled.ok:
        first_err = next((d for d in compiled.diagnostics if d.severity == "error"), None)
        return Stage0Result(
            ok=False,
            compiled=compiled,
            reject_code=first_err.code if first_err else "COMPILE_ERROR",
            reject_reason=first_err.message if first_err else "DSL 静态编译未通过",
        )

    # 1. Direction-invariant duplicate guard
    if existing_dir_hash_fn(compiled.direction_invariant_hash):
        return Stage0Result(
            ok=False,
            compiled=compiled,
            reject_code="DUPLICATE_DIR_HASH",
            reject_reason=f"方向无关 AST 哈希重复（{compiled.direction_invariant_hash}），禁止镜像换皮提交",
        )

    # 2. AST Complexity cap (anti-overfitting parsimony gate)
    op_nodes = [n for n in compiled.dag_nodes if n.stage_kind not in ("INPUT", "OUTPUT")]
    if len(op_nodes) > spec.max_ast_operators:
        return Stage0Result(
            ok=False,
            compiled=compiled,
            reject_code="COMPLEXITY_EXCEEDED",
            reject_reason=f"算子节点数 ({len(op_nodes)}) 超出本赛道上限 {spec.max_ast_operators}（简洁度防过拟合拦截）",
            operator_count=len(op_nodes),
        )

    # 3. Gate 5: Worker Domain Field Whitelist & Required Domain Fields
    used_names = {f.name for f in compiled.fields_used}
    allowed_set = set(spec.allowed_fields)
    disallowed = used_names - allowed_set
    if disallowed:
        return Stage0Result(
            ok=False,
            compiled=compiled,
            reject_code="GATE5_DISALLOWED_FIELD",
            reject_reason=f"Gate 5 赛道隔离拦截：【{spec.name}】禁止使用字段 {', '.join(sorted(disallowed))}",
            operator_count=len(op_nodes),
        )

    if spec.required_any_fields and not (used_names & set(spec.required_any_fields)):
        return Stage0Result(
            ok=False,
            compiled=compiled,
            reject_code="GATE5_MISSING_DOMAIN_FIELD",
            reject_reason=f"Gate 5 赛道隔离拦截：必须至少引用以下核心赛道字段之一：{', '.join(spec.required_any_fields)}",
            operator_count=len(op_nodes),
        )

    if spec.min_window_required is not None:
        win_vals = [
            int(n.scalar_args["window"])
            for n in compiled.dag_nodes
            if "window" in n.scalar_args
        ]
        if not win_vals or max(win_vals) < spec.min_window_required:
            return Stage0Result(
                ok=False,
                compiled=compiled,
                reject_code="GATE5_WINDOW_TOO_SHORT",
                reject_reason=f"Gate 5 赛道约束：【{spec.name}】至少需要一个窗口 >= {spec.min_window_required} 交易日（防滑入超短反转）",
                operator_count=len(op_nodes),
            )

    return Stage0Result(ok=True, compiled=compiled, operator_count=len(op_nodes))


# ---------------------------------------------------------------------------
# Fast Vectorized Signal Metrics Helper (used by Stage 1, Stage 2, Cliff, L3, L4)
# ---------------------------------------------------------------------------

def _fast_slice_metrics(
    panel_with_fwd: pl.DataFrame,
    sig_df: pl.DataFrame,
    date_start: str,
    date_end: str,
    direction: int | None = None,
    horizon_days: int = 5,
) -> dict[str, Any]:
    """
    Ultra-fast Polars cross-sectional evaluator over [date_start, date_end].
    Uses horizon-matched executable forward returns (tr_o[t+1+h]/tr_o[t+1] - 1)
    with Newey-West autocorrelation correction (lags = horizon_days) and
    horizon-matched rebalance turnover so metrics match real weekly/monthly trading.
    """
    fwd_col = "_fwd_h" if "_fwd_h" in panel_with_fwd.columns else "_fwd_1d"
    sub = (
        panel_with_fwd.with_columns(sig_df["signal"].alias("_sig"))
        .filter(
            (pl.col("date") >= pl.lit(date_start).str.to_date())
            & (pl.col("date") <= pl.lit(date_end).str.to_date())
            & pl.col("in_universe")
        )
    )
    if sub.height == 0:
        return {"ok": False, "reason": "区间内无有效股票池样本"}

    cov_df = sub.group_by("date").agg(
        (pl.col("_sig").is_not_null().sum() / pl.len()).alias("cov")
    )
    avg_cov = float(cov_df["cov"].mean() or 0.0) if cov_df.height > 0 else 0.0

    valid = sub.filter(pl.col("_sig").is_not_null() & pl.col(fwd_col).is_not_null())
    if valid.height < 500:
        return {"ok": False, "reason": "有效因子观测不足"}

    valid = valid.with_columns(
        pl.col("_sig").rank(method="average").over("date").alias("_srk"),
        pl.col(fwd_col).rank(method="average").over("date").alias("_rrk"),
        pl.len().over("date").alias("_nday"),
    ).filter(pl.col("_nday") >= 20)

    if valid.height < 500:
        return {"ok": False, "reason": "有效截面（>=20只）交易日不足"}

    # Daily Rank IC + Size exposure correlation
    daily = (
        valid.group_by("date")
        .agg(
            pl.corr("_srk", "_rrk").fill_nan(None).alias("rank_ic"),
            pl.corr("_sig", "_log_adv20").fill_nan(None).alias("size_corr"),
            pl.len().alias("n"),
        )
        .sort("date")
    )
    ics = daily["rank_ic"].to_numpy()
    ics_fin = ics[np.isfinite(ics)]
    if len(ics_fin) < 30:
        return {"ok": False, "reason": "有效 IC 交易日少于 30 天"}

    raw_ic_mean = float(np.mean(ics_fin))
    resolved_dir = direction if direction in (-1, 1) else (1 if raw_ic_mean >= 0 else -1)
    oriented_ics = ics_fin * resolved_dir

    ic_mean = float(np.mean(oriented_ics))
    nw_t = _newey_west_tstat(oriented_ics, lags=max(5, horizon_days))
    n_years = max(0.5, len(oriented_ics) / 252.0)
    # Overlap-adjusted annualized ICIR directly via Newey-West t / sqrt(years)
    icir = float(nw_t / math.sqrt(n_years))
    size_arr = daily["size_corr"].to_numpy()
    size_corr = float(np.mean(size_arr[np.isfinite(size_arr)])) if np.any(np.isfinite(size_arr)) else 0.0

    # Oriented Quintile Q5-Q1 spread over horizon_days + horizon-matched rebalance turnover
    q_df = valid.with_columns(
        ((pl.col("_sig") * resolved_dir).rank(method="average").over("date")).alias("_osrk")
    ).with_columns(
        (((pl.col("_osrk") - 1.0) * 5.0 / pl.col("_nday")).floor().cast(pl.Int32).clip(0, 4)).alias("_q")
    )
    q_ret = (
        q_df.filter(pl.col("_q").is_in([0, 4]))
        .group_by(["date", "_q"])
        .agg(pl.col(fwd_col).mean().alias("r"))
        .pivot(on="_q", index="date", values="r")
        .sort("date")
    )
    c4 = q_ret["4"].fill_null(0.0).to_numpy() if "4" in q_ret.columns else np.zeros(q_ret.height)
    c0 = q_ret["0"].fill_null(0.0).to_numpy() if "0" in q_ret.columns else np.zeros(q_ret.height)
    ls_h = 0.5 * (c4 - c0)
    ann_scale = 252.0 / max(1, horizon_days)
    ls_ann = float(np.mean(ls_h) * ann_scale)
    # Non-overlapping subsample for realistic volatility / Sharpe
    ls_nonoverlap = ls_h[:: max(1, horizon_days)]
    ls_vol = (
        float(np.std(ls_nonoverlap, ddof=1) * math.sqrt(ann_scale))
        if len(ls_nonoverlap) > 3
        else 0.10
    )
    ls_sharpe = ls_ann / max(0.01, ls_vol)

    # Exact horizon-rebalance turnover on top/bottom quintiles (shift by horizon_days)
    tb = q_df.filter(pl.col("_q").is_in([0, 4])).select(["date", "entity_id", "_q"])
    d_map = daily.select(["date"]).with_columns(pl.col("date").shift(max(1, horizon_days)).alias("prev_date"))
    ret_j = tb.join(d_map, on="date", how="left").join(
        tb.rename({"date": "prev_date"}).with_columns(pl.lit(1).alias("_k")),
        on=["prev_date", "entity_id", "_q"],
        how="left",
    )
    t_df = ret_j.filter(pl.col("prev_date").is_not_null()).group_by(["date", "_q"]).agg(
        (1.0 - pl.col("_k").fill_null(0).sum() / pl.len()).alias("turn")
    )
    avg_turn_rebal = float(t_df["turn"].mean() or 0.35) if t_df.height > 0 else 0.35
    avg_turn_daily = avg_turn_rebal / max(1, horizon_days)
    breakeven_bps = (
        (float(np.mean(ls_h)) / max(1e-5, 2.0 * avg_turn_rebal)) * 10000.0
        if avg_turn_rebal > 1e-4
        else 0.0
    )
    # Realistic net-of-cost L-S performance assuming 5.0 bps one-way institutional trading cost
    cost_per_rebal = 2.0 * avg_turn_rebal * (5.0 / 10000.0)
    ls_h_net = ls_h - cost_per_rebal
    net_ls_ann = float(np.mean(ls_h_net) * ann_scale)
    net_ls_sharpe = net_ls_ann / max(0.01, ls_vol)

    # Era consistency (annual buckets)
    era_df = (
        daily.with_columns(
            pl.col("date").dt.year().alias("yr"),
            (pl.col("rank_ic") * resolved_dir).alias("o_ic"),
        )
        .group_by("yr")
        .agg(pl.col("o_ic").mean().alias("m_ic"), pl.len().alias("cnt"))
        .filter(pl.col("cnt") >= 40)
    )
    era_consistency = (
        float((era_df["m_ic"] > 0.0).mean() or 0.0) if era_df.height > 0 else 0.0
    )

    # SP500 vs R2000 split migration check (if flags exist)
    sp500_ic: float | None = None
    r2000_ic: float | None = None
    if "_in_sp500" in valid.columns:
        sp_sub = valid.filter(pl.col("_in_sp500"))
        if sp_sub.height > 500:
            sp_d = (
                sp_sub.with_columns(
                    (pl.col("_sig") * resolved_dir).rank("average").over("date").alias("_a"),
                    pl.col(fwd_col).rank("average").over("date").alias("_b"),
                )
                .group_by("date")
                .agg(pl.corr("_a", "_b").fill_nan(None).alias("ic"), pl.len().alias("c"))
                .filter(pl.col("c") >= 20)
            )
            arr = sp_d["ic"].to_numpy()
            arr = arr[np.isfinite(arr)]
            if len(arr) >= 20:
                sp500_ic = float(np.mean(arr))
    if "_in_r2000" in valid.columns:
        r2_sub = valid.filter(pl.col("_in_r2000"))
        if r2_sub.height > 500:
            r2_d = (
                r2_sub.with_columns(
                    (pl.col("_sig") * resolved_dir).rank("average").over("date").alias("_a"),
                    pl.col(fwd_col).rank("average").over("date").alias("_b"),
                )
                .group_by("date")
                .agg(pl.corr("_a", "_b").fill_nan(None).alias("ic"), pl.len().alias("c"))
                .filter(pl.col("c") >= 20)
            )
            arr = r2_d["ic"].to_numpy()
            arr = arr[np.isfinite(arr)]
            if len(arr) >= 20:
                r2000_ic = float(np.mean(arr))

    return {
        "ok": True,
        "direction": resolved_dir,
        "rankIc": _sf(ic_mean, 4),
        "icir": _sf(icir, 2),
        "nwT": _sf(nw_t, 2),
        "lsAnnRet": _sf(ls_ann, 4),
        "lsSharpe": _sf(ls_sharpe, 2),
        "netLsAnnRet": _sf(net_ls_ann, 4),
        "netLsSharpe": _sf(net_ls_sharpe, 2),
        "turnover": _sf(avg_turn_daily, 3),
        "rebalTurnover": _sf(avg_turn_rebal, 3),
        "breakevenBps": _sf(breakeven_bps, 1),
        "coverage": _sf(avg_cov, 3),
        "sizeCorr": _sf(size_corr, 3),
        "eraConsistency": _sf(era_consistency, 3),
        "sp500RankIc": _sf(sp500_ic, 4) if sp500_ic is not None else None,
        "r2000RankIc": _sf(r2000_ic, 4) if r2000_ic is not None else None,
        "dailyIcs": oriented_ics[:: max(1, horizon_days)],
    }


def compute_cross_signal_correlation(
    sig_a: pl.DataFrame,
    sig_b: pl.DataFrame,
    date_start: str,
    date_end: str,
) -> float:
    """Compute mean daily cross-sectional correlation between two [date, entity_id, signal] frames."""
    a = sig_a.filter(
        (pl.col("date") >= pl.lit(date_start).str.to_date())
        & (pl.col("date") <= pl.lit(date_end).str.to_date())
        & pl.col("signal").is_not_null()
    ).rename({"signal": "sa"})
    b = sig_b.filter(
        (pl.col("date") >= pl.lit(date_start).str.to_date())
        & (pl.col("date") <= pl.lit(date_end).str.to_date())
        & pl.col("signal").is_not_null()
    ).rename({"signal": "sb"})
    joined = a.join(b, on=["date", "entity_id"], how="inner")
    if joined.height < 200:
        return 0.0
    d = joined.group_by("date").agg(
        pl.corr("sa", "sb").fill_nan(None).alias("c"),
        pl.len().alias("n"),
    ).filter(pl.col("n") >= 20)
    arr = d["c"].to_numpy()
    arr = arr[np.isfinite(arr)]
    return float(np.mean(arr)) if len(arr) else 0.0


# ---------------------------------------------------------------------------
# Gate 5 Anti-Fake Ablation Contribution Check
# ---------------------------------------------------------------------------

def run_domain_ablation_check(
    panel: pl.DataFrame,
    compiled: CompiledDsl,
    full_sig: pl.DataFrame,
    spec: WorkerSpec,
) -> float | None:
    """
    Neutralize this Worker's signature domain fields (e.g. short_interest / days_to_cover)
    to their daily cross-sectional median, re-run the DAG, and measure correlation vs original signal.
    If correlation > 0.85, the factor is merely window-dressing a price signal!
    """
    used = {f.name for f in compiled.fields_used}
    targets = [c for c in spec.ablation_fields if c in used and c in panel.columns]
    if not targets:
        return None

    # Replace target domain columns with their per-date cross-sectional median (zero cross-sectional info)
    # Wait: for price columns like tr_o, replacing with tr_c cleanly tests whether tr_o adds real gap info!
    repl_exprs: list[pl.Expr] = []
    for c in targets:
        if c in ("tr_o", "tr_vw") and "tr_c" in panel.columns:
            repl_exprs.append(pl.col("tr_c").alias(c))
        else:
            repl_exprs.append(pl.col(c).median().over("date").alias(c))

    ablated_panel = panel.with_columns(repl_exprs)
    ablated_sig = execute_compiled_dsl(ablated_panel, compiled, output_col="signal")
    corr = abs(
        compute_cross_signal_correlation(
            full_sig, ablated_sig, spec.splits.l1_train_start, spec.splits.l1_train_end
        )
    )
    return _sf(corr, 3)


# ---------------------------------------------------------------------------
# Parameter Cliff Audit (±20% Window Perturbation)
# ---------------------------------------------------------------------------

def _perturb_expression_windows(expression: str, factor: float) -> str | None:
    """Perturb positive integer window arguments inside ts_*/returns/delay calls by `factor` (0.8 / 1.2)."""
    changed = False

    def _repl(m: re.Match) -> str:
        nonlocal changed
        prefix = m.group(1)
        val = int(m.group(2))
        suffix = m.group(3)
        if val <= 2:
            return m.group(0)
        new_val = max(2, min(504, int(round(val * factor))))
        if new_val == val:
            new_val = val + 1 if factor > 1.0 else max(2, val - 1)
        changed = True
        return f"{prefix}{new_val}{suffix}"

    # Match `, <int>)` or `, <int>,` inside function call arguments
    out = re.sub(r"(,\s*)(\d{1,3})(\s*[\),])", _repl, expression)
    return out if changed else None


def run_parameter_cliff_audit(
    panel_with_fwd: pl.DataFrame,
    expression: str,
    spec: WorkerSpec,
    base_l1_icir: float,
    direction: int,
    horizon_days: int = 5,
) -> float:
    """
    Perturb numeric windows by -20% and +20%, re-evaluate on L1 train, and return
    mean retention ratio `mean(neighbor_icir / base_icir)`.
    Returns 1.0 if expression has no tunable windows (e.g. pure cross-sectional fundamentals).
    """
    if abs(base_l1_icir) < 1e-6:
        return 0.0
    ratios: list[float] = []
    for mult in (0.80, 1.20):
        pert_expr = _perturb_expression_windows(expression, mult)
        if not pert_expr or pert_expr == expression:
            continue
        c_p = compile_market_dsl(pert_expr, spec.splits.l1_train_start, spec.splits.l2_val_end)
        if not c_p.ok:
            continue
        sig_p = execute_compiled_dsl(panel_with_fwd, c_p, output_col="signal")
        m_p = _fast_slice_metrics(
            panel_with_fwd,
            sig_p,
            spec.splits.l1_train_start,
            spec.splits.l1_train_end,
            direction=direction,
            horizon_days=horizon_days,
        )
        if not m_p.get("ok"):
            ratios.append(0.0)
            continue
        # If sign flips on ±20% perturbation, retention is 0
        if m_p["icir"] <= 0:
            ratios.append(0.0)
        else:
            ratios.append(min(1.5, m_p["icir"] / max(0.05, base_l1_icir)))

    if not ratios:
        return 1.0
    return _sf(float(np.mean(ratios)), 3)


# ---------------------------------------------------------------------------
# Full Panel Preparation Helper (Shared Canonical Cache per Generation + Horizon)
# ---------------------------------------------------------------------------

_GENERATION_BASE_FIELDS: dict[str, set[str]] = {
    "us_eq_std_v1_2012_2026": {"tr_o", "tr_h", "tr_l", "tr_c", "tr_vw", "v", "n", "dollar_vol", "sic_code"},
    "us_eq_short_v1_2018_2026": {"tr_o", "tr_c", "dollar_vol", "v", "sic_code", "short_interest", "days_to_cover"},
    "us_eq_fund_v1_2008_2020": {
        "tr_o", "tr_c", "dollar_vol", "sic_code",
        "revenues", "netIncome", "freeCashFlow", "assets", "shareholdersEquity",
        "marketCapitalization", "enterpriseValue",
        "roe_quarterly_calc", "roa_quarterly_calc", "grossMargin", "priceToBookValue",
    },
}


def _attach_pit_index_flags(panel: pl.DataFrame, date_start: str, date_end: str) -> pl.DataFrame:
    """Attach exact read-only PIT `_in_sp500` and `_in_r2000` flags for large-cap vs small-cap split IC checks."""
    try:
        con = open_readonly_connection()
        try:
            rows = con.execute(
                """
                SELECT entity_id, index_name, start_date, end_date
                FROM union_pit_intervals_clean
                WHERE entity_id IS NOT NULL
                  AND index_name IN ('SP500', 'R2000')
                  AND start_date <= CAST(? AS DATE)
                  AND end_date >= CAST(? AS DATE)
                """,
                [date_end, date_start],
            ).fetchall()
        finally:
            con.close()
        if not rows:
            return panel
        iv_df = pl.DataFrame(
            rows,
            schema=["entity_id", "index_name", "start_date", "end_date"],
            orient="row",
        ).with_columns(
            pl.col("start_date").cast(pl.Date),
            pl.col("end_date").cast(pl.Date),
        )
        base_keys = panel.select(["entity_id", "date"])
        for idx_name, col_flag in (("SP500", "_in_sp500"), ("R2000", "_in_r2000")):
            sub_iv = iv_df.filter(pl.col("index_name") == idx_name).select(["entity_id", "start_date", "end_date"])
            if sub_iv.height == 0:
                panel = panel.with_columns(pl.lit(False).alias(col_flag))
                continue
            matched = (
                base_keys.join(sub_iv, on="entity_id", how="inner")
                .filter((pl.col("date") >= pl.col("start_date")) & (pl.col("date") <= pl.col("end_date")))
                .select(["entity_id", "date"])
                .unique()
                .with_columns(pl.lit(True).alias(col_flag))
            )
            panel = panel.join(matched, on=["entity_id", "date"], how="left").with_columns(
                pl.col(col_flag).fill_null(False)
            )
    except Exception:
        pass
    return panel


def prepare_research_panel(
    spec: WorkerSpec,
    requested_fields: set[str],
    warmup_days: int,
    *,
    end_date_override: str | None = None,
    indices_override: tuple[str, ...] | None = None,
) -> tuple[pl.DataFrame, dict]:
    """
    Load shared read-only panel up to `end_date_override` (defaults to L2 end during mining!).
    Caches one canonical panel per (generation_id, indices, end_date, horizon_days) containing
    all generation fields so W1..W4 share a single in-memory Polars DataFrame (15x speedup!).
    """
    end_date = end_date_override or spec.splits.l2_val_end
    eff_indices = tuple(indices_override) if indices_override else tuple(spec.indices)
    horizon = _worker_horizon_days(spec)
    base_fields = _GENERATION_BASE_FIELDS.get(spec.splits.generation_id, set(spec.allowed_fields))
    full_fields = base_fields | requested_fields | {"tr_o", "tr_c", "dollar_vol"}
    eff_warmup = max(260, warmup_days)
    cache_key = (
        spec.splits.generation_id,
        eff_indices,
        spec.splits.l1_train_start,
        end_date,
        horizon,
        frozenset(full_fields),
        eff_warmup,
    )
    with _PANEL_CACHE_LOCK:
        hit = _PANEL_CACHE.get(cache_key)
    if hit is not None:
        return hit

    u_spec = UniverseSpec(
        indices=eff_indices,
        date_start=spec.splits.l1_train_start,
        date_end=end_date,
        min_raw_price=5.0,
        min_adv20_usd=5_000_000.0,
        exclude_otc=True,
        exclude_zero_vol=True,
        filter_lag_days=1,
    )
    panel, meta = load_pit_panel(
        u_spec,
        requested_fields=full_fields,
        warmup_days=eff_warmup,
        include_execution_cols=False,
    )

    # Pre-attach horizon-matched executable forward return (tr_o[t+1+h]/tr_o[t+1] - 1) & log ADV20
    entry_px = pl.col("tr_o").shift(-1).over("entity_id")
    exit_px = pl.coalesce(
        [
            pl.col("tr_o").shift(-(1 + horizon)).over("entity_id"),
            pl.col("tr_c").shift(-horizon).over("entity_id"),
        ]
    )
    fwd_h = (
        pl.when((entry_px > 0) & (exit_px > 0))
        .then(exit_px / entry_px - 1.0)
        .otherwise(None)
        .clip(-0.95, 5.0)
    )
    panel = panel.with_columns(
        fwd_h.alias("_fwd_h"),
        pl.col("_adv20").log1p().alias("_log_adv20"),
    )
    panel = _attach_pit_index_flags(panel, spec.splits.l1_train_start, end_date)
    with _PANEL_CACHE_LOCK:
        if len(_PANEL_CACHE) >= 8:
            _PANEL_CACHE.pop(next(iter(_PANEL_CACHE)))
        _PANEL_CACHE[cache_key] = (panel, meta)
    return panel, meta


# ---------------------------------------------------------------------------
# Complete 3-Stage Funnel Evaluation (Stage 0 -> Stage 1 -> Stage 2)
# ---------------------------------------------------------------------------

def evaluate_candidate_funnel(
    *,
    expression: str,
    hypothesis: str,
    spec: WorkerSpec,
    existing_dir_hash_fn,
    admitted_signals_cache: dict[str, tuple[str, pl.DataFrame]],
    n_global_trials_next: int,
    db_watermark: str,
    indices_override: tuple[str, ...] | None = None,
    strict_cost_gate: bool = False,
) -> dict[str, Any]:
    """
    Execute the complete 3-Stage Cascading Funnel on REAL US_Equity data.
    Returns full trial record + sanitized Diagnosis Envelope (ZERO L3/L4 info!).
    """
    t0 = time.perf_counter()

    # ---------- STAGE 0 (<5ms) ----------
    s0 = run_stage0_static_and_domain_gate(expression, spec, existing_dir_hash_fn)
    if not s0.ok:
        return {
            "stage_reached": "STAGE_0",
            "status": "REJECTED",
            "reject_code": s0.reject_code,
            "reject_reason": s0.reject_reason,
            "compiled": s0.compiled,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
            "diagnosis_envelope": {
                "stage": "STAGE_0",
                "status": "REJECTED",
                "code": s0.reject_code,
                "reason": s0.reject_reason,
                "expression": expression,
                "suggestedAction": "FIX_SYNTAX_OR_DOMAIN_SCOPE",
            },
        }

    compiled = s0.compiled
    horizon = _worker_horizon_days(spec)
    req_fields = {f.name for f in compiled.fields_used}
    # Load panel STRICTLY truncated at L2_VAL_END (physically impossible to peek L3/L4!)
    panel, _ = prepare_research_panel(
        spec,
        req_fields,
        compiled.warmup_days,
        end_date_override=spec.splits.l2_val_end,
        indices_override=indices_override,
    )

    # ---------- STAGE 1: Fast L1 Train Screen + Gate 5 Ablation + Cross-Pod Orthogonality ----------
    full_sig = execute_compiled_dsl(panel, compiled, output_col="signal")
    m1 = _fast_slice_metrics(
        panel,
        full_sig,
        spec.splits.l1_train_start,
        spec.splits.l1_train_end,
        direction=None,
        horizon_days=horizon,
    )

    if not m1.get("ok"):
        return {
            "stage_reached": "STAGE_1",
            "status": "REJECTED",
            "reject_code": "INSUFFICIENT_L1_SAMPLES",
            "reject_reason": m1.get("reason", "L1 训练集有效观测不足"),
            "compiled": compiled,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
            "diagnosis_envelope": {
                "stage": "STAGE_1",
                "status": "REJECTED",
                "code": "INSUFFICIENT_L1_SAMPLES",
                "expression": expression,
                "suggestedAction": "CHANGE_FIELDS_OR_SIMPLIFY",
            },
        }

    direction = int(m1["direction"])

    # Gate 5 Anti-Fake Ablation Check
    ablation_corr = run_domain_ablation_check(panel, compiled, full_sig, spec)
    if ablation_corr is not None and ablation_corr > 0.85:
        return {
            "stage_reached": "STAGE_1",
            "status": "REJECTED",
            "reject_code": "GATE5_FAKE_DOMAIN_DRESSING",
            "reject_reason": f"Gate 5 消融拦截：抹去特色字段后信号相关性仍高达 {ablation_corr:.3f} (>0.85)，判定为挂羊头卖狗肉",
            "compiled": compiled,
            "l1": m1,
            "ablation_corr": ablation_corr,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
            "diagnosis_envelope": {
                "stage": "STAGE_1",
                "status": "REJECTED_FAKE_DOMAIN",
                "ablationCorr": ablation_corr,
                "expression": expression,
                "suggestedAction": "INCREASE_DOMAIN_FIELD_WEIGHT",
            },
        }

    # Cross-Pod Orthogonality Gate (against ALL admitted factors across ALL Pods!)
    max_corr = 0.0
    nearest_id: str | None = None
    for fid, (f_gen, f_sig) in admitted_signals_cache.items():
        if f_gen != spec.splits.generation_id:
            continue
        c = abs(compute_cross_signal_correlation(full_sig, f_sig, spec.splits.l1_train_start, spec.splits.l1_train_end))
        if c > max_corr:
            max_corr = c
            nearest_id = fid

    if max_corr > spec.max_cross_pod_corr:
        return {
            "stage_reached": "STAGE_1",
            "status": "REJECTED",
            "reject_code": "CROSS_POD_REDUNDANT",
            "reject_reason": f"跨赛道正交门拦截：与在库因子 {nearest_id} 的 L1 日均截面 |corr| = {max_corr:.3f} (> {spec.max_cross_pod_corr})",
            "compiled": compiled,
            "l1": m1,
            "ablation_corr": ablation_corr,
            "max_pod_corr": _sf(max_corr, 3),
            "nearest_factor_id": nearest_id,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
            "diagnosis_envelope": {
                "stage": "STAGE_1",
                "status": "REJECTED_REDUNDANT",
                "maxPodCorr": _sf(max_corr, 3),
                "nearestFactor": nearest_id,
                "l1RankIc": m1["rankIc"],
                "expression": expression,
                "suggestedAction": "EXPLORE_ORTHOGONAL_MECHANISM",
            },
        }

    # Stage 1 Signal, Turnover, Cost Breakeven, Net-of-Cost Sharpe, SP500 Large-Cap Migration & Size Leak Thresholds
    s1_reject: tuple[str, str, str] | None = None
    eff_min_be = max(spec.min_breakeven_bps, 5.0) if strict_cost_gate else spec.min_breakeven_bps
    if m1["rankIc"] < spec.min_l1_abs_ic or abs(m1["nwT"]) < spec.min_l1_abs_tstat:
        s1_reject = (
            "WEAK_L1_SIGNAL",
            f"L1 信号强度不足：Rank IC={m1['rankIc']:.4f} (<{spec.min_l1_abs_ic}) 或 NW-t={m1['nwT']:.2f} (<{spec.min_l1_abs_tstat})",
            "EXPLORE_NEW_HYPOTHESIS",
        )
    elif m1["turnover"] > spec.max_daily_turnover or m1["breakevenBps"] < eff_min_be:
        s1_reject = (
            "HIGH_TURNOVER_OR_LOW_BREAKEVEN",
            f"交易可行性不达标：日换手={m1['turnover']*100:.1f}%，成本盈亏平衡={m1['breakevenBps']:.1f} bps (<{eff_min_be:.1f} bps)",
            "REDUCE_TURNOVER",
        )
    elif strict_cost_gate and m1["netLsSharpe"] <= max(0.0, spec.min_net_ls_sharpe):
        s1_reject = (
            "NET_COST_SHARPE_FAIL",
            f"扣费净收益门拦截（单边 5bps）：净多空夏普={m1['netLsSharpe']:.2f} (<= {max(0.0, spec.min_net_ls_sharpe):.2f})，盈亏平衡仅 {m1['breakevenBps']:.1f} bps",
            "REDUCE_TURNOVER",
        )
    elif (
        spec.require_sp500_positive
        and m1.get("sp500RankIc") is not None
        and float(m1["sp500RankIc"]) < -0.0005
    ):
        s1_reject = (
            "SP500_CAPACITY_FLIP",
            f"大盘容量门拦截：SP500 独立子池 Rank IC={m1['sp500RankIc']:.4f} 发生反向（疑似纯小盘 R2000 流动性微结构假象）",
            "NEUTRALIZE_SIZE",
        )
    elif abs(m1["sizeCorr"]) > spec.max_size_corr:
        s1_reject = (
            "EXCESSIVE_SIZE_EXPOSURE",
            f"规模 Beta 过重：与 log(ADV20) 相关系数={m1['sizeCorr']:.3f} (>{spec.max_size_corr})",
            "NEUTRALIZE_SIZE",
        )

    if s1_reject is not None:
        code, reason, action = s1_reject
        return {
            "stage_reached": "STAGE_1",
            "status": "REJECTED",
            "reject_code": code,
            "reject_reason": reason,
            "compiled": compiled,
            "l1": m1,
            "ablation_corr": ablation_corr,
            "max_pod_corr": _sf(max_corr, 3),
            "nearest_factor_id": nearest_id,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
            "diagnosis_envelope": {
                "stage": "STAGE_1",
                "status": f"REJECTED_{code}",
                "l1": {
                    "rankIc": m1["rankIc"],
                    "icir": m1["icir"],
                    "nwT": m1["nwT"],
                    "turnover": m1["turnover"],
                    "breakevenBps": m1["breakevenBps"],
                    "netLsSharpe": m1["netLsSharpe"],
                    "sp500RankIc": m1.get("sp500RankIc"),
                    "sizeCorr": m1["sizeCorr"],
                },
                "expression": expression,
                "suggestedAction": action,
            },
        }

    # ---------- STAGE 2: Full Precision Audit (L2 Val Gate + Cliff ±20% + Era + Prefix/Re-Anchoring Dual Audit) ----------
    # 1. L2 Selection Validation Gate (strictly frozen direction from L1!)
    m2 = _fast_slice_metrics(
        panel,
        full_sig,
        spec.splits.l2_val_start,
        spec.splits.l2_val_end,
        direction=direction,
        horizon_days=horizon,
    )
    l2_sign_ok = bool(m2.get("ok") and m2["rankIc"] > 0.001)

    # 2. Parameter Cliff Audit (±20% window perturbation)
    cliff_ret = run_parameter_cliff_audit(
        panel, expression, spec, m1["icir"], direction, horizon_days=horizon
    )

    # 3. Real Black-Box Prefix-Invariance + Re-Anchoring Dual Audit
    # Run on a real recent multi-year slice (1y warmup + full L2 window) containing real corporate actions/splits
    l2_yr = int(spec.splits.l2_val_start[:4])
    audit_warmup_start = f"{max(2005, l2_yr - 1)}-01-01"
    audit_panel = panel.filter(pl.col("date") >= pl.lit(audit_warmup_start).str.to_date())
    dual_audit = run_dual_causality_audit(
        panel=audit_panel,
        compiled=compiled,
        date_start=spec.splits.l2_val_start,
        date_end=spec.splits.l2_val_end,
        db_watermark=db_watermark,
    )
    dual_ok = (
        dual_audit["prefixInvariance"]["status"] == "VERIFIED"
        and dual_audit["reAnchoring"]["status"] == "VERIFIED"
    )

    # 4. Global DSR computed with N_global across ALL Pods
    global_dsr = _sf(_global_dsr(m1["dailyIcs"], n_global_trials_next), 3)

    s2_reject: tuple[str, str, str] | None = None
    if not dual_ok:
        s2_reject = ("DUAL_AUDIT_FAILED", "黑盒前缀不变性或复权重锚定审计未通过", "FIX_CAUSALITY")
    elif not l2_sign_ok:
        s2_reject = (
            "L2_VAL_SIGN_FLIP",
            f"L2 验证集方向翻转或衰减严重（L2 Rank IC={m2.get('rankIc', 0.0):.4f}），疑似 L1 过拟合",
            "EXPLORE_NEW_HYPOTHESIS",
        )
    elif cliff_ret < spec.min_cliff_retention:
        s2_reject = (
            "PARAMETER_CLIFF_FRAGILE",
            f"参数悬崖审计未通过：±20% 窗口扰动 ICIR 保持率仅 {cliff_ret*100:.1f}% (<{spec.min_cliff_retention*100:.0f}%)",
            "STABILIZE_WINDOWS",
        )
    elif m1["eraConsistency"] < spec.min_era_consistency:
        s2_reject = (
            "ERA_INCONSISTENT",
            f"时代一致性不足：L1 正 IC 年份占比仅 {m1['eraConsistency']*100:.1f}% (<{spec.min_era_consistency*100:.0f}%)",
            "EXPLORE_NEW_HYPOTHESIS",
        )

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

    if s2_reject is not None:
        code, reason, action = s2_reject
        return {
            "stage_reached": "STAGE_2",
            "status": "REJECTED",
            "reject_code": code,
            "reject_reason": reason,
            "compiled": compiled,
            "l1": m1,
            "l2": m2,
            "l2_sign_preserved": l2_sign_ok,
            "cliff_retention": cliff_ret,
            "dual_audit": dual_audit,
            "dual_audit_passed": dual_ok,
            "ablation_corr": ablation_corr,
            "max_pod_corr": _sf(max_corr, 3),
            "nearest_factor_id": nearest_id,
            "global_dsr": global_dsr,
            "elapsed_ms": elapsed_ms,
            "diagnosis_envelope": {
                "stage": "STAGE_2",
                "status": f"REJECTED_{code}",
                "l1": {"rankIc": m1["rankIc"], "icir": m1["icir"], "eraConsistency": m1["eraConsistency"]},
                "l2Gate": {"signPreserved": l2_sign_ok},  # Sanitized boolean only!
                "cliffRetention": cliff_ret,
                "expression": expression,
                "suggestedAction": action,
            },
        }

    return {
        "stage_reached": "STAGE_2",
        "status": "ADMITTED",
        "reject_code": None,
        "reject_reason": None,
        "compiled": compiled,
        "direction": direction,
        "l1": m1,
        "l2": m2,
        "l2_sign_preserved": True,
        "cliff_retention": cliff_ret,
        "dual_audit": dual_audit,
        "dual_audit_passed": True,
        "ablation_corr": ablation_corr,
        "max_pod_corr": _sf(max_corr, 3),
        "nearest_factor_id": nearest_id,
        "global_dsr": global_dsr,
        "signal_df": full_sig,
        "elapsed_ms": elapsed_ms,
        "diagnosis_envelope": {
            "stage": "STAGE_2",
            "status": "ADMITTED",
            "l1": {"rankIc": m1["rankIc"], "icir": m1["icir"], "breakevenBps": m1["breakevenBps"]},
            "l2Gate": {"signPreserved": True},
            "cliffRetention": cliff_ret,
            "expression": expression,
            "suggestedAction": "EXPLORE_ORTHOGONAL_BRANCH",
        },
    }


def evaluate_human_gate_blind_tier(
    factor: dict[str, Any],
    spec: WorkerSpec,
    tier: str,
) -> dict[str, Any]:
    """
    Human Gate B ONLY (never called by LLM workers!):
    Evaluate an admitted factor on L3 (Blind Holdout) or one-shot L4 (Final Vault).
    """
    if tier == "L3":
        d_start, d_end = spec.splits.l3_holdout_start, spec.splits.l3_holdout_end
    elif tier == "L4":
        d_start, d_end = spec.splits.l4_vault_start, spec.splits.l4_vault_end
    else:
        raise ValueError("tier 必须为 L3 或 L4")

    compiled = compile_market_dsl(factor["expression"], d_start, d_end)
    if not compiled.ok:
        raise ValueError("已入库表达式重新编译失败")

    req_fields = {f.name for f in compiled.fields_used}
    u_spec = UniverseSpec(
        indices=tuple(factor["indices"]),
        date_start=d_start,
        date_end=d_end,
        min_raw_price=5.0,
        min_adv20_usd=5_000_000.0,
        exclude_otc=True,
        exclude_zero_vol=True,
        filter_lag_days=1,
    )
    panel, meta = load_pit_panel(
        u_spec,
        requested_fields=req_fields | {"tr_o", "tr_c", "dollar_vol"},
        warmup_days=max(65, compiled.warmup_days),
        include_execution_cols=False,
    )
    horizon = _worker_horizon_days(spec)
    entry_px = pl.col("tr_o").shift(-1).over("entity_id")
    exit_px = pl.coalesce(
        [
            pl.col("tr_o").shift(-(1 + horizon)).over("entity_id"),
            pl.col("tr_c").shift(-horizon).over("entity_id"),
        ]
    )
    panel = panel.with_columns(
        pl.when((entry_px > 0) & (exit_px > 0))
        .then(exit_px / entry_px - 1.0)
        .otherwise(None)
        .clip(-0.95, 5.0)
        .alias("_fwd_h"),
        pl.col("_adv20").log1p().alias("_log_adv20"),
    )
    sig_df = execute_compiled_dsl(panel, compiled, output_col="signal")
    m = _fast_slice_metrics(
        panel,
        sig_df,
        d_start,
        d_end,
        direction=int(factor["direction"]),
        horizon_days=horizon,
    )
    if not m.get("ok"):
        raise ValueError(m.get("reason", f"{tier} 区间无有效样本"))

    passed = (m["rankIc"] > 0.002) and (m["lsAnnRet"] > 0.0)
    return {
        "tier": tier,
        "dateRange": f"{d_start} → {d_end}",
        "directionFrozen": int(factor["direction"]),
        "status": "PASS" if passed else "FAIL",
        "rankIc": m["rankIc"],
        "icir": m["icir"],
        "nwT": m["nwT"],
        "lsAnnRet": m["lsAnnRet"],
        "lsSharpe": m["lsSharpe"],
        "turnover": m["turnover"],
        "breakevenBps": m["breakevenBps"],
        "coverage": m["coverage"],
        "eraConsistency": m["eraConsistency"],
        "rowsEvaluated": meta["rowsLoaded"],
    }
