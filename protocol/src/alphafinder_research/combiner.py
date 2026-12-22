"""
Multi-Sleeve Portfolio Combiner with Internal Crossing, Dropout Buffer,
Signal-Level Composite Alpha Blending, and One-Click `.afproj.json` Export (Zero Mock Data).

Combines 2+ graduated factors across Specialist Pods:
- Computes exact Cross-Pod daily return correlation matrix
- Supports Top-K + Dropout Buffer (turnover control) + optional causal EWM signal smoothing
- Directly quantifies **Internal Crossing** benefit (Crossed vs Uncrossed turnover & bps saved)
- Simultaneously benchmarks **Signal-Level Composite Alpha Blending** (cross-sectional Z-score
  synthesis with strictly causal sleeve weights)
- Exports the composed Multi-Pod Composite Alpha as a valid, compiler-verified
  `projects/composite_multipod_*.afproj.json` file that opens directly in `5173` via `?openProject=`!
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
import re
from typing import Any
import numpy as np
import polars as pl

from alphafinder.config import PROJECTS_DIR, US_EQUITY_DUCKDB_PATH
from alphafinder.data.loader import UniverseSpec, load_pit_panel
from alphafinder.dsl.compiler import compile_market_dsl
from alphafinder.dsl.executor import execute_compiled_dsl
from alphafinder.trading.allocation import compute_robust_risk_budget_weights


def _nav_stats(daily_ret: np.ndarray, daily_turn: np.ndarray, rf_ann: float = 0.02) -> dict:
    r = daily_ret[np.isfinite(daily_ret)]
    n = len(r)
    if n < 5:
        return {"annRet": 0.0, "annVol": 0.0, "sharpe": 0.0, "maxDd": 0.0, "avgTurnover": 0.0, "finalNav": 1.0}
    nav = np.cumprod(1.0 + r)
    years = max(0.1, n / 252.0)
    ann_ret = float(nav[-1] ** (1.0 / years) - 1.0) if nav[-1] > 0 else -1.0
    ann_vol = float(np.std(r, ddof=1) * math.sqrt(252.0))
    sh = (ann_ret - rf_ann) / max(0.01, ann_vol)
    pk = np.maximum.accumulate(np.concatenate([[1.0], nav]))[1:]
    mdd = float(np.min(nav / pk - 1.0))
    return {
        "annRet": round(ann_ret, 4),
        "annVol": round(ann_vol, 4),
        "sharpe": round(sh, 2),
        "maxDd": round(mdd, 4),
        "avgTurnover": round(float(np.mean(daily_turn)), 4),
        "finalNav": round(float(nav[-1]), 3),
    }


def _build_buffered_weights(
    ents: np.ndarray,
    sc: np.ndarray,
    prev_w: np.ndarray,
    *,
    top_k: int,
    dropout_buffer_pct: float,
    is_ls: bool,
    n_entities: int,
) -> np.ndarray:
    """
    Rebalance Top-K (Long-Only or Long-Short) with a Turnover Dropout Buffer.
    Existing longs stay held as long as they remain inside Top-(K * (1 + buffer/100));
    existing shorts stay held as long as they remain inside Bottom-(K * (1 + buffer/100)).
    """
    w_new = np.zeros(n_entities, dtype=np.float64)
    fin_loc = np.where(np.isfinite(sc))[0]
    if len(fin_loc) < max(8, top_k):
        return w_new

    order = fin_loc[np.argsort(-sc[fin_loc])]
    ranked_ents = ents[order]
    m = len(ranked_ents)
    kl = min(top_k, m // 2 if is_ls else m)
    buf_k = min(m // 2 if is_ls else m, max(kl, int(round(kl * (1.0 + max(0.0, dropout_buffer_pct) / 100.0)))))

    # Long leg with hysteresis buffer
    long_band = ranked_ents[:buf_k]
    kept_longs = [int(e) for e in long_band if prev_w[int(e)] > 1e-9]
    if len(kept_longs) >= kl:
        chosen_longs = kept_longs[:kl]
    else:
        kept_set = set(kept_longs)
        fill_longs = [int(e) for e in ranked_ents[:buf_k] if int(e) not in kept_set]
        chosen_longs = kept_longs + fill_longs[: (kl - len(kept_longs))]
    if chosen_longs:
        w_new[chosen_longs] = (0.5 / len(chosen_longs)) if is_ls else (1.0 / len(chosen_longs))

    if is_ls:
        short_band = ranked_ents[m - buf_k :][::-1]  # worst first
        long_set = set(chosen_longs)
        kept_shorts = [int(e) for e in short_band if prev_w[int(e)] < -1e-9 and int(e) not in long_set]
        if len(kept_shorts) >= kl:
            chosen_shorts = kept_shorts[:kl]
        else:
            kept_s_set = set(kept_shorts) | long_set
            fill_shorts = [int(e) for e in short_band if int(e) not in kept_s_set]
            chosen_shorts = kept_shorts + fill_shorts[: (kl - len(kept_shorts))]
        if chosen_shorts:
            w_new[chosen_shorts] = -0.5 / len(chosen_shorts)

    return w_new


def namespace_dsl_statements(expr: str, prefix: str, out_var: str) -> list[str]:
    """
    Safely rename all local assigned variables inside a multi-statement DSL expression
    to `<prefix>_<var>` and bind the final output expression to `out_var`.
    Prevents variable collisions when composing multiple Pod factors into one DSL program!
    """
    raw_stmts = [s.strip() for s in expr.strip().split(";") if s.strip() and not s.strip().startswith("#")]
    if not raw_stmts:
        raise ValueError("空 DSL 表达式无法合成")

    assigned_vars: list[str] = []
    parsed: list[tuple[str | None, str]] = []
    for st in raw_stmts:
        m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.+)$", st)
        if m:
            vname, rhs = m.group(1), m.group(2).strip()
            assigned_vars.append(vname)
            parsed.append((vname, rhs))
        else:
            parsed.append((None, st))

    def _subst(text: str) -> str:
        out = text
        for v in assigned_vars:
            # Replace standalone variable identifiers, avoiding function calls like `v(`
            out = re.sub(rf"\b{re.escape(v)}\b(?!\s*\()", f"{prefix}_{v}", out)
        return out

    result_stmts: list[str] = []
    for i, (lhs, rhs) in enumerate(parsed):
        rhs_sub = _subst(rhs)
        is_last = i == len(parsed) - 1
        if is_last:
            if lhs is not None:
                result_stmts.append(f"{out_var} = {rhs_sub}")
            else:
                result_stmts.append(f"{out_var} = {rhs_sub}")
        else:
            if lhs is not None:
                result_stmts.append(f"{prefix}_{lhs} = {rhs_sub}")
            else:
                result_stmts.append(rhs_sub)
    return result_stmts


def build_composite_dsl_expression(
    factors: list[dict[str, Any]],
    weights: list[float] | None = None,
    *,
    signal_smooth_span: int = 1,
) -> str:
    """Build a valid multi-statement AlphaFinder Composite Alpha DSL expression from 2+ factors."""
    n = len(factors)
    if n < 2:
        raise ValueError("合成 Composite Alpha 至少需要 2 个因子")
    if weights is None or len(weights) != n:
        w_arr = [1.0 / n] * n
    else:
        s = sum(max(0.0, float(x)) for x in weights)
        w_arr = [max(0.0, float(x)) / s if s > 1e-8 else 1.0 / n for x in weights]

    all_stmts: list[str] = []
    terms: list[str] = []
    for i, (f, w) in enumerate(zip(factors, w_arr)):
        out_var = f"_pod{i}_sig"
        all_stmts.extend(namespace_dsl_statements(f["expression"], prefix=f"p{i}", out_var=out_var))
        sign = "" if int(f.get("direction", 1)) >= 0 else "-"
        core = f"ts_ewm({out_var}, {signal_smooth_span})" if signal_smooth_span > 1 else out_var
        terms.append(f"{w:.3f} * zscore({sign}{core})")

    blend_expr = " + ".join(terms)
    all_stmts.append(f"winsor_mad(group_zscore({blend_expr}, sic_code), 3.0)")
    return ";\n".join(all_stmts)


def export_composite_alpha_to_afproj(
    factors: list[dict[str, Any]],
    *,
    weights: list[float] | None = None,
    direction_mode: str = "LONG_SHORT",
    date_start: str = "2018-01-02",
    date_end: str = "2026-11-25",
    top_k: int = 40,
    dropout_buffer_pct: float = 100.0,
    signal_smooth_span: int = 1,
) -> dict[str, Any]:
    """Compile-verify and export a Multi-Pod Composite Alpha as a 5173-ready `.afproj.json` file."""
    expr = build_composite_dsl_expression(factors, weights, signal_smooth_span=signal_smooth_span)
    comp = compile_market_dsl(expr, date_start, date_end)
    if not comp.ok:
        errs = [d.message for d in comp.diagnostics if d.severity == "error"]
        raise ValueError(f"合成 Composite Alpha 编译未通过: {'; '.join(errs)}")

    PROJECTS_DIR.mkdir(parents=True, exist_ok=True)
    fids = [f["factorId"] for f in factors]
    short_hash = hashlib.sha256(("|".join(fids) + expr).encode("utf-8")).hexdigest()[:8]
    fname = f"composite_multipod_{len(factors)}pods_{short_hash}.afproj.json"
    out_path = PROJECTS_DIR / fname

    union_indices = sorted({idx for f in factors for idx in (f.get("indices") or ["SP500"])}) or ["SP500"]
    now_iso = datetime.now(timezone.utc).isoformat()
    w_norm = (
        [round(x / max(1e-8, sum(weights)), 3) for x in weights]
        if weights and len(weights) == len(factors)
        else [round(1.0 / len(factors), 3)] * len(factors)
    )
    weight_desc = ", ".join(f"{f['factorId']}({w*100:.0f}%)" for f, w in zip(factors, w_norm))

    proj = {
        "schemaVersion": "alphafinder.project.v1",
        "projectId": f"afp_comp_{short_hash}",
        "meta": {
            "name": f"Composite_{len(factors)}Pod_{short_hash}",
            "fileName": fname,
            "description": f"[Multi-Pod Composite Alpha] 融合 {weight_desc} | 平滑={signal_smooth_span}d | Buffer={dropout_buffer_pct:.0f}%",
            "author": "AlphaResearcher Multi-Pod Combiner",
            "createdAt": now_iso,
            "updatedAt": now_iso,
            "tags": ["COMPOSITE_ALPHA", "MULTI_POD", *[f["workerId"] for f in factors]],
        },
        "dataSourceBinding": {
            "duckdbPath": str(US_EQUITY_DUCKDB_PATH),
            "accessMode": "READ_ONLY",
            "pinnedWatermark": date_end,
        },
        "universe": {
            "indices": union_indices,
            "dateStart": date_start,
            "dateEnd": date_end,
            "minRawPrice": 5.0,
            "minAdv20Usd": 5000000.0,
            "excludeOtc": True,
            "excludeZeroVol": True,
            "excludeVwapOutliersForVwapExec": True,
            "filterLagDays": 1,
        },
        "dslModules": {
            "entry_alpha": f"# Multi-Pod Orthogonal Composite Alpha\n# Sleeves: {weight_desc}\n{expr}",
            "exit_signal": "(ts_mean(dollar_vol, 5) / (ts_mean(dollar_vol, 60) + 1) < 0.25) || (ts_rank(tr_c, 60) < 0.05)",
            "sizing_feature": "ts_std(log(tr_c / ts_delay(tr_c, 1)), 20) * 15.8745",
            "regime_feature": "yield_10_year - yield_3_month",
        },
        "activeFactorName": f"Composite {len(factors)}-Pod Alpha ({short_hash})",
        "tradingSystem": {
            "direction": direction_mode,
            "rebalanceFreq": "WEEKLY",
            "topKLong": int(top_k),
            "topKShort": int(top_k),
            "dropoutBufferPct": int(round(dropout_buffer_pct)),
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
            "borrowCostBpsAnn": 65.0,
            "useYield3mForCash": True,
            "delistingHaircutPct": -15.0,
        },
        "experiments": [],
        "checksum": f"proj_{comp.canonical_hash}",
    }
    out_path.write_text(json.dumps(proj, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "fileName": fname,
        "expression": expr,
        "factorIds": fids,
        "weights": w_norm,
        "openUrl5173": f"http://127.0.0.1:5173/?openProject={fname}",
    }


def run_multi_sleeve_internal_crossing(
    factors: list[dict[str, Any]],
    *,
    direction_mode: str = "LONG_SHORT",
    allocation_method: str = "ROBUST_RISK_BUDGET",
    date_start: str = "2018-01-02",
    date_end: str = "2026-11-25",
    top_k: int = 40,
    rebalance_every: int = 5,
    one_way_cost_bps: float = 6.0,
    dropout_buffer_pct: float = 100.0,
    signal_smooth_span: int = 1,
) -> dict[str, Any]:
    if len(factors) < 2:
        raise ValueError("多袖套组合至少需要选择 2 个已入库因子")

    # Compile all selected factors & gather union of required fields
    compiled_list = []
    all_fields: set[str] = {"tr_o", "tr_c", "dollar_vol"}
    max_warmup = 65
    union_indices: set[str] = set()
    for f in factors:
        c = compile_market_dsl(f["expression"], date_start, date_end)
        if not c.ok:
            raise ValueError(f"因子 {f['factorId']} 编译失败")
        compiled_list.append(c)
        all_fields.update(fs.name for fs in c.fields_used)
        max_warmup = max(max_warmup, c.warmup_days)
        union_indices.update(f.get("indices") or ["SP500"])

    u_spec = UniverseSpec(
        indices=tuple(sorted(union_indices)) or ("SP500",),
        date_start=date_start,
        date_end=date_end,
        min_raw_price=5.0,
        min_adv20_usd=5_000_000.0,
        exclude_otc=True,
        exclude_zero_vol=True,
        filter_lag_days=1,
    )
    panel, meta = load_pit_panel(
        u_spec,
        requested_fields=all_fields,
        warmup_days=max_warmup,
        include_execution_cols=False,
    )

    # Next-open executable 1d return
    entry_px = pl.col("tr_o").shift(-1).over("entity_id")
    exit_px = pl.coalesce(
        [pl.col("tr_o").shift(-2).over("entity_id"), pl.col("tr_c").shift(-1).over("entity_id")]
    )
    base = panel.select(["date", "entity_id", "in_universe", "tr_o", "tr_c"]).with_columns(
        pl.when((entry_px > 0) & (exit_px > 0))
        .then(exit_px / entry_px - 1.0)
        .otherwise(None)
        .clip(-0.90, 3.0)
        .alias("_fwd_1d")
    )

    # Execute every sleeve's DSL (+ optional causal EWM smoothing + daily cross-sectional Z-score for Signal Blending)
    S = len(factors)
    sig_cols: list[str] = []
    z_cols: list[str] = []
    smooth_n = max(1, int(signal_smooth_span))
    for idx, (f, comp) in enumerate(zip(factors, compiled_list)):
        cname = f"_s{idx}"
        zname = f"_z{idx}"
        sig = execute_compiled_dsl(panel, comp, output_col=cname)
        orient = int(f.get("direction", 1))
        expr_s = sig[cname] * orient
        base = base.with_columns(expr_s.alias(cname))
        if smooth_n > 1:
            base = base.with_columns(
                pl.col(cname).ewm_mean(span=smooth_n, adjust=False, min_samples=1).over("entity_id").alias(cname)
            )
        base = base.with_columns(
            (
                (pl.col(cname) - pl.col(cname).mean().over("date"))
                / (pl.col(cname).std().over("date") + 1e-8)
            )
            .clip(-3.5, 3.5)
            .alias(zname)
        )
        sig_cols.append(cname)
        z_cols.append(zname)

    work = (
        base.filter(
            (pl.col("date") >= pl.lit(date_start).str.to_date())
            & (pl.col("date") <= pl.lit(date_end).str.to_date())
            & pl.col("in_universe")
        )
        .sort(["date", "entity_id"])
    )
    if work.height == 0:
        raise ValueError("所选时间区间无可用多袖套样本（若含 W6 基本面因子请将终点设为 <= 2020-04-03）")

    # Map entity_id to compact integer index
    ent_df = work.select(pl.col("entity_id").unique().sort()).with_row_index("_ei")
    N = ent_df.height
    work = work.join(ent_df, on="entity_id", how="left").sort(["date", "_ei"])

    day_agg = work.group_by("date", maintain_order=True).agg(pl.len().alias("_cnt"))
    dates = [d.isoformat() for d in day_agg["date"].to_list()]
    T = len(dates)
    counts = day_agg["_cnt"].to_numpy().astype(np.int64)
    day_ends = np.cumsum(counts)
    day_starts = np.concatenate([[0], day_ends[:-1]])

    ei_all = work["_ei"].to_numpy().astype(np.int32)
    fwd_all = work["_fwd_1d"].fill_null(0.0).to_numpy().astype(np.float64)
    sigs_all = [work[c].fill_null(np.nan).to_numpy().astype(np.float64) for c in sig_cols]
    zs_all = np.vstack([work[c].fill_null(0.0).to_numpy().astype(np.float64) for c in z_cols])  # (S, M)

    is_ls = direction_mode == "LONG_SHORT"
    sleeve_w_prev = np.zeros((S, N), dtype=np.float64)
    sleeve_rets = np.zeros((T, S), dtype=np.float64)
    sleeve_turns = np.zeros((T, S), dtype=np.float64)
    sleeve_w_history_daily = np.zeros((T, S), dtype=np.float64)
    all_target_weights = np.zeros((T, S, N), dtype=np.float32)

    # First pass: independent sleeve paths with Top-K + Dropout Buffer
    for t in range(T):
        s_i, e_i = int(day_starts[t]), int(day_ends[t])
        ents = ei_all[s_i:e_i]
        rets_day = fwd_all[s_i:e_i]
        do_rebal = (t == 0) or (t % max(1, rebalance_every) == 0)

        for k in range(S):
            if do_rebal:
                w_new = _build_buffered_weights(
                    ents,
                    sigs_all[k][s_i:e_i],
                    sleeve_w_prev[k],
                    top_k=top_k,
                    dropout_buffer_pct=dropout_buffer_pct,
                    is_ls=is_ls,
                    n_entities=N,
                )
                turn = 0.5 * float(np.sum(np.abs(w_new - sleeve_w_prev[k])))
                sleeve_w_prev[k] = w_new
            else:
                turn = 0.0
            all_target_weights[t, k, :] = sleeve_w_prev[k].astype(np.float32)
            sleeve_turns[t, k] = turn
            sleeve_rets[t, k] = float(np.dot(sleeve_w_prev[k, ents], rets_day))

    # Determine strictly causal capital allocation weights (recomputed monthly!)
    if allocation_method == "ROBUST_RISK_BUDGET" and T >= 40:
        cap_w = np.full(S, 1.0 / S, dtype=np.float64)
        for t in range(T):
            if t >= 40 and (t == 40 or dates[t][:7] != dates[t - 1][:7]):
                cap_w = compute_robust_risk_budget_weights(
                    sleeve_rets[max(0, t - 126) : t, :],
                    np.ones(S, dtype=np.float64),
                    score_tilt=0.0,
                )
            sleeve_w_history_daily[t, :] = cap_w
        final_sleeve_weights = cap_w
    else:
        final_sleeve_weights = np.full(S, 1.0 / S, dtype=np.float64)
        sleeve_w_history_daily[:, :] = final_sleeve_weights[None, :]

    # Second pass: Compare (1) Uncrossed, (2) Multi-Sleeve Internal Crossing, (3) Signal-Level Composite Alpha!
    cost_rate = one_way_cost_bps / 10000.0
    uncrossed_ret = np.zeros(T, dtype=np.float64)
    crossed_ret = np.zeros(T, dtype=np.float64)
    composite_ret = np.zeros(T, dtype=np.float64)
    uncrossed_turn = np.zeros(T, dtype=np.float64)
    crossed_turn = np.zeros(T, dtype=np.float64)
    composite_turn = np.zeros(T, dtype=np.float64)

    prev_net_w = np.zeros(N, dtype=np.float64)
    prev_comp_w = np.zeros(N, dtype=np.float64)
    for t in range(T):
        s_i, e_i = int(day_starts[t]), int(day_ends[t])
        ents = ei_all[s_i:e_i]
        rets_day = fwd_all[s_i:e_i]
        cw = sleeve_w_history_daily[t, :]

        # Multi-Sleeve Crossed vs Uncrossed
        gross_r = float(np.dot(cw, sleeve_rets[t, :]))
        t_uncross = float(np.dot(cw, sleeve_turns[t, :]))
        net_w = np.tensordot(cw, all_target_weights[t], axes=(0, 0)).astype(np.float64)
        t_cross = 0.5 * float(np.sum(np.abs(net_w - prev_net_w)))
        prev_net_w = net_w

        uncrossed_turn[t] = t_uncross
        crossed_turn[t] = t_cross
        uncrossed_ret[t] = gross_r - 2.0 * t_uncross * cost_rate
        crossed_ret[t] = gross_r - 2.0 * t_cross * cost_rate

        # Signal-Level Composite Alpha Blending (using the exact same causal monthly weights cw!)
        do_rebal = (t == 0) or (t % max(1, rebalance_every) == 0)
        if do_rebal:
            comp_sc = np.dot(cw, zs_all[:, s_i:e_i])
            w_comp = _build_buffered_weights(
                ents,
                comp_sc,
                prev_comp_w,
                top_k=top_k,
                dropout_buffer_pct=dropout_buffer_pct,
                is_ls=is_ls,
                n_entities=N,
            )
            t_comp = 0.5 * float(np.sum(np.abs(w_comp - prev_comp_w)))
            prev_comp_w = w_comp
        else:
            t_comp = 0.0
        comp_gross = float(np.dot(prev_comp_w[ents], rets_day))
        composite_turn[t] = t_comp
        composite_ret[t] = comp_gross - 2.0 * t_comp * cost_rate

    st_uncross = _nav_stats(uncrossed_ret, uncrossed_turn)
    st_cross = _nav_stats(crossed_ret, crossed_turn)
    st_comp = _nav_stats(composite_ret, composite_turn)

    turn_reduction_pct = (
        (1.0 - st_cross["avgTurnover"] / max(1e-6, st_uncross["avgTurnover"])) * 100.0
        if st_uncross["avgTurnover"] > 1e-6
        else 0.0
    )
    cost_saved_bps_yr = round(
        2.0 * (st_uncross["avgTurnover"] - st_cross["avgTurnover"]) * 252.0 * one_way_cost_bps,
        1,
    )

    corr_mat = np.corrcoef(sleeve_rets.T) if T > 10 else np.eye(S)
    corr_mat = np.nan_to_num(corr_mat, nan=0.0)

    nav_cross = np.cumprod(1.0 + crossed_ret)
    nav_uncross = np.cumprod(1.0 + uncrossed_ret)
    nav_comp = np.cumprod(1.0 + composite_ret)
    step = max(1, T // 240)
    idxs = list(range(0, T, step))
    if idxs[-1] != T - 1:
        idxs.append(T - 1)

    nav_series = [
        {
            "date": dates[i],
            "crossedNav": round(float(nav_cross[i]), 4),
            "uncrossedNav": round(float(nav_uncross[i]), 4),
            "compositeNav": round(float(nav_comp[i]), 4),
        }
        for i in idxs
    ]

    sleeve_summaries = []
    for k, f in enumerate(factors):
        net_k = sleeve_rets[:, k] - 2.0 * sleeve_turns[:, k] * cost_rate
        sk = _nav_stats(net_k, sleeve_turns[:, k])
        sleeve_summaries.append(
            {
                "factorId": f["factorId"],
                "workerId": f["workerId"],
                "name": f["name"],
                "capitalWeightPct": round(float(final_sleeve_weights[k]) * 100.0, 1),
                **sk,
            }
        )

    return {
        "directionMode": direction_mode,
        "allocationMethod": allocation_method,
        "dateRange": f"{dates[0]} → {dates[-1]}",
        "rowsEvaluated": meta["rowsLoaded"],
        "dropoutBufferPct": dropout_buffer_pct,
        "signalSmoothSpan": smooth_n,
        "finalWeights": [round(float(w), 4) for w in final_sleeve_weights],
        "crossedSummary": st_cross,
        "uncrossedSummary": st_uncross,
        "compositeSummary": st_comp,
        "internalCrossingBenefit": {
            "turnoverReductionPct": round(turn_reduction_pct, 1),
            "costSavedBpsPerYear": cost_saved_bps_yr,
            "sharpeLift": round(st_cross["sharpe"] - st_uncross["sharpe"], 2),
        },
        "sleeves": sleeve_summaries,
        "correlationMatrix": {
            "labels": [f"{f['factorId']} ({f['workerId'].split('_')[0]})" for f in factors],
            "values": [[round(float(corr_mat[i, j]), 3) for j in range(S)] for i in range(S)],
        },
        "navSeries": nav_series,
    }
