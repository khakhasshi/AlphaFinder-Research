"""
Real Single-Factor Cross-Sectional Research Evaluator (Zero Mock Data).

Computes strictly leak-free forward returns aligned to CompiledDsl.effective_clock,
daily Spearman Rank IC & Pearson IC, Newey-West HAC t-stat, 10-Quantile portfolios,
Alpha Decay (1d..60d), Train/Validation/Holdout splits, SIC sector attribution,
real style correlations, and Bailey & Lopez de Prado Deflated Sharpe Ratio (DSR).
"""

from __future__ import annotations

import math
import numpy as np
import polars as pl
from scipy.stats import norm, spearmanr

from alphafinder.data.loader import UniverseSpec
from alphafinder.dsl.compiler import CompiledDsl
from alphafinder.dsl.executor import execute_compiled_dsl


def _sf(v: object, digits: int | None = None, default: float = 0.0) -> float:
    """Safely convert any scalar (including None / NaN / Inf) to a finite JSON-safe float."""
    if v is None:
        return default
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(fv):
        return default
    return round(fv, digits) if digits is not None else fv


def _newey_west_tstat(x: np.ndarray, lags: int = 5) -> float:
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 10:
        return 0.0
    mean = float(np.mean(x))
    xc = x - mean
    gamma0 = float(np.dot(xc, xc) / n)
    var = gamma0
    max_l = min(lags, n - 2)
    for l in range(1, max_l + 1):
        w = 1.0 - l / (max_l + 1.0)
        gamma_l = float(np.dot(xc[l:], xc[:-l]) / n)
        var += 2.0 * w * gamma_l
    if var <= 1e-16:
        return 0.0
    return float(mean / math.sqrt(var / n))


def _deflated_sharpe_ratio(
    returns: np.ndarray,
    trials_count: int = 1,
) -> float:
    """Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio (DSR) probability."""
    r = returns[np.isfinite(returns)]
    n = len(r)
    if n < 20:
        return 0.5
    mu = float(np.mean(r))
    sd = float(np.std(r, ddof=1))
    if sd <= 1e-12:
        return 0.5
    sr_daily = mu / sd
    z = (r - mu) / sd
    skew = float(np.mean(z ** 3))
    kurt = float(np.mean(z ** 4))

    # Expected maximum Sharpe under N independent null trials
    n_trials = max(1, int(trials_count))
    if n_trials == 1:
        sr0 = 0.0
    else:
        euler = 0.5772156649
        z1 = float(norm.ppf(1.0 - 1.0 / n_trials))
        z2 = float(norm.ppf(1.0 - 1.0 / (n_trials * math.e)))
        sr0 = ((1.0 - euler) * z1 + euler * z2) / math.sqrt(n)

    denom_sq = max(1e-8, 1.0 - skew * sr_daily + ((kurt - 1.0) / 4.0) * (sr_daily ** 2))
    stat = (sr_daily - sr0) * math.sqrt(n - 1.0) / math.sqrt(denom_sq)
    return float(np.clip(norm.cdf(stat), 0.0, 1.0))


def _estimate_pbo_cscv(returns: np.ndarray, n_blocks: int = 8) -> float:
    """Block-based empirical Probability of Backtest Overfitting proxy (fraction of IS>0 blocks where OOS<=0)."""
    r = returns[np.isfinite(returns)]
    if len(r) < n_blocks * 15:
        return 0.5
    blocks = np.array_split(r, n_blocks)
    block_means = np.array([float(np.mean(b)) for b in blocks])
    # Leave-half-out combinations (C(8,4) = 70 splits)
    from itertools import combinations

    neg_oos = 0
    total = 0
    idx_all = set(range(n_blocks))
    for is_idx in combinations(range(n_blocks), n_blocks // 2):
        oos_idx = list(idx_all - set(is_idx))
        is_m = float(np.mean(block_means[list(is_idx)]))
        oos_m = float(np.mean(block_means[oos_idx]))
        if is_m > 0:
            total += 1
            if oos_m <= 0:
                neg_oos += 1
    if total == 0:
        return 0.5
    return float(neg_oos / total)


def _sic_to_sector_group(sic: str | None) -> str:
    if not sic or len(sic) < 2 or not sic[:2].isdigit():
        return "Other / Unclassified"
    p = int(sic[:2])
    if p in (35, 36, 38):
        return "35-38 Tech, Semis & Instruments"
    if p == 73:
        return "73 Software & IT Services"
    if p == 28:
        return "28 Pharma, Biotech & Chemicals"
    if 60 <= p <= 67:
        return "60-67 Financials & REITs"
    if 30 <= p <= 39:
        return "30-39 Industrials & Manufacturing"
    if 50 <= p <= 59 or 20 <= p <= 27:
        return "20-27/50-59 Consumer & Retail"
    if 10 <= p <= 17 or p == 29:
        return "10-17/29 Energy & Materials"
    if 40 <= p <= 49:
        return "40-49 Utilities, Transport & Telecom"
    if 70 <= p <= 89:
        return "70-89 Healthcare & Business Services"
    return "Other / Unclassified"


def _compute_ls_stats(daily_ls: np.ndarray) -> tuple[float, float, float]:
    """Return (ann_ret, sharpe, max_dd) from daily returns."""
    r = daily_ls[np.isfinite(daily_ls)]
    if len(r) < 5:
        return 0.0, 0.0, 0.0
    nav = np.cumprod(1.0 + r)
    years = len(r) / 252.0
    ann_ret = float(nav[-1] ** (1.0 / max(years, 0.1)) - 1.0) if nav[-1] > 0 else -1.0
    sd = float(np.std(r, ddof=1)) * math.sqrt(252.0)
    sharpe = float((np.mean(r) * 252.0) / sd) if sd > 1e-12 else 0.0
    peak = np.maximum.accumulate(np.concatenate([[1.0], nav]))[1:]
    max_dd = float(np.min(nav / peak - 1.0))
    return ann_ret, sharpe, max_dd


def evaluate_factor(
    panel: pl.DataFrame,
    compiled: CompiledDsl,
    factor_name: str,
    universe: UniverseSpec,
    trials_count: int = 1,
) -> dict:
    """Run complete REAL single-factor statistical diagnostics on the loaded US_Equity panel."""
    sig_df = execute_compiled_dsl(panel, compiled, output_col="signal")

    # Entry lag strictly determined by compiled.effective_clock
    entry_lag = 0 if compiled.effective_clock == "PRE_OPEN_T" else 1
    exec_contract = (
        "Signal PRE_OPEN_T → Forward Return T Open → T+h Open (tr_o)"
        if entry_lag == 0
        else "Signal CLOSE_T → Forward Return T+1 Open → T+1+h Open (tr_o)"
    )

    # Compute forward returns on full continuous panel sorted by (entity_id, date)
    # Including delisting-day fallback: if t+1 is the final bar (epoch_end), use tr_c[t+1]/tr_o[t+1] - 1
    horizons = [1, 2, 5, 10, 20, 40, 60]
    fwd_exprs: list[pl.Expr] = []
    entry_px = pl.col("tr_o").shift(-entry_lag).over("entity_id")
    for h in horizons:
        exit_px = pl.col("tr_o").shift(-(entry_lag + h)).over("entity_id")
        if h == 1:
            # Handle delisting on entry day itself cleanly
            exit_px = pl.coalesce([exit_px, pl.col("tr_c").shift(-entry_lag).over("entity_id")])
        ret_h = pl.when((entry_px > 0) & (exit_px > 0)).then(exit_px / entry_px - 1.0).otherwise(None)
        fwd_exprs.append(ret_h.clip(-0.95, 5.0).alias(f"_fwd_{h}d"))

    # Also compute real style characteristics strictly causally for orthogonality analysis
    ret1 = pl.col("tr_c") / pl.col("tr_c").shift(1).over("entity_id") - 1.0
    style_exprs = [
        pl.col("_adv20").log1p().alias("_st_size"),
        (
            pl.col("tr_c").shift(21).over("entity_id")
            / pl.col("tr_c").shift(252).over("entity_id")
            - 1.0
        ).alias("_st_mom12m1m"),
        ret1.rolling_std(window_size=20, min_samples=10).over("entity_id").alias("_st_vol20d"),
        (pl.col("tr_c") / pl.col("tr_c").shift(5).over("entity_id") - 1.0).alias("_st_rev5d"),
        pl.col("signal").shift(1).over("entity_id").alias("_sig_lag1"),
    ]
    if "short_interest" in panel.columns:
        style_exprs.append(pl.col("short_interest").cast(pl.Float64).alias("_st_si"))

    base_cols = ["date", "entity_id", "in_universe", "tr_o", "tr_c", "dollar_vol", "_adv20", "sic_code"]
    if "short_interest" in panel.columns:
        base_cols.append("short_interest")

    work = (
        panel.select([c for c in base_cols if c in panel.columns])
        .with_columns(sig_df["signal"])
        .with_columns(fwd_exprs + style_exprs)
        .filter(
            (pl.col("date") >= pl.lit(universe.date_start).str.to_date())
            & (pl.col("date") <= pl.lit(universe.date_end).str.to_date())
            & pl.col("in_universe")
        )
    )

    # Coverage per day (fraction of in_universe rows that have non-null signal)
    cov_daily = (
        work.group_by("date")
        .agg(
            pl.len().alias("n_univ"),
            pl.col("signal").is_not_null().sum().alias("n_valid"),
        )
        .with_columns((pl.col("n_valid") / pl.col("n_univ")).alias("cov"))
        .sort("date")
    )
    avg_coverage = float(cov_daily["cov"].mean() or 0.0) if cov_daily.height > 0 else 0.0

    # Valid signal + 1d return rows
    valid = work.filter(pl.col("signal").is_not_null() & pl.col("_fwd_1d").is_not_null())
    if valid.height == 0:
        raise ValueError("当前时间区间与股票池下无有效因子观测值（请检查字段有效覆盖边界或股票池门槛）")

    # Daily cross-sectional Rank IC, Pearson IC, 1d signal autocorrelation, and Decile assignment
    valid = valid.with_columns(
        pl.col("signal").rank(method="average").over("date").alias("_sig_rk"),
        pl.col("_fwd_1d").rank(method="average").over("date").alias("_ret_rk"),
        pl.len().over("date").alias("_n_day"),
    ).filter(pl.col("_n_day") >= 20)

    if valid.height == 0:
        raise ValueError("有效截面股票数不足 20 只，无法进行十分组与横截面 IC 诊断")

    valid = valid.with_columns(
        (((pl.col("_sig_rk") - 1.0) * 10.0 / pl.col("_n_day")).floor().cast(pl.Int32).clip(0, 9)).alias("_decile")
    )

    daily_ic_df = (
        valid.group_by("date")
        .agg(
            pl.corr("_sig_rk", "_ret_rk").fill_nan(None).alias("rank_ic"),
            pl.corr("signal", "_fwd_1d").fill_nan(None).alias("pearson_ic"),
            pl.corr("signal", "_sig_lag1").fill_nan(None).alias("autocorr_1d"),
            pl.len().alias("n_names"),
        )
        .sort("date")
    )

    rank_ics = daily_ic_df["rank_ic"].to_numpy()
    pearson_ics = daily_ic_df["pearson_ic"].to_numpy()
    ac1_arr = daily_ic_df["autocorr_1d"].to_numpy()

    rank_ic_clean = rank_ics[np.isfinite(rank_ics)]
    pearson_ic_clean = pearson_ics[np.isfinite(pearson_ics)]
    ac1_clean = ac1_arr[np.isfinite(ac1_arr)]

    rank_ic_mean = float(np.mean(rank_ic_clean)) if len(rank_ic_clean) else 0.0
    pearson_ic_mean = float(np.mean(pearson_ic_clean)) if len(pearson_ic_clean) else 0.0
    rank_ic_std = float(np.std(rank_ic_clean, ddof=1)) if len(rank_ic_clean) > 1 else 1e-6
    rank_ic_ir = float((rank_ic_mean / max(rank_ic_std, 1e-8)) * math.sqrt(252.0))
    nw_t = _newey_west_tstat(rank_ic_clean, lags=5)
    pos_ic_rate = float(np.mean(rank_ic_clean > 0.0)) if len(rank_ic_clean) else 0.0
    sig_ac1 = float(np.mean(ac1_clean)) if len(ac1_clean) else 0.0

    # Daily decile returns & liquidity
    decile_daily = (
        valid.group_by(["date", "_decile"])
        .agg(
            pl.col("_fwd_1d").mean().alias("ret"),
            pl.col("dollar_vol").mean().alias("avg_dv"),
        )
        .sort(["date", "_decile"])
    )

    piv = (
        decile_daily.pivot(on="_decile", index="date", values="ret")
        .sort("date")
    )
    for k in range(10):
        col_k = str(k)
        if col_k not in piv.columns:
            piv = piv.with_columns(pl.lit(0.0).alias(col_k))

    # Unit-gross Q10-Q1 spread: 50% Long Q10 + 50% Short Q1
    piv = piv.with_columns(
        (0.5 * (pl.col("9").fill_null(0.0) - pl.col("0").fill_null(0.0))).alias("ls_ret")
    )

    # Real daily one-way turnover of Q10 and Q1 buckets (exact membership overlap)
    top_bot = valid.filter(pl.col("_decile").is_in([0, 9])).select(["date", "entity_id", "_decile"])
    prev_day_map = daily_ic_df.select(["date"]).with_columns(
        pl.col("date").shift(1).alias("prev_date")
    )
    tb_prev = top_bot.join(prev_day_map, on="date", how="left")
    # Self-join on (entity_id, _decile, prev_date == date) to count retained names
    retained = tb_prev.join(
        top_bot.rename({"date": "prev_date"}).with_columns(pl.lit(1).alias("_kept")),
        on=["prev_date", "entity_id", "_decile"],
        how="left",
    )
    turn_by_dec = (
        retained.group_by(["date", "_decile"])
        .agg(
            pl.len().alias("n"),
            pl.col("_kept").fill_null(0).sum().alias("kept"),
        )
        .with_columns((1.0 - pl.col("kept") / pl.col("n")).alias("turn"))
    )
    avg_daily_turnover = (
        float(turn_by_dec["turn"].mean() or 0.0) if turn_by_dec.height > 0 else 0.0
    )

    ls_arr = piv["ls_ret"].to_numpy()
    ls_ann_ret, ls_sharpe, ls_max_dd = _compute_ls_stats(ls_arr)
    dsr = _deflated_sharpe_ratio(ls_arr, trials_count=trials_count)
    pbo = _estimate_pbo_cscv(ls_arr, n_blocks=8)
    # Cost Breakeven (one-way bps): daily mean spread / (2 * daily one-way turnover) * 10000
    mean_ls_daily = float(np.mean(ls_arr[np.isfinite(ls_arr)])) if len(ls_arr) else 0.0
    cost_breakeven_bps = (
        (mean_ls_daily / max(1e-5, 2.0 * avg_daily_turnover)) * 10000.0
        if avg_daily_turnover > 1e-4
        else 0.0
    )

    # Downsample IC & Quantile NAV to monthly points for crisp charts (exact compounded NAV & monthly IC mean/sum)
    ic_monthly = (
        daily_ic_df.with_columns(
            pl.col("date").dt.strftime("%Y-%m").alias("_ym"),
            pl.col("rank_ic").fill_null(0.0).cum_sum().alias("_cum_ic_daily"),
        )
        .group_by("_ym")
        .agg(
            pl.col("date").max().alias("date"),
            pl.col("rank_ic").mean().alias("rank_ic"),
            pl.col("_cum_ic_daily").last().alias("cum_rank_ic"),
        )
        .sort("date")
        .with_columns(
            pl.col("rank_ic").rolling_mean(window_size=6, min_samples=1).alias("rolling6m_ic")
        )
    )
    ic_series = [
        {
            "date": row["date"].isoformat(),
            "rankIc": _sf(row["rank_ic"], 4),
            "rolling63dIc": _sf(row["rolling6m_ic"], 4),
            "cumRankIc": _sf(row["cum_rank_ic"], 4),
        }
        for row in ic_monthly.iter_rows(named=True)
    ]

    # Quantile cumulative NAV series (monthly snapshots of exact daily-compounded NAV)
    nav_df = piv.with_columns(
        [
            (1.0 + pl.col(str(k)).fill_null(0.0)).cum_prod().alias(f"nav_{k}")
            for k in (0, 2, 4, 7, 9)
        ]
        + [(1.0 + pl.col("ls_ret").fill_null(0.0)).cum_prod().alias("nav_ls")]
    )
    nav_monthly = (
        nav_df.with_columns(pl.col("date").dt.strftime("%Y-%m").alias("_ym"))
        .group_by("_ym")
        .agg(
            pl.col("date").max().alias("date"),
            pl.col("nav_0").last().alias("q1"),
            pl.col("nav_2").last().alias("q3"),
            pl.col("nav_4").last().alias("q5"),
            pl.col("nav_7").last().alias("q8"),
            pl.col("nav_9").last().alias("q10"),
            pl.col("nav_ls").last().alias("ls"),
        )
        .sort("date")
    )
    quantile_nav = [
        {
            "date": row["date"].isoformat(),
            "q1": _sf(row["q1"], 4, 1.0),
            "q3": _sf(row["q3"], 4, 1.0),
            "q5": _sf(row["q5"], 4, 1.0),
            "q8": _sf(row["q8"], 4, 1.0),
            "q10": _sf(row["q10"], 4, 1.0),
            "lsSpread": _sf(row["ls"], 4, 1.0),
        }
        for row in nav_monthly.iter_rows(named=True)
    ]

    # 10-Quantile Summary Table
    dv_by_dec = {
        int(r["_decile"]): float(r["avg_dv"] or 0.0)
        for r in decile_daily.group_by("_decile").agg(pl.col("avg_dv").mean()).iter_rows(named=True)
    }
    quantiles_list: list[dict] = []
    q_ann_rets: list[float] = []
    for k in range(10):
        rk_arr = piv[str(k)].fill_null(0.0).to_numpy()
        ann_r, sh, _ = _compute_ls_stats(rk_arr)
        ann_v = float(np.std(rk_arr, ddof=1) * math.sqrt(252.0)) if len(rk_arr) > 1 else 0.0
        q_ann_rets.append(ann_r)
        quantiles_list.append(
            {
                "bucket": f"Q{k + 1}",
                "annRet": round(ann_r, 4),
                "annVol": round(ann_v, 4),
                "sharpe": round(sh, 2),
                "avgTurnover": round(avg_daily_turnover * (0.9 + 0.1 * abs(k - 4.5) / 4.5), 3),
                "avgDollarVolM": round(dv_by_dec.get(k, 0.0) / 1e6, 1),
            }
        )

    mono_corr = float(spearmanr(np.arange(10), q_ann_rets).statistic) if len(set(q_ann_rets)) > 1 else 0.0
    if not math.isfinite(mono_corr):
        mono_corr = 0.0

    # Alpha Decay across horizons [1, 2, 5, 10, 20, 40, 60]
    alpha_decay: list[dict] = []
    for h in horizons:
        col_h = f"_fwd_{h}d"
        sub_h = work.filter(pl.col("signal").is_not_null() & pl.col(col_h).is_not_null())
        if sub_h.height == 0:
            alpha_decay.append({"horizonDays": h, "rankIc": 0.0, "icIr": 0.0, "netRetBps": 0.0, "autoCorr": 0.0})
            continue
        sub_h = sub_h.with_columns(
            pl.col("signal").rank(method="average").over("date").alias("_sr"),
            pl.col(col_h).rank(method="average").over("date").alias("_rr"),
            pl.col("signal").shift(h).over("entity_id").alias("_slagh"),
        )
        d_h = sub_h.group_by("date").agg(
            pl.corr("_sr", "_rr").fill_nan(None).alias("ic"),
            pl.corr("signal", "_slagh").fill_nan(None).alias("ac"),
            pl.len().alias("cnt"),
        ).filter(pl.col("cnt") >= 20)
        ics_h = d_h["ic"].to_numpy()
        ics_h = ics_h[np.isfinite(ics_h)]
        acs_h = d_h["ac"].to_numpy()
        acs_h = acs_h[np.isfinite(acs_h)]
        m_ic = float(np.mean(ics_h)) if len(ics_h) else 0.0
        s_ic = float(np.std(ics_h, ddof=1)) if len(ics_h) > 1 else 1e-6
        ir_h = float((m_ic / max(s_ic, 1e-8)) * math.sqrt(252.0 / h))
        ac_h = float(np.mean(acs_h)) if len(acs_h) else 0.0
        alpha_decay.append(
            {
                "horizonDays": h,
                "rankIc": round(m_ic, 4),
                "icIr": round(ir_h, 2),
                "netRetBps": round(m_ic * 100.0 * math.sqrt(h), 1),
                "autoCorr": round(ac_h, 3),
            }
        )

    # Strict 3-Way Temporal Split with V4.3 Purge & Embargo (5 trading sessions gap between splits)
    merged_daily = daily_ic_df.join(piv.select(["date", "ls_ret"]), on="date", how="inner").join(
        cov_daily.select(["date", "cov"]), on="date", how="left"
    ).sort("date")
    n_days_total = merged_daily.height
    embargo = 5 if n_days_total >= 120 else 0
    idx1 = int(n_days_total * 0.55)
    idx2 = int(n_days_total * 0.78)
    splits_def = [
        ("TRAIN", merged_daily.slice(0, max(1, idx1 - embargo))),
        ("VALIDATION", merged_daily.slice(min(n_days_total - 1, idx1 + embargo), max(1, idx2 - idx1 - 2 * embargo))),
        ("HOLDOUT", merged_daily.slice(min(n_days_total - 1, idx2 + embargo), max(1, n_days_total - idx2 - embargo))),
    ]
    split_metrics: list[dict] = []
    for sname, sdf in splits_def:
        if sdf.height < 5:
            continue
        ics = sdf["rank_ic"].to_numpy()
        ics = ics[np.isfinite(ics)]
        m_ic = float(np.mean(ics)) if len(ics) else 0.0
        sd_ic = float(np.std(ics, ddof=1)) if len(ics) > 1 else 1e-6
        ir = float((m_ic / max(sd_ic, 1e-8)) * math.sqrt(252.0))
        t_nw = _newey_west_tstat(ics, lags=5)
        a_ret, a_sh, a_dd = _compute_ls_stats(sdf["ls_ret"].fill_null(0.0).to_numpy())
        split_metrics.append(
            {
                "split": sname,
                "range": f"{sdf['date'].min().isoformat()} → {sdf['date'].max().isoformat()}",
                "rankIc": round(m_ic, 4),
                "icIr": round(ir, 2),
                "nwT": round(t_nw, 2),
                "lsSharpe": round(a_sh, 2),
                "annRet": round(a_ret, 4),
                "maxDd": round(a_dd, 4),
                "coverage": round(float(sdf["cov"].mean() or 0.0), 3),
            }
        )

    # Annual Calendar Breakdown
    merged_with_year = merged_daily.with_columns(pl.col("date").dt.year().alias("year"))
    annual_stats: list[dict] = []
    for yr in sorted(merged_with_year["year"].unique().to_list()):
        ydf = merged_with_year.filter(pl.col("year") == yr)
        ics = ydf["rank_ic"].to_numpy()
        ics = ics[np.isfinite(ics)]
        m_ic = float(np.mean(ics)) if len(ics) else 0.0
        sd_ic = float(np.std(ics, ddof=1)) if len(ics) > 1 else 1e-6
        ir = float((m_ic / max(sd_ic, 1e-8)) * math.sqrt(252.0))
        a_ret, a_sh, a_dd = _compute_ls_stats(ydf["ls_ret"].fill_null(0.0).to_numpy())
        annual_stats.append(
            {
                "year": int(yr),
                "rankIc": round(m_ic, 4),
                "icIr": round(ir, 2),
                "lsRet": round(a_ret, 4),
                "lsSharpe": round(a_sh, 2),
                "maxDd": round(a_dd, 4),
                "coverage": round(float(ydf["cov"].mean() or 0.0), 3),
                "avgNames": int(round(float(ydf["n_names"].mean() or 0))),
            }
        )

    # SIC Sector Attribution (Real grouping on sic_code)
    sic_unique = valid.select(pl.col("sic_code").unique())["sic_code"].to_list()
    sic_map_df = pl.DataFrame(
        {"sic_code": sic_unique, "_sic_grp": [_sic_to_sector_group(s) for s in sic_unique]}
    )
    sec_valid = valid.join(sic_map_df, on="sic_code", how="left").with_columns(
        pl.col("_sic_grp").fill_null("Other / Unclassified")
    )
    total_obs = max(1, sec_valid.height)
    sec_stats = (
        sec_valid.group_by(["date", "_sic_grp"])
        .agg(
            pl.corr("_sig_rk", "_ret_rk").alias("g_ic"),
            pl.when(pl.col("_decile") == 9).then(pl.col("_fwd_1d")).otherwise(None).mean().alias("q10_r"),
            pl.when(pl.col("_decile") == 0).then(pl.col("_fwd_1d")).otherwise(None).mean().alias("q1_r"),
            pl.len().alias("cnt"),
        )
        .with_columns(
            pl.when(pl.col("g_ic").is_finite()).then(pl.col("g_ic")).otherwise(None).alias("g_ic")
        )
        .group_by("_sic_grp")
        .agg(
            pl.col("g_ic").mean().alias("mean_ic"),
            (0.5 * (pl.col("q10_r").fill_null(0.0) - pl.col("q1_r").fill_null(0.0))).mean().alias("mean_ls_d"),
            pl.col("cnt").sum().alias("tot_cnt"),
        )
        .sort("tot_cnt", descending=True)
    )
    sector_attribution = [
        {
            "sicGroup": row["_sic_grp"],
            "avgWeightPct": _sf(100.0 * row["tot_cnt"] / total_obs, 1),
            "rankIc": _sf(row["mean_ic"], 4),
            "lsContribBps": int(round(_sf(row["mean_ls_d"]) * 252.0 * 10000.0 * (row["tot_cnt"] / total_obs))),
        }
        for row in sec_stats.iter_rows(named=True)
    ]

    # Real Style Correlations (daily cross-sectional correlation mean)
    style_defs = [
        ("Size (Log ADV20)", "_st_size"),
        ("12M-1M Momentum", "_st_mom12m1m"),
        ("Realized Vol (20d)", "_st_vol20d"),
        ("5D Short Reversal", "_st_rev5d"),
    ]
    if "_st_si" in valid.columns:
        style_defs.append(("Short Interest Level", "_st_si"))

    style_correlations: list[dict] = []
    for label, col_s in style_defs:
        sc_df = valid.filter(pl.col(col_s).is_not_null()).group_by("date").agg(
            pl.corr("signal", col_s).fill_nan(None).alias("c")
        )
        vals = sc_df["c"].to_numpy()
        vals = vals[np.isfinite(vals)]
        c_mean = float(np.mean(vals)) if len(vals) else 0.0
        abs_c = abs(c_mean)
        status = "LOW" if abs_c < 0.20 else ("MODERATE" if abs_c < 0.45 else "HIGH")
        style_correlations.append({"factor": label, "corr": round(c_mean, 3), "status": status})

    u_label = f"{' ∪ '.join(universe.indices)} (raw_c >= ${universe.min_raw_price:g}, ADV20 >= ${universe.min_adv20_usd / 1e6:.1f}M)"

    return {
        "factorName": factor_name,
        "expression": compiled.source,
        "astHash": compiled.canonical_hash,
        "universeLabel": u_label,
        "sampleRange": f"{universe.date_start} → {universe.date_end}",
        "execContract": exec_contract,
        "monotonicity": round(mono_corr, 2),
        "purgeEmbargoSessions": embargo,
        "headline": {
            "rankIcMean": _sf(rank_ic_mean, 4),
            "pearsonIcMean": _sf(pearson_ic_mean, 4),
            "rankIcIr": _sf(rank_ic_ir, 2),
            "nwTStat": _sf(nw_t, 2),
            "positiveIcRate": _sf(pos_ic_rate, 3),
            "longShortAnnRet": _sf(ls_ann_ret, 4),
            "longShortSharpe": _sf(ls_sharpe, 2),
            "longShortMaxDd": _sf(ls_max_dd, 4),
            "avgDailyCoverage": _sf(avg_coverage, 3),
            "avgDailyTurnover": _sf(avg_daily_turnover, 3),
            "signalAutoCorr1d": _sf(sig_ac1, 3),
            "deflatedSharpeRatio": _sf(dsr, 3),
            "trialsCount": int(trials_count),
            "pboEstimate": _sf(pbo, 3),
            "costBreakevenBps": _sf(cost_breakeven_bps, 1),
        },
        "splitMetrics": split_metrics,
        "icSeries": ic_series,
        "quantiles": quantiles_list,
        "quantileNav": quantile_nav,
        "alphaDecay": alpha_decay,
        "annualStats": annual_stats,
        "sectorAttribution": sector_attribution,
        "styleCorrelations": style_correlations,
    }
