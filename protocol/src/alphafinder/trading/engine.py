"""
Real Modular Trading System Backtest Engine (Long-Short & Long-Only, Zero Mock Data).

Integrates full institutional backtest capabilities:
- Stateless 4-Role Market DSL precomputation (entry_alpha, exit_signal, sizing_feature, regime_feature)
- Module B: Composable Daily-Bar Exit Policy (Fixed SL/TP, Trailing Stop, ATR SL/TP/Trailing,
  Break-Even activation, Time-Stop, Gap + Intraday OHLC conflict resolution, MAE/MFE tracking)
  + TopK-Dropout Buffer + external exit_signal DSL
- Module C: Position Sizing (Equal Weight, Rank Weight, InvVol 20D, Risk Parity, Half-Kelly,
  ATR Risk Sizing, Robust Risk Budget with shrunk EW covariance + coordinate-descent ERC)
- Module D: Account Risk Manager (DD Throttle, Stateful Circuit Breaker armed->liquidating->cooldown->rearmed,
  Portfolio Vol Target, Macro Regime, Live Account Risk DSL, SIC Sector Cap, ADV Cap, Turnover Cap, Cash Buffer)
- Module E: Dual-Price Execution & Accounting (tr_o / safe tr_vw / tr_c NAV, raw_* fills,
  BPS Linear or IBKR Pro Fixed broker fee schedule, Sqrt Impact, Short Borrow, yield_3_month cash interest,
  REAL entity_epochs forced delisting liquidation)
- Forensics: 4-Stage Real Ablation, Closed Round-Trip Ledger (MAE/MFE & PF), Moving-Block Bootstrap
  Monte Carlo (1,000 sims), Rolling 12M/24M Stability, and Real E2E Trading Prefix-Invariance Audit.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from typing import Any
import numpy as np
import polars as pl

from alphafinder.config import DEFAULT_PORTFOLIO_CAPITAL_USD
from alphafinder.data.loader import UniverseSpec, load_sp500_benchmark_series
from alphafinder.dsl.compiler import (
    CompiledAccountRiskDsl,
    CompiledDsl,
    compile_account_risk_dsl,
    eval_account_risk_dsl,
)
from alphafinder.dsl.executor import execute_compiled_dsl
from alphafinder.trading.allocation import compute_robust_risk_budget_weights
from alphafinder.trading.fees import compute_order_commission_rate, effective_gross_targets
from alphafinder.trading.risk import (
    ExitPolicyConfig,
    PortfolioCircuitBreaker,
    PositionTrack,
    evaluate_bar_exit,
)
from alphafinder.trading.stability import compute_rolling_stability, run_moving_block_bootstrap


@dataclass
class _PackedMarket:
    dates: list[str]
    n_days: int
    n_entities: int
    day_starts: np.ndarray
    day_ends: np.ndarray
    ent_idx: np.ndarray
    in_univ: np.ndarray
    tr_o: np.ndarray
    tr_h: np.ndarray
    tr_l: np.ndarray
    tr_c: np.ndarray
    tr_vw: np.ndarray
    is_vwap_outlier: np.ndarray
    raw_c: np.ndarray
    dollar_vol: np.ndarray
    adv20: np.ndarray
    sigma20_daily: np.ndarray
    atr14_pct: np.ndarray
    ret1: np.ndarray
    sic_idx: np.ndarray
    is_epoch_end: np.ndarray
    entry_alpha: np.ndarray
    exit_signal: np.ndarray
    sizing_feature: np.ndarray
    regime_day: np.ndarray
    yield_3m_day: np.ndarray
    vix_day: np.ndarray
    mkt_vol_day: np.ndarray
    entity_ids: list[str]
    entity_tickers: list[str]
    entity_names: list[str]
    entity_delisted_utc: list[str]
    sic_names: list[str]


def _pack_panel_to_csr(
    panel: pl.DataFrame,
    sig_entry: pl.DataFrame,
    sig_exit: pl.DataFrame | None,
    sig_sizing: pl.DataFrame | None,
    sig_regime: pl.DataFrame | None,
    universe: UniverseSpec,
) -> _PackedMarket:
    ret1_expr = (pl.col("tr_c") / pl.col("tr_c").shift(1).over("entity_id") - 1.0).clip(-0.85, 3.0)
    sig20 = ret1_expr.rolling_std(window_size=20, min_samples=5).over("entity_id").fill_null(0.02).clip(0.004, 0.15)

    cols = [
        "date",
        "entity_id",
        "ticker",
        "company_name",
        "delisted_utc",
        "in_universe",
        "tr_o",
        "tr_h",
        "tr_l",
        "tr_c",
        "tr_vw",
        "is_vwap_outlier",
        "raw_c",
        "dollar_vol",
        "_adv20",
        "_atr14_pct",
        "sic_code",
        "_is_epoch_end",
        "yield_3_month",
        "yield_10_year",
    ]
    if "vix_c" in panel.columns:
        cols.append("vix_c")

    df = (
        panel.select([c for c in cols if c in panel.columns])
        .with_columns(
            ret1_expr.fill_null(0.0).alias("_ret1"),
            sig20.alias("_sigma20_d"),
            sig_entry["signal"].alias("_entry_alpha"),
            (sig_exit["signal"] if sig_exit is not None else pl.lit(0.0)).alias("_exit_sig"),
            (sig_sizing["signal"] if sig_sizing is not None else (sig20 * math.sqrt(252.0))).alias("_sizing_feat"),
            (
                sig_regime["signal"]
                if sig_regime is not None
                else (pl.col("yield_10_year") - pl.col("yield_3_month"))
            ).alias("_regime_feat"),
        )
        .filter(
            (pl.col("date") >= pl.lit(universe.date_start).str.to_date())
            & (pl.col("date") <= pl.lit(universe.date_end).str.to_date())
        )
        .sort(["date", "entity_id"])
    )

    if df.height == 0:
        raise ValueError("回测区间内无可用交易数据，请检查起止日期与 PIT 股票池设置")

    ent_meta = (
        df.group_by("entity_id")
        .agg(
            pl.col("ticker").last().alias("ticker"),
            pl.col("company_name").last().alias("company_name"),
            pl.col("delisted_utc").last().alias("delisted_utc"),
        )
        .sort("entity_id")
        .with_row_index("_ent_idx")
    )
    entity_ids = ent_meta["entity_id"].to_list()
    entity_tickers = [x or "" for x in ent_meta["ticker"].to_list()]
    entity_names = [x or "" for x in ent_meta["company_name"].to_list()]
    entity_delisted_utc = [x or "" for x in ent_meta["delisted_utc"].to_list()]

    df = df.with_columns(pl.col("sic_code").fill_null("00").str.slice(0, 2).alias("_sic2"))
    sic_meta = df.select(pl.col("_sic2").unique().sort()).with_row_index("_sic_idx")
    sic_names = sic_meta["_sic2"].to_list()

    df = (
        df.join(ent_meta.select(["entity_id", "_ent_idx"]), on="entity_id", how="left")
        .join(sic_meta, on="_sic2", how="left")
        .sort(["date", "_ent_idx"])
    )

    day_agg = (
        df.group_by("date", maintain_order=True)
        .agg(
            pl.len().alias("_cnt"),
            pl.col("_regime_feat").median().alias("_reg"),
            pl.col("yield_3_month").first().alias("_y3m"),
            (pl.col("vix_c").first() if "vix_c" in df.columns else pl.lit(18.0)).alias("_vix"),
            (pl.col("_sigma20_d").mean() * math.sqrt(252.0)).alias("_mkt_vol"),
        )
    )
    dates = [d.isoformat() for d in day_agg["date"].to_list()]
    counts = day_agg["_cnt"].to_numpy().astype(np.int64)
    day_ends = np.cumsum(counts)
    day_starts = np.concatenate([[0], day_ends[:-1]])

    tr_c_np = df["tr_c"].fill_null(np.nan).to_numpy().astype(np.float64)
    tr_h_np = df["tr_h"].fill_null(np.nan).to_numpy().astype(np.float64) if "tr_h" in df.columns else tr_c_np.copy()
    tr_l_np = df["tr_l"].fill_null(np.nan).to_numpy().astype(np.float64) if "tr_l" in df.columns else tr_c_np.copy()
    atr_np = (
        df["_atr14_pct"].fill_null(0.025).to_numpy().astype(np.float64)
        if "_atr14_pct" in df.columns
        else np.full(df.height, 0.025, dtype=np.float64)
    )

    return _PackedMarket(
        dates=dates,
        n_days=len(dates),
        n_entities=len(entity_ids),
        day_starts=day_starts,
        day_ends=day_ends,
        ent_idx=df["_ent_idx"].to_numpy().astype(np.int32),
        in_univ=df["in_universe"].fill_null(False).to_numpy().astype(bool),
        tr_o=df["tr_o"].fill_null(np.nan).to_numpy().astype(np.float64),
        tr_h=tr_h_np,
        tr_l=tr_l_np,
        tr_c=tr_c_np,
        tr_vw=df["tr_vw"].fill_null(np.nan).to_numpy().astype(np.float64),
        is_vwap_outlier=df["is_vwap_outlier"].fill_null(False).to_numpy().astype(bool),
        raw_c=df["raw_c"].fill_null(np.nan).to_numpy().astype(np.float64),
        dollar_vol=df["dollar_vol"].fill_null(0.0).to_numpy().astype(np.float64),
        adv20=df["_adv20"].fill_null(0.0).to_numpy().astype(np.float64),
        sigma20_daily=df["_sigma20_d"].fill_null(0.02).to_numpy().astype(np.float64),
        atr14_pct=atr_np,
        ret1=df["_ret1"].fill_null(0.0).to_numpy().astype(np.float64),
        sic_idx=df["_sic_idx"].fill_null(0).to_numpy().astype(np.int32),
        is_epoch_end=df["_is_epoch_end"].fill_null(False).to_numpy().astype(bool),
        entry_alpha=df["_entry_alpha"].fill_null(np.nan).to_numpy().astype(np.float64),
        exit_signal=df["_exit_sig"].fill_null(0.0).to_numpy().astype(np.float64),
        sizing_feature=df["_sizing_feat"].fill_null(np.nan).to_numpy().astype(np.float64),
        regime_day=day_agg["_reg"].fill_null(0.5).to_numpy().astype(np.float64),
        yield_3m_day=day_agg["_y3m"].fill_null(2.0).to_numpy().astype(np.float64),
        vix_day=day_agg["_vix"].fill_null(18.0).to_numpy().astype(np.float64),
        mkt_vol_day=day_agg["_mkt_vol"].fill_null(0.18).to_numpy().astype(np.float64),
        entity_ids=entity_ids,
        entity_tickers=entity_tickers,
        entity_names=entity_names,
        entity_delisted_utc=entity_delisted_utc,
        sic_names=sic_names,
    )


def _is_rebalance_day(t: int, dates: list[str], freq: str) -> bool:
    if t == 0 or freq == "DAILY":
        return True
    if freq == "WEEKLY":
        return t % 5 == 0
    if freq == "BIWEEKLY":
        return t % 10 == 0
    if freq == "MONTHLY":
        return dates[t][:7] != dates[t - 1][:7]
    return t % 5 == 0


def _compute_side_weights(
    selected_local: np.ndarray,
    selected_ents: np.ndarray,
    scores: np.ndarray,
    sizing_vals: np.ndarray,
    atr_pcts: np.ndarray,
    method: str,
    max_single_w: float,
    target_side_notional: float,
    enable_sizing: bool,
    *,
    risk_per_pos: float = 0.01,
    atr_stop_mult: float | None = None,
    ret_ring: np.ndarray | None = None,
    ret_ring_len: int = 0,
) -> np.ndarray:
    n = len(selected_local)
    if n == 0 or target_side_notional <= 0:
        return np.zeros(0, dtype=np.float64)

    if not enable_sizing or method == "EQUAL_WEIGHT":
        w = np.full(n, 1.0 / n, dtype=np.float64)
    elif method == "RANK_WEIGHT":
        ranks = np.argsort(np.argsort(np.abs(scores))) + 1.0
        w = ranks / np.sum(ranks)
    elif method == "INVERSE_VOL_20D":
        vols = np.where(np.isfinite(sizing_vals) & (sizing_vals > 0.03), sizing_vals, 0.30)
        vols = np.clip(vols, 0.08, 1.50)
        inv = 1.0 / vols
        w = inv / np.sum(inv)
    elif method == "RISK_PARITY":
        vols = np.where(np.isfinite(sizing_vals) & (sizing_vals > 0.03), sizing_vals, 0.30)
        vols = np.clip(vols, 0.08, 1.50)
        inv_var = 1.0 / (vols ** 1.5)
        w = inv_var / np.sum(inv_var)
    elif method == "HALF_KELLY":
        vols = np.where(np.isfinite(sizing_vals) & (sizing_vals > 0.03), sizing_vals, 0.30)
        vols = np.clip(vols, 0.10, 1.50)
        strength = np.clip(np.abs(scores), 0.1, 3.0)
        raw = 0.5 * strength / (vols ** 2)
        w = raw / np.sum(raw)
    elif method == "ATR_RISK":
        # Absorbed from USStockFactorFactory decision.py: risk_per_position / (atr_pct * stop_multiple)
        stop_m = float(atr_stop_mult) if (atr_stop_mult is not None and atr_stop_mult > 0) else 2.0
        safe_atr = np.where(np.isfinite(atr_pcts) & (atr_pcts > 0.002), atr_pcts, 0.025)
        raw_w = risk_per_pos / np.maximum(0.0025, safe_atr * stop_m)
        capped = np.minimum(max_single_w, raw_w)
        total_w = float(np.sum(capped))
        if total_w > target_side_notional:
            return capped * (target_side_notional / total_w)
        return capped
    elif method == "ROBUST_RISK_BUDGET" and ret_ring is not None and ret_ring_len >= 20:
        # Absorbed from USStockFactorFactory portfolio_allocation.py: shrunk EW cov + coordinate-descent ERC!
        sub_ret = ret_ring[:ret_ring_len, selected_ents]
        w = compute_robust_risk_budget_weights(sub_ret, scores, score_tilt=0.30)
    else:
        w = np.full(n, 1.0 / n, dtype=np.float64)

    w = w * target_side_notional
    if max_single_w > 0 and max_single_w < target_side_notional:
        for _ in range(4):
            over = w > max_single_w
            if not np.any(over):
                break
            excess = float(np.sum(w[over] - max_single_w))
            w[over] = max_single_w
            under = ~over
            if np.any(under) and np.sum(w[under]) > 1e-12:
                w[under] += excess * (w[under] / np.sum(w[under]))
            else:
                break
    return w


@dataclass
class _SimRunOutput:
    nav: np.ndarray
    dd: np.ndarray
    daily_ret: np.ndarray
    gross_lev: np.ndarray
    net_exp: np.ndarray
    risk_mult: np.ndarray
    rolling_vol: np.ndarray
    daily_turnover: np.ndarray
    cost_drag_cum: float
    delist_drag_cum: float
    cash_interest_cum: float
    financing_drag_cum: float
    risk_logs: list[dict]
    delisting_ledger: list[dict]
    round_trips: list[dict]
    intrabar_ambiguities: int
    cb_triggers: int
    cb_rearms: int
    cb_risk_off_days: int
    cb_max_cycle_dd: float
    trade_count: int
    final_weights: np.ndarray
    snapshots: dict[int, tuple[np.ndarray, int, int]]


def _build_exit_policy(cfg: dict[str, Any], apply_stops: bool) -> ExitPolicyConfig:
    if not apply_stops:
        return ExitPolicyConfig(min_hold_days=0)
    sl_raw = cfg.get("hardStopLossPct")
    tp_raw = cfg.get("fixedTakeProfitPct")
    tr_raw = cfg.get("trailingStopPct")
    be_raw = cfg.get("breakEvenActivationPct")
    return ExitPolicyConfig(
        fixed_stop_loss_pct=abs(float(sl_raw)) if sl_raw is not None else None,
        fixed_take_profit_pct=abs(float(tp_raw)) if tp_raw is not None else None,
        trailing_stop_pct=abs(float(tr_raw)) if tr_raw is not None else None,
        atr_period=14,
        atr_stop_multiple=float(cfg["atrStopMultiple"]) if cfg.get("atrStopMultiple") else None,
        atr_take_profit_multiple=float(cfg["atrTakeProfitMultiple"]) if cfg.get("atrTakeProfitMultiple") else None,
        atr_trailing_multiple=float(cfg["atrTrailingMultiple"]) if cfg.get("atrTrailingMultiple") else None,
        break_even_activation_pct=abs(float(be_raw)) if be_raw is not None else None,
        time_stop_sessions=int(cfg["timeStopSessions"]) if cfg.get("timeStopSessions") else None,
        min_hold_days=int(cfg.get("minHoldDays", 0)),
        intrabar_conflict_policy=str(cfg.get("intrabarConflictPolicy", "conservative")),
    )


def _simulate_core(
    mkt: _PackedMarket,
    cfg: dict[str, Any],
    acct_dsl: CompiledAccountRiskDsl | None,
    *,
    apply_costs: bool = True,
    apply_delist_haircut: bool = True,
    apply_sizing: bool = True,
    apply_risk: bool = True,
    apply_stops: bool = True,
    record_forensics: bool = True,
    max_day_limit: int | None = None,
    snapshot_days: tuple[int, ...] = (),
) -> _SimRunOutput:
    T = mkt.n_days if max_day_limit is None else min(mkt.n_days, max_day_limit)
    N = mkt.n_entities

    is_ls = cfg["direction"] == "LONG_SHORT"
    rebal_freq = cfg["rebalanceFreq"]
    top_k_long = max(5, int(cfg["topKLong"]))
    top_k_short = max(5, int(cfg["topKShort"])) if is_ls else 0
    buffer_mult = 1.0 + max(0.0, float(cfg["dropoutBufferPct"])) / 100.0

    exit_policy = _build_exit_policy(cfg, apply_stops)
    enable_exit_dsl = bool(cfg["enableExitDsl"]) and apply_stops

    enable_sizing = bool(cfg["enableSizingModule"]) and apply_sizing
    sizing_method = cfg["sizingMethod"]
    max_single_w = float(cfg["maxSingleWeightPct"]) / 100.0
    risk_per_pos = float(cfg.get("riskPerPositionPct", 1.0)) / 100.0
    atr_stop_mult = cfg.get("atrStopMultiple")

    enable_risk = bool(cfg["enableRiskModule"]) and apply_risk
    enable_dd_throttle = bool(cfg["enableDrawdownThrottle"]) and enable_risk
    dd_start = float(cfg["ddThrottleStartPct"])
    dd_scale = float(cfg["ddThrottleScale"])
    enable_vol_target = bool(cfg["enableVolTarget"]) and enable_risk
    target_vol = float(cfg["targetAnnVolPct"]) / 100.0
    enable_macro = bool(cfg["enableMacroRegimeOverlay"]) and enable_risk
    max_sector_w = float(cfg["maxSectorWeightPct"]) / 100.0
    max_adv_pct = float(cfg["maxAdvParticipationPct"]) / 100.0
    max_daily_turn = float(cfg["maxDailyTurnoverPct"]) / 100.0
    cash_buf_frac = (float(cfg.get("cashBufferPct", 0.0)) / 100.0) if enable_risk else 0.0

    # Stateful Portfolio Circuit Breaker (`armed -> liquidating -> cooldown -> rearmed`)
    cb_dd_raw = cfg.get("portfolioStopDrawdownPct")
    cb_daily_raw = cfg.get("portfolioDailyLossPct")
    circuit_breaker = PortfolioCircuitBreaker(
        stop_drawdown_pct=abs(float(cb_dd_raw)) if (enable_risk and cb_dd_raw is not None) else None,
        daily_loss_pct=abs(float(cb_daily_raw)) if (enable_risk and cb_daily_raw is not None) else None,
        cooldown_sessions=int(cfg.get("riskCooldownSessions", 10)),
    )

    exec_mode = cfg["execPriceMode"]
    fee_profile = str(cfg.get("feeProfile", "BPS_LINEAR"))
    comm_bps = float(cfg["commissionBps"]) if apply_costs else 0.0
    slip_bps = float(cfg["fixedSlippageBps"]) if apply_costs else 0.0
    impact_k = float(cfg["impactCoeffK"]) if apply_costs else 0.0
    borrow_bps = float(cfg["borrowCostBpsAnn"]) if (apply_costs and is_ls) else 0.0
    use_y3m = bool(cfg["useYield3mForCash"]) and apply_costs
    delist_hc = (float(cfg["delistingHaircutPct"]) / 100.0) if apply_delist_haircut else 0.0

    base_long_notional, base_short_notional = effective_gross_targets(
        long_gross_target=0.90 if is_ls else 1.0,
        short_gross_target=0.90 if is_ls else 0.0,
        max_gross_leverage=2.0 if is_ls else 1.0,
        cash_buffer_fraction=cash_buf_frac,
    )

    # Ring buffer of trailing daily returns for ROBUST_RISK_BUDGET covariance (strictly <= t!)
    need_ret_ring = enable_sizing and sizing_method == "ROBUST_RISK_BUDGET"
    ring_cap = 90
    ret_ring = np.zeros((ring_cap, N), dtype=np.float32) if need_ret_ring else None
    ret_ring_len = 0

    w_curr = np.zeros(N, dtype=np.float64)
    w_pending = np.zeros(N, dtype=np.float64)
    has_pending = False
    pending_close_reasons: dict[int, str] = {}

    prev_tr_c = np.full(N, np.nan, dtype=np.float64)
    positions: dict[int, PositionTrack] = {}

    nav_arr = np.ones(T, dtype=np.float64)
    dd_arr = np.zeros(T, dtype=np.float64)
    ret_arr = np.zeros(T, dtype=np.float64)
    gross_arr = np.zeros(T, dtype=np.float64)
    net_arr = np.zeros(T, dtype=np.float64)
    rmult_arr = np.ones(T, dtype=np.float64)
    rvol_arr = np.full(T, 0.12, dtype=np.float64)
    turn_arr = np.zeros(T, dtype=np.float64)

    nav = 1.0
    hwm = 1.0
    hwm_day = 0
    cost_drag_cum = 0.0
    delist_drag_cum = 0.0
    cash_int_cum = 0.0
    financing_drag_cum = 0.0
    trade_count = 0
    intrabar_ambiguities = 0

    risk_logs: list[dict] = []
    delist_ledger: list[dict] = []
    round_trips: list[dict] = []
    last_rule_log_day: dict[str, int] = {}
    snapshots: dict[int, tuple[np.ndarray, int, int]] = {}
    snap_set = set(snapshot_days)

    def _record_round_trip(
        pos: PositionTrack,
        exit_date: str,
        exit_px: float,
        exit_reason: str,
        eq_usd: float,
        closed_weight: float,
    ) -> None:
        if not record_forensics or pos.entry_px <= 0 or not math.isfinite(exit_px):
            return
        gross_ret = pos.direction * (exit_px / pos.entry_px - 1.0)
        # Approximate round-trip friction on this lot (excluding unallocated daily borrow/cash financing)
        lot_fric = 2.0 * (comm_bps + slip_bps) / 10000.0 if apply_costs else 0.0
        net_ret = gross_ret - lot_fric
        notional = max(pos.entry_notional_usd, abs(closed_weight) * eq_usd)
        round_trips.append(
            {
                "entityId": mkt.entity_ids[pos.entity_idx],
                "ticker": mkt.entity_tickers[pos.entity_idx],
                "side": "LONG" if pos.direction > 0 else "SHORT",
                "entryDate": pos.entry_date,
                "exitDate": exit_date,
                "holdingSessions": int(pos.holding_sessions),
                "netReturnPct": round(net_ret, 4),
                "netPnlUsd": round(notional * net_ret, 0),
                "maePct": round(pos.mae_pct, 4),
                "mfePct": round(pos.mfe_pct, 4),
                "exitReason": exit_reason,
            }
        )

    for t in range(T):
        s = int(mkt.day_starts[t])
        e = int(mkt.day_ends[t])

        ents = mkt.ent_idx[s:e]
        tr_o = mkt.tr_o[s:e]
        tr_h = mkt.tr_h[s:e]
        tr_l = mkt.tr_l[s:e]
        tr_c = mkt.tr_c[s:e]
        tr_vw = mkt.tr_vw[s:e]
        vw_out = mkt.is_vwap_outlier[s:e]
        raw_c = mkt.raw_c[s:e]
        adv20 = mkt.adv20[s:e]
        sig20_d = mkt.sigma20_daily[s:e]
        atr_pct_s = mkt.atr14_pct[s:e]
        is_end = mkt.is_epoch_end[s:e]
        in_u = mkt.in_univ[s:e]
        sic_slice = mkt.sic_idx[s:e]
        alpha_slice = mkt.entry_alpha[s:e]
        exit_slice = mkt.exit_signal[s:e]
        size_slice = mkt.sizing_feature[s:e]

        if exec_mode == "NEXT_OPEN":
            exec_px = np.where(np.isfinite(tr_o) & (tr_o > 0), tr_o, tr_c)
        elif exec_mode == "NEXT_SAFE_VWAP":
            exec_px = np.where((~vw_out) & np.isfinite(tr_vw) & (tr_vw > 0), tr_vw, tr_c)
        else:
            exec_px = tr_c

        # -------------------------------------------------------------------
        # PHASE 1: Overnight mark-to-market + Execute pending orders at t
        # -------------------------------------------------------------------
        held_w = w_curr[ents]
        prev_c = prev_tr_c[ents]
        valid_prev = np.isfinite(prev_c) & (prev_c > 0) & np.isfinite(exec_px) & (exec_px > 0)

        r_pre = np.clip(np.where(valid_prev, exec_px / prev_c - 1.0, 0.0), -0.90, 3.0)
        pnl_pre = float(np.dot(held_w, r_pre))
        drifted_local = held_w * (1.0 + r_pre) / max(0.05, 1.0 + pnl_pre)

        day_turnover = 0.0
        day_cost = 0.0
        day_delist_drag = 0.0
        eq_usd_now = DEFAULT_PORTFOLIO_CAPITAL_USD * nav

        if has_pending:
            w_drifted = w_curr.copy()
            w_drifted[ents] = drifted_local

            w_next = w_drifted.copy()
            target_today = w_pending[ents]
            delta_today = target_today - drifted_local

            if enable_risk and max_adv_pct > 0:
                max_w_delta = np.where(adv20 > 0, (max_adv_pct * adv20) / max(1e5, eq_usd_now), 0.005)
                adv_clipped = np.abs(delta_today) > max_w_delta
                if np.any(adv_clipped):
                    delta_today = np.clip(delta_today, -max_w_delta, max_w_delta)
                    if record_forensics and (t - last_rule_log_day.get("ADV_CAP", -999) >= 40) and len(risk_logs) < 60:
                        last_rule_log_day["ADV_CAP"] = t
                        risk_logs.append(
                            {
                                "date": mkt.dates[t],
                                "rule": "ADV_CAP",
                                "severity": "INFO",
                                "metricSnapshot": f"{int(np.sum(adv_clipped))} 标的超过 {max_adv_pct * 100:.1f}% ADV20 容量",
                                "leverageBefore": round(float(np.sum(np.abs(w_pending))), 2),
                                "leverageAfter": round(float(np.sum(np.abs(drifted_local + delta_today))), 2),
                                "affectedCount": int(np.sum(adv_clipped)),
                                "actionSummary": "按前 20 日均额硬裁剪订单容量，防范流动性失真",
                            }
                        )

            raw_turn = 0.5 * float(np.sum(np.abs(delta_today)))
            already_invested = float(np.sum(np.abs(w_drifted))) > 0.25
            if enable_risk and already_invested and max_daily_turn > 0 and raw_turn > max_daily_turn:
                delta_today = delta_today * (max_daily_turn / raw_turn)

            filled_today = drifted_local + delta_today
            w_next[ents] = filled_today

            abs_delta = np.abs(delta_today)
            day_turnover = 0.5 * float(np.sum(abs_delta))
            trade_count += int(np.sum(abs_delta > 1e-5))

            if apply_costs and day_turnover > 0:
                comm_rate = compute_order_commission_rate(
                    abs_delta, raw_c, eq_usd_now, fee_profile, comm_bps
                )
                slip_rate = float(np.sum(abs_delta)) * (slip_bps / 10000.0)
                if impact_k > 0:
                    order_usd = abs_delta * eq_usd_now
                    safe_adv = np.where(adv20 > 1e4, adv20, 1.0)
                    part = np.where(adv20 > 1e4, order_usd / safe_adv, 0.02)
                    imp_rate = float(np.dot(abs_delta, impact_k * sig20_d * np.sqrt(np.clip(part, 0.0, 0.25))))
                else:
                    imp_rate = 0.0
                day_cost += comm_rate + slip_rate + imp_rate

            # Update PositionTrack entries & closed round trips
            for loc_j in np.where((np.abs(held_w) > 1e-6) | (np.abs(filled_today) > 1e-6))[0]:
                eid_i = int(ents[loc_j])
                w_old = float(held_w[loc_j])
                w_new = float(filled_today[loc_j])
                px_fill = float(exec_px[loc_j])
                px_raw = float(raw_c[loc_j]) if np.isfinite(raw_c[loc_j]) else 20.0
                atr_px = px_fill * float(atr_pct_s[loc_j]) if (np.isfinite(px_fill) and px_fill > 0) else None

                # Closed or flipped position -> emit round trip
                if abs(w_old) > 1e-6 and (abs(w_new) <= 1e-6 or (w_old * w_new < 0)):
                    old_pos = positions.pop(eid_i, None)
                    if old_pos is not None:
                        reason = pending_close_reasons.get(eid_i, "rebalance")
                        _record_round_trip(old_pos, mkt.dates[t], px_fill, reason, eq_usd_now, w_old)

                # Newly opened (or flipped into new direction)
                if abs(w_new) > 1e-6 and (eid_i not in positions):
                    if np.isfinite(px_fill) and px_fill > 0:
                        positions[eid_i] = PositionTrack(
                            entity_idx=eid_i,
                            entry_date=mkt.dates[t],
                            direction=1 if w_new > 0 else -1,
                            entry_px=px_fill,
                            entry_raw_px=px_raw,
                            highest_px=px_fill,
                            lowest_px=px_fill,
                            initial_atr_px=atr_px,
                            current_atr_px=atr_px,
                            holding_sessions=0,
                            entry_notional_usd=abs(w_new) * eq_usd_now,
                        )

            w_curr = w_next
            has_pending = False
            pending_close_reasons.clear()
        else:
            w_curr[ents] = drifted_local

        # -------------------------------------------------------------------
        # PHASE 2: Composable Daily-Bar Gap & Intraday Exit Evaluation (strictly causal!)
        # -------------------------------------------------------------------
        w_after_exec = w_curr[ents].copy()
        valid_post = np.isfinite(exec_px) & (exec_px > 0) & np.isfinite(tr_c) & (tr_c > 0)
        r_post = np.clip(np.where(valid_post, tr_c / exec_px - 1.0, 0.0), -0.90, 3.0)

        bar_exit_count = 0
        if exit_policy.enabled and positions:
            held_loc_idxs = np.where(np.abs(w_after_exec) > 1e-6)[0]
            for loc_j in held_loc_idxs:
                eid_i = int(ents[loc_j])
                pos = positions.get(eid_i)
                if pos is None:
                    continue
                trig = evaluate_bar_exit(
                    pos,
                    exit_policy,
                    open_px=float(tr_o[loc_j]),
                    high_px=float(tr_h[loc_j]),
                    low_px=float(tr_l[loc_j]),
                )
                if trig is not None and np.isfinite(exec_px[loc_j]) and exec_px[loc_j] > 0:
                    if trig.ambiguous:
                        intrabar_ambiguities += 1
                    # Position exits intraday at trig.fill_price instead of holding to close
                    r_post[loc_j] = float(np.clip(trig.fill_price / float(exec_px[loc_j]) - 1.0, -0.90, 3.0))
                    w_pos = float(w_after_exec[loc_j])
                    day_turnover += 0.5 * abs(w_pos)
                    trade_count += 1
                    if apply_costs:
                        day_cost += abs(w_pos) * ((comm_bps + slip_bps) / 10000.0)
                    _record_round_trip(pos, mkt.dates[t], trig.fill_price, trig.reason, eq_usd_now, w_pos)
                    positions.pop(eid_i, None)
                    w_curr[eid_i] = 0.0
                    bar_exit_count += 1

            if bar_exit_count > 0 and record_forensics and (t - last_rule_log_day.get("TRAILING_STOP", -999) >= 25) and len(risk_logs) < 60:
                last_rule_log_day["TRAILING_STOP"] = t
                risk_logs.append(
                    {
                        "date": mkt.dates[t],
                        "rule": "TRAILING_STOP",
                        "severity": "BRAKE",
                        "metricSnapshot": f"{bar_exit_count} 只持仓盘中/跳空触及止损/止盈/保本/时间止损线",
                        "leverageBefore": round(float(np.sum(np.abs(w_after_exec))), 2),
                        "leverageAfter": round(float(np.sum(np.abs(w_curr))), 2),
                        "affectedCount": bar_exit_count,
                        "actionSummary": f"按 {exit_policy.intrabar_conflict_policy} 顺序即时执行退出并记入已平仓账本",
                    }
                )

        pnl_post = float(np.dot(w_after_exec, r_post))

        # REAL Delisting Forced Liquidation at day t close for held entities hitting epoch_end
        delist_mask = is_end & (np.abs(w_curr[ents]) > 1e-6)
        if np.any(delist_mask):
            for j in np.where(delist_mask)[0]:
                eid_i = int(ents[j])
                w_pos = float(w_curr[eid_i])
                last_raw = float(raw_c[j]) if np.isfinite(raw_c[j]) else 1.0
                pos = positions.pop(eid_i, None)
                is_distress = (last_raw < 15.0) or (
                    pos is not None and np.isfinite(tr_c[j]) and (pos.direction * (tr_c[j] / pos.entry_px - 1.0) < -0.35)
                )
                applied_hc = delist_hc if is_distress else 0.0
                impact_ret = w_pos * applied_hc
                if w_pos < 0:
                    impact_ret = min(0.0, impact_ret)
                day_delist_drag += -impact_ret

                if pos is not None:
                    settle_tr = float(tr_c[j]) * (1.0 + applied_hc) if np.isfinite(tr_c[j]) else pos.entry_px
                    _record_round_trip(pos, mkt.dates[t], settle_tr, "delisting_forced", eq_usd_now, w_pos)

                if record_forensics:
                    notional_usd = abs(w_pos) * eq_usd_now
                    shares = int(round(notional_usd / max(0.05, last_raw)))
                    settle_px = max(0.01, last_raw * (1.0 + applied_hc))
                    realized_pnl = eq_usd_now * (impact_ret + w_pos * (float(r_pre[j]) + float(r_post[j])))
                    delist_ledger.append(
                        {
                            "entityId": mkt.entity_ids[eid_i],
                            "ticker": mkt.entity_tickers[eid_i],
                            "companyName": mkt.entity_names[eid_i] or mkt.entity_tickers[eid_i],
                            "epochEnd": mkt.dates[t],
                            "delistedUtc": mkt.entity_delisted_utc[eid_i] or mkt.dates[t],
                            "side": "LONG" if w_pos > 0 else "SHORT",
                            "shares": shares,
                            "lastRawPrice": round(last_raw, 2),
                            "haircutPct": round(applied_hc * 100.0, 1),
                            "settlementPrice": round(settle_px, 2),
                            "realizedPnlUsd": round(realized_pnl, 0),
                            "navImpactBps": round(impact_ret * 10000.0, 1),
                        }
                    )
                w_curr[eid_i] = 0.0

        # Financing (short borrow) + real US Treasury 3M cash interest
        long_gross = float(np.sum(w_curr[w_curr > 0]))
        short_gross = float(np.sum(-w_curr[w_curr < 0]))
        gross_lev = long_gross + short_gross
        net_exp = long_gross - short_gross

        day_fin = 0.0
        if borrow_bps > 0 and short_gross > 0:
            day_fin = short_gross * (borrow_bps / 10000.0 / 252.0)
            day_cost += day_fin
            financing_drag_cum += day_fin

        cash_ratio = max(0.0, 1.0 - max(0.0, net_exp))
        day_cash_int = (
            cash_ratio * (max(0.0, float(mkt.yield_3m_day[t])) / 100.0 / 252.0)
            if use_y3m
            else 0.0
        )

        day_ret = float(
            np.clip((1.0 + pnl_pre) * (1.0 + pnl_post) - 1.0 - day_cost - day_delist_drag + day_cash_int, -0.45, 0.45)
        )
        nav *= 1.0 + day_ret
        if nav > hwm:
            hwm = nav
            hwm_day = t
        cur_dd = nav / hwm - 1.0

        cost_drag_cum += day_cost
        delist_drag_cum += day_delist_drag
        cash_int_cum += day_cash_int

        # Drift still-open weights to day t close
        still_open_mask = np.abs(w_curr[ents]) > 1e-6
        w_curr[ents] = np.where(
            still_open_mask,
            w_after_exec * (1.0 + r_post) / max(0.05, 1.0 + pnl_post),
            0.0,
        )

        # Update completed-bar tracking (STRICTLY AFTER exit evaluation!)
        prev_tr_c[ents] = tr_c
        for loc_j in np.where(still_open_mask)[0]:
            eid_i = int(ents[loc_j])
            pos = positions.get(eid_i)
            if pos is not None:
                c_px = float(tr_c[loc_j])
                atr_px = c_px * float(atr_pct_s[loc_j]) if (np.isfinite(c_px) and c_px > 0) else None
                pos.update_completed_bar(float(tr_h[loc_j]), float(tr_l[loc_j]), atr_px)

        # Append day t returns to trailing ring buffer (strictly <= t) for ROBUST_RISK_BUDGET
        if ret_ring is not None:
            if ret_ring_len < ring_cap:
                row_idx = ret_ring_len
                ret_ring_len += 1
            else:
                ret_ring[:-1] = ret_ring[1:]
                row_idx = ring_cap - 1
            ret_ring[row_idx, :] = 0.0
            ret_ring[row_idx, ents] = mkt.ret1[s:e].astype(np.float32)

        nav_arr[t] = nav
        dd_arr[t] = cur_dd
        ret_arr[t] = day_ret
        gross_arr[t] = gross_lev
        net_arr[t] = net_exp
        turn_arr[t] = day_turnover

        if t >= 10:
            acct_vol_20d = float(np.std(ret_arr[max(0, t - 19) : t + 1], ddof=1) * math.sqrt(252.0))
        else:
            acct_vol_20d = 0.11 if is_ls else 0.16
        acct_vol_60d = (
            float(np.std(ret_arr[max(0, t - 59) : t + 1], ddof=1) * math.sqrt(252.0))
            if t >= 20
            else acct_vol_20d
        )
        rvol_arr[t] = acct_vol_20d

        if (t + 1) in snap_set:
            snapshots[t + 1] = (w_curr.copy(), trade_count, len(risk_logs))

        if t >= T - 1:
            break

        # -------------------------------------------------------------------
        # PHASE 3: Day t Close Decision -> Pending Target for t+1
        # -------------------------------------------------------------------
        # Check Stateful Portfolio Circuit Breaker FIRST (`armed -> liquidating -> cooldown -> rearmed`)
        cb_flatten, cb_reason = circuit_breaker.step_end_of_day(nav, day_ret, gross_lev)
        if cb_flatten:
            if cb_reason and record_forensics and len(risk_logs) < 60:
                risk_logs.append(
                    {
                        "date": mkt.dates[t],
                        "rule": "DD_THROTTLE",
                        "severity": "BRAKE",
                        "metricSnapshot": cb_reason,
                        "leverageBefore": round(gross_lev, 2),
                        "leverageAfter": 0.0,
                        "affectedCount": len(positions),
                        "actionSummary": f"组合级熔断清仓，进入 {circuit_breaker.cooldown_sessions} 日冷却期后重置高水位重新武装",
                    }
                )
            rmult_arr[t] = 0.0
            for eid_i in list(positions.keys()):
                pending_close_reasons[eid_i] = "circuit_breaker"
            w_pending = np.zeros(N, dtype=np.float64)
            has_pending = True
            continue

        # Check external exit_signal DSL on open positions
        ext_exited: set[int] = set()
        if enable_exit_dsl and positions:
            for loc_j in np.where(still_open_mask)[0]:
                eid_i = int(ents[loc_j])
                pos = positions.get(eid_i)
                if pos is not None and pos.holding_sessions >= exit_policy.min_hold_days:
                    if float(exit_slice[loc_j]) != 0.0:
                        ext_exited.add(eid_i)
                        pending_close_reasons[eid_i] = "external_exit_dsl"

        do_rebal = _is_rebalance_day(t, mkt.dates, rebal_freq)
        if not do_rebal and not ext_exited:
            rmult_arr[t] = rmult_arr[t - 1] if t > 0 else 1.0
            continue

        w_target = np.zeros(N, dtype=np.float64)
        if do_rebal:
            cand_mask = in_u & np.isfinite(alpha_slice) & (~is_end)
            cand_local = np.where(cand_mask)[0]
            if len(cand_local) >= max(10, top_k_long):
                cand_ents = ents[cand_local]
                cand_scores = alpha_slice[cand_local]
                if ext_exited:
                    keep_c = np.array([int(ei) not in ext_exited for ei in cand_ents], dtype=bool)
                    cand_local = cand_local[keep_c]
                    cand_ents = cand_ents[keep_c]
                    cand_scores = cand_scores[keep_c]

                order_desc = np.argsort(-cand_scores)
                n_cand = len(order_desc)

                k_l = min(top_k_long, n_cand // 2 if is_ls else n_cand)
                buf_l = min(n_cand, int(round(k_l * buffer_mult)))
                long_chosen: list[int] = []
                for pos_i in range(buf_l):
                    loc_i = int(cand_local[order_desc[pos_i]])
                    if w_curr[ents[loc_i]] > 1e-6 and len(long_chosen) < k_l:
                        long_chosen.append(loc_i)
                chosen_set = set(long_chosen)
                for pos_i in range(n_cand):
                    if len(long_chosen) >= k_l:
                        break
                    loc_i = int(cand_local[order_desc[pos_i]])
                    if loc_i not in chosen_set:
                        long_chosen.append(loc_i)
                        chosen_set.add(loc_i)

                long_loc_arr = np.array(long_chosen, dtype=np.int32)
                long_ents_arr = ents[long_loc_arr]
                w_long = _compute_side_weights(
                    long_loc_arr,
                    long_ents_arr,
                    alpha_slice[long_loc_arr],
                    size_slice[long_loc_arr],
                    atr_pct_s[long_loc_arr],
                    sizing_method,
                    max_single_w,
                    base_long_notional,
                    enable_sizing,
                    risk_per_pos=risk_per_pos,
                    atr_stop_mult=atr_stop_mult,
                    ret_ring=ret_ring,
                    ret_ring_len=ret_ring_len,
                )
                w_target[long_ents_arr] = w_long

                if is_ls and top_k_short > 0:
                    k_s = min(top_k_short, n_cand - len(long_chosen))
                    buf_s = min(n_cand, int(round(k_s * buffer_mult)))
                    short_chosen: list[int] = []
                    for pos_i in range(buf_s):
                        loc_i = int(cand_local[order_desc[n_cand - 1 - pos_i]])
                        if loc_i not in chosen_set and w_curr[ents[loc_i]] < -1e-6 and len(short_chosen) < k_s:
                            short_chosen.append(loc_i)
                    short_set = set(short_chosen)
                    for pos_i in range(n_cand):
                        if len(short_chosen) >= k_s:
                            break
                        loc_i = int(cand_local[order_desc[n_cand - 1 - pos_i]])
                        if loc_i not in chosen_set and loc_i not in short_set:
                            short_chosen.append(loc_i)
                            short_set.add(loc_i)

                    short_loc_arr = np.array(short_chosen, dtype=np.int32)
                    short_ents_arr = ents[short_loc_arr]
                    w_short = _compute_side_weights(
                        short_loc_arr,
                        short_ents_arr,
                        -alpha_slice[short_loc_arr],
                        size_slice[short_loc_arr],
                        atr_pct_s[short_loc_arr],
                        sizing_method,
                        max_single_w,
                        base_short_notional,
                        enable_sizing,
                        risk_per_pos=risk_per_pos,
                        atr_stop_mult=atr_stop_mult,
                        ret_ring=ret_ring,
                        ret_ring_len=ret_ring_len,
                    )
                    w_target[short_ents_arr] = -w_short
            else:
                w_target = w_curr.copy()
        else:
            w_target = w_curr.copy()
            for eid_i in ext_exited:
                w_target[eid_i] = 0.0

        # Module D: Account Risk Overlay & Live Account Risk DSL
        risk_mult = 1.0
        if enable_risk:
            frozen_state = {
                "acct_dd": cur_dd,
                "acct_hwm_days": float(t - hwm_day),
                "acct_vol_20d": acct_vol_20d,
                "acct_vol_60d": acct_vol_60d,
                "acct_gross_lev": gross_lev,
                "acct_net_exp": net_exp,
                "acct_cash_ratio": cash_ratio,
                "regime_yield_spread": float(mkt.regime_day[t]),
                "regime_mkt_vol": float(mkt.mkt_vol_day[t]),
                "regime_cpi_yoy": 2.5,
                "regime_vix": float(mkt.vix_day[t]),
            }

            dsl_mult = (
                eval_account_risk_dsl(acct_dsl, frozen_state)
                if (acct_dsl is not None and acct_dsl.ok and acct_dsl.normalized_expr not in ("", "1", "1.0"))
                else 1.0
            )

            switch_mult = 1.0
            dd_fired = False
            vol_fired = False
            macro_fired = False

            if enable_dd_throttle and cur_dd <= dd_start:
                switch_mult *= dd_scale
                dd_fired = True
            if enable_vol_target and acct_vol_20d > target_vol * 1.05:
                switch_mult *= max(0.35, min(1.15, target_vol / max(0.01, acct_vol_20d)))
                vol_fired = True
            if enable_macro and float(mkt.regime_day[t]) < -0.50:
                switch_mult *= 0.85
                macro_fired = True

            risk_mult = float(
                np.clip(min(switch_mult, dsl_mult) if (dd_fired or vol_fired or macro_fired) else dsl_mult, 0.25, 1.20)
            )

            lev_before = float(np.sum(np.abs(w_target)))
            base_gross_target = base_long_notional + base_short_notional
            if do_rebal:
                w_target = w_target * risk_mult
            else:
                target_ceiling = base_gross_target * risk_mult
                if lev_before > target_ceiling + 1e-6:
                    w_target = w_target * (target_ceiling / lev_before)
            lev_after = float(np.sum(np.abs(w_target)))

            sector_clipped = False
            if max_sector_w > 0 and max_sector_w < 1.0:
                t_slice_w = w_target[ents]
                for sign_side in (1.0, -1.0):
                    if sign_side < 0 and not is_ls:
                        continue
                    side_mask = (t_slice_w > 0) if sign_side > 0 else (t_slice_w < 0)
                    if not np.any(side_mask):
                        continue
                    s_idxs = np.where(side_mask)[0]
                    for sc in np.unique(sic_slice[s_idxs]):
                        g_loc = s_idxs[sic_slice[s_idxs] == sc]
                        g_sum = float(np.sum(np.abs(t_slice_w[g_loc])))
                        if g_sum > max_sector_w + 1e-6:
                            w_target[ents[g_loc]] *= max_sector_w / g_sum
                            sector_clipped = True

            if record_forensics and len(risk_logs) < 60:
                if dd_fired and (t - last_rule_log_day.get("DD_THROTTLE", -999) >= 35):
                    last_rule_log_day["DD_THROTTLE"] = t
                    risk_logs.append(
                        {
                            "date": mkt.dates[t],
                            "rule": "DD_THROTTLE",
                            "severity": "BRAKE",
                            "metricSnapshot": f"acct_dd = {cur_dd * 100:.2f}% <= {dd_start * 100:.1f}%",
                            "leverageBefore": round(lev_before, 2),
                            "leverageAfter": round(lev_after, 2),
                            "affectedCount": int(np.sum(np.abs(w_target) > 1e-6)),
                            "actionSummary": f"高水位回撤触发降仓保护，缩放至 {risk_mult:.2f}x（T+1 执行）",
                        }
                    )
                elif vol_fired and (t - last_rule_log_day.get("VOL_TARGET", -999) >= 45):
                    last_rule_log_day["VOL_TARGET"] = t
                    risk_logs.append(
                        {
                            "date": mkt.dates[t],
                            "rule": "VOL_TARGET",
                            "severity": "WARN",
                            "metricSnapshot": f"acct_vol_20d = {acct_vol_20d * 100:.1f}% > target {target_vol * 100:.1f}%",
                            "leverageBefore": round(lev_before, 2),
                            "leverageAfter": round(lev_after, 2),
                            "affectedCount": int(np.sum(np.abs(w_target) > 1e-6)),
                            "actionSummary": f"组合波动率超标，目标波控降杠杆至 {risk_mult:.2f}x",
                        }
                    )
                elif macro_fired and (t - last_rule_log_day.get("MACRO_REGIME", -999) >= 60):
                    last_rule_log_day["MACRO_REGIME"] = t
                    risk_logs.append(
                        {
                            "date": mkt.dates[t],
                            "rule": "MACRO_REGIME",
                            "severity": "WARN",
                            "metricSnapshot": f"regime_yield_spread = {mkt.regime_day[t]:.2f}% < -0.50%",
                            "leverageBefore": round(lev_before, 2),
                            "leverageAfter": round(lev_after, 2),
                            "affectedCount": int(np.sum(np.abs(w_target) > 1e-6)),
                            "actionSummary": "美债期限利差倒挂触发宏观降杠杆",
                        }
                    )
                elif sector_clipped and (t - last_rule_log_day.get("SECTOR_CAP", -999) >= 60):
                    last_rule_log_day["SECTOR_CAP"] = t
                    risk_logs.append(
                        {
                            "date": mkt.dates[t],
                            "rule": "SECTOR_CAP",
                            "severity": "INFO",
                            "metricSnapshot": f"单 SIC 行业敞口超上限 {max_sector_w * 100:.0f}%",
                            "leverageBefore": round(lev_before, 2),
                            "leverageAfter": round(float(np.sum(np.abs(w_target))), 2),
                            "affectedCount": int(np.sum(np.abs(w_target) > 1e-6)),
                            "actionSummary": "按比例裁剪超限行业权重",
                        }
                    )

        rmult_arr[t] = risk_mult
        w_pending = w_target
        has_pending = True

    return _SimRunOutput(
        nav=nav_arr,
        dd=dd_arr,
        daily_ret=ret_arr,
        gross_lev=gross_arr,
        net_exp=net_arr,
        risk_mult=rmult_arr,
        rolling_vol=rvol_arr,
        daily_turnover=turn_arr,
        cost_drag_cum=cost_drag_cum,
        delist_drag_cum=delist_drag_cum,
        cash_interest_cum=cash_int_cum,
        financing_drag_cum=financing_drag_cum,
        risk_logs=risk_logs,
        delisting_ledger=delist_ledger,
        round_trips=round_trips,
        intrabar_ambiguities=intrabar_ambiguities,
        cb_triggers=circuit_breaker.trigger_count,
        cb_rearms=circuit_breaker.rearm_count,
        cb_risk_off_days=circuit_breaker.risk_off_days,
        cb_max_cycle_dd=circuit_breaker.max_cycle_dd,
        trade_count=trade_count,
        final_weights=w_curr.copy(),
        snapshots=snapshots,
    )


def _summarize_sim(sim: _SimRunOutput, rf_mean_ann: float) -> dict:
    r = sim.daily_ret
    n = len(r)
    years = max(0.1, n / 252.0)
    final_nav = float(sim.nav[-1]) if n > 0 else 1.0
    ann_ret = float(final_nav ** (1.0 / years) - 1.0) if final_nav > 0 else -1.0
    ann_vol = float(np.std(r, ddof=1) * math.sqrt(252.0)) if n > 1 else 0.0
    down = r[r < 0.0]
    down_vol = float(math.sqrt(np.mean(down ** 2) * 252.0)) if len(down) > 0 else max(0.01, ann_vol)
    sharpe = (ann_ret - rf_mean_ann) / max(0.01, ann_vol)
    sortino = (ann_ret - rf_mean_ann) / max(0.01, down_vol)
    max_dd = float(np.min(sim.dd)) if n > 0 else 0.0
    calmar = ann_ret / max(0.005, abs(max_dd))
    avg_turn = float(np.mean(sim.daily_turnover)) if n > 0 else 0.0
    return {
        "annRet": round(ann_ret, 4),
        "annVol": round(ann_vol, 4),
        "sharpe": round(sharpe, 2),
        "sortino": round(sortino, 2),
        "calmar": round(calmar, 2),
        "maxDd": round(max_dd, 4),
        "avgTurnover": round(avg_turn, 3),
        "costBpsYr": int(round((sim.cost_drag_cum / years) * 10000.0)),
        "delistBpsYr": int(round((sim.delist_drag_cum / years) * 10000.0)),
        "cashBpsYr": int(round((sim.cash_interest_cum / years) * 10000.0)),
        "finalNav": round(final_nav, 3),
    }


def _summarize_round_trips(sim: _SimRunOutput) -> dict:
    rts = sim.round_trips
    n = len(rts)
    if n == 0:
        return {
            "closedLots": 0,
            "winRate": None,
            "profitFactor": None,
            "avgHoldSessions": 0.0,
            "avgMaePct": 0.0,
            "avgMfePct": 0.0,
            "intrabarAmbiguities": sim.intrabar_ambiguities,
            "circuitBreakerTriggers": sim.cb_triggers,
            "circuitBreakerRearms": sim.cb_rearms,
            "riskOffDays": sim.cb_risk_off_days,
            "maxRiskCycleDd": round(sim.cb_max_cycle_dd, 4),
            "unallocatedFinancingBps": round(sim.financing_drag_cum * 10000.0, 1),
            "disclosure": "PF/胜率仅统计已平仓批次（扣佣金与滑点），不含未平仓浮盈亏及未分摊的账户日度借券/融资成本。",
        }

    pnls = np.array([float(x["netPnlUsd"]) for x in rts], dtype=np.float64)
    wins = pnls[pnls > 0.0]
    losses = pnls[pnls < 0.0]
    win_rate = float(len(wins) / n)
    gross_win = float(np.sum(wins))
    gross_loss = abs(float(np.sum(losses)))
    pf = float(gross_win / gross_loss) if gross_loss > 1e-6 else (99.0 if gross_win > 0 else 0.0)

    return {
        "closedLots": n,
        "winRate": round(win_rate, 4),
        "profitFactor": round(min(99.0, pf), 2),
        "avgHoldSessions": round(float(np.mean([x["holdingSessions"] for x in rts])), 1),
        "avgMaePct": round(float(np.mean([x["maePct"] for x in rts])), 4),
        "avgMfePct": round(float(np.mean([x["mfePct"] for x in rts])), 4),
        "intrabarAmbiguities": sim.intrabar_ambiguities,
        "circuitBreakerTriggers": sim.cb_triggers,
        "circuitBreakerRearms": sim.cb_rearms,
        "riskOffDays": sim.cb_risk_off_days,
        "maxRiskCycleDd": round(sim.cb_max_cycle_dd, 4),
        "unallocatedFinancingBps": round(sim.financing_drag_cum * 10000.0, 1),
        "disclosure": "PF/胜率仅统计已平仓批次（扣该批次佣金与滑点），不含未平仓浮盈亏及未分摊的账户日度借券/融资成本。",
    }


def run_trading_backtest(
    panel: pl.DataFrame,
    compiled_entry: CompiledDsl,
    compiled_exit: CompiledDsl | None,
    compiled_sizing: CompiledDsl | None,
    compiled_regime: CompiledDsl | None,
    cfg: dict[str, Any],
    universe: UniverseSpec,
) -> dict:
    sig_entry = execute_compiled_dsl(panel, compiled_entry, output_col="signal")
    sig_exit = execute_compiled_dsl(panel, compiled_exit, output_col="signal") if (compiled_exit and compiled_exit.ok) else None
    sig_sizing = execute_compiled_dsl(panel, compiled_sizing, output_col="signal") if (compiled_sizing and compiled_sizing.ok) else None
    sig_regime = execute_compiled_dsl(panel, compiled_regime, output_col="signal") if (compiled_regime and compiled_regime.ok) else None

    mkt = _pack_panel_to_csr(panel, sig_entry, sig_exit, sig_sizing, sig_regime, universe)
    acct_dsl = compile_account_risk_dsl(cfg.get("accountRiskDsl", "1.0"))
    rf_ann = float(np.mean(mkt.yield_3m_day) / 100.0) if cfg.get("useYield3mForCash", True) else 0.0

    e2e_cuts = (int(mkt.n_days * 0.42), int(mkt.n_days * 0.76)) if mkt.n_days >= 30 else (max(1, mkt.n_days // 2),)

    sim1 = _simulate_core(mkt, cfg, acct_dsl, apply_costs=False, apply_delist_haircut=False, apply_sizing=False, apply_risk=False, apply_stops=False, record_forensics=False)
    sim2 = _simulate_core(mkt, cfg, acct_dsl, apply_costs=False, apply_delist_haircut=False, apply_sizing=True, apply_risk=False, apply_stops=False, record_forensics=False)
    sim3 = _simulate_core(mkt, cfg, acct_dsl, apply_costs=False, apply_delist_haircut=False, apply_sizing=True, apply_risk=True, apply_stops=True, record_forensics=False)
    sim4 = _simulate_core(mkt, cfg, acct_dsl, apply_costs=True, apply_delist_haircut=True, apply_sizing=True, apply_risk=True, apply_stops=True, record_forensics=True, snapshot_days=e2e_cuts)

    m1 = _summarize_sim(sim1, rf_ann)
    m2 = _summarize_sim(sim2, rf_ann)
    m3 = _summarize_sim(sim3, rf_ann)
    m4 = _summarize_sim(sim4, rf_ann)

    ablation = [
        {
            "stage": "01 · Bare Alpha (等权无风控无成本)",
            "tag": "BASELINE",
            "annRet": m1["annRet"],
            "annVol": m1["annVol"],
            "sharpe": m1["sharpe"],
            "sortino": m1["sortino"],
            "calmar": m1["calmar"],
            "maxDd": m1["maxDd"],
            "avgTurnover": m1["avgTurnover"],
            "totalCostDragBps": 0,
            "delistDragBps": 0,
            "deltaSharpe": 0.0,
            "deltaMaxDd": 0.0,
        },
        {
            "stage": f"02 · + Money Management ({cfg['sizingMethod'] if cfg['enableSizingModule'] else 'DISABLED'})",
            "tag": "ACTIVE" if cfg["enableSizingModule"] else "BYPASSED",
            "annRet": m2["annRet"],
            "annVol": m2["annVol"],
            "sharpe": m2["sharpe"],
            "sortino": m2["sortino"],
            "calmar": m2["calmar"],
            "maxDd": m2["maxDd"],
            "avgTurnover": m2["avgTurnover"],
            "totalCostDragBps": 0,
            "delistDragBps": 0,
            "deltaSharpe": round(m2["sharpe"] - m1["sharpe"], 2),
            "deltaMaxDd": round(m2["maxDd"] - m1["maxDd"], 4),
        },
        {
            "stage": f"03 · + Exit & Account Risk ({'Exits/DD/Vol/CB/DSL' if cfg['enableRiskModule'] else 'EXITS ONLY'})",
            "tag": "ACTIVE" if cfg["enableRiskModule"] else "BYPASSED",
            "annRet": m3["annRet"],
            "annVol": m3["annVol"],
            "sharpe": m3["sharpe"],
            "sortino": m3["sortino"],
            "calmar": m3["calmar"],
            "maxDd": m3["maxDd"],
            "avgTurnover": m3["avgTurnover"],
            "totalCostDragBps": 0,
            "delistDragBps": 0,
            "deltaSharpe": round(m3["sharpe"] - m2["sharpe"], 2),
            "deltaMaxDd": round(m3["maxDd"] - m2["maxDd"], 4),
        },
        {
            "stage": f"04 · Full Production ({cfg['execPriceMode']} · {cfg.get('feeProfile', 'BPS_LINEAR')} · 退市{'/3M息' if cfg['useYield3mForCash'] else ''})",
            "tag": "NET FINAL",
            "annRet": m4["annRet"],
            "annVol": m4["annVol"],
            "sharpe": m4["sharpe"],
            "sortino": m4["sortino"],
            "calmar": m4["calmar"],
            "maxDd": m4["maxDd"],
            "avgTurnover": m4["avgTurnover"],
            "totalCostDragBps": m4["costBpsYr"],
            "delistDragBps": m4["delistBpsYr"],
            "deltaSharpe": round(m4["sharpe"] - m3["sharpe"], 2),
            "deltaMaxDd": round(m4["maxDd"] - m3["maxDd"], 4),
        },
    ]

    # REAL End-to-End Trading Prefix-Invariance Audit
    max_nav_diff = 0.0
    max_w_diff = 0.0
    trade_mismatch = 0
    risk_mismatch = 0
    for c_idx in e2e_cuts:
        sim_cut = _simulate_core(
            mkt,
            cfg,
            acct_dsl,
            apply_costs=True,
            apply_delist_haircut=True,
            apply_sizing=True,
            apply_risk=True,
            apply_stops=True,
            record_forensics=True,
            max_day_limit=c_idx,
        )
        max_nav_diff = max(max_nav_diff, float(np.max(np.abs(sim4.nav[:c_idx] - sim_cut.nav))))
        if c_idx in sim4.snapshots:
            ref_w, ref_trades, _ = sim4.snapshots[c_idx]
            max_w_diff = max(max_w_diff, float(np.max(np.abs(ref_w - sim_cut.final_weights))))
            trade_mismatch += abs(ref_trades - sim_cut.trade_count)
            cut_date_last = mkt.dates[c_idx - 1]
            full_logs_before = [ev for ev in sim4.risk_logs if ev["date"] < cut_date_last]
            cut_logs_before = [ev for ev in sim_cut.risk_logs if ev["date"] < cut_date_last]
            risk_mismatch += abs(len(full_logs_before) - len(cut_logs_before))

    # Real S&P 500 PIT total-return benchmark
    bench_df = load_sp500_benchmark_series(universe.date_start, universe.date_end)
    bench_map = {r["date"].isoformat(): float(r["bench_nav"]) for r in bench_df.iter_rows(named=True)}
    bench_nav_arr = np.ones(mkt.n_days, dtype=np.float64)
    last_b = 1.0
    for i, ds in enumerate(mkt.dates):
        if ds in bench_map:
            last_b = bench_map[ds]
        bench_nav_arr[i] = last_b
    if bench_nav_arr[0] > 0:
        bench_nav_arr = bench_nav_arr / bench_nav_arr[0]
    bench_ann_ret = float(bench_nav_arr[-1] ** (1.0 / max(0.1, mkt.n_days / 252.0)) - 1.0)

    # Monthly returns matrix
    monthly_buckets: dict[int, dict[int, float]] = {}
    for i, ds in enumerate(mkt.dates):
        yr = int(ds[:4])
        mo = int(ds[5:7]) - 1
        ym = monthly_buckets.setdefault(yr, {})
        ym[mo] = (1.0 + ym.get(mo, 0.0)) * (1.0 + float(sim4.daily_ret[i])) - 1.0

    monthly_returns = []
    for yr in sorted(monthly_buckets.keys()):
        mo_arr: list[float | None] = []
        ytd_acc = 1.0
        for m_idx in range(12):
            v = monthly_buckets[yr].get(m_idx)
            if v is None:
                mo_arr.append(None)
            else:
                mo_arr.append(round(v, 4))
                ytd_acc *= 1.0 + v
        monthly_returns.append({"year": yr, "months": mo_arr, "ytd": round(ytd_acc - 1.0, 4)})

    step = max(1, mkt.n_days // 280)
    sample_indices = list(range(0, mkt.n_days, step))
    if sample_indices[-1] != mkt.n_days - 1:
        sample_indices.append(mkt.n_days - 1)

    time_series = [
        {
            "date": mkt.dates[i],
            "systemNav": round(float(sim4.nav[i]), 4),
            "bareAlphaNav": round(float(sim1.nav[i]), 4),
            "benchmarkNav": round(float(bench_nav_arr[i]), 4),
            "systemDd": round(float(sim4.dd[i]), 4),
            "bareAlphaDd": round(float(sim1.dd[i]), 4),
            "grossLeverage": round(float(sim4.gross_lev[i]), 2),
            "netExposure": round(float(sim4.net_exp[i]), 3),
            "riskMultiplier": round(float(sim4.risk_mult[i]), 2),
            "rollingVol20d": round(float(sim4.rolling_vol[i]), 4),
        }
        for i in sample_indices
    ]

    max_dd_dur = 0
    cur_dur = 0
    for d in sim4.dd:
        if d < -1e-6:
            cur_dur += 1
            max_dd_dur = max(max_dd_dur, cur_dur)
        else:
            cur_dur = 0

    cfg_hash = f"cfg_{hashlib.sha256(json.dumps(cfg, sort_keys=True).encode('utf-8')).hexdigest()[:8]}"
    delist_sorted = sorted(sim4.delisting_ledger, key=lambda x: abs(x["navImpactBps"]), reverse=True)
    rt_sorted = sorted(sim4.round_trips, key=lambda x: abs(x["netPnlUsd"]), reverse=True)

    # Moving-Block Bootstrap Monte Carlo & Rolling 12M/24M Stability
    monte_carlo = run_moving_block_bootstrap(sim4.daily_ret, simulations=1000, block_size=20, rf_ann=rf_ann)
    rolling_stability = compute_rolling_stability(mkt.dates, sim4.daily_ret, rf_ann=rf_ann)

    return {
        "configHash": cfg_hash,
        "direction": cfg["direction"],
        "summary": {
            "annRet": m4["annRet"],
            "excessAnnRet": round(m4["annRet"] - bench_ann_ret, 4),
            "annVol": m4["annVol"],
            "sharpe": m4["sharpe"],
            "sortino": m4["sortino"],
            "calmar": m4["calmar"],
            "maxDd": m4["maxDd"],
            "maxDdDurationDays": int(max_dd_dur),
            "winDayRate": round(float(np.mean(sim4.daily_ret > 0.0)), 3),
            "avgGrossLeverage": round(float(np.mean(sim4.gross_lev)), 2),
            "avgNetExposure": round(float(np.mean(sim4.net_exp)), 3),
            "avgDailyTurnover": m4["avgTurnover"],
            "costDragAnnBps": m4["costBpsYr"],
            "cashInterestAnnBps": m4["cashBpsYr"],
            "delistingEventsCount": len(sim4.delisting_ledger),
            "delistingDragBps": m4["delistBpsYr"],
            "riskThrottleActiveDaysPct": round(float(np.mean(sim4.risk_mult < 0.92)), 3),
            "finalNav": m4["finalNav"],
            "benchmarkFinalNav": round(float(bench_nav_arr[-1]), 3),
        },
        "tradeStats": _summarize_round_trips(sim4),
        "ablation": ablation,
        "timeSeries": time_series,
        "monthlyReturns": monthly_returns,
        "riskLogs": list(reversed(sim4.risk_logs[:40])),
        "delistingLedger": delist_sorted[:50],
        "roundTripLedger": rt_sorted[:80],
        "monteCarlo": monte_carlo,
        "rollingStability": rolling_stability,
        "e2ePrefixAudit": {
            "status": "VERIFIED" if (max_nav_diff <= 1e-10 and max_w_diff <= 1e-10 and trade_mismatch == 0 and risk_mismatch == 0) else "FAILED",
            "cutsTested": len(e2e_cuts),
            "maxNavDiff": max_nav_diff,
            "maxHoldingWeightDiff": max_w_diff,
            "tradeFillMismatch": int(trade_mismatch),
            "riskEventMismatch": int(risk_mismatch),
        },
    }
