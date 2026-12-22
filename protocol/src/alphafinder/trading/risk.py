"""
Composable daily-bar exit policies (Fixed SL/TP, Trailing, ATR SL/TP/Trailing,
Break-Even activation, Time-Stop, Gap + Intraday OHLC conflict resolution, MAE/MFE)
and Stateful Portfolio Circuit Breaker (`armed -> liquidating -> cooldown -> rearmed`).

Absorbed & adapted from USStockFactorFactory step_event_v2 protocol.
"""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class ExitPolicyConfig:
    fixed_stop_loss_pct: float | None = None      # positive decimal e.g. 0.10 = 10% loss
    fixed_take_profit_pct: float | None = None    # positive decimal e.g. 0.25 = 25% gain
    trailing_stop_pct: float | None = None        # positive decimal e.g. 0.12 = 12% trail
    atr_period: int = 14
    atr_stop_multiple: float | None = None        # e.g. 2.5 * initial ATR
    atr_take_profit_multiple: float | None = None # e.g. 4.0 * initial ATR
    atr_trailing_multiple: float | None = None    # e.g. 3.0 * current ATR
    break_even_activation_pct: float | None = None # e.g. 0.08 -> move stop to entry
    time_stop_sessions: int | None = None         # max holding trading days
    min_hold_days: int = 0
    intrabar_conflict_policy: str = "conservative"  # conservative (stop first) | optimistic

    @property
    def enabled(self) -> bool:
        return any(
            v is not None
            for v in (
                self.fixed_stop_loss_pct,
                self.fixed_take_profit_pct,
                self.trailing_stop_pct,
                self.atr_stop_multiple,
                self.atr_take_profit_multiple,
                self.atr_trailing_multiple,
                self.break_even_activation_pct,
                self.time_stop_sessions,
            )
        )


@dataclass
class PositionTrack:
    entity_idx: int
    entry_date: str
    direction: int          # +1 long, -1 short
    entry_px: float         # tr_c/tr_o adjusted coordinate for continuous return & level checks
    entry_raw_px: float     # raw price at entry for share display
    highest_px: float       # updated ONLY at completed closes (strictly causal!)
    lowest_px: float
    initial_atr_px: float | None = None
    current_atr_px: float | None = None
    holding_sessions: int = 0
    mfe_pct: float = 0.0
    mae_pct: float = 0.0
    entry_notional_usd: float = 0.0

    def update_completed_bar(self, high_px: float, low_px: float, atr_px: float | None) -> None:
        if math.isfinite(high_px) and high_px > 0:
            self.highest_px = max(self.highest_px, high_px)
        if math.isfinite(low_px) and low_px > 0:
            self.lowest_px = min(self.lowest_px, low_px)
        if atr_px is not None and math.isfinite(atr_px) and atr_px > 0:
            self.current_atr_px = atr_px
        if self.entry_px > 0:
            if self.direction > 0:
                self.mfe_pct = max(self.mfe_pct, self.highest_px / self.entry_px - 1.0)
                self.mae_pct = min(self.mae_pct, self.lowest_px / self.entry_px - 1.0)
            else:
                self.mfe_pct = max(self.mfe_pct, 1.0 - self.lowest_px / self.entry_px)
                self.mae_pct = min(self.mae_pct, 1.0 - self.highest_px / self.entry_px)
        self.holding_sessions += 1


@dataclass(frozen=True)
class ExitTrigger:
    reason: str
    fill_price: float
    gap: bool = False
    ambiguous: bool = False


def compute_risk_levels(pos: PositionTrack, policy: ExitPolicyConfig) -> tuple[float | None, float | None]:
    """Compute tightest effective (stop_price, take_profit_price) from levels known BEFORE current bar."""
    d = pos.direction
    entry = pos.entry_px
    init_atr = pos.initial_atr_px
    cur_atr = pos.current_atr_px or init_atr

    stops: list[float] = []
    targets: list[float] = []

    if policy.fixed_stop_loss_pct is not None and policy.fixed_stop_loss_pct > 0:
        stops.append(entry * (1.0 - d * policy.fixed_stop_loss_pct))
    if policy.atr_stop_multiple is not None and init_atr and init_atr > 0:
        stops.append(entry - d * policy.atr_stop_multiple * init_atr)
    if policy.trailing_stop_pct is not None and policy.trailing_stop_pct > 0:
        anchor = pos.highest_px if d > 0 else pos.lowest_px
        stops.append(anchor * (1.0 - d * policy.trailing_stop_pct))
    if policy.atr_trailing_multiple is not None and cur_atr and cur_atr > 0:
        anchor = pos.highest_px if d > 0 else pos.lowest_px
        stops.append(anchor - d * policy.atr_trailing_multiple * cur_atr)
    if policy.break_even_activation_pct is not None and policy.break_even_activation_pct > 0:
        favorable = (
            (pos.highest_px / entry - 1.0)
            if d > 0
            else (1.0 - pos.lowest_px / entry)
        )
        if favorable >= policy.break_even_activation_pct:
            stops.append(entry)

    if policy.fixed_take_profit_pct is not None and policy.fixed_take_profit_pct > 0:
        targets.append(entry * (1.0 + d * policy.fixed_take_profit_pct))
    if policy.atr_take_profit_multiple is not None and init_atr and init_atr > 0:
        targets.append(entry + d * policy.atr_take_profit_multiple * init_atr)

    if d > 0:
        stop_px = max(stops) if stops else None
        tp_px = min(targets) if targets else None
    else:
        stop_px = min(stops) if stops else None
        tp_px = max(targets) if targets else None

    return stop_px, tp_px


def evaluate_bar_exit(
    pos: PositionTrack,
    policy: ExitPolicyConfig,
    *,
    open_px: float,
    high_px: float,
    low_px: float,
) -> ExitTrigger | None:
    """
    Evaluate a position against stop/TP/time levels frozen BEFORE current bar `t`:
    1. Open gap check first (if open jumps across stop/TP, fills at open_px).
    2. Time-stop check at open.
    3. Intraday high/low check (without updating trailing anchor until AFTER evaluation!).
    4. Conservative (stop first) vs optimistic conflict resolution when both touched same day.
    """
    if not policy.enabled or pos.holding_sessions < policy.min_hold_days:
        return None
    if not (math.isfinite(open_px) and open_px > 0):
        return None

    stop_px, tp_px = compute_risk_levels(pos, policy)
    d = pos.direction

    # Stage 1: Open gap triggers
    gap_stop = stop_px is not None and (open_px <= stop_px if d > 0 else open_px >= stop_px)
    gap_tp = tp_px is not None and (open_px >= tp_px if d > 0 else open_px <= tp_px)
    if gap_stop:
        return ExitTrigger("risk_stop_gap", open_px, gap=True)
    if gap_tp:
        return ExitTrigger("risk_take_profit_gap", open_px, gap=True)
    if policy.time_stop_sessions is not None and pos.holding_sessions >= policy.time_stop_sessions:
        return ExitTrigger("risk_time_stop", open_px, gap=False)

    # Stage 2: Intraday high/low triggers (strictly using prior-bar frozen stop/TP)
    if not (math.isfinite(high_px) and math.isfinite(low_px) and high_px > 0 and low_px > 0):
        return None

    intra_stop = stop_px is not None and (low_px <= stop_px if d > 0 else high_px >= stop_px)
    intra_tp = tp_px is not None and (high_px >= tp_px if d > 0 else low_px <= tp_px)
    if intra_stop and intra_tp:
        choose_stop = policy.intrabar_conflict_policy != "optimistic"
        return ExitTrigger(
            "risk_stop_intraday" if choose_stop else "risk_take_profit_intraday",
            float(stop_px if choose_stop else tp_px),
            gap=False,
            ambiguous=True,
        )
    if intra_stop and stop_px is not None:
        return ExitTrigger("risk_stop_intraday", float(stop_px))
    if intra_tp and tp_px is not None:
        return ExitTrigger("risk_take_profit_intraday", float(tp_px))
    return None


@dataclass
class PortfolioCircuitBreaker:
    """
    Stateful Portfolio Circuit Breaker (`armed -> liquidating -> cooldown -> rearmed`).
    Prevents permanent cash lockup by resetting risk HWM upon cooldown completion.
    """
    stop_drawdown_pct: float | None = None    # positive decimal e.g. 0.15 = 15% cycle DD
    daily_loss_pct: float | None = None       # positive decimal e.g. 0.04 = 4% 1-day drop
    cooldown_sessions: int = 10

    state: str = "armed"
    risk_hwm: float = 1.0
    cooldown_remaining: int = 0
    trigger_count: int = 0
    rearm_count: int = 0
    risk_off_days: int = 0
    max_cycle_dd: float = 0.0

    @property
    def enabled(self) -> bool:
        return (self.stop_drawdown_pct is not None and self.stop_drawdown_pct > 0) or (
            self.daily_loss_pct is not None and self.daily_loss_pct > 0
        )

    def step_end_of_day(self, nav: float, daily_ret: float, current_gross: float) -> tuple[bool, str | None]:
        """
        Advance circuit breaker at day t close.
        Returns `(force_flatten_next_open, trigger_reason_if_newly_fired)`.
        """
        if not self.enabled:
            return False, None

        if self.state == "armed":
            if nav > self.risk_hwm:
                self.risk_hwm = nav
            cycle_dd = nav / self.risk_hwm - 1.0 if self.risk_hwm > 0 else 0.0
            if cycle_dd < self.max_cycle_dd:
                self.max_cycle_dd = cycle_dd

            hit_dd = (
                self.stop_drawdown_pct is not None
                and self.stop_drawdown_pct > 0
                and (-cycle_dd >= self.stop_drawdown_pct)
            )
            hit_daily = (
                self.daily_loss_pct is not None
                and self.daily_loss_pct > 0
                and (-daily_ret >= self.daily_loss_pct)
            )
            if hit_dd or hit_daily:
                self.state = "liquidating"
                self.cooldown_remaining = max(0, int(self.cooldown_sessions))
                self.trigger_count += 1
                reason = (
                    f"组合周期回撤 {cycle_dd * 100:.2f}% 越过熔断线 -{self.stop_drawdown_pct * 100:.1f}%"
                    if hit_dd
                    else f"单日亏损 {daily_ret * 100:.2f}% 越过单日熔断线 -{self.daily_loss_pct * 100:.1f}%"
                )
                return True, reason
            return False, None

        if self.state == "liquidating":
            self.risk_off_days += 1
            if current_gross <= 1e-4:
                if self.cooldown_remaining <= 0:
                    self.state = "armed"
                    self.risk_hwm = nav
                    self.rearm_count += 1
                    return False, None
                self.state = "cooldown"
                self.cooldown_remaining -= 1
                return True, None
            return True, None

        if self.state == "cooldown":
            self.risk_off_days += 1
            if self.cooldown_remaining <= 0:
                self.state = "armed"
                self.risk_hwm = nav
                self.rearm_count += 1
                return False, None
            self.cooldown_remaining -= 1
            return True, None

        return False, None
