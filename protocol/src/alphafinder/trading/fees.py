"""
Deterministic US equity broker fee schedules & operating leverage buffer helpers.
Absorbs IBKR Pro Fixed ($0.005/share, min $1.00, max 1% of trade notional, cent half-up)
from USStockFactorFactory.
"""

from __future__ import annotations

import numpy as np


def compute_order_commission_rate(
    abs_delta_w: np.ndarray,
    raw_prices: np.ndarray,
    equity_usd: float,
    fee_profile: str,
    commission_bps: float,
) -> float:
    """
    Return total commission as a fraction of portfolio equity for a batch of rebalance orders.
    Supports:
    - `BPS_LINEAR`: flat commission_bps on traded notional
    - `IBKR_PRO_FIXED`: USD 0.005/share, min $1.00/order, capped at 1% of trade value
    """
    mask = abs_delta_w > 1e-6
    if not np.any(mask) or equity_usd <= 0:
        return 0.0

    dw = abs_delta_w[mask]
    if fee_profile != "IBKR_PRO_FIXED":
        return float(np.sum(dw) * (commission_bps / 10000.0))

    notionals = dw * equity_usd
    px = np.where(np.isfinite(raw_prices[mask]) & (raw_prices[mask] > 0.05), raw_prices[mask], 20.0)
    shares = np.maximum(1.0, np.round(notionals / px))
    per_order_fee = np.minimum(np.maximum(shares * 0.005, 1.0), notionals * 0.01)
    # Broker cent half-up rounding
    per_order_fee = np.floor(per_order_fee * 100.0 + 0.5) / 100.0
    return float(np.sum(per_order_fee) / equity_usd)


def effective_gross_targets(
    *,
    long_gross_target: float,
    short_gross_target: float,
    max_gross_leverage: float,
    cash_buffer_fraction: float,
) -> tuple[float, float]:
    """Scale configured long/short targets to stay within max_gross * (1 - cash_buffer)."""
    configured = long_gross_target + short_gross_target
    operating_cap = max_gross_leverage * (1.0 - max(0.0, min(0.5, cash_buffer_fraction)))
    scale = min(1.0, max(0.0, operating_cap) / configured) if configured > 1e-12 else 0.0
    return long_gross_target * scale, short_gross_target * scale
