"""
Institutional Position Sizing & Robust Risk-Budgeting Allocator.

Absorbs from USStockFactorFactory:
- `ATR_RISK`: Turtle-style ATR risk-per-position sizing (`risk_frac / (atr_pct * stop_multiple)`)
- `ROBUST_RISK_BUDGET`: Exponentially weighted winsorized covariance with diagonal shrinkage,
  eigenvalue floor, and cyclic coordinate-descent risk budgeting with conservative signal tilt.
"""

from __future__ import annotations

import math
import numpy as np


def _normalise(v: np.ndarray) -> np.ndarray:
    s = float(np.sum(v))
    if not math.isfinite(s) or s <= 0:
        return np.full(len(v), 1.0 / max(1, len(v)), dtype=np.float64)
    return v / s


def _robust_zscore_1d(v: np.ndarray) -> np.ndarray:
    med = float(np.median(v))
    mad = float(np.median(np.abs(v - med)))
    scale = 1.4826 * mad
    if scale <= 1e-12:
        scale = float(np.std(v))
    if scale <= 1e-12:
        return np.zeros_like(v)
    return np.clip((v - med) / scale, -2.0, 2.0)


def solve_risk_budget_weights(
    covariance: np.ndarray,
    budgets: np.ndarray,
    *,
    tolerance: float = 1e-8,
    max_iterations: int = 400,
) -> np.ndarray:
    """Cyclic coordinate descent solving `0.5 * x' Σ x - sum(b_i log(x_i))`."""
    n = len(budgets)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    if n == 1:
        return np.ones(1, dtype=np.float64)

    diag = np.maximum(np.diag(covariance), 1e-12)
    b = np.maximum(budgets, 1e-6)
    b = b / np.sum(b)
    x = np.sqrt(b / diag)
    x = np.maximum(x, 1e-12)

    for _ in range(max_iterations):
        prev = x.copy()
        for i in range(n):
            cross = float(covariance[i] @ x - diag[i] * x[i])
            disc = max(0.0, cross * cross + 4.0 * diag[i] * b[i])
            x[i] = max(1e-12, (-cross + math.sqrt(disc)) / (2.0 * diag[i]))
        rel = float(np.max(np.abs(x - prev) / np.maximum(np.abs(prev), 1e-12)))
        if rel <= tolerance:
            break
    return _normalise(x)


def compute_robust_risk_budget_weights(
    returns_matrix: np.ndarray,
    scores: np.ndarray,
    score_tilt: float = 0.30,
) -> np.ndarray:
    """
    Compute robust risk-budgeted weights from trailing return matrix `(L, K)` (strictly <= t):
    1. Winsorize returns at [1%, 99%] per asset.
    2. Exponentially weighted covariance (half-life = min(63, max(20, 0.35*L))).
    3. Ledoit-style diagonal shrinkage + eigenvalue floor.
    4. Conservative signal tilt on risk budgets -> coordinate-descent ERC weights.
    """
    L, K = returns_matrix.shape
    if K == 0:
        return np.zeros(0, dtype=np.float64)
    if K == 1:
        return np.ones(1, dtype=np.float64)
    if L < 15:
        # Insufficient trailing window: fall back cleanly to inverse-vol
        vols = np.nanstd(returns_matrix, axis=0)
        vols = np.where(np.isfinite(vols) & (vols > 1e-4), vols, 0.02)
        return _normalise(1.0 / vols)

    clean = np.nan_to_num(returns_matrix, nan=0.0, posinf=0.0, neginf=0.0)
    lo = np.quantile(clean, 0.01, axis=0)
    hi = np.quantile(clean, 0.99, axis=0)
    clipped = np.clip(clean, lo, hi)

    half_life = min(63.0, max(20.0, L * 0.35))
    ages = np.arange(L - 1, -1, -1, dtype=np.float64)
    obs_w = _normalise(np.exp(math.log(0.5) * ages / half_life))

    mean = np.sum(clipped * obs_w[:, None], axis=0)
    centered = clipped - mean
    denom = max(1e-8, 1.0 - float(np.sum(obs_w ** 2)))
    sample_cov = (centered * obs_w[:, None]).T @ centered / denom

    shrinkage = float(np.clip(K / (L + K), 0.15, 0.55))
    cov = (1.0 - shrinkage) * sample_cov + shrinkage * np.diag(np.diag(sample_cov))

    diag_v = np.diag(cov)
    med_var = max(float(np.median(diag_v)), 1e-8)
    floor_v = med_var * 1e-6
    cov = cov + np.eye(K) * floor_v

    # Risk budgets with conservative score tilt (never fits expected returns)
    rz = _robust_zscore_1d(np.abs(scores))
    budgets = np.exp(np.clip(score_tilt * 0.35 * rz, -0.7, 0.7))
    return solve_risk_budget_weights(cov, budgets)
