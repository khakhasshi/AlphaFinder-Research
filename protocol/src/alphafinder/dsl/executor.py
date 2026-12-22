"""
Polars Vectorized Multi-Stage DAG Executor for compiled Safe Factor DSL (60+ operators).

Includes full V2 & Qlib-compatible operator implementations absorbed from USStockFactorFactory:
- Centered numerically stable rolling OLS (`ts_corr_v2`, `ts_beta`, `ts_residual`)
- Rolling time-trend regression (`ts_slope`, `ts_rsquare`, `ts_resi`)
- Robust rolling statistics (`ts_median`, `ts_mad`, `ts_robust_zscore`, `ts_quantile`)
- Conditional & event-window operators (`where`, `ts_count`, `ts_mean_if`, `ts_drawdown`, `ts_bars_since`, `ts_streak`, exact 1-indexed `ts_argmax`/`ts_argmin`)
- Finite-window normalized `ts_ewm` & null-safe weighted `ts_decay_linear`
- Cross-sectional OLS residual (`cs_residual`), `winsor`, `winsor_mad`, and discrete-key `group_*`
"""

from __future__ import annotations

import numpy as np
import polars as pl

from alphafinder.dsl.compiler import CompiledDsl, DagNode


def _clean_float(expr: pl.Expr) -> pl.Expr:
    e = expr.cast(pl.Float64)
    return pl.when(e.is_finite()).then(e).otherwise(None)


def _make_centered_regression_fn(op: str, w: int):
    """Centered rolling OLS kernel (prevents catastrophic cancellation at large price offsets)."""
    def _kernel(series: pl.Series) -> pl.Series:
        xv = np.asarray(series.struct.field("x").to_numpy(), dtype=np.float64)
        yv = np.asarray(series.struct.field("y").to_numpy(), dtype=np.float64)
        out = np.full(len(xv), np.nan, dtype=np.float64)
        if len(xv) < w:
            return pl.Series(out, dtype=pl.Float64).fill_nan(None)
        xs = np.lib.stride_tricks.sliding_window_view(xv, w)
        ys = np.lib.stride_tricks.sliding_window_view(yv, w)
        for start in range(0, len(xs), 4096):
            a = xs[start : start + 4096]
            c = ys[start : start + 4096]
            valid = np.isfinite(a).all(axis=1) & np.isfinite(c).all(axis=1)
            a_c = a - a[:, :1]
            c_c = c - c[:, :1]
            a_c = a_c - a_c.mean(axis=1)[:, None]
            c_c = c_c - c_c.mean(axis=1)[:, None]
            xx = (a_c * a_c).sum(axis=1)
            yy = (c_c * c_c).sum(axis=1)
            xy = (a_c * c_c).sum(axis=1)
            denom = (np.sqrt(xx) * np.sqrt(yy)) if op == "ts_corr_v2" else xx
            res = np.divide(xy, denom, out=np.full(len(a), np.nan), where=valid & (denom > 0.0))
            if op == "ts_corr_v2":
                res = np.clip(res, -1.0, 1.0)
            elif op == "ts_residual":
                res = c_c[:, -1] - res * a_c[:, -1]
                tol = 32.0 * np.finfo(np.float64).eps * np.maximum(1.0, np.max(np.abs(c_c), axis=1))
                res = np.where(np.abs(res) <= tol, 0.0, res)
            out[w - 1 + start : w - 1 + start + len(a)] = np.where(valid, res, np.nan)
        return pl.Series(out, dtype=pl.Float64).fill_nan(None)
    return _kernel


def _make_window_kernel(op: str, w: int):
    """Chunked sliding_window_view kernel for nonlinear bounded-window V2 statistics."""
    def _kernel(series: pl.Series) -> pl.Series:
        values = np.asarray(series.to_numpy(), dtype=np.float64)
        out = np.full(len(values), np.nan, dtype=np.float64)
        if len(values) < w:
            return pl.Series(out, dtype=pl.Float64).fill_nan(None)
        view = np.lib.stride_tricks.sliding_window_view(values, w)
        for start in range(0, len(view), 4096):
            chunk = view[start : start + 4096]
            valid = np.isfinite(chunk).all(axis=1)
            if op in ("ts_mad", "ts_robust_zscore"):
                med = np.median(chunk, axis=1)
                mad = np.median(np.abs(chunk - med[:, None]), axis=1)
                if op == "ts_mad":
                    res = mad
                else:
                    res = np.divide(
                        chunk[:, -1] - med,
                        1.4826 * mad,
                        out=np.full(len(chunk), np.nan),
                        where=mad > 0.0,
                    )
            elif op == "ts_bars_since":
                truth = chunk != 0.0
                res = np.where(truth.any(axis=1), np.argmax(truth[:, ::-1], axis=1).astype(np.float64), np.nan)
            elif op == "ts_streak":
                truth = chunk != 0.0
                res = np.where(truth.all(axis=1), float(w), np.argmax(~truth[:, ::-1], axis=1).astype(np.float64))
            elif op in ("ts_argmax", "ts_arg_max"):
                res = (np.argmax(chunk, axis=1) + 1).astype(np.float64)
            elif op in ("ts_argmin", "ts_arg_min"):
                res = (np.argmin(chunk, axis=1) + 1).astype(np.float64)
            else:
                res = np.full(len(chunk), np.nan)
            out[w - 1 + start : w - 1 + start + len(chunk)] = np.where(valid, res, np.nan)
        return pl.Series(out, dtype=pl.Float64).fill_nan(None)
    return _kernel


def _apply_node_step(work: pl.DataFrame, node: DagNode) -> pl.DataFrame:
    """Apply a single DAG node safely to `work`, materializing any internal window helpers cleanly."""
    op = node.op
    ins = node.inputs
    sa = node.scalar_args
    alias = node.id

    def with_col(expr: pl.Expr) -> pl.DataFrame:
        return work.with_columns(_clean_float(expr).alias(alias))

    # Inputs & literals
    if op == "LIT":
        return work.with_columns(pl.lit(float(sa["value"])).cast(pl.Float64).alias(alias))
    if op == "SCAN_COL":
        col = sa["column"]
        if node.sort_type == "Category":
            return work.with_columns(pl.col(col).cast(pl.Utf8).alias(alias))
        return with_col(pl.col(col))

    # Unary & Binary & Ternary
    if op.startswith("UNARY("):
        uop = sa["op"]
        x = pl.col(ins[0])
        return with_col(-x if uop == "-" else (x == 0.0).cast(pl.Float64))

    if op.startswith("BIN("):
        bop = sa["op"]
        l, r = pl.col(ins[0]), pl.col(ins[1])
        if bop == "+": return with_col(l + r)
        if bop == "-": return with_col(l - r)
        if bop == "*": return with_col(l * r)
        if bop == "/": return with_col(pl.when(r.abs() > 1e-12).then(l / r).otherwise(None))
        if bop == ">": return with_col((l > r).cast(pl.Float64))
        if bop == "<": return with_col((l < r).cast(pl.Float64))
        if bop == ">=": return with_col((l >= r).cast(pl.Float64))
        if bop == "<=": return with_col((l <= r).cast(pl.Float64))
        if bop == "==": return with_col((l == r).cast(pl.Float64))
        if bop == "!=": return with_col((l != r).cast(pl.Float64))
        if bop == "&&": return with_col(((l != 0.0) & (r != 0.0)).cast(pl.Float64))
        if bop == "||": return with_col(((l != 0.0) | (r != 0.0)).cast(pl.Float64))

    if op == "TERNARY":
        c, t, e = pl.col(ins[0]), pl.col(ins[1]), pl.col(ins[2])
        return with_col(pl.when(c.is_null()).then(None).when(c != 0.0).then(t).otherwise(e))

    # Elementwise functions
    if op == "abs":
        return with_col(pl.col(ins[0]).abs())
    if op == "sign":
        return with_col(pl.col(ins[0]).sign())
    if op == "log":
        x = pl.col(ins[0])
        return with_col(pl.when(x > 0.0).then(x.log()).otherwise(None))
    if op == "sqrt":
        x = pl.col(ins[0])
        return with_col(pl.when(x >= 0.0).then(x.sqrt()).otherwise(None))
    if op == "clip":
        return with_col(pl.col(ins[0]).clip(float(sa.get("lo", -1e9)), float(sa.get("hi", 1e9))))
    if op in ("max", "maximum"):
        return with_col(pl.max_horizontal(pl.col(ins[0]), pl.col(ins[1])))
    if op in ("min", "minimum"):
        return with_col(pl.min_horizontal(pl.col(ins[0]), pl.col(ins[1])))
    if op == "gt":
        l, r = pl.col(ins[0]), pl.col(ins[1])
        return with_col(pl.when(l.is_null() | r.is_null()).then(None).otherwise((l > r).cast(pl.Float64)))
    if op == "lt":
        l, r = pl.col(ins[0]), pl.col(ins[1])
        return with_col(pl.when(l.is_null() | r.is_null()).then(None).otherwise((l < r).cast(pl.Float64)))
    if op in ("if_else", "where"):
        c, t, e = pl.col(ins[0]), pl.col(ins[1]), pl.col(ins[2])
        return with_col(pl.when(c.is_null()).then(None).when(c != 0.0).then(t).otherwise(e))
    if op == "fillna":
        return with_col(pl.col(ins[0]).fill_null(float(sa.get("fill_value", 0.0))))

    # Time-series causal operators (strictly .over("entity_id"))
    if op in ("ts_delay", "delay"):
        d = int(sa["window"])
        return with_col(pl.col(ins[0]).shift(d).over("entity_id"))
    if op == "ts_delta":
        d = int(sa["window"])
        x = pl.col(ins[0])
        return with_col((x - x.shift(d)).over("entity_id"))
    if op in ("ts_pct_change", "returns"):
        d = int(sa["window"])
        x = pl.col(ins[0])
        prev = x.shift(d)
        return with_col(pl.when(prev.abs() > 1e-12).then(x / prev - 1.0).otherwise(None).over("entity_id"))

    if op in ("ts_mean", "ts_sum", "ts_std", "ts_min", "ts_max", "ts_median"):
        w = int(sa["window"])
        x = pl.col(ins[0])
        min_s = w if op == "ts_median" else (max(2, w // 2) if w >= 4 else w)
        if op == "ts_mean": return with_col(x.rolling_mean(w, min_samples=min_s).over("entity_id"))
        if op == "ts_sum": return with_col(x.rolling_sum(w, min_samples=min_s).over("entity_id"))
        if op == "ts_std": return with_col(x.rolling_std(w, min_samples=max(2, min_s)).over("entity_id"))
        if op == "ts_min": return with_col(x.rolling_min(w, min_samples=min_s).over("entity_id"))
        if op == "ts_max": return with_col(x.rolling_max(w, min_samples=min_s).over("entity_id"))
        if op == "ts_median": return with_col(x.rolling_median(w, min_samples=w).over("entity_id"))

    if op == "ts_quantile":
        w = int(sa["window"])
        q = float(sa["scalar"])
        return with_col(
            pl.col(ins[0]).rolling_quantile(q, interpolation="linear", window_size=w, min_samples=w).over("entity_id")
        )

    if op == "ts_ema":
        w = int(sa["window"])
        min_s = max(2, w // 2) if w >= 4 else w
        return with_col(pl.col(ins[0]).ewm_mean(span=w, min_samples=min_s, adjust=False).over("entity_id"))

    if op in ("ts_wma", "ts_decay_linear", "ts_ewm"):
        w = int(sa["window"])
        if op == "ts_ewm":
            alpha = 2.0 / (w + 1.0)
            weights = ((1.0 - alpha) ** np.arange(w - 1, -1, -1, dtype=np.float64))
        else:
            weights = np.arange(1, w + 1, dtype=np.float64)
        weights = (weights / weights.sum()).tolist()
        x = pl.col(ins[0])
        # Null-safe weighted rolling (Polars weighted rolling requires non-null input)
        tmp_cnt = f"__{alias}_cnt"
        tmp_fil = f"__{alias}_fil"
        tmp_val = f"__{alias}_val"
        work = work.with_columns(
            x.is_not_null().cast(pl.Int32).rolling_sum(w, min_samples=w).over("entity_id").alias(tmp_cnt),
            x.fill_null(0.0).alias(tmp_fil),
        ).with_columns(
            pl.col(tmp_fil).rolling_mean(w, weights=weights, min_samples=w).over("entity_id").alias(tmp_val)
        ).with_columns(
            _clean_float(pl.when(pl.col(tmp_cnt) == w).then(pl.col(tmp_val)).otherwise(None)).alias(alias)
        ).drop([tmp_cnt, tmp_fil, tmp_val])
        return work

    if op == "ts_zscore":
        w = int(sa["window"])
        min_s = max(2, w // 2) if w >= 4 else w
        x = pl.col(ins[0])
        mu = x.rolling_mean(w, min_samples=min_s)
        sd = x.rolling_std(w, min_samples=max(2, min_s))
        return with_col(pl.when(sd > 1e-12).then((x - mu) / sd).otherwise(None).over("entity_id"))

    if op == "ts_rank":
        w = int(sa["window"])
        min_s = max(2, w // 2) if w >= 4 else w
        x = pl.col(ins[0])
        if hasattr(x, "rolling_rank"):
            return with_col(
                ((x.rolling_rank(window_size=w, min_samples=min_s, method="average") - 1.0) / max(1.0, float(w - 1)))
                .over("entity_id")
            )
        rmin = x.rolling_min(w, min_samples=min_s)
        rmax = x.rolling_max(w, min_samples=min_s)
        return with_col(pl.when((rmax - rmin) > 1e-12).then((x - rmin) / (rmax - rmin)).otherwise(0.5).over("entity_id"))

    if op == "ts_drawdown":
        w = int(sa["window"])
        x = pl.col(ins[0])
        tmp_pos = f"__{alias}_pos"
        tmp_max = f"__{alias}_max"
        work = work.with_columns(
            pl.when(x > 0.0).then(x).otherwise(None).alias(tmp_pos)
        ).with_columns(
            pl.col(tmp_pos).rolling_max(w, min_samples=w).over("entity_id").alias(tmp_max)
        ).with_columns(
            _clean_float(pl.col(tmp_pos) / pl.col(tmp_max) - 1.0).alias(alias)
        ).drop([tmp_pos, tmp_max])
        return work

    if op == "ts_count":
        w = int(sa["window"])
        x = pl.col(ins[0])
        return with_col((x != 0.0).cast(pl.Float64).rolling_sum(w, min_samples=w).over("entity_id"))

    if op == "ts_mean_if":
        w = int(sa["window"])
        x = pl.col(ins[0])
        cond = pl.col(ins[1])
        valid = x.is_not_null() & cond.is_not_null()
        t_hits = f"__{alias}_h"
        t_sel = f"__{alias}_s"
        t_n = f"__{alias}_n"
        t_tot = f"__{alias}_t"
        work = work.with_columns(
            pl.when(valid).then((cond != 0.0).cast(pl.Float64)).otherwise(None).alias(t_hits),
            pl.when(valid).then(pl.when(cond != 0.0).then(x).otherwise(0.0)).otherwise(None).alias(t_sel),
        ).with_columns(
            pl.col(t_hits).rolling_sum(w, min_samples=w).over("entity_id").alias(t_n),
            pl.col(t_sel).rolling_sum(w, min_samples=w).over("entity_id").alias(t_tot),
        ).with_columns(
            _clean_float(pl.when(pl.col(t_n) > 0.0).then(pl.col(t_tot) / pl.col(t_n)).otherwise(None)).alias(alias)
        ).drop([t_hits, t_sel, t_n, t_tot])
        return work

    if op in ("ts_mad", "ts_robust_zscore", "ts_bars_since", "ts_streak", "ts_argmax", "ts_argmin", "ts_arg_max", "ts_arg_min"):
        w = int(sa["window"])
        kernel = _make_window_kernel(op, w)
        return with_col(pl.col(ins[0]).map_batches(kernel, return_dtype=pl.Float64).over("entity_id"))

    if op == "ts_skew":
        w = int(sa["window"])
        return with_col(pl.col(ins[0]).rolling_skew(window_size=w).over("entity_id"))

    if op in ("ts_slope", "ts_rsquare", "ts_resi"):
        w = int(sa["window"])
        x = pl.col(ins[0])
        n = float(w)
        sum_x = n * (n + 1.0) / 2.0
        sum_x2 = n * (n + 1.0) * (2.0 * n + 1.0) / 6.0
        x_denom = n * sum_x2 - sum_x * sum_x
        w_idx = [float(i) for i in range(1, w + 1)]
        t_sy = f"__{alias}_sy"
        t_sy2 = f"__{alias}_sy2"
        t_sxy = f"__{alias}_sxy"
        t_fil = f"__{alias}_fil"
        t_cnt = f"__{alias}_cnt"
        work = work.with_columns(
            x.is_not_null().cast(pl.Int32).rolling_sum(w, min_samples=w).over("entity_id").alias(t_cnt),
            x.fill_null(0.0).alias(t_fil),
            x.rolling_sum(w, min_samples=w).over("entity_id").alias(t_sy),
            (x * x).rolling_sum(w, min_samples=w).over("entity_id").alias(t_sy2),
        ).with_columns(
            pl.col(t_fil).rolling_sum(w, weights=w_idx, min_samples=w).over("entity_id").alias(t_sxy)
        )
        num = n * pl.col(t_sxy) - sum_x * pl.col(t_sy)
        slope_e = num / (x_denom + 1e-12)
        if op == "ts_slope":
            res_e = slope_e
        elif op == "ts_rsquare":
            y_denom = n * pl.col(t_sy2) - pl.col(t_sy) * pl.col(t_sy)
            res_e = pl.when(y_denom > 1e-12).then((num * num) / (x_denom * y_denom)).otherwise(None)
        else:
            intercept = pl.col(t_sy) / n - slope_e * (sum_x / n)
            res_e = x - (slope_e * n + intercept)
        work = work.with_columns(
            _clean_float(pl.when(pl.col(t_cnt) == w).then(res_e).otherwise(None)).alias(alias)
        ).drop([t_sy, t_sy2, t_sxy, t_fil, t_cnt])
        return work

    if op == "ts_corr":
        w = int(sa["window"])
        min_s = max(3, w // 2) if w >= 6 else w
        return with_col(pl.rolling_corr(pl.col(ins[0]), pl.col(ins[1]), window_size=w, min_samples=min_s).over("entity_id"))

    if op == "ts_cov":
        w = int(sa["window"])
        min_s = max(2, w // 2) if w >= 4 else w
        return with_col(pl.rolling_cov(pl.col(ins[0]), pl.col(ins[1]), window_size=w, min_samples=min_s).over("entity_id"))

    if op in ("ts_corr_v2", "ts_beta", "ts_residual"):
        w = int(sa["window"])
        y = pl.col(ins[0])
        x = pl.col(ins[1])
        t_x = f"__{alias}_x"
        t_y = f"__{alias}_y"
        valid = x.is_not_null() & y.is_not_null()
        kernel = _make_centered_regression_fn(op, w)
        work = work.with_columns(
            pl.when(valid).then(x).otherwise(None).alias(t_x),
            pl.when(valid).then(y).otherwise(None).alias(t_y),
        ).with_columns(
            _clean_float(
                pl.struct(pl.col(t_x).alias("x"), pl.col(t_y).alias("y"))
                .map_batches(kernel, return_dtype=pl.Float64)
                .over("entity_id")
            ).alias(alias)
        ).drop([t_x, t_y])
        return work

    # Cross-sectional operators (STRICTLY Universe-First masked!)
    if op in ("cs_rank", "rank", "cs_zscore", "zscore", "cs_demean", "cs_winsorize", "winsor", "winsor_mad", "cs_scale"):
        raw_x = pl.col(ins[0])
        t_m = f"__{alias}_m"
        work = work.with_columns(pl.when(pl.col("in_universe")).then(raw_x).otherwise(None).alias(t_m))
        m = pl.col(t_m)
        if op in ("cs_rank", "rank"):
            cnt = m.count().over("date")
            rk = m.rank(method="average").over("date")
            res = pl.when((cnt > 1) & m.is_not_null()).then((rk - 1.0) / (cnt - 1.0)).otherwise(None)
        elif op in ("cs_zscore", "zscore"):
            mu = m.mean().over("date")
            sd = m.std().over("date")
            res = pl.when((sd > 1e-12) & m.is_not_null()).then((m - mu) / sd).otherwise(None)
        elif op == "cs_demean":
            mu = m.mean().over("date")
            res = pl.when(m.is_not_null()).then(m - mu).otherwise(None)
        elif op == "winsor":
            mu = m.mean().over("date")
            sd = m.std().over("date")
            res = pl.when(m.is_not_null()).then(m.clip(mu - 2.5 * sd, mu + 2.5 * sd)).otherwise(None)
        elif op in ("cs_winsorize", "winsor_mad"):
            n_mad = float(sa.get("scalar", sa.get("n_mad", 3.0)))
            t_med = f"__{alias}_med"
            t_mad = f"__{alias}_mad"
            work = work.with_columns(m.median().over("date").alias(t_med)).with_columns(
                ((m - pl.col(t_med)).abs().median().over("date") * 1.4826).alias(t_mad)
            )
            res = pl.when(m.is_not_null()).then(
                pl.when(pl.col(t_mad) > 1e-12)
                .then(m.clip(pl.col(t_med) - n_mad * pl.col(t_mad), pl.col(t_med) + n_mad * pl.col(t_mad)))
                .otherwise(m)
            ).otherwise(None)
            work = work.with_columns(_clean_float(res).alias(alias)).drop([t_m, t_med, t_mad])
            return work
        else:  # cs_scale
            denom = m.abs().sum().over("date")
            res = pl.when((denom > 1e-12) & m.is_not_null()).then(m / denom).otherwise(None)
        return work.with_columns(_clean_float(res).alias(alias)).drop([t_m])

    if op == "cs_residual":
        y_raw = pl.col(ins[0])
        x_raw = pl.col(ins[1])
        valid = pl.col("in_universe") & x_raw.is_not_null() & y_raw.is_not_null()
        tx, ty, tdx, tdy = f"__{alias}_x", f"__{alias}_y", f"__{alias}_dx", f"__{alias}_dy"
        work = work.with_columns(
            pl.when(valid).then(x_raw).otherwise(None).alias(tx),
            pl.when(valid).then(y_raw).otherwise(None).alias(ty),
        ).with_columns(
            (pl.col(tx) - pl.col(tx).mean().over("date")).alias(tdx),
            (pl.col(ty) - pl.col(ty).mean().over("date")).alias(tdy),
        )
        var_x = (pl.col(tdx) * pl.col(tdx)).mean().over("date")
        cov_xy = (pl.col(tdx) * pl.col(tdy)).mean().over("date")
        cnt = pl.col(tx).count().over("date")
        res = pl.when((cnt >= 3) & (var_x > 1e-12) & pl.col(tx).is_not_null()).then(
            pl.col(tdy) - (cov_xy / var_x) * pl.col(tdx)
        ).otherwise(None)
        return work.with_columns(_clean_float(res).alias(alias)).drop([tx, ty, tdx, tdy])

    # Group cross-sectional (Category column OR discrete Bool node!)
    if op in ("group_neutralize", "group_rank", "group_zscore"):
        raw_x = pl.col(ins[0])
        gcol = sa.get("group_col") or sa.get("group_node_id")
        t_m = f"__{alias}_gm"
        work = work.with_columns(
            pl.when(pl.col("in_universe") & pl.col(gcol).is_not_null()).then(raw_x).otherwise(None).alias(t_m)
        )
        m = pl.col(t_m)
        keys = ["date", gcol]
        if op == "group_neutralize":
            mu = m.mean().over(keys)
            res = pl.when(m.is_not_null()).then(m - mu).otherwise(None)
        elif op == "group_rank":
            cnt = m.count().over(keys)
            rk = m.rank(method="average").over(keys)
            res = pl.when((cnt >= 2) & m.is_not_null()).then((rk - 1.0) / (cnt - 1.0)).otherwise(None)
        else:  # group_zscore
            cnt = m.count().over(keys)
            mu = m.mean().over(keys)
            sd = m.std(ddof=1).over(keys)
            res = pl.when((cnt >= 2) & (sd > 1e-12) & m.is_not_null()).then((m - mu) / sd).otherwise(None)
        return work.with_columns(_clean_float(res).alias(alias)).drop([t_m])

    raise ValueError(f"Unsupported DAG operator: {op}")


def execute_compiled_dsl(
    panel: pl.DataFrame,
    compiled: CompiledDsl,
    output_col: str = "signal",
) -> pl.DataFrame:
    """Execute a compiled DSL DAG in topological order on `panel` (sorted by entity_id, date)."""
    if not compiled.output_node_id:
        return panel.select(["date", "entity_id"]).with_columns(
            pl.lit(None, dtype=pl.Float64).alias(output_col)
        )

    needed_base_cols = {"date", "entity_id", "in_universe"}
    for f in compiled.fields_used:
        needed_base_cols.add(f.name)

    work = panel.select([c for c in needed_base_cols if c in panel.columns])
    computed_ids: set[str] = set()

    pending = [n for n in compiled.dag_nodes if n.stage_kind != "OUTPUT"]
    while pending:
        ready = [n for n in pending if all(inp in computed_ids for inp in n.inputs)]
        if not ready:
            raise RuntimeError("Cyclic or unresolved dependency detected in compiled DSL DAG")
        for n in ready:
            work = _apply_node_step(work, n)
            computed_ids.add(n.id)
        ready_ids = {n.id for n in ready}
        pending = [n for n in pending if n.id not in ready_ids]

    out_id = compiled.output_node_id
    return work.select(
        [
            pl.col("date"),
            pl.col("entity_id"),
            pl.when(pl.col("in_universe"))
            .then(pl.col(out_id))
            .otherwise(None)
            .cast(pl.Float64)
            .alias(output_col),
        ]
    )
