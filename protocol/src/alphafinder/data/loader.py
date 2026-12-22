"""High-speed Read-Only DuckDB -> Arrow -> Polars PIT panel loader with LRU caching."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import threading
import time
import polars as pl

from alphafinder.config import PANEL_CACHE_MAX_ITEMS
from alphafinder.data.catalog import (
    FIELD_REGISTRY_MAP,
    open_readonly_connection,
)


@dataclass(frozen=True)
class UniverseSpec:
    indices: tuple[str, ...]
    date_start: str
    date_end: str
    min_raw_price: float = 5.0
    min_adv20_usd: float = 5_000_000.0
    exclude_otc: bool = True
    exclude_zero_vol: bool = True
    exclude_vwap_outliers_for_vwap_exec: bool = True
    filter_lag_days: int = 1


_CACHE_LOCK = threading.Lock()
_PANEL_CACHE: OrderedDict[tuple, tuple[pl.DataFrame, dict]] = OrderedDict()


def _resolve_warmup_start_date(con, date_start: str, warmup_days: int) -> str:
    """Shift date_start backward by `warmup_days + 25` real US trading days (for ADV20 + DSL warmup)."""
    extra = max(25, warmup_days + 25)
    row = con.execute(
        """
        WITH prev_days AS (
            SELECT date, ROW_NUMBER() OVER (ORDER BY date DESC) AS rn
            FROM trading_dates
            WHERE date <= CAST(? AS DATE)
        )
        SELECT COALESCE(
            (SELECT date::VARCHAR FROM prev_days WHERE rn = ?),
            (SELECT MIN(date)::VARCHAR FROM trading_dates)
        )
        """,
        [date_start, extra + 1],
    ).fetchall()[0]
    return row[0]


def load_pit_panel(
    universe: UniverseSpec,
    requested_fields: set[str],
    warmup_days: int = 20,
    include_execution_cols: bool = True,
) -> tuple[pl.DataFrame, dict]:
    """
    Load a continuous, sorted-by-(entity_id, date) Polars panel for all entities
    that belonged to the selected PIT indices during [date_start, date_end].

    - Continuous history from [warmup_start, date_end] ensures rolling TS operators
      have zero cold-start NaNs on index-entry days.
    - Exact PIT membership column `in_pit_index` and tradability column `in_universe`
      are computed strictly causally (using `filter_lag_days` lag for ADV20/raw_c if configured)
      so all CS/GROUP operators stay strictly within the PIT investable mask.
    """
    # Normalize indices & required fields
    valid_indices = tuple(
        sorted(i for i in universe.indices if i in {"SP500", "NDX100", "R2000"})
    )
    if not valid_indices:
        valid_indices = ("SP500",)

    # Core columns always needed for alignment, returns, universe mask, ATR/exits, delisting & diagnostics
    base_daily_cols = {
        "tr_o",
        "tr_h",
        "tr_l",
        "tr_c",
        "tr_vw",
        "raw_c",
        "raw_o",
        "raw_v",
        "dollar_vol",
        "otc",
        "is_zero_vol",
        "is_vwap_outlier",
    }
    if not include_execution_cols:
        base_daily_cols = {"tr_o", "tr_c", "raw_c", "dollar_vol", "otc", "is_zero_vol"}

    # Determine which source tables need to be joined based on requested DSL fields
    extra_daily_cols: set[str] = set()
    need_short_vol = False
    need_short_int = False
    need_vix = False
    need_inflation = False
    need_fundamentals: set[str] = set()

    for fname in requested_fields:
        spec = FIELD_REGISTRY_MAP.get(fname)
        if spec is None:
            continue
        if spec.source_table == "daily_clean":
            extra_daily_cols.add(fname)
        elif spec.source_table == "short_volume_clean":
            need_short_vol = True
        elif spec.source_table == "short_interest_clean":
            need_short_int = True
        elif spec.source_table == "index_vix_daily":
            need_vix = True
        elif spec.source_table == "macro_inflation_clean":
            need_inflation = True
        elif spec.source_table == "financials_v2_qa_legacy_clean":
            need_fundamentals.add(fname)

    all_daily_cols = sorted(base_daily_cols | extra_daily_cols)
    fund_cols_sorted = tuple(sorted(need_fundamentals))

    cache_key = (
        valid_indices,
        universe.date_start,
        universe.date_end,
        warmup_days,
        tuple(all_daily_cols),
        need_short_vol,
        need_short_int,
        need_vix,
        need_inflation,
        fund_cols_sorted,
        universe.min_raw_price,
        universe.min_adv20_usd,
        universe.exclude_otc,
        universe.exclude_zero_vol,
        universe.filter_lag_days,
    )

    with _CACHE_LOCK:
        cached = _PANEL_CACHE.get(cache_key)
        if cached is not None:
            _PANEL_CACHE.move_to_end(cache_key)
            df_cached, meta_cached = cached
            return df_cached, {**meta_cached, "cacheHit": True}

    t0 = time.perf_counter()
    con = open_readonly_connection()
    try:
        warmup_start = _resolve_warmup_start_date(con, universe.date_start, warmup_days)
        idx_sql_list = ", ".join(f"'{i}'" for i in valid_indices)
        daily_select = ", ".join(f"d.{c}" for c in all_daily_cols)

        select_parts = [
            "b.*",
            "e.name AS company_name",
            "e.sic_code",
            "e.primary_exchange",
            "e.type AS security_type",
            "e.active AS is_active_entity",
            "e.epoch_end",
            "e.delisted_utc",
            "ty.yield_3_month",
            "ty.yield_2_year",
            "ty.yield_10_year",
        ]
        join_parts = [
            "LEFT JOIN entity_epochs e ON b.entity_id = e.entity_id",
            "ASOF LEFT JOIN macro_treasury_yields_clean ty ON b.date >= ty.date",
        ]

        if need_short_vol:
            select_parts.extend(["sv.short_volume", "sv.short_volume_ratio"])
            join_parts.append(
                "LEFT JOIN short_volume_clean sv ON b.entity_id = sv.entity_id AND b.date = sv.date"
            )

        if need_short_int:
            select_parts.extend(
                [
                    "CASE WHEN si.settlement_date IS NOT NULL AND DATE_DIFF('day', si.settlement_date, b.date) <= 45 THEN si.short_interest ELSE NULL END AS short_interest",
                    "CASE WHEN si.settlement_date IS NOT NULL AND DATE_DIFF('day', si.settlement_date, b.date) <= 45 THEN si.days_to_cover ELSE NULL END AS days_to_cover",
                ]
            )
            join_parts.append(
                """ASOF LEFT JOIN (
                    SELECT entity_id, settlement_date, available_date, short_interest, days_to_cover
                    FROM short_interest_clean
                    ORDER BY entity_id, available_date
                ) si ON b.entity_id = si.entity_id AND b.date >= si.available_date"""
            )

        if need_vix:
            select_parts.extend(
                ["vx.vix_c", "vx.vix3m_c", "vx.vix_term_slope_3m", "vx.vvix_c", "vx.skew_c"]
            )
            join_parts.append("ASOF LEFT JOIN index_vix_daily vx ON b.date >= vx.date")

        if need_inflation:
            select_parts.extend(["inf_cpi.cpi_year_over_year", "inf_pce.pce_core"])
            join_parts.append(
                """ASOF LEFT JOIN (
                    SELECT cpi_available_date, cpi_year_over_year
                    FROM macro_inflation_clean
                    WHERE cpi_available_date IS NOT NULL
                    ORDER BY cpi_available_date
                ) inf_cpi ON b.date >= inf_cpi.cpi_available_date"""
            )
            join_parts.append(
                """ASOF LEFT JOIN (
                    SELECT pce_available_date, pce_core
                    FROM macro_inflation_clean
                    WHERE pce_available_date IS NOT NULL
                    ORDER BY pce_available_date
                ) inf_pce ON b.date >= inf_pce.pce_available_date"""
            )

        if fund_cols_sorted:
            f_inner_cols = ", ".join(f'"{c}"' for c in fund_cols_sorted)
            for c in fund_cols_sorted:
                select_parts.append(f'f."{c}"')
            join_parts.append(
                f"""ASOF LEFT JOIN (
                    SELECT entity_id, pit_available_date, {f_inner_cols}
                    FROM financials_v2_qa_legacy_clean
                    WHERE entity_id IS NOT NULL AND pit_available_date IS NOT NULL
                    ORDER BY entity_id, pit_available_date
                ) f ON b.entity_id = f.entity_id AND b.date >= f.pit_available_date"""
            )

        sql = f"""
        WITH pit_intervals AS (
            SELECT entity_id, start_date, end_date
            FROM union_pit_intervals_clean
            WHERE entity_id IS NOT NULL
              AND index_name IN ({idx_sql_list})
              AND start_date <= CAST('{universe.date_end}' AS DATE)
              AND end_date >= CAST('{universe.date_start}' AS DATE)
        ),
        eligible_entities AS (
            SELECT DISTINCT entity_id FROM pit_intervals
        ),
        base AS (
            SELECT
                d.date,
                d.entity_id,
                d.ticker,
                {daily_select},
                EXISTS (
                    SELECT 1 FROM pit_intervals p
                    WHERE p.entity_id = d.entity_id
                      AND d.date BETWEEN p.start_date AND p.end_date
                ) AS in_pit_index
            FROM daily_clean d
            INNER JOIN eligible_entities ee ON d.entity_id = ee.entity_id
            WHERE d.date BETWEEN CAST('{warmup_start}' AS DATE) AND CAST('{universe.date_end}' AS DATE)
        )
        SELECT {", ".join(select_parts)}
        FROM base b
        {" ".join(join_parts)}
        ORDER BY b.entity_id, b.date
        """

        arrow_tbl = con.sql(sql).to_arrow_table()
        df = pl.from_arrow(arrow_tbl)
    finally:
        con.close()

    # Compute strictly causal ADV20, causal 14-day ATR%, and exact delisting-day flag
    extra_cols = [
        pl.col("dollar_vol")
        .rolling_mean(window_size=20, min_samples=5)
        .over("entity_id")
        .alias("_adv20"),
        (
            (~pl.col("is_active_entity").fill_null(True))
            & (pl.col("date") == pl.col("epoch_end"))
        ).alias("_is_epoch_end"),
    ]
    if "tr_h" in df.columns and "tr_l" in df.columns:
        prev_c = pl.col("tr_c").shift(1).over("entity_id")
        tr_range = pl.max_horizontal(
            (pl.col("tr_h") - pl.col("tr_l")).abs(),
            (pl.col("tr_h") - prev_c).abs(),
            (pl.col("tr_l") - prev_c).abs(),
        )
        extra_cols.append(
            (
                tr_range.rolling_mean(window_size=14, min_samples=5).over("entity_id")
                / pl.when(pl.col("tr_c") > 1e-12).then(pl.col("tr_c")).otherwise(None)
            )
            .clip(0.002, 0.25)
            .alias("_atr14_pct")
        )
    df = df.with_columns(extra_cols)

    # Universe tradability filter (respecting filter_lag_days to prevent subtle open-of-day leakage)
    if universe.filter_lag_days > 0:
        px_cond = (
            pl.col("raw_c").shift(universe.filter_lag_days).over("entity_id")
            >= universe.min_raw_price
        )
        adv_cond = (
            pl.col("_adv20").shift(universe.filter_lag_days).over("entity_id")
            >= universe.min_adv20_usd
        )
    else:
        px_cond = pl.col("raw_c") >= universe.min_raw_price
        adv_cond = pl.col("_adv20") >= universe.min_adv20_usd

    mask_expr = pl.col("in_pit_index") & px_cond.fill_null(False) & adv_cond.fill_null(False)
    if universe.exclude_otc and "otc" in df.columns:
        mask_expr = mask_expr & (~pl.col("otc").fill_null(False))
    if universe.exclude_zero_vol and "is_zero_vol" in df.columns:
        mask_expr = mask_expr & (~pl.col("is_zero_vol").fill_null(False))

    df = df.with_columns(mask_expr.alias("in_universe"))

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
    meta = {
        "rowsLoaded": df.height,
        "entitiesLoaded": df.select(pl.col("entity_id").n_unique()).item(),
        "warmupStart": warmup_start,
        "loadMs": elapsed_ms,
        "cacheHit": False,
    }

    with _CACHE_LOCK:
        _PANEL_CACHE[cache_key] = (df, meta)
        while len(_PANEL_CACHE) > PANEL_CACHE_MAX_ITEMS:
            _PANEL_CACHE.popitem(last=False)

    return df, meta


def load_sp500_benchmark_series(date_start: str, date_end: str) -> pl.DataFrame:
    """
    Compute a REAL total-return dollar-volume-weighted S&P 500 PIT benchmark NAV series
    directly from US_Equity `daily_clean` + `union_pit_intervals_clean` (zero mock data!).
    """
    con = open_readonly_connection()
    try:
        sql = f"""
        WITH sp AS (
            SELECT d.date, d.entity_id, d.tr_c, d.dollar_vol
            FROM daily_clean d
            WHERE d.date BETWEEN CAST('{date_start}' AS DATE) AND CAST('{date_end}' AS DATE)
              AND EXISTS (
                  SELECT 1 FROM union_pit_intervals_clean u
                  WHERE u.entity_id = d.entity_id
                    AND u.index_name = 'SP500'
                    AND d.date BETWEEN u.start_date AND u.end_date
              )
        ),
        rets AS (
            SELECT
                date,
                entity_id,
                tr_c / NULLIF(LAG(tr_c) OVER (PARTITION BY entity_id ORDER BY date), 0) - 1.0 AS ret,
                LAG(dollar_vol) OVER (PARTITION BY entity_id ORDER BY date) AS w_prev
            FROM sp
        )
        SELECT
            date,
            COALESCE(
                SUM(CASE WHEN ret IS NOT NULL AND ABS(ret) < 0.8 AND w_prev > 0 THEN ret * SQRT(w_prev) ELSE 0 END)
                / NULLIF(SUM(CASE WHEN ret IS NOT NULL AND ABS(ret) < 0.8 AND w_prev > 0 THEN SQRT(w_prev) ELSE 0 END), 0),
                0.0
            ) AS bench_ret
        FROM rets
        GROUP BY date
        ORDER BY date
        """
        df = pl.from_arrow(con.sql(sql).to_arrow_table())
    finally:
        con.close()

    return df.with_columns((1.0 + pl.col("bench_ret")).cum_prod().alias("bench_nav"))
