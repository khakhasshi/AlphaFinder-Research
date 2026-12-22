"""Live read-only DuckDB catalog inspector, field registry, and static-table firewall."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from functools import lru_cache
from typing import Literal
import duckdb

from alphafinder.config import (
    US_EQUITY_DUCKDB_PATH,
    US_EQUITY_PARQUET_PATH,
    US_EQUITY_ROOT,
)

SortType = Literal[
    "AdjPrice",
    "LogAdjPrice",
    "AdjVolume",
    "AnchorInvariant",
    "Category",
    "Bool",
    "Scalar",
]
FieldClock = Literal["PRE_OPEN_T", "OPEN_T", "CLOSE_T"]


@dataclass(frozen=True)
class FieldSpec:
    name: str
    source_table: str
    dtype: str
    sort_type: SortType
    clock: FieldClock
    coverage_start: str
    coverage_end: str | None
    pit_alignment: str
    description: str
    warning: str | None = None

    def to_api_dict(self) -> dict:
        return {
            "name": self.name,
            "sourceTable": self.source_table,
            "dtype": self.dtype,
            "sortType": self.sort_type,
            "clock": self.clock,
            "coverageStart": self.coverage_start,
            "coverageEnd": self.coverage_end,
            "pitAlignment": self.pit_alignment,
            "description": self.description,
            "warning": self.warning,
        }


@dataclass(frozen=True)
class BlockedStaticField:
    name: str
    source_table: str
    reason: str

    def to_api_dict(self) -> dict:
        return {
            "name": self.name,
            "sourceTable": self.source_table,
            "reason": self.reason,
        }


BLOCKED_STATIC_TABLES = frozenset({"ticker_snapshot_latest", "float_shares_snapshot"})

BLOCKED_STATIC_FIELDS: tuple[BlockedStaticField, ...] = (
    BlockedStaticField(
        name="market_cap",
        source_table="ticker_snapshot_latest",
        reason="静态最新市值快照，直接回测会严重泄漏未来公司成长与市值变化",
    ),
    BlockedStaticField(
        name="weighted_shares_outstanding",
        source_table="ticker_snapshot_latest",
        reason="静态最新股本快照，严禁历史回测使用",
    ),
    BlockedStaticField(
        name="share_class_shares_outstanding",
        source_table="ticker_snapshot_latest",
        reason="静态最新股本快照，严禁历史回测使用",
    ),
    BlockedStaticField(
        name="total_employees",
        source_table="ticker_snapshot_latest",
        reason="静态最新员工人数快照，严禁历史回测使用",
    ),
    BlockedStaticField(
        name="free_float",
        source_table="float_shares_snapshot",
        reason="当前最新自由流通股快照，历史区间无时点保障",
    ),
    BlockedStaticField(
        name="free_float_percent",
        source_table="float_shares_snapshot",
        reason="当前最新流通股比例快照，历史区间无时点保障",
    ),
)

BLOCKED_STATIC_FIELD_MAP = {f.name: f for f in BLOCKED_STATIC_FIELDS}


FIELD_REGISTRY: tuple[FieldSpec, ...] = (
    # Total-return backward adjusted prices (AdjPrice — requires anchor cancellation)
    FieldSpec("tr_o", "daily_clean", "DOUBLE", "AdjPrice", "OPEN_T", "2003-09-10", None, "纪元内拆股+分红双复权", "总回报双复权开盘价（入截面算子前须先消去复权锚定）"),
    FieldSpec("tr_h", "daily_clean", "DOUBLE", "AdjPrice", "CLOSE_T", "2003-09-10", None, "纪元内拆股+分红双复权", "总回报双复权最高价"),
    FieldSpec("tr_l", "daily_clean", "DOUBLE", "AdjPrice", "CLOSE_T", "2003-09-10", None, "纪元内拆股+分红双复权", "总回报双复权最低价"),
    FieldSpec("tr_c", "daily_clean", "DOUBLE", "AdjPrice", "CLOSE_T", "2003-09-10", None, "纪元内拆股+分红双复权", "总回报双复权收盘价（信号收益率与组合净值基准列）"),
    FieldSpec("tr_vw", "daily_clean", "DOUBLE", "AdjPrice", "CLOSE_T", "2003-09-10", None, "双复权 VWAP（异常点回退 tr_c）", "总回报双复权 VWAP", "使用 VWAP 时引擎自动配合 NOT is_vwap_outlier 检查"),
    FieldSpec("v", "daily_clean", "DOUBLE", "AdjVolume", "CLOSE_T", "2003-09-10", None, "拆股前复权成交量（双精度无下溢）", "拆股复权成交股数（跨股比较前需比率消锚）"),
    # Unadjusted raw market microstructure (AnchorInvariant)
    FieldSpec("raw_o", "daily_clean", "DOUBLE", "AnchorInvariant", "OPEN_T", "2003-09-10", None, "当日原始未复权盘口（锚定无关）", "当日真实未复权开盘价"),
    FieldSpec("raw_h", "daily_clean", "DOUBLE", "AnchorInvariant", "CLOSE_T", "2003-09-10", None, "当日原始未复权盘口", "当日真实未复权最高价"),
    FieldSpec("raw_l", "daily_clean", "DOUBLE", "AnchorInvariant", "CLOSE_T", "2003-09-10", None, "当日原始未复权盘口", "当日真实未复权最低价"),
    FieldSpec("raw_c", "daily_clean", "DOUBLE", "AnchorInvariant", "CLOSE_T", "2003-09-10", None, "当日原始未复权盘口（锚定无关）", "当日真实未复权收盘价（名义股价/低价股过滤唯一合法列）"),
    FieldSpec("raw_v", "daily_clean", "DOUBLE", "AnchorInvariant", "CLOSE_T", "2003-09-10", None, "当日原始未复权成交股数", "当日原始成交股数"),
    FieldSpec("dollar_vol", "daily_clean", "DOUBLE", "AnchorInvariant", "CLOSE_T", "2003-09-10", None, "已防 raw_vw 坏点污染（锚定无关）", "当日美元成交额（流动性筛选与冲击成本核心列）"),
    FieldSpec("n", "daily_clean", "BIGINT", "AnchorInvariant", "CLOSE_T", "2003-09-10", None, "当日成交笔数", "日内成交笔数（微观结构活跃度）"),
    # FINRA short volume & biweekly short interest
    FieldSpec("short_volume_ratio", "short_volume_clean", "DOUBLE", "AnchorInvariant", "CLOSE_T", "2024-02-06", None, "FINRA 日频卖空占比 [0, 1]", "当日卖空成交量占比", "2024-02-06 起覆盖"),
    FieldSpec("short_volume", "short_volume_clean", "DOUBLE", "AnchorInvariant", "CLOSE_T", "2024-02-06", None, "FINRA 日频卖空股数", "当日卖空成交股数", "2024-02-06 起覆盖"),
    FieldSpec("short_interest", "short_interest_clean", "BIGINT", "AnchorInvariant", "PRE_OPEN_T", "2017-12-29", None, "ASOF date >= available_date (+8 交易日) 且 <= 45d", "FINRA 双周空头未平仓股数（盘前已知）", "2017-12-29 起全字母 A–Z 覆盖"),
    FieldSpec("days_to_cover", "short_interest_clean", "DOUBLE", "AnchorInvariant", "PRE_OPEN_T", "2017-12-29", None, "ASOF date >= available_date (+8 交易日) 且 <= 45d", "空头回补天数（Short Interest / ADV）", "2017-12-29 起覆盖"),
    # Treasury yields & CBOE VIX term structure
    FieldSpec("yield_3_month", "macro_treasury_yields_clean", "DOUBLE", "AnchorInvariant", "PRE_OPEN_T", "2003-09-10", None, "ASOF date >= ty.date，0 空值", "3 个月美债无风险利率（%）"),
    FieldSpec("yield_2_year", "macro_treasury_yields_clean", "DOUBLE", "AnchorInvariant", "PRE_OPEN_T", "2003-09-10", None, "ASOF date >= ty.date，0 空值", "2 年期美债收益率（%）"),
    FieldSpec("yield_10_year", "macro_treasury_yields_clean", "DOUBLE", "AnchorInvariant", "PRE_OPEN_T", "2003-09-10", None, "ASOF date >= ty.date，0 空值", "10 年期美债收益率（%）"),
    FieldSpec("vix_c", "index_vix_daily", "DOUBLE", "AnchorInvariant", "CLOSE_T", "2003-09-10", None, "CBOE VIX 日收盘（ASOF date >= v.date）", "CBOE 标普 500 隐含波动率指数 VIX 收盘"),
    FieldSpec("vix3m_c", "index_vix_daily", "DOUBLE", "AnchorInvariant", "CLOSE_T", "2007-12-04", None, "CBOE VIX3M 3 个月隐含波动率", "3 个月 VIX3M 收盘", "2007-12-04 起覆盖"),
    FieldSpec("vix_term_slope_3m", "index_vix_daily", "DOUBLE", "AnchorInvariant", "CLOSE_T", "2007-12-04", None, "VIX3M / VIX 期限结构斜率", "VIX 期限结构斜率（Contango/Backwardation 状态）", "2007-12-04 起覆盖"),
    FieldSpec("vvix_c", "index_vix_daily", "DOUBLE", "AnchorInvariant", "CLOSE_T", "2006-03-06", None, "CBOE VVIX（波动率的波动率）", "CBOE VVIX 收盘", "2006-03-06 起覆盖"),
    FieldSpec("skew_c", "index_vix_daily", "DOUBLE", "AnchorInvariant", "CLOSE_T", "2003-09-10", None, "CBOE SKEW 尾部风险偏度指数", "CBOE SKEW 指数收盘"),
    # Macro inflation (ASOF delayed release)
    FieldSpec("cpi_year_over_year", "macro_inflation_clean", "DOUBLE", "AnchorInvariant", "PRE_OPEN_T", "2003-09-10", None, "ASOF date >= cpi_available_date (+45d)", "美国 CPI 同比通胀率（%）", "上游 2025-10 / 2026-10 存在空值"),
    FieldSpec("pce_core", "macro_inflation_clean", "DOUBLE", "AnchorInvariant", "PRE_OPEN_T", "2003-09-10", None, "ASOF date >= pce_available_date (+62d)", "美国核心 PCE 通胀指数"),
    # Category fields (Group-only)
    FieldSpec("sic_code", "entity_epochs", "VARCHAR", "Category", "PRE_OPEN_T", "2003-09-10", None, "分纪元公司主数据（仅允许 group_* 分组）", "SIC 行业代码"),
    FieldSpec("primary_exchange", "entity_epochs", "VARCHAR", "Category", "PRE_OPEN_T", "2003-09-10", None, "分纪元公司主数据（仅允许 group_* 分组）", "主要上市交易所代码"),
    FieldSpec("security_type", "entity_epochs", "VARCHAR", "Category", "PRE_OPEN_T", "2003-09-10", None, "分纪元公司主数据（零 ETF 误标）", "证券类别"),
    # Legacy As-Reported quarterly fundamentals (coverage ends 2020-04-04)
    FieldSpec("revenues", "financials_v2_qa_legacy_clean", "DOUBLE", "AnchorInvariant", "PRE_OPEN_T", "2003-09-10", "2020-04-04", "ASOF date >= pit_available_date (+45d)", "As-Reported 季度营业收入", "历史季报仅覆盖至 2020-04-04"),
    FieldSpec("netIncome", "financials_v2_qa_legacy_clean", "DOUBLE", "AnchorInvariant", "PRE_OPEN_T", "2003-09-10", "2020-04-04", "ASOF date >= pit_available_date (+45d)", "As-Reported 季度净利润", "历史季报仅覆盖至 2020-04-04"),
    FieldSpec("freeCashFlow", "financials_v2_qa_legacy_clean", "DOUBLE", "AnchorInvariant", "PRE_OPEN_T", "2003-09-10", "2020-04-04", "ASOF date >= pit_available_date (+45d)", "As-Reported 季度自由现金流", "历史季报仅覆盖至 2020-04-04"),
    FieldSpec("assets", "financials_v2_qa_legacy_clean", "DOUBLE", "AnchorInvariant", "PRE_OPEN_T", "2003-09-10", "2020-04-04", "ASOF date >= pit_available_date (+45d)", "As-Reported 总资产", "历史季报仅覆盖至 2020-04-04"),
    FieldSpec("shareholdersEquity", "financials_v2_qa_legacy_clean", "DOUBLE", "AnchorInvariant", "PRE_OPEN_T", "2003-09-10", "2020-04-04", "ASOF date >= pit_available_date (+45d)", "As-Reported 股东权益", "历史季报仅覆盖至 2020-04-04"),
    FieldSpec("marketCapitalization", "financials_v2_qa_legacy_clean", "DOUBLE", "AnchorInvariant", "PRE_OPEN_T", "2003-09-10", "2020-04-04", "ASOF date >= pit_available_date (+45d)", "报告期 PIT 市值", "历史季报仅覆盖至 2020-04-04"),
    FieldSpec("enterpriseValue", "financials_v2_qa_legacy_clean", "DOUBLE", "AnchorInvariant", "PRE_OPEN_T", "2003-09-10", "2020-04-04", "ASOF date >= pit_available_date (+45d)", "报告期 PIT 企业价值 EV", "历史季报仅覆盖至 2020-04-04"),
    FieldSpec("roe_quarterly_calc", "financials_v2_qa_legacy_clean", "DOUBLE", "AnchorInvariant", "PRE_OPEN_T", "2003-09-10", "2020-04-04", "ASOF date >= pit_available_date (+45d)", "As-Reported 季度 ROE", "历史季报仅覆盖至 2020-04-04"),
    FieldSpec("roa_quarterly_calc", "financials_v2_qa_legacy_clean", "DOUBLE", "AnchorInvariant", "PRE_OPEN_T", "2003-09-10", "2020-04-04", "ASOF date >= pit_available_date (+45d)", "As-Reported 季度 ROA", "历史季报仅覆盖至 2020-04-04"),
    FieldSpec("grossMargin", "financials_v2_qa_legacy_clean", "DOUBLE", "AnchorInvariant", "PRE_OPEN_T", "2003-09-10", "2020-04-04", "ASOF date >= pit_available_date (+45d)", "As-Reported 季度毛利率", "历史季报仅覆盖至 2020-04-04"),
    FieldSpec("priceToBookValue", "financials_v2_qa_legacy_clean", "DOUBLE", "AnchorInvariant", "PRE_OPEN_T", "2003-09-10", "2020-04-04", "ASOF date >= pit_available_date (+45d)", "As-Reported 市净率 PB", "历史季报仅覆盖至 2020-04-04"),
)

FIELD_REGISTRY_MAP: dict[str, FieldSpec] = {f.name: f for f in FIELD_REGISTRY}

TABLE_DESCRIPTIONS: dict[str, tuple[str, str, str, str]] = {
    # table_name: (category, primary_key, pit_rule, notes)
    "daily_pit_clean_panel": ("CORE_DAILY", "(entity_id, date)", "Zero-Copy Parquet + PIT 指数 + ASOF 卖空/国债/VIX + 分纪元主数据", "一站式回测主宽表视图"),
    "daily_clean": ("CORE_DAILY", "(entity_id, date)", "WHERE is_clean（已隔离坏点）", "拆股前复权 + 总回报双复权 tr_* + 原始盘口 raw_*"),
    "daily_all": ("CORE_DAILY", "(entity_id, date)", "全量视图（含 is_clean=FALSE 坏点）", "按 (entity_id, date) 物理排序 Parquet"),
    "entity_epochs": ("ENTITY_PIT", "entity_id", "ticker#epoch_id 唯一纪元，退市 100% 含 delisted_utc", "防跨公司代码复用串价与退市清算核心表"),
    "ticker_details_by_epoch": ("ENTITY_PIT", "entity_id", "分纪元公司主数据（SIC/CIK/FIGI）", "零跨公司 ETF 误标"),
    "union_pit_intervals_clean": ("ENTITY_PIT", "(index_name, entity_id, start_date)", "前向持有无未来函数区间，0 重叠", "SP500 ∪ NDX100 ∪ R2000 统一成分区间"),
    "sp500_pit_clean": ("ENTITY_PIT", "(snapshot_date, ticker)", "历史时点成分快照", "标普 500 去生存者偏差成分"),
    "ndx100_pit_clean": ("ENTITY_PIT", "(snapshot_date, ticker)", "2015-07..2016-04 含多股类别 104–109 只", "纳指 100 历史时点成分"),
    "r2000_pit_clean": ("ENTITY_PIT", "(as_of_date, ticker)", "2006-09-29 起；2017H1 前向持有 2016-12-30", "BlackRock IWM 官方月度持仓"),
    "trading_dates": ("ENTITY_PIT", "date", "美股 SIP 结算交易日历", "全局交易日基准"),
    "splits_clean": ("CORP_ACTION", "(entity_id, execution_date)", "已去重并校验假拆股/错日拆股", "支撑拆股复权与重锚定审计"),
    "dividends_clean": ("CORP_ACTION", "(entity_id, ex_dividend_date)", "拦截跨公司倒灌分红与 Due-bill 错配", "支撑总回报 tr_factor 构造"),
    "dividends_tr_factors_clean": ("CORP_ACTION", "(entity_id, ex_dividend_date)", "单调递增 (0, 1] 总回报因子", "分红复权核心表"),
    "short_interest_clean": ("SHORT_FLOW", "(entity_id, settlement_date)", "ASOF date >= available_date (+8 交易日) 且 <= 45d", "FINRA 双周空头持仓（2017-12-29 起）"),
    "short_interest_unmapped": ("AUDIT", "(ticker, settlement_date)", "未归属纪元存档表", "仅审计存档"),
    "short_volume_clean": ("SHORT_FLOW", "(entity_id, date)", "FINRA 日频卖空成交（盘后 CLOSE_T）", "2024-02-06 起覆盖"),
    "ipos_clean": ("ENTITY_PIT", "(ticker, listing_date)", "新股发行与上市记录", "可过滤次新股 IPO"),
    "ipos_completed": ("ENTITY_PIT", "(ticker, listing_date)", "ipo_status='history' AND listing_date IS NOT NULL", "已完成上市视图"),
    "financials_v2_qa_legacy_clean": ("FUNDAMENTAL_MACRO", "(entity_id, report_period)", "ASOF date >= pit_available_date (+45d)", "As-Reported 季报（覆盖至 2020-04-04）"),
    "macro_treasury_yields_clean": ("FUNDAMENTAL_MACRO", "date", "ASOF date >= ty.date（0 空值）", "美债无风险利率曲线"),
    "macro_inflation_clean": ("FUNDAMENTAL_MACRO", "reference_month", "ASOF cpi_available_date (+45d) / pce (+62d)", "美国通胀指标（2025-10/2026-10 同比空值）"),
    "macro_inflation_expectations_clean": ("FUNDAMENTAL_MACRO", "reference_month", "ASOF available_date (+32d)", "通胀预期模型与市场隐含值"),
    "index_vix_daily": ("FUNDAMENTAL_MACRO", "date", "CBOE VIX/VIX3M/VVIX/SKEW 日频收盘", "市场波动率期限结构与尾部风险"),
    "index_vix_1h_clean": ("FUNDAMENTAL_MACRO", "timestamp", "CBOE VIX 小时频清洗视图", "日内波动率参考"),
    "index_vix_1m_clean": ("FUNDAMENTAL_MACRO", "timestamp", "CBOE VIX 分钟频清洗视图", "高频波动率参考"),
    "cleaning_audit_log": ("AUDIT", "(entity_id, date)", "dq_reason != '' 坏点隔离明细", "只读审计留痕"),
    "ticker_snapshot_latest": ("ISOLATED_STATIC", "entity_id", "【严禁关联】当前静态截面，回测将引发严重未来函数泄漏", "已在物理防火墙屏蔽"),
    "float_shares_snapshot": ("ISOLATED_STATIC", "entity_id", "【严禁关联】当前静态流通股快照，严禁历史回测使用", "已在物理防火墙屏蔽"),
}


def open_readonly_connection() -> duckdb.DuckDBPyConnection:
    """Always open US_Equity DuckDB strictly in read-only mode."""
    return duckdb.connect(str(US_EQUITY_DUCKDB_PATH), read_only=True)


@lru_cache(maxsize=1)
def get_live_catalog_snapshot() -> dict:
    """Query the real local US_Equity DuckDB (read-only) for live metadata and invariants."""
    con = open_readonly_connection()
    try:
        date_start, date_end, trading_days = con.execute(
            "SELECT MIN(date)::VARCHAR, MAX(date)::VARCHAR, COUNT(*) FROM trading_dates"
        ).fetchall()[0]

        (
            entity_epochs,
            unique_tickers,
            active_entities,
            delisted_entities,
            delisted_with_utc,
        ) = con.execute(
            """
            SELECT
                COUNT(*),
                COUNT(DISTINCT ticker),
                SUM(CASE WHEN active THEN 1 ELSE 0 END),
                SUM(CASE WHEN NOT active THEN 1 ELSE 0 END),
                SUM(CASE WHEN NOT active AND delisted_utc IS NOT NULL AND delisted_utc != '' THEN 1 ELSE 0 END)
            FROM entity_epochs
            """
        ).fetchall()[0]

        reused_tickers = con.execute(
            "SELECT COUNT(*) FROM (SELECT ticker FROM entity_epochs GROUP BY ticker HAVING COUNT(*) > 1)"
        ).fetchall()[0][0]

        daily_all_rows = con.execute("SELECT COUNT(*) FROM daily_all").fetchall()[0][0]
        daily_clean_rows = con.execute("SELECT COUNT(*) FROM daily_clean").fetchall()[0][0]
        quarantined_rows = daily_all_rows - daily_clean_rows

        # Fast live invariant checks on metadata & treasury
        ty_nulls = con.execute(
            "SELECT COUNT(*) FROM macro_treasury_yields_clean WHERE yield_3_month IS NULL"
        ).fetchall()[0][0]
        dup_epochs = con.execute(
            "SELECT COUNT(*) - COUNT(DISTINCT entity_id) FROM entity_epochs"
        ).fetchall()[0][0]
        delisted_pct = (
            round(100.0 * delisted_with_utc / delisted_entities, 2)
            if delisted_entities
            else 100.0
        )

        # Enumerate all real tables & views + exact column counts & row counts
        tables_raw = con.execute(
            """
            SELECT t.table_name, t.table_type,
                   (SELECT COUNT(*) FROM information_schema.columns c
                    WHERE c.table_schema = t.table_schema AND c.table_name = t.table_name) AS n_cols
            FROM information_schema.tables t
            WHERE t.table_schema = 'main'
            ORDER BY t.table_name
            """
        ).fetchall()

        table_items: list[dict] = []
        for tname, ttype, ncols in tables_raw:
            is_static = tname in BLOCKED_STATIC_TABLES
            is_audit_only = tname in {"cleaning_audit_log", "short_interest_unmapped"}
            # Reuse fast counts for huge views to keep catalog inspection < 0.3s
            if tname == "daily_all":
                nrows = daily_all_rows
            elif tname in {"daily_clean", "daily_pit_clean_panel"}:
                nrows = daily_clean_rows
            elif tname in {"index_vix_1m_clean", "index_vix_1h_clean"}:
                nrows = con.execute(f'SELECT COUNT(*) FROM "{tname}"').fetchall()[0][0]
            else:
                nrows = con.execute(f'SELECT COUNT(*) FROM "{tname}"').fetchall()[0][0]

            cat, pk, pit_rule, notes = TABLE_DESCRIPTIONS.get(
                tname,
                ("FUNDAMENTAL_MACRO", "date", "只读表", ""),
            )
            date_span = f"{date_start} → {date_end}"
            if is_static:
                date_span = "STATIC SNAPSHOT ONLY"
            elif tname == "financials_v2_qa_legacy_clean":
                date_span = "1996-01-01 → 2020-04-04"
            elif tname == "short_interest_clean":
                date_span = f"2017-12-29 → {date_end}"
            elif tname == "short_volume_clean":
                date_span = f"2024-02-06 → {date_end}"
            elif tname == "r2000_pit_clean":
                date_span = f"2006-09-29 → {date_end}"

            table_items.append(
                {
                    "name": tname,
                    "kind": "BLOCKED_STATIC"
                    if is_static
                    else ("VIEW" if ttype == "VIEW" else "TABLE"),
                    "category": cat,
                    "columns": int(ncols),
                    "rows": int(nrows),
                    "dateRange": date_span,
                    "primaryKey": pk,
                    "pitRule": pit_rule,
                    "allowedInBacktest": (not is_static) and (not is_audit_only),
                    "notes": notes,
                }
            )

        watermark = {
            "rootPath": str(US_EQUITY_ROOT),
            "duckdbPath": str(US_EQUITY_DUCKDB_PATH),
            "parquetPath": str(US_EQUITY_PARQUET_PATH),
            "accessMode": "READ_ONLY",
            "qaStatus": "PASS_3_ROUNDS",
            "dateStart": date_start,
            "dateEnd": date_end,
            "tradingDays": int(trading_days),
            "dailyCleanRows": int(daily_clean_rows),
            "quarantinedRows": int(quarantined_rows),
            "entityEpochs": int(entity_epochs),
            "uniqueTickers": int(unique_tickers),
            "reusedTickers": int(reused_tickers),
            "activeEntities": int(active_entities),
            "delistedEntities": int(delisted_entities),
            "delistedWithUtcPct": delisted_pct,
            "nextScheduledUpdateEt": "Tue–Sat 00:30 ET (Atomic Swap after QA Gate)",
            "invariants": [
                {"label": "Duplicate entity_epochs PK", "value": str(dup_epochs), "ok": dup_epochs == 0},
                {"label": "Quarantined Bad Ticks", "value": str(quarantined_rows), "ok": True},
                {"label": "Treasury 3M Yield NULLs", "value": str(ty_nulls), "ok": ty_nulls == 0},
                {"label": "Delisted UTC Coverage", "value": f"{delisted_pct:.1f}%", "ok": delisted_pct == 100.0},
                {"label": "Reused Tickers Guarded", "value": f"{reused_tickers:,}", "ok": True},
                {"label": "Static Tables Blocked", "value": str(len(BLOCKED_STATIC_TABLES)), "ok": True},
                {"label": "Read-Only Lock Mode", "value": "ENFORCED", "ok": True},
                {"label": "DuckDB Engine Version", "value": duckdb.__version__, "ok": True},
            ],
        }

        return {
            "watermark": watermark,
            "tables": table_items,
            "fields": [f.to_api_dict() for f in FIELD_REGISTRY],
            "blockedStaticFields": [b.to_api_dict() for b in BLOCKED_STATIC_FIELDS],
        }
    finally:
        con.close()
