"""
Declarative Specialist Pod Worker Specifications (W1..W7) & 4-Tier Data Generations.

Each WorkerSpec strictly isolates:
- Allowed field whitelist (hard-enforced in Gate 5)
- Required domain fields & ablation target fields (prevents fake domain dressing)
- Dedicated L1/L2/L3/L4 date splits matching US_Equity heterogeneous coverage boundaries
- Operator preferences, complexity cap, turnover & cost-breakeven gates
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Literal


@dataclass(frozen=True)
class DataGenerationSplits:
    generation_id: str
    l1_train_start: str
    l1_train_end: str
    l2_val_start: str
    l2_val_end: str
    l3_holdout_start: str
    l3_holdout_end: str
    l4_vault_start: str
    l4_vault_end: str
    embargo_days: int = 5


UNIVERSE_TIERS: dict[str, tuple[str, ...]] = {
    "LARGE_CAP_CORE": ("SP500", "NDX100"),
    "BROAD_US": ("SP500", "NDX100", "R2000"),
}


@dataclass(frozen=True)
class WorkerSpec:
    worker_id: str
    name: str
    subtitle: str
    domain_role: Literal["ALPHA_POD", "COMBINER_POD", "RISK_OVERLAY_POD"]
    description: str
    default_enabled: bool
    default_budget: int
    max_consecutive_failures: int
    allowed_fields: tuple[str, ...]
    required_any_fields: tuple[str, ...]
    ablation_fields: tuple[str, ...]  # Neutralized in Gate 5 to prove genuine contribution (<0.85 corr)
    preferred_operators: tuple[str, ...]
    min_window_required: int | None
    max_ast_operators: int
    min_l1_abs_ic: float
    min_l1_abs_tstat: float
    min_breakeven_bps: float
    max_daily_turnover: float
    max_size_corr: float
    max_cross_pod_corr: float
    min_era_consistency: float
    min_cliff_retention: float
    indices: tuple[str, ...]
    splits: DataGenerationSplits
    seed_hypotheses: tuple[tuple[str, str], ...]  # (hypothesis, starter_dsl)
    min_net_ls_sharpe: float = 0.0
    require_sp500_positive: bool = True

    def to_api_dict(self) -> dict:
        return {
            "workerId": self.worker_id,
            "name": self.name,
            "subtitle": self.subtitle,
            "domainRole": self.domain_role,
            "description": self.description,
            "defaultEnabled": self.default_enabled,
            "defaultBudget": self.default_budget,
            "maxConsecutiveFailures": self.max_consecutive_failures,
            "allowedFields": list(self.allowed_fields),
            "requiredAnyFields": list(self.required_any_fields),
            "ablationFields": list(self.ablation_fields),
            "preferredOperators": list(self.preferred_operators),
            "minWindowRequired": self.min_window_required,
            "maxAstOperators": self.max_ast_operators,
            "thresholds": {
                "minL1AbsIc": self.min_l1_abs_ic,
                "minL1AbsTstat": self.min_l1_abs_tstat,
                "minBreakevenBps": self.min_breakeven_bps,
                "minNetLsSharpe": self.min_net_ls_sharpe,
                "requireSp500Positive": self.require_sp500_positive,
                "maxDailyTurnover": self.max_daily_turnover,
                "maxSizeCorr": self.max_size_corr,
                "maxCrossPodCorr": self.max_cross_pod_corr,
                "minEraConsistency": self.min_era_consistency,
                "minCliffRetention": self.min_cliff_retention,
            },
            "indices": list(self.indices),
            "splits": asdict(self.splits),
        }


# Standard Full-History US_Equity Generation (Price / Vol / Gap Pods)
GEN_STANDARD_2012_2026 = DataGenerationSplits(
    generation_id="us_eq_std_v1_2012_2026",
    l1_train_start="2012-01-03",
    l1_train_end="2018-12-31",
    l2_val_start="2019-01-02",
    l2_val_end="2021-12-31",
    l3_holdout_start="2022-01-03",
    l3_holdout_end="2024-06-28",
    l4_vault_start="2024-07-01",
    l4_vault_end="2026-11-25",
    embargo_days=5,
)

# FINRA Short-Interest Generation (short_interest_clean begins 2017-12-29)
GEN_SHORT_FLOW_2018_2026 = DataGenerationSplits(
    generation_id="us_eq_short_v1_2018_2026",
    l1_train_start="2018-02-01",
    l1_train_end="2021-12-31",
    l2_val_start="2022-01-03",
    l2_val_end="2023-12-29",
    l3_holdout_start="2024-01-02",
    l3_holdout_end="2025-06-30",
    l4_vault_start="2025-07-01",
    l4_vault_end="2026-11-25",
    embargo_days=5,
)

# Legacy As-Reported Fundamental Generation (financials_v2_qa_legacy_clean ends 2020-04-04)
GEN_FUNDAMENTAL_2008_2020 = DataGenerationSplits(
    generation_id="us_eq_fund_v1_2008_2020",
    l1_train_start="2008-01-02",
    l1_train_end="2014-12-31",
    l2_val_start="2015-01-02",
    l2_val_end="2017-12-29",
    l3_holdout_start="2018-01-02",
    l3_holdout_end="2019-06-28",
    l4_vault_start="2019-07-01",
    l4_vault_end="2020-04-03",
    embargo_days=5,
)


WORKER_SPECS: tuple[WorkerSpec, ...] = (
    WorkerSpec(
        worker_id="W1_MOMENTUM",
        name="W1 · 动量与趋势 Pod",
        subtitle="Momentum & Trend Persistence",
        domain_role="ALPHA_POD",
        description="专注中短期趋势延续、波动调整动量、线性趋势斜率与拟合优度、上涨日条件均值与连胜强度。",
        default_enabled=True,
        default_budget=8,
        max_consecutive_failures=5,
        allowed_fields=("tr_c", "tr_h", "tr_l", "dollar_vol", "sic_code"),
        required_any_fields=("tr_c",),
        ablation_fields=(),
        preferred_operators=(
            "returns",
            "ts_ewm",
            "ts_decay_linear",
            "ts_slope",
            "ts_rsquare",
            "ts_streak",
            "ts_mean_if",
            "ts_sum",
            "ts_std",
            "group_zscore",
            "winsor_mad",
        ),
        min_window_required=10,
        max_ast_operators=12,
        min_l1_abs_ic=0.0020,
        min_l1_abs_tstat=1.6,
        min_breakeven_bps=1.5,
        max_daily_turnover=0.35,
        max_size_corr=0.40,
        max_cross_pod_corr=0.70,
        min_era_consistency=0.55,
        min_cliff_retention=0.60,
        indices=("SP500", "NDX100", "R2000"),
        splits=GEN_STANDARD_2012_2026,
        seed_hypotheses=(
            (
                "中长期波动调整动量（剔除近 5 日短期反转噪音）并做行业中性化",
                "r = returns(tr_c, 1); mom = ts_sum(r, 60) - ts_sum(r, 5); vol = ts_std(r, 20); winsor_mad(group_zscore(mom / (vol + 1e-6), sic_code), 3.0)",
            ),
            (
                "高拟合优度平滑趋势：用 R² 加权 40 日指数衰减收益率以过滤高噪声伪突破",
                "r = returns(tr_c, 1); trend = ts_ewm(r, 40) * ts_rsquare(ts_sum(r, 20), 20); winsor_mad(group_zscore(rank(trend), sic_code), 3.0)",
            ),
            (
                "上涨日收益质量与持续度：结合 30 日条件上涨均值与趋势衰减动量",
                "r = returns(tr_c, 1); up_m = ts_mean_if(r, gt(r, 0), 30); dec = ts_decay_linear(r, 30); winsor_mad(group_zscore(rank(dec) - 0.5 * rank(up_m), sic_code), 3.0)",
            ),
            (
                "中长周期相对 60 日极值位置平滑（低换手趋势强弱）",
                "pos = ts_ewm(ts_rank(tr_c, 60), 10); winsor_mad(group_zscore(pos, sic_code), 3.0)",
            ),
        ),
    ),
    WorkerSpec(
        worker_id="W2_REVERSAL",
        name="W2 · 均值回归与反转 Pod",
        subtitle="Overreaction & Mean Reversion",
        domain_role="ALPHA_POD",
        description="专注短期过度反应修复、稳健 Z-Score 偏离、相对峰值回撤修复与下跌条件冲击回吐。",
        default_enabled=True,
        default_budget=8,
        max_consecutive_failures=5,
        allowed_fields=("tr_c", "tr_h", "tr_l", "dollar_vol", "sic_code"),
        required_any_fields=("tr_c",),
        ablation_fields=(),
        preferred_operators=(
            "returns",
            "ts_robust_zscore",
            "ts_drawdown",
            "ts_bars_since",
            "ts_resi",
            "ts_mean_if",
            "ts_ewm",
            "cs_residual",
            "group_zscore",
            "winsor_mad",
        ),
        min_window_required=None,
        max_ast_operators=12,
        min_l1_abs_ic=0.0020,
        min_l1_abs_tstat=1.6,
        min_breakeven_bps=1.5,
        max_daily_turnover=0.55,
        max_size_corr=0.40,
        max_cross_pod_corr=0.70,
        min_era_consistency=0.55,
        min_cliff_retention=0.60,
        indices=("SP500", "NDX100", "R2000"),
        splits=GEN_STANDARD_2012_2026,
        seed_hypotheses=(
            (
                "稳健 MAD 标准化 10 日收益率反转（经 3 日 EWM 平滑压低换手并行业中性）",
                "rev = -ts_robust_zscore(returns(tr_c, 10), 20); winsor_mad(group_zscore(ts_ewm(rank(rev), 3), sic_code), 3.0)",
            ),
            (
                "20 日峰值回撤深度与距最近上涨天数交互（捕捉超跌修复）",
                "r = returns(tr_c, 1); dd = ts_drawdown(tr_c, 20); sig = -rank(dd) * rank(ts_ewm(ts_bars_since(gt(r, 0), 15), 3)); winsor_mad(group_zscore(sig, sic_code), 3.0)",
            ),
            (
                "剥离流动性规模后的 5 日平滑反转（防小盘微结构假信号）",
                "r5 = ts_ewm(returns(tr_c, 5), 3); raw = cs_residual(-rank(r5), rank(log(ts_mean(dollar_vol, 20) + 1))); winsor_mad(group_zscore(raw, sic_code), 3.0)",
            ),
            (
                "下跌日条件幅度过度反应回归（仅统计负收益日的平均冲击）",
                "r = returns(tr_c, 1); dn = ts_mean_if(r, lt(r, 0), 15); winsor_mad(group_zscore(-rank(dn), sic_code), 3.0)",
            ),
        ),
    ),
    WorkerSpec(
        worker_id="W3_VOL_MICRO",
        name="W3 · 波动与量价微结构 Pod",
        subtitle="Volatility, Liquidity & Volume-Price OLS",
        domain_role="ALPHA_POD",
        description="专注低波异象、收益稳健绝对中位差 MAD、量价中心化 OLS 残差/相关性、成交笔数活跃度与尾部偏度。",
        default_enabled=True,
        default_budget=8,
        max_consecutive_failures=5,
        allowed_fields=("tr_c", "tr_h", "tr_l", "dollar_vol", "v", "n", "raw_c", "sic_code"),
        required_any_fields=("dollar_vol", "v", "n", "tr_h", "tr_l"),
        ablation_fields=("v", "n"),
        preferred_operators=(
            "ts_std",
            "ts_mad",
            "ts_skew",
            "ts_corr_v2",
            "ts_beta",
            "ts_residual",
            "cs_residual",
            "group_rank",
            "group_zscore",
            "winsor_mad",
        ),
        min_window_required=None,
        max_ast_operators=12,
        min_l1_abs_ic=0.0020,
        min_l1_abs_tstat=1.6,
        min_breakeven_bps=1.5,
        max_daily_turnover=0.40,
        max_size_corr=0.35,
        max_cross_pod_corr=0.70,
        min_era_consistency=0.55,
        min_cliff_retention=0.60,
        indices=("SP500", "NDX100", "R2000"),
        splits=GEN_STANDARD_2012_2026,
        seed_hypotheses=(
            (
                "量价中心化相关系数反转（量价背离/放量滞涨预警）且截面剥离成交额规模",
                "r = returns(tr_c, 1); dv_r = dollar_vol / (ts_mean(dollar_vol, 20) + 1); c = ts_corr_v2(r, dv_r, 20); raw = cs_residual(-rank(c), rank(log(ts_mean(dollar_vol, 20) + 1))); winsor_mad(group_zscore(raw, sic_code), 3.0)",
            ),
            (
                "特质低波异象：20 日收益 MAD 绝对中位差（抗单日跳空毛刺）+ 行业与规模中性",
                "r = returns(tr_c, 1); mad20 = ts_mad(r, 20); raw = cs_residual(-rank(mad20), rank(log(ts_mean(dollar_vol, 20) + 1))); winsor_mad(group_zscore(raw, sic_code), 3.0)",
            ),
            (
                "成交量冲击下的收益 OLS 残差（剔除被动放量冲击后的纯净价格信息）",
                "r = returns(tr_c, 1); dv_r = log(dollar_vol / (ts_mean(dollar_vol, 20) + 1) + 0.01); res = ts_ewm(ts_residual(r, dv_r, 20), 5); winsor_mad(group_zscore(rank(res), sic_code), 3.0)",
            ),
            (
                "振幅波动压缩与单笔成交额跃升（微观结构机构建仓代理）",
                "amp = ts_mean((tr_h - tr_l) / (tr_c + 1e-6), 20); avg_trd = dollar_vol / (n + 1); trd_z = ts_robust_zscore(avg_trd, 20); sig = -rank(amp) + 0.4 * rank(trd_z); winsor_mad(group_zscore(sig, sic_code), 3.0)",
            ),
        ),
    ),
    WorkerSpec(
        worker_id="W4_GAP_INTRADAY",
        name="W4 · 隔夜跳空与日内结构 Pod",
        subtitle="Overnight Gap & Intraday VWAP Microstructure",
        domain_role="ALPHA_POD",
        description="专注分离隔夜信息定价（tr_o/delay(tr_c,1)-1）与日内交易消化（tr_c/tr_o-1）及收盘相对 VWAP 位置。",
        default_enabled=True,
        default_budget=6,
        max_consecutive_failures=5,
        allowed_fields=("tr_o", "tr_h", "tr_l", "tr_c", "tr_vw", "dollar_vol", "sic_code"),
        required_any_fields=("tr_o", "tr_vw"),
        ablation_fields=("tr_o", "tr_vw"),
        preferred_operators=(
            "delay",
            "ts_mean",
            "ts_ewm",
            "ts_mean_if",
            "ts_count",
            "where",
            "gt",
            "lt",
            "group_zscore",
            "winsor_mad",
        ),
        min_window_required=None,
        max_ast_operators=12,
        min_l1_abs_ic=0.0020,
        min_l1_abs_tstat=1.6,
        min_breakeven_bps=1.5,
        max_daily_turnover=0.50,
        max_size_corr=0.40,
        max_cross_pod_corr=0.70,
        min_era_consistency=0.55,
        min_cliff_retention=0.60,
        indices=("SP500", "NDX100", "R2000"),
        splits=GEN_STANDARD_2012_2026,
        seed_hypotheses=(
            (
                "隔夜正向动量 vs 日内反转分离（经典美股隔夜/日内收益结构异象）",
                "gap = tr_o / delay(tr_c, 1) - 1; intra = tr_c / tr_o - 1; sig = rank(ts_ewm(gap, 20)) - rank(ts_ewm(intra, 10)); winsor_mad(group_zscore(sig, sic_code), 3.0)",
            ),
            (
                "收盘相对 VWAP 尾盘拉升回吐平滑（识别尾盘情绪追高）",
                "vw_dev = tr_c / tr_vw - 1; sig = -ts_ewm(vw_dev, 10); winsor_mad(group_zscore(rank(sig), sic_code), 3.0)",
            ),
            (
                "阳线日隔夜跳空均值（条件筛选高开高走持续性）",
                "gap = tr_o / delay(tr_c, 1) - 1; cond = gt(tr_c, tr_o); sig = ts_mean_if(gap, cond, 20); winsor_mad(group_zscore(rank(sig), sic_code), 3.0)",
            ),
        ),
    ),
    WorkerSpec(
        worker_id="W5_SHORT_FLOW",
        name="W5 · 卖空拥挤与借券资金流 Pod",
        subtitle="FINRA Short Interest & Squeeze Dynamics (2018+)",
        domain_role="ALPHA_POD",
        description="专注 FINRA 双周空头持仓（2017-12-29 起）变化、回补天数拥挤度与知情卖空信号，独立 2018–2026 时间世代。",
        default_enabled=True,
        default_budget=6,
        max_consecutive_failures=5,
        allowed_fields=("short_interest", "days_to_cover", "tr_c", "dollar_vol", "sic_code"),
        required_any_fields=("short_interest", "days_to_cover"),
        ablation_fields=("short_interest", "days_to_cover"),
        preferred_operators=(
            "returns",
            "ts_robust_zscore",
            "ts_ewm",
            "ts_delta",
            "cs_residual",
            "group_zscore",
            "winsor_mad",
        ),
        min_window_required=None,
        max_ast_operators=12,
        min_l1_abs_ic=0.0020,
        min_l1_abs_tstat=1.5,
        min_breakeven_bps=1.5,
        max_daily_turnover=0.35,
        max_size_corr=0.45,
        max_cross_pod_corr=0.70,
        min_era_consistency=0.55,
        min_cliff_retention=0.55,
        indices=("SP500", "NDX100", "R2000"),
        splits=GEN_SHORT_FLOW_2018_2026,
        seed_hypotheses=(
            (
                "空头持仓边际增仓负面信号（知情卖空增加预示后市承压）+ 行业中性",
                "si_chg = short_interest / (delay(short_interest, 20) + 1) - 1; winsor_mad(group_zscore(-rank(ts_ewm(si_chg, 5)), sic_code), 3.0)",
            ),
            (
                "高回补天数 DTC 偏离度（剥离流动性规模后的空头拥挤度信号）",
                "dtc_z = ts_robust_zscore(days_to_cover, 60); raw = cs_residual(-rank(dtc_z), rank(log(ts_mean(dollar_vol, 20) + 1))); winsor_mad(group_zscore(raw, sic_code), 3.0)",
            ),
            (
                "空头持仓下降叠加趋势企稳（空头回补推动延续）",
                "si_chg = short_interest / (delay(short_interest, 30) + 1) - 1; mom = returns(tr_c, 20); sig = -0.65 * rank(si_chg) + 0.35 * rank(mom); winsor_mad(group_zscore(sig, sic_code), 3.0)",
            ),
        ),
    ),
    WorkerSpec(
        worker_id="W6_FUNDAMENTAL",
        name="W6 · 基本面估值与盈利质量 Pod",
        subtitle="As-Reported PIT Financials (2008..2020-04)",
        domain_role="ALPHA_POD",
        description="专注 As-Reported PIT 季报（PRE_OPEN_T，覆盖至 2020-04-04）盈利收益率、自由现金流、ROE 质量与毛利率改善，禁用高频量价。",
        default_enabled=True,
        default_budget=6,
        max_consecutive_failures=5,
        allowed_fields=(
            "revenues",
            "netIncome",
            "freeCashFlow",
            "assets",
            "shareholdersEquity",
            "marketCapitalization",
            "enterpriseValue",
            "roe_quarterly_calc",
            "roa_quarterly_calc",
            "grossMargin",
            "priceToBookValue",
            "sic_code",
        ),
        required_any_fields=(
            "revenues",
            "netIncome",
            "freeCashFlow",
            "roe_quarterly_calc",
            "grossMargin",
            "priceToBookValue",
        ),
        ablation_fields=(),
        preferred_operators=(
            "ts_delta",
            "ts_mean",
            "rank",
            "zscore",
            "group_zscore",
            "group_rank",
            "winsor_mad",
        ),
        min_window_required=None,
        max_ast_operators=12,
        min_l1_abs_ic=0.0025,
        min_l1_abs_tstat=1.5,
        min_breakeven_bps=2.5,
        max_daily_turnover=0.15,
        max_size_corr=0.45,
        max_cross_pod_corr=0.70,
        min_era_consistency=0.55,
        min_cliff_retention=0.55,
        indices=("SP500", "R2000"),
        splits=GEN_FUNDAMENTAL_2008_2020,
        seed_hypotheses=(
            (
                "盈利收益率 + 自由现金流收益率 + 季度 ROE 行业中性质量价值复合",
                "ep = netIncome / (marketCapitalization + 1e-6); fcf_y = freeCashFlow / (enterpriseValue + 1e-6); sig = 0.4 * rank(ep) + 0.35 * rank(fcf_y) + 0.25 * rank(roe_quarterly_calc); winsor_mad(group_zscore(sig, sic_code), 3.0)",
            ),
            (
                "盈利质量与现金流含金量（FCF/Assets + ROA + 毛利率）行业内排序",
                "fcf_a = freeCashFlow / (assets + 1e-6); sig = 0.4 * rank(fcf_a) + 0.35 * rank(roa_quarterly_calc) + 0.25 * rank(grossMargin); winsor_mad(group_zscore(sig, sic_code), 3.0)",
            ),
            (
                "季度毛利率与 ROE 边际改善（基本面盈利拐点动量）",
                "gm_chg = ts_delta(grossMargin, 63); roe_chg = ts_delta(roe_quarterly_calc, 63); sig = 0.5 * rank(gm_chg) + 0.5 * rank(roe_chg); winsor_mad(group_zscore(sig, sic_code), 3.0)",
            ),
        ),
    ),
    WorkerSpec(
        worker_id="W7_CROSS_COMBINER",
        name="W7 · 跨赛道条件融合 Pod (Phase A2)",
        subtitle="Cross-Pod Dynamic Regime Blending & Risk Overlay",
        domain_role="COMBINER_POD",
        description="自动读取 W1–W5 已入库原子因子表达式，结合 VIX 期限结构与美债利差（vix_term_slope_3m / yield_10_year-yield_3_month）构建动态状态切换融合因子。",
        default_enabled=True,
        default_budget=4,
        max_consecutive_failures=4,
        allowed_fields=(
            "tr_c",
            "tr_h",
            "tr_l",
            "tr_o",
            "tr_vw",
            "v",
            "n",
            "dollar_vol",
            "vix_c",
            "vix_term_slope_3m",
            "yield_10_year",
            "yield_3_month",
            "sic_code",
        ),
        required_any_fields=("vix_c", "vix_term_slope_3m", "yield_10_year"),
        ablation_fields=("vix_c", "vix_term_slope_3m", "yield_10_year"),
        preferred_operators=("where", "gt", "lt", "ts_ewm", "cs_residual", "group_zscore", "winsor_mad"),
        min_window_required=None,
        max_ast_operators=28,
        min_l1_abs_ic=0.0030,
        min_l1_abs_tstat=1.8,
        min_breakeven_bps=2.0,
        max_daily_turnover=0.38,
        max_size_corr=0.40,
        max_cross_pod_corr=0.82,
        min_era_consistency=0.60,
        min_cliff_retention=0.55,
        indices=("SP500", "NDX100", "R2000"),
        splits=GEN_STANDARD_2012_2026,
        seed_hypotheses=(
            (
                "VIX 期限结构状态切换：低恐慌（Contango）偏平滑趋势，高恐慌切换尾盘 VWAP 回吐修复",
                "r = returns(tr_c, 1); trend = rank(ts_ewm(r, 40) * ts_rsquare(ts_sum(r, 20), 20)); vw_rev = rank(-ts_ewm(tr_c / tr_vw - 1, 10)); sig = where(gt(vix_c, 22), 0.75 * vw_rev + 0.25 * trend, 0.75 * trend + 0.25 * vw_rev); winsor_mad(group_zscore(sig, sic_code), 3.0)",
            ),
            (
                "美债利差状态门控：收益率曲线趋平时防御反转，曲线陡峭时偏动量",
                "r = returns(tr_c, 1); trend = rank(ts_ewm(r, 40) * ts_rsquare(ts_sum(r, 20), 20)); rev = rank(-ts_ewm(returns(tr_c, 5), 3)); sig = where(lt(yield_10_year - yield_3_month, 1.0), 0.7 * rev + 0.3 * trend, 0.7 * trend + 0.3 * rev); winsor_mad(group_zscore(sig, sic_code), 3.0)",
            ),
        ),
    ),
)

WORKER_SPEC_MAP: dict[str, WorkerSpec] = {w.worker_id: w for w in WORKER_SPECS}
