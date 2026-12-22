"""Pydantic v2 request contracts matching frontend/src/contracts/api.ts 1-to-1."""

from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field

from alphafinder.data.loader import UniverseSpec


class UniverseRequest(BaseModel):
    indices: list[Literal["SP500", "NDX100", "R2000"]] = Field(
        default_factory=lambda: ["SP500", "NDX100", "R2000"]
    )
    dateStart: str = "2015-01-02"
    dateEnd: str = "2026-11-25"
    minRawPrice: float = 5.0
    minAdv20Usd: float = 5_000_000.0
    excludeOtc: bool = True
    excludeZeroVol: bool = True
    excludeVwapOutliersForVwapExec: bool = True
    filterLagDays: Literal[0, 1] = 1

    def to_spec(self) -> UniverseSpec:
        return UniverseSpec(
            indices=tuple(self.indices),
            date_start=self.dateStart,
            date_end=self.dateEnd,
            min_raw_price=self.minRawPrice,
            min_adv20_usd=self.minAdv20Usd,
            exclude_otc=self.excludeOtc,
            exclude_zero_vol=self.excludeZeroVol,
            exclude_vwap_outliers_for_vwap_exec=self.excludeVwapOutliersForVwapExec,
            filter_lag_days=self.filterLagDays,
        )


class CompileDslRequest(BaseModel):
    source: str
    dateStart: str = "2010-01-04"
    dateEnd: str = "2026-11-25"


class CompileAccountDslRequest(BaseModel):
    source: str


class AuditDslRequest(BaseModel):
    source: str
    universe: UniverseRequest


class ResearchEvaluateRequest(BaseModel):
    factorName: str = "Custom Factor"
    source: str
    universe: UniverseRequest
    trialsCount: int = 1


class TradingSystemConfigRequest(BaseModel):
    direction: Literal["LONG_SHORT", "LONG_ONLY"] = "LONG_SHORT"
    rebalanceFreq: Literal["DAILY", "WEEKLY", "BIWEEKLY", "MONTHLY"] = "WEEKLY"
    topKLong: int = 60
    topKShort: int = 60
    dropoutBufferPct: float = 20.0
    enableExitDsl: bool = True
    # Composable Exit Policy (Step-Event V2)
    hardStopLossPct: float | None = -0.10
    fixedTakeProfitPct: float | None = None
    trailingStopPct: float | None = -0.12
    atrStopMultiple: float | None = None
    atrTakeProfitMultiple: float | None = None
    atrTrailingMultiple: float | None = None
    breakEvenActivationPct: float | None = None
    timeStopSessions: int | None = None
    intrabarConflictPolicy: Literal["conservative", "optimistic"] = "conservative"
    minHoldDays: int = 5
    # Module C: Money Management / Sizing
    enableSizingModule: bool = True
    sizingMethod: Literal[
        "EQUAL_WEIGHT",
        "RANK_WEIGHT",
        "INVERSE_VOL_20D",
        "RISK_PARITY",
        "HALF_KELLY",
        "ATR_RISK",
        "ROBUST_RISK_BUDGET",
    ] = "INVERSE_VOL_20D"
    maxSingleWeightPct: float = 3.0
    riskPerPositionPct: float = 1.0
    # Module D: Account Risk Manager + Stateful Circuit Breaker
    enableRiskModule: bool = True
    enableDrawdownThrottle: bool = True
    ddThrottleStartPct: float = -0.08
    ddThrottleScale: float = 0.50
    portfolioStopDrawdownPct: float | None = None
    portfolioDailyLossPct: float | None = None
    riskCooldownSessions: int = 10
    enableVolTarget: bool = True
    targetAnnVolPct: float = 11.0
    enableMacroRegimeOverlay: bool = True
    maxSectorWeightPct: float = 20.0
    maxAdvParticipationPct: float = 2.0
    maxDailyTurnoverPct: float = 30.0
    cashBufferPct: float = 0.0
    accountRiskDsl: str = "1.0"
    # Module E: Execution, Broker Fee Profile & Delisting Liquidation
    execPriceMode: Literal["NEXT_OPEN", "NEXT_SAFE_VWAP", "NEXT_CLOSE"] = "NEXT_OPEN"
    feeProfile: Literal["BPS_LINEAR", "IBKR_PRO_FIXED"] = "BPS_LINEAR"
    commissionBps: float = 1.0
    fixedSlippageBps: float = 3.0
    impactCoeffK: float = 0.18
    borrowCostBpsAnn: float = 65.0
    useYield3mForCash: bool = True
    delistingHaircutPct: float = -15.0


class TradingBacktestRequest(BaseModel):
    dslModules: dict[str, str]
    universe: UniverseRequest
    config: TradingSystemConfigRequest


class SaveProjectRequest(BaseModel):
    fileName: str
    project: dict[str, Any]
