"""FastAPI Server for AlphaResearcher Multi-Pod Factor Mining System (Port 8001)."""

from __future__ import annotations

import math
from typing import Any, Literal
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from alphafinder_research.combiner import (
    export_composite_alpha_to_afproj,
    run_multi_sleeve_internal_crossing,
)
from alphafinder_research.orchestrator import ORCHESTRATOR


def _clean_json(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else 0.0
    if isinstance(obj, dict):
        return {k: _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean_json(v) for v in obj]
    return obj


app = FastAPI(
    title="AlphaResearcher Multi-Pod Factor Mining API",
    version="0.2.0",
    description="Dedicated Multi-Pod LLM Specialist Factor Research Orchestrator (Port 8001 / Web 5174)",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PodConfigPatch(BaseModel):
    enabled: bool | None = None
    budget: int | None = None
    universeTier: Literal["LARGE_CAP_CORE", "BROAD_US"] | None = None
    strictCostGate: bool | None = None


class StartRequest(BaseModel):
    workerIds: list[str] | None = None


class ResetRequest(BaseModel):
    preserveColdMemory: bool = False


class LlmConfigRequest(BaseModel):
    provider: Literal["STRUCTURED_ENGINE", "GEMINI", "OPENAI_COMPAT", "ANTHROPIC"] = "STRUCTURED_ENGINE"
    apiKey: str | None = None
    baseUrl: str = ""
    plannerModel: str = "gemini-2.5-pro"
    synthesizerModel: str = "gemini-2.5-flash"
    temperature: float = 0.65
    batchSize: int = Field(default=3, ge=1, le=4)


class LlmTestRequest(BaseModel):
    provider: Literal["STRUCTURED_ENGINE", "GEMINI", "OPENAI_COMPAT", "ANTHROPIC"] | None = None
    apiKey: str | None = None
    baseUrl: str | None = None
    plannerModel: str | None = None
    synthesizerModel: str | None = None


class UnlockTierRequest(BaseModel):
    tier: Literal["L3", "L4"]


class MultiSleeveRequest(BaseModel):
    factorIds: list[str] = Field(min_length=2)
    directionMode: Literal["LONG_SHORT", "LONG_ONLY"] = "LONG_SHORT"
    allocationMethod: Literal["ROBUST_RISK_BUDGET", "EQUAL_WEIGHT"] = "ROBUST_RISK_BUDGET"
    dateStart: str = "2018-01-02"
    dateEnd: str = "2026-11-25"
    topK: int = 40
    rebalanceEvery: int = 5
    oneWayCostBps: float = 6.0
    dropoutBufferPct: float = 100.0
    signalSmoothSpan: int = 1


class CompositeExportRequest(BaseModel):
    factorIds: list[str] = Field(min_length=2)
    weights: list[float] | None = None
    directionMode: Literal["LONG_SHORT", "LONG_ONLY"] = "LONG_SHORT"
    dateStart: str = "2018-01-02"
    dateEnd: str = "2026-11-25"
    topK: int = 40
    dropoutBufferPct: float = 100.0
    signalSmoothSpan: int = 1


@app.get("/api/v1/health")
def health() -> dict:
    return {"status": "ok", "service": "alphafinder-research", "port": 8001}


@app.get("/api/v1/status")
def get_status() -> dict:
    return _clean_json(ORCHESTRATOR.get_status_snapshot())


@app.post("/api/v1/pods/{worker_id}/config")
def patch_pod_config(worker_id: str, req: PodConfigPatch) -> dict:
    try:
        return ORCHESTRATOR.configure_pod(
            worker_id,
            enabled=req.enabled,
            budget=req.budget,
            universe_tier=req.universeTier,
            strict_cost_gate=req.strictCostGate,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/v1/llm/config")
def set_llm_config(req: LlmConfigRequest) -> dict:
    return ORCHESTRATOR.update_llm_config(req.model_dump())


@app.post("/api/v1/llm/test")
def test_llm_endpoint(req: LlmTestRequest | None = None) -> dict:
    return _clean_json(ORCHESTRATOR.test_llm(req.model_dump() if req else None))


@app.post("/api/v1/orchestrator/start")
def start_orchestrator(req: StartRequest | None = None) -> dict:
    try:
        return ORCHESTRATOR.start(req.workerIds if req else None)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/v1/orchestrator/stop")
def stop_orchestrator() -> dict:
    return ORCHESTRATOR.stop()


@app.post("/api/v1/orchestrator/reset")
def reset_orchestrator(req: ResetRequest | None = None) -> dict:
    try:
        return ORCHESTRATOR.reset_session(
            preserve_cold_memory=bool(req.preserveColdMemory) if req else False
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.get("/api/v1/memory")
def list_memory_summaries() -> dict:
    return _clean_json({"workers": ORCHESTRATOR.list_all_cold_memory_summaries()})


@app.get("/api/v1/memory/{worker_id}")
def get_worker_memory(worker_id: str) -> dict:
    try:
        return _clean_json(ORCHESTRATOR.get_worker_cold_memory(worker_id))
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/v1/trials")
def list_trials(limit: int = 120, worker_id: str | None = None) -> dict:
    return _clean_json(
        {
            "counts": ORCHESTRATOR.ledger.get_trial_counts(),
            "trials": ORCHESTRATOR.ledger.list_trials(limit=limit, worker_id=worker_id),
            "graveyard": ORCHESTRATOR.ledger.list_all_graveyard(limit=60),
        }
    )


@app.get("/api/v1/library")
def list_library() -> dict:
    return _clean_json({"factors": ORCHESTRATOR.ledger.list_admitted_factors()})


@app.get("/api/v1/library/correlation")
def get_library_correlation() -> dict:
    return _clean_json(ORCHESTRATOR.get_cross_pod_correlation_matrix())


@app.post("/api/v1/library/{factor_id}/unlock")
def unlock_blind_tier(factor_id: str, req: UnlockTierRequest) -> dict:
    try:
        return _clean_json(ORCHESTRATOR.unlock_human_gate(factor_id, req.tier))
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/v1/combiner/run")
def run_combiner(req: MultiSleeveRequest) -> dict:
    factors = []
    for fid in req.factorIds:
        f = ORCHESTRATOR.ledger.get_admitted_factor(fid)
        if not f:
            raise HTTPException(status_code=404, detail=f"因子不存在: {fid}")
        factors.append(f)
    try:
        return _clean_json(
            run_multi_sleeve_internal_crossing(
                factors,
                direction_mode=req.directionMode,
                allocation_method=req.allocationMethod,
                date_start=req.dateStart,
                date_end=req.dateEnd,
                top_k=req.topK,
                rebalance_every=req.rebalanceEvery,
                one_way_cost_bps=req.oneWayCostBps,
                dropout_buffer_pct=req.dropoutBufferPct,
                signal_smooth_span=req.signalSmoothSpan,
            )
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/v1/combiner/export")
def export_composite_alpha(req: CompositeExportRequest) -> dict:
    factors = []
    for fid in req.factorIds:
        f = ORCHESTRATOR.ledger.get_admitted_factor(fid)
        if not f:
            raise HTTPException(status_code=404, detail=f"因子不存在: {fid}")
        factors.append(f)
    try:
        return _clean_json(
            export_composite_alpha_to_afproj(
                factors,
                weights=req.weights,
                direction_mode=req.directionMode,
                date_start=req.dateStart,
                date_end=req.dateEnd,
                top_k=req.topK,
                dropout_buffer_pct=req.dropoutBufferPct,
                signal_smooth_span=req.signalSmoothSpan,
            )
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
