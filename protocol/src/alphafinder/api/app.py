"""FastAPI server connecting the AlphaFinder web console to real US_Equity DuckDB + Polars."""

from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware


def _sanitize_json(obj: Any) -> Any:
    """Recursively ensure no float NaN/Inf ever leaks into JSON responses."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else 0.0
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    return obj

from alphafinder.audit.causality import run_dual_causality_audit
from alphafinder.config import PROJECTS_DIR, US_EQUITY_DUCKDB_PATH
from alphafinder.data.catalog import get_live_catalog_snapshot
from alphafinder.data.loader import load_pit_panel
from alphafinder.dsl.compiler import (
    OPERATOR_REGISTRY,
    compile_account_risk_dsl,
    compile_market_dsl,
)
from alphafinder.research.evaluator import evaluate_factor
from alphafinder.trading.engine import run_trading_backtest
from alphafinder.api.schemas import (
    AuditDslRequest,
    CompileAccountDslRequest,
    CompileDslRequest,
    ResearchEvaluateRequest,
    SaveProjectRequest,
    TradingBacktestRequest,
)

app = FastAPI(
    title="AlphaFinder Quant Research & Backtest Engine",
    version="0.1.0",
    description="Real Read-Only DuckDB + Polars DSL Factor Research & Modular Trading Backtest API",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/v1/health")
def health() -> dict:
    snap = get_live_catalog_snapshot()
    return {
        "status": "ok",
        "mode": "LIVE_DUCKDB_POLARS",
        "readOnly": True,
        "duckdbPath": str(US_EQUITY_DUCKDB_PATH),
        "dateEnd": snap["watermark"]["dateEnd"],
        "dailyCleanRows": snap["watermark"]["dailyCleanRows"],
    }


@app.get("/api/v1/catalog")
def get_catalog() -> dict:
    snap = get_live_catalog_snapshot()
    ops = {
        name: {
            "stage": op.stage,
            "minArity": op.min_arity,
            "maxArity": op.max_arity,
            "anchorBehavior": op.anchor_behavior,
            "description": op.description,
        }
        for name, op in OPERATOR_REGISTRY.items()
    }
    return {**snap, "operators": ops}


@app.post("/api/v1/dsl/compile")
def api_compile_dsl(req: CompileDslRequest) -> dict:
    compiled = compile_market_dsl(req.source, req.dateStart, req.dateEnd)
    return compiled.to_api_dict()


@app.post("/api/v1/dsl/compile-account")
def api_compile_account_dsl(req: CompileAccountDslRequest) -> dict:
    res = compile_account_risk_dsl(req.source)
    return res.to_api_dict()


@app.post("/api/v1/dsl/audit")
def api_audit_dsl(req: AuditDslRequest) -> dict:
    t0 = time.perf_counter()
    compiled = compile_market_dsl(req.source, req.universe.dateStart, req.universe.dateEnd)
    if not compiled.ok:
        raise HTTPException(
            status_code=422,
            detail={
                "message": "DSL 表达式未通过静态防泄漏编译检查，拒绝执行审计与计算",
                "compile": compiled.to_api_dict(),
            },
        )
    u_spec = req.universe.to_spec()
    fields = {f.name for f in compiled.fields_used}
    panel, load_meta = load_pit_panel(
        u_spec,
        requested_fields=fields,
        warmup_days=compiled.warmup_days,
        include_execution_cols=False,
    )
    snap = get_live_catalog_snapshot()
    report = run_dual_causality_audit(
        panel=panel,
        compiled=compiled,
        date_start=u_spec.date_start,
        date_end=u_spec.date_end,
        db_watermark=f"{snap['watermark']['dateEnd']} ({snap['watermark']['tradingDays']:,}d)",
    )
    report["computeTelemetry"]["totalApiMs"] = round((time.perf_counter() - t0) * 1000, 1)
    report["computeTelemetry"]["loadMs"] = load_meta["loadMs"]
    report["computeTelemetry"]["cacheHit"] = load_meta["cacheHit"]
    return report


@app.post("/api/v1/research/evaluate")
def api_evaluate_factor(req: ResearchEvaluateRequest) -> dict:
    t0 = time.perf_counter()
    compiled = compile_market_dsl(req.source, req.universe.dateStart, req.universe.dateEnd)
    if not compiled.ok:
        raise HTTPException(
            status_code=422,
            detail={
                "message": "DSL 表达式未通过静态防泄漏编译，禁止进入单因子诊断",
                "compile": compiled.to_api_dict(),
            },
        )

    u_spec = req.universe.to_spec()
    fields = {f.name for f in compiled.fields_used}
    panel, load_meta = load_pit_panel(
        u_spec,
        requested_fields=fields,
        warmup_days=max(255, compiled.warmup_days),  # 252d for real 12M-1M style correlation
        include_execution_cols=False,
    )
    try:
        report = evaluate_factor(
            panel=panel,
            compiled=compiled,
            factor_name=req.factorName,
            universe=u_spec,
            trials_count=req.trialsCount,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    report["telemetry"] = {
        "totalMs": round((time.perf_counter() - t0) * 1000, 1),
        "loadMs": load_meta["loadMs"],
        "cacheHit": load_meta["cacheHit"],
        "rowsLoaded": load_meta["rowsLoaded"],
    }
    return _sanitize_json(report)


@app.post("/api/v1/trading/backtest")
def api_trading_backtest(req: TradingBacktestRequest) -> dict:
    t0 = time.perf_counter()
    u_spec = req.universe.to_spec()

    entry_src = req.dslModules.get("entry_alpha", "").strip()
    c_entry = compile_market_dsl(entry_src, u_spec.date_start, u_spec.date_end)
    if not c_entry.ok:
        raise HTTPException(
            status_code=422,
            detail={
                "message": "开仓因子 entry_alpha 未通过静态防泄漏校验，禁止回测",
                "compile": c_entry.to_api_dict(),
            },
        )

    exit_src = req.dslModules.get("exit_signal", "").strip()
    sizing_src = req.dslModules.get("sizing_feature", "").strip()
    regime_src = req.dslModules.get("regime_feature", "").strip()

    c_exit = compile_market_dsl(exit_src, u_spec.date_start, u_spec.date_end) if exit_src else None
    c_sizing = compile_market_dsl(sizing_src, u_spec.date_start, u_spec.date_end) if sizing_src else None
    c_regime = compile_market_dsl(regime_src, u_spec.date_start, u_spec.date_end) if regime_src else None

    for role_name, comp in [("exit_signal", c_exit), ("sizing_feature", c_sizing), ("regime_feature", c_regime)]:
        if comp is not None and not comp.ok:
            raise HTTPException(
                status_code=422,
                detail={
                    "message": f"辅助因子 {role_name} 未通过静态防泄漏校验",
                    "compile": comp.to_api_dict(),
                },
            )

    acct_comp = compile_account_risk_dsl(req.config.accountRiskDsl)
    if not acct_comp.ok:
        raise HTTPException(
            status_code=422,
            detail={
                "message": "账户风控 DSL 校验失败",
                "compile": acct_comp.to_api_dict(),
            },
        )

    needed_fields: set[str] = set()
    max_warmup = 25
    for comp in (c_entry, c_exit, c_sizing, c_regime):
        if comp is not None:
            needed_fields.update(f.name for f in comp.fields_used)
            max_warmup = max(max_warmup, comp.warmup_days)
    if "regime_vix" in acct_comp.referenced_vars:
        needed_fields.add("vix_c")

    panel, load_meta = load_pit_panel(
        u_spec,
        requested_fields=needed_fields,
        warmup_days=max_warmup,
        include_execution_cols=True,
    )

    try:
        report = run_trading_backtest(
            panel=panel,
            compiled_entry=c_entry,
            compiled_exit=c_exit,
            compiled_sizing=c_sizing,
            compiled_regime=c_regime,
            cfg=req.config.model_dump(),
            universe=u_spec,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    report["telemetry"] = {
        "totalMs": round((time.perf_counter() - t0) * 1000, 1),
        "loadMs": load_meta["loadMs"],
        "cacheHit": load_meta["cacheHit"],
        "rowsLoaded": load_meta["rowsLoaded"],
    }
    return _sanitize_json(report)


# ---------------------------------------------------------------------------
# Workspace Disk Project File API (AlphaFinder/projects/*.afproj.json)
# ---------------------------------------------------------------------------

def _safe_project_path(file_name: str) -> Path:
    clean_name = Path(file_name).name
    if not clean_name.endswith(".json"):
        clean_name += ".afproj.json"
    PROJECTS_DIR.mkdir(parents=True, exist_ok=True)
    return PROJECTS_DIR / clean_name


@app.get("/api/v1/projects")
def api_list_projects() -> dict:
    PROJECTS_DIR.mkdir(parents=True, exist_ok=True)
    items: list[dict] = []
    for p in sorted(PROJECTS_DIR.glob("*.afproj.json"), key=lambda x: x.stat().st_mtime, reverse=True):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            meta = data.get("meta", {})
            items.append(
                {
                    "fileName": p.name,
                    "path": str(p),
                    "projectId": data.get("projectId", p.stem),
                    "name": meta.get("name", p.stem),
                    "description": meta.get("description", ""),
                    "updatedAt": meta.get("updatedAt", ""),
                    "direction": data.get("tradingSystem", {}).get("direction", "LONG_SHORT"),
                    "universeLabel": " + ".join(data.get("universe", {}).get("indices", ["SP500"])),
                    "experimentCount": len(data.get("experiments", [])),
                }
            )
        except Exception:
            continue
    return {"projectsDir": str(PROJECTS_DIR), "projects": items}


@app.get("/api/v1/projects/{file_name}")
def api_load_project(file_name: str) -> dict:
    path = _safe_project_path(file_name)
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"工程文件不存在: {file_name}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return {"fileName": path.name, "path": str(path), "project": data}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"工程文件损坏: {exc}") from exc


@app.post("/api/v1/projects/save")
def api_save_project(req: SaveProjectRequest) -> dict:
    path = _safe_project_path(req.fileName)
    payload = dict(req.project)
    if isinstance(payload.get("meta"), dict):
        payload["meta"]["fileName"] = path.name
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"saved": True, "fileName": path.name, "path": str(path)}
