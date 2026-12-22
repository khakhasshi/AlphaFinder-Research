"""CLI entrypoint for AlphaFinder (`uv run alphafinder serve` / `run <file>.afproj.json`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import uvicorn

from alphafinder.api.schemas import TradingBacktestRequest, UniverseRequest, TradingSystemConfigRequest
from alphafinder.data.loader import load_pit_panel
from alphafinder.dsl.compiler import compile_market_dsl
from alphafinder.trading.engine import run_trading_backtest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="alphafinder", description="AlphaFinder Quant Research Engine CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_serve = sub.add_parser("serve", help="Start the FastAPI backend server")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)

    p_run = sub.add_parser("run", help="Execute a saved .afproj.json project file headlessly")
    p_run.add_argument("project_file", help="Path to .afproj.json file")

    args = parser.parse_args(argv)

    if args.cmd == "serve":
        uvicorn.run("alphafinder.api.app:app", host=args.host, port=args.port, reload=False)
        return 0

    if args.cmd == "run":
        path = Path(args.project_file)
        if not path.exists():
            print(f"Error: project file not found: {path}", file=sys.stderr)
            return 1
        data = json.loads(path.read_text(encoding="utf-8"))
        u_req = UniverseRequest(**data["universe"])
        t_cfg = TradingSystemConfigRequest(**data["tradingSystem"])
        dsl = data["dslModules"]
        u_spec = u_req.to_spec()

        c_entry = compile_market_dsl(dsl["entry_alpha"], u_spec.date_start, u_spec.date_end)
        if not c_entry.ok:
            print(json.dumps({"ok": False, "diagnostics": [d.to_api_dict() for d in c_entry.diagnostics]}, ensure_ascii=False, indent=2))
            return 2

        c_exit = compile_market_dsl(dsl["exit_signal"], u_spec.date_start, u_spec.date_end) if dsl.get("exit_signal") else None
        c_sizing = compile_market_dsl(dsl["sizing_feature"], u_spec.date_start, u_spec.date_end) if dsl.get("sizing_feature") else None
        c_regime = compile_market_dsl(dsl["regime_feature"], u_spec.date_start, u_spec.date_end) if dsl.get("regime_feature") else None

        fields = set()
        warmup = 25
        for c in (c_entry, c_exit, c_sizing, c_regime):
            if c and c.ok:
                fields.update(f.name for f in c.fields_used)
                warmup = max(warmup, c.warmup_days)

        panel, meta = load_pit_panel(u_spec, requested_fields=fields, warmup_days=warmup, include_execution_cols=True)
        report = run_trading_backtest(panel, c_entry, c_exit, c_sizing, c_regime, t_cfg.model_dump(), u_spec)
        print(
            json.dumps(
                {
                    "project": data.get("meta", {}).get("name"),
                    "loadMeta": meta,
                    "summary": report["summary"],
                    "ablation": report["ablation"],
                    "e2ePrefixAudit": report["e2ePrefixAudit"],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
