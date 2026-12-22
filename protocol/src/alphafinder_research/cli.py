"""CLI entrypoint for AlphaResearcher Multi-Pod Factor Mining Server (Port 8001)."""

from __future__ import annotations

import argparse
import uvicorn


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="alphafinder-research", description="AlphaResearcher Multi-Pod Factor Factory")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_serve = sub.add_parser("serve", help="Start the Multi-Pod Research FastAPI server")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8001)
    args = parser.parse_args(argv)
    if args.cmd == "serve":
        uvicorn.run("alphafinder_research.api:app", host=args.host, port=args.port, reload=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
