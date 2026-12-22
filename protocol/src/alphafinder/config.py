"""Configuration and immutable read-only paths for AlphaFinder."""

from pathlib import Path
import os

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
PROJECTS_DIR = Path(os.environ.get("ALPHAFINDER_PROJECTS_DIR", WORKSPACE_ROOT / "projects"))

US_EQUITY_ROOT = Path(
    os.environ.get("ALPHAFINDER_US_EQUITY_ROOT", WORKSPACE_ROOT / "var" / "US_Equity")
)
US_EQUITY_DUCKDB_PATH = Path(
    os.environ.get(
        "ALPHAFINDER_DUCKDB_PATH",
        US_EQUITY_ROOT / "clean" / "us_equity_clean.duckdb",
    )
)
US_EQUITY_PARQUET_PATH = Path(
    os.environ.get(
        "ALPHAFINDER_PARQUET_PATH",
        US_EQUITY_ROOT / "clean" / "daily_clean_all.parquet",
    )
)

PANEL_CACHE_MAX_ITEMS = 6
DEFAULT_PORTFOLIO_CAPITAL_USD = 10_000_000.0
