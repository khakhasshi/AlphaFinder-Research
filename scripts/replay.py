"""Extract unrounded L3 statistics from the archived evaluator; no model or L4 calls.

The recorded L3 observations are decision evidence, not an opportunity to update
any expression or ranking. Cache compact daily vectors, never input price panels.
"""

import argparse
import gc
import os
import sys
from pathlib import Path
from dataset import ROOT

from dataset import DATA, MAIN, NAMES, FABLE, ensure, groups, load, put, sha, uid


def engine():
    clean = Path(os.environ["ALPHAFINDER_CLEAN_DIR"]).resolve()
    os.environ.update(
        POLARS_MAX_THREADS="2",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        ALPHAFINDER_DUCKDB_PATH=str(clean / "us_equity_clean.duckdb"),
        ALPHAFINDER_PARQUET_PATH=str(clean / "daily_clean_all.parquet"),
    )
    sys.path.insert(0, str(ROOT / "protocol/src"))
    provenance = load(ROOT / "protocol/source-provenance.json")["files"]
    ensure(
        all(sha(ROOT / "protocol/src" / p) == h for p, h in provenance.items()),
        "Historical source differs",
    )
    from alphafinder.data import catalog, loader
    from alphafinder_research import gates

    original = catalog.open_readonly_connection

    def limited():
        con = original()
        con.execute("SET threads=2")
        con.execute("SET memory_limit='2GB'")
        return con

    loader.open_readonly_connection = limited
    loader.PANEL_CACHE_MAX_ITEMS = 2
    with limited() as c:
        days = [
            r[0].isoformat()
            for r in c.execute(
                "SELECT date FROM trading_dates WHERE date BETWEEN '2022-01-03' AND '2024-06-28' ORDER BY date"
            ).fetchall()
        ]
    return gates, days


def extract(gates, days, factor, spec, key):
    import polars as pl
    import numpy as np

    captured = {}

    def observe(frame, event, arg):
        if event != "return" or frame.f_code is not gates._fast_slice_metrics.__code__:
            return
        v = frame.f_locals
        if not arg or not arg.get("ok"):
            return
        # Take the exact returns and turnover used by the archived evaluator.
        by_day = v["q_ret"]
        daily_ic = v["daily"].select(
            "date", (pl.col("rank_ic") * factor["direction"]).alias("ic")
        )
        daily_turn = v["t_df"].group_by("date").agg(pl.col("turn").mean().alias("turn"))
        joined = (
            by_day.select("date", "4", "0")
            .with_columns(pl.Series("spread", v["ls_h"]))
            .join(daily_ic, on="date", how="left")
            .join(daily_turn, on="date", how="left")
            .sort("date")
        )
        captured.update(
            dates=[d.isoformat() for d in joined["date"]],
            long=joined["4"].to_list(),
            low=joined["0"].to_list(),
            ic=joined["ic"].to_list(),
            spread=joined["spread"].to_list(),
            turn=joined["turn"].to_list(),
            meanTurn=v["avg_turn_rebal"],
            volatility=v["ls_vol"],
            annual=v["ls_ann"],
            nw5=v["nw_t"],
            icMean=v["ic_mean"],
            annualNet5=v["net_ls_ann"],
            coverage=v["avg_cov"],
            inUniverse=v["sub"].height,
            validRows=v["valid"].height,
            icDays=len(v["ics_fin"]),
            net5Sharpe=v["net_ls_sharpe"],
            origNw20=gates._newey_west_tstat(v["oriented_ics"], lags=20),
        )
        # A pure descriptive loading check: relation to industry-unadjusted
        # short-term reversal, before any availability filter on future labels.
        panel = v["panel_with_fwd"]
        pair = panel.select(
            "date",
            "in_universe",
            (1 - pl.col("tr_c") / pl.col("tr_c").shift(5).over("entity_id")).alias(
                "rev"
            ),
            (v["sig_df"]["signal"] * factor["direction"]).alias("signal"),
        )
        pair = pair.filter(
            pl.col("in_universe")
            & (pl.col("date") >= pl.lit(days[0]).str.to_date())
            & pl.col("rev").is_finite()
            & pl.col("signal").is_finite()
        )
        pair = pair.with_columns(pl.col("rev", "signal").rank("average").over("date"))
        cor = pair.group_by("date").agg(
            pl.corr("signal", "rev").alias("r"), pl.len().alias("n")
        )
        captured["reversalLoading"] = float(
            cor.filter((pl.col("n") >= 20) & pl.col("r").is_finite())["r"].mean()
        )

    prev = sys.getprofile()
    sys.setprofile(observe)
    try:
        check = gates.evaluate_human_gate_blind_tier(factor, spec, "L3")
    finally:
        sys.setprofile(prev)
    old = factor["l3Report"]
    differences = {
        k: (old.get(k), val) for k, val in check.items() if val != old.get(k)
    }
    ensure(not differences, f"{key}: archived L3 mismatch {differences}")
    ensure(
        captured["dates"] and len(set(captured["dates"])) == len(captured["dates"]),
        f"{key}: no distinct dates",
    )
    ensure(set(captured["dates"]) <= set(days), f"{key}: data outside L3")
    ensure(
        np.isfinite(captured["spread"]).all()
        and abs(
            captured["annualNet5"]
            - (captured["annual"] - (252 / 5) * 2 * captured["meanTurn"] * 0.0005)
        )
        < 1e-9,
        f"{key}: turnover identity",
    )
    return captured


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cohort", choices=["other-seven", "fresh", "all"], default="all"
    )
    args = parser.parse_args()
    subset = set(NAMES)
    if args.cohort == "other-seven":
        subset.remove(FABLE)
    else:
        if args.cohort == "fresh":
            subset = {FABLE}
    gates, days = engine()
    from alphafinder_research.specs import WORKER_SPEC_MAP

    cache = ROOT / "output" / "market-replay"
    put(cache / "calendar.json", days)
    seen = 0
    for m, w, folder, d in groups(only=subset):
        fingerprint = d["sourceSha256"]
        for f in sorted(d["admittedFactors"], key=lambda x: x["trialId"]):
            key = uid(m, w, f["trialId"])
            path = cache / (key + ".json")
            seen += 1
            if (
                path.exists()
                and load(path).get("sourceSha256") == fingerprint
                and load(path).get("version") == 1
            ):
                continue
            replay = extract(gates, days, f, WORKER_SPEC_MAP[w], key)
            put(
                path,
                dict(
                    version=1,
                    key=key,
                    sourceSha256=fingerprint,
                    l3Identical=True,
                    **replay,
                ),
            )
            print(
                key,
                replay["icDays"],
                "days; all archived metrics reproduced",
                flush=True,
            )
            gc.collect()
    print(f"{seen} L3 series checked, no L4 requests.")


if __name__ == "__main__":
    main()
