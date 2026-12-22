"""Offline verification of the public release. Python 3.11+, standard library only."""

import argparse
import csv
from itertools import zip_longest
import math
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile

from scripts.dataset import ROOT, INPUT, DATA, TEX, ensure, groups, load, sha, uid

OUT = ROOT / "output"


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def verify():
    manifest = (ROOT / "SHA256SUMS").read_text().splitlines()
    for line in manifest:
        digest, filename = line.split("  ", 1)
        ensure(sha(ROOT / filename) == digest, f"Checksum mismatch for {filename}")
    for file, digest in load(ROOT / "protocol/source-provenance.json")["files"].items():
        ensure(
            sha(ROOT / "protocol/src" / file) == digest, f"Protocol mismatch for {file}"
        )
    trials = rows(INPUT / "trials.csv")
    factors = rows(INPUT / "admissions.csv")
    calls = rows(INPUT / "requests.csv")
    tmap = {t["key"]: t for t in trials}
    fmap = {f["key"]: f for f in factors}
    ensure(
        len(tmap) == len(trials) == 480 and len(fmap) == len(factors) == 61,
        "Trial cardinality",
    )
    ensure(
        len(calls) == 611 and sum(r["nonSuccess"] == "True" for r in calls) == 5,
        "Call accounting",
    )
    ensure(
        math.isclose(sum(float(r["costUSD"]) for r in calls), 41.0395057),
        "Cost accounting",
    )
    seen = set()
    for m, w, _, d in groups():
        for t in d["trials"]:
            key = uid(m, w, t["trialId"])
            row = tmap[key]
            seen.add(key)
            ensure(
                all(
                    row[k] == t[k]
                    for k in ["expression", "status", "dirHash", "astHash"]
                ),
                key,
            )
            ensure((key in fmap) == (t["status"] == "ADMITTED"), key)
        for f in d["admittedFactors"]:
            key = uid(m, w, f["trialId"])
            row = fmap[key]
            ensure(
                int(row["direction"]) == f["direction"]
                and row["expression"] == f["expression"],
                key,
            )
            ensure(
                row["l3Status"] == tmap[key]["l3Status"] == f["l3Report"]["status"], key
            )
            replay = load(INPUT / "replay" / (key + ".json"))
            ensure(
                replay["sourceSha256"] == d["sourceSha256"] and replay["l3Identical"],
                key,
            )
            ensure(
                len(replay["dates"])
                == len(replay["ic"])
                == len(replay["spread"])
                == 620,
                key,
            )
    passed = [f for f in factors if f["l3Status"] == "PASS"]
    ensure(
        seen == set(tmap)
        and len(passed) == 29
        and sum(float(f["net5"]) > 0 for f in passed) == 6,
        "Verdicts",
    )
    print(
        f"{len(manifest)} checksums OK. 16 groups, 480 trials, 611 requests, 61 admitted, 29 L3 passes, 6 positive after 5 bp."
    )


def make_sqlite():
    OUT.mkdir(exist_ok=True)
    dest = OUT / "merged_results.sqlite"
    with tempfile.TemporaryDirectory(dir=OUT) as temp:
        dbfile = Path(temp) / dest.name
        db = sqlite3.connect(dbfile)
        try:
            for name in ["trials", "admissions", "requests", "models", "workers"]:
                data = rows(INPUT / (name + ".csv"))
                columns = list(data[0])
                defs = []
                for col in columns:
                    values = [r[col] for r in data if r[col]]
                    try:
                        for v in values:
                            float(v)
                        kind = (
                            "INTEGER"
                            if all(v.lstrip("-").isdigit() for v in values)
                            else "REAL"
                        )
                    except ValueError:
                        kind = "TEXT"
                    defs.append(f'"{col}" {kind}')
                db.execute(f"CREATE TABLE {name} ({', '.join(defs)})")
                db.executemany(
                    f"INSERT INTO {name} VALUES ({','.join('?' for c in columns)})",
                    ([r[c] or None for c in columns] for r in data),
                )
            db.executescript("""
                CREATE UNIQUE INDEX trial_key ON trials(key);
                CREATE UNIQUE INDEX admission_key ON admissions(key);
                CREATE UNIQUE INDEX request_key ON requests(code,worker,seq);
                CREATE VIEW l3_pass AS SELECT * FROM admissions WHERE l3Status='PASS';
                CREATE VIEW scoreboard AS SELECT code, worker, count(*) AS attempts,
                    sum(admitted) AS admitted, sum(passed) AS passed FROM trials GROUP BY code, worker;
            """)
            ensure(
                db.execute("SELECT count(*) FROM l3_pass").fetchone()[0] == 29,
                "SQLite check",
            )
        finally:
            db.close()
        os.replace(dbfile, dest)
    print(dest)


def same(a, b):
    if a == b:
        return True
    try:
        return math.isclose(float(a), float(b), rel_tol=1e-8, abs_tol=1e-10)
    except (ValueError, TypeError):
        return False


def compare(source, target):
    with (
        source.open(encoding="utf-8-sig", newline="") as a,
        target.open(encoding="utf-8-sig", newline="") as b,
    ):
        for i, (x, y) in enumerate(zip_longest(csv.reader(a), csv.reader(b)), 1):
            ensure(
                x is not None
                and y is not None
                and len(x) == len(y)
                and all(same(l, r) for l, r in zip(x, y)),
                f"{source.name} row {i} differs",
            )


def reproduce():
    for entry in ["scripts/analyse.py", "scripts/exhibits.py", "evolution.py"]:
        subprocess.run([sys.executable, entry], cwd=ROOT, check=True)
    tables = [
        (f, DATA / f.name)
        for f in INPUT.glob("*.csv")
        if f.name != "universe_by_date.csv"
    ]
    tables += [(f, OUT / f.name) for f in (ROOT / "study/tables").glob("*.csv")]
    for src, dst in tables:
        compare(src, dst)
    charts = list((ROOT / "report/exhibits").glob("*.tex"))
    for src in charts:
        ensure(src.read_text() == (TEX / src.name).read_text(), f"{src.name} differs")
    subprocess.run(
        [sys.executable, "scripts/preprint.py", "--check"], cwd=ROOT, check=True
    )
    print(f"Matched {len(tables)} CSV tables and {len(charts)} TeX exhibits.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reproduce",
        action="store_true",
        help="Rebuild and compare the statistical outputs with locked dependencies",
    )
    parser.add_argument(
        "--sqlite",
        action="store_true",
        help="Replace the derived output/merged_results.sqlite",
    )
    args = parser.parse_args()
    verify()
    if args.reproduce:
        reproduce()
    if args.sqlite:
        make_sqlite()
