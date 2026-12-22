"""Paths and read-only consistency checks for the December W1/W2 report."""

from __future__ import annotations

from contextlib import closing
from datetime import datetime, timezone
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import tempfile


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MAIN = ROOT / "records"
ARCHIVE = MAIN / "superseded"
INPUT = ROOT / "data"
DATA = ROOT / "output" / "analysis"
TEX = ROOT / "output" / "exhibits"
FABLE = "fable5.2"
WORKERS = ("W1_MOMENTUM", "W2_REVERSAL")
NAMES = {
    "gpt6.3-astra": "GPT-6.3 Astra",
    "gpt6.2-astra": "GPT-6.2 Astra",
    "gpt6-astra": "GPT-6 Astra",
    "fable5.2": "Fable 5.2",
    "fable5.1": "Fable 5.1",
    "opus5.5": "Opus 5.5",
    "kimi-k3.1-pro-highspeed": "Kimi K3.1",
    "haiku5.5": "Haiku 5.5",
}
CODES = dict(zip(NAMES, ["A63", "A62", "A60", "F52", "F51", "O55", "K31", "H55"]))


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def ensure(condition, message):
    if not condition:
        raise ValueError(message)


def stamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def put(path, value):
    path.parent.mkdir(exist_ok=True, parents=True)
    if not isinstance(value, str):
        value = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as f:
        f.write(value)
    os.replace(f.name, path)


def write_rows(path, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        fields = list(dict.fromkeys(k for row in rows for k in row))
        w = csv.DictWriter(stream, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def uid(model, worker, trial):
    return f"{CODES[model]}-{worker[:2]}-{trial:02d}"


def read_group(path, model, worker, model_id):
    """Check the allowlisted public projection of a verified group."""
    d = load(path / "result.json")
    ctx = f"{model}/{worker}"
    ts = d["trials"]
    fs = d["admittedFactors"]
    reports = d["l3Reports"]
    ensure(d["model"] == model_id and d["worker"] == worker, f"{ctx}: identity")
    ensure(
        d["status"] == "completed" and d["roundsRequested"] == 30, f"{ctx}: incomplete"
    )
    ensure(
        d["fallbackTrials"] == 0
        and all(t["providerMode"] == f"AMAZON_BEDROCK:{model_id}" for t in ts),
        f"{ctx}: wrong source",
    )
    ensure([t["trialId"] for t in ts] == list(range(1, 31)), f"{ctx}: trial sequence")
    ensure(
        all(
            t["workerId"] == worker and t["status"] in ("ADMITTED", "REJECTED")
            for t in ts
        ),
        f"{ctx}: worker",
    )
    passed = {t["trialId"] for t in ts if t["status"] == "ADMITTED"}
    ensure(
        passed == {f["trialId"] for f in fs} and len(fs) == len(passed),
        f"{ctx}: admissions",
    )
    ensure(set(reports) == {f["factorId"] for f in fs}, f"{ctx}: missing reports")
    for f in fs:
        t = ts[f["trialId"] - 1]
        r = reports[f["factorId"]]
        ensure(
            t["expression"] == f["expression"] and t["dirHash"] == f["dirHash"],
            f"{ctx}: expression",
        )
        ensure(
            f["workerId"] == worker
            and f["direction"] in (-1, 1)
            and r["directionFrozen"] == f["direction"],
            f"{ctx}: direction",
        )
        ensure(
            t["dualAuditPassed"]
            and f["l3Unlocked"]
            and r == f["l3Report"]
            and not f["l4Unlocked"]
            and not f["l4Contaminated"]
            and not f["l4Report"],
            f"{ctx}: holdout state",
        )
        ensure(
            r["tier"] == "L3"
            and r["dateRange"] == "2022-01-03 → 2024-06-28"
            and r["status"]
            == ("PASS" if r["rankIc"] > 0.002 and r["lsAnnRet"] > 0 else "FAIL"),
            f"{ctx}: verdict",
        )
    ensure(
        d["sourceSha256"] == load(MAIN / "manifest.json")["sourceHashes"][ctx],
        "Source fingerprint mismatch",
    )
    return d


def groups(*, main=MAIN, only=None, replace=None):
    m = load(main / "manifest.json")
    ensure(
        set(m["models"]) == set(NAMES) and tuple(m["workers"]) == WORKERS,
        "Unexpected cohort",
    )
    signatures = {}
    for model in NAMES:
        if only is not None and model not in only:
            continue
        for worker in WORKERS:
            source = replace if replace is not None and model == FABLE else main
            folder = source / "runs" / model / worker
            d = read_group(folder, model, worker, m["models"][model][0])
            ensure(
                signatures.setdefault(worker, d["settings"]) == d["settings"],
                f"Incompatible settings: {model}/{worker}",
            )
            yield model, worker, folder, d
