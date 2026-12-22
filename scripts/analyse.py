"""Descriptive diagnostics, exact cash-cost scenarios and portfolio replays.

Use only canonical run files and the frozen evaluator's L3 vectors. No call to a
model, live market data provider, or the L4 evaluation path. Units in data/ are
decimal returns, not percentages, except explicitly named Bps and USD fields.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import date
from itertools import combinations
import math
import os
from pathlib import Path
import re
from statistics import median

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
from scipy.stats import norm, spearmanr, false_discovery_control

from dataset import (
    MAIN,
    DATA,
    INPUT,
    FABLE,
    CODES,
    NAMES,
    groups,
    load,
    ensure,
    sha,
    put,
    uid,
    write_rows,
)

ANN = 252 / 5
GRID = (0, 1.5, 3, 5, 10, 15)
RNG_SEED = 20261216
BOOT = 5000
BLOCK = 20


def mid(items):
    vals = [x for x in items if x is not None and math.isfinite(x)]
    return median(vals) if vals else None


def calls_for(model, worker, group, run, sources):
    logs = [
        l for l in sources if l["code"] == CODES[model] and l["worker"] == worker[:2]
    ]
    ensure(
        len(logs) == run["actualCalls"]
        and math.isclose(
            sum(r["costUSD"] for r in logs), run["totalEstimatedCostUsd"], abs_tol=1e-8
        ),
        f"{model}/{worker}: call count or cost discrepancy",
    )
    ensure(
        [x["trial"] for x in logs if x["kind"] == "proposal" and not x["nonSuccess"]]
        == list(range(1, 31)),
        f"Missing proposal: {model}/{worker}",
    )
    return logs


def bootstrap_means(matrix, block=BLOCK, seed=RNG_SEED):
    """Synchronous circular moving blocks across ALL columns, incl. paired paths."""
    rng = np.random.default_rng(seed)
    n = len(matrix)
    weights = np.zeros((BOOT, n))
    for i in range(0, BOOT, 250):
        starts = rng.integers(n, size=(250, math.ceil(n / block)))
        idx = ((starts[:, :, None] + np.arange(block)) % n).reshape(250, -1)[:, :n]
        np.add.at(weights, (np.arange(i, i + 250)[:, None], idx), 1)
    return weights @ matrix / n


def curve(series, dates, phase):
    indices = np.arange(phase, len(dates) - 6, 5, dtype=int)
    entry = dates[phase + 1]
    exits = [dates[i + 6] for i in indices]
    path = series[indices]
    ensure(
        np.isfinite(path).all() and (path > -1).all(), "Invalid non-overlapping return"
    )
    nav = np.r_[1.0, np.cumprod(1 + path)]
    drawdown = nav / np.maximum.accumulate(nav) - 1
    years = (date.fromisoformat(exits[-1]) - date.fromisoformat(entry)).days / 365.25
    stats = dict(
        start=entry,
        end=exits[-1],
        periods=len(path),
        total=float(nav[-1] - 1),
        cagr=float(nav[-1] ** (1 / years) - 1),
        maxDD=float(drawdown.min()),
        vol=float(path.std(ddof=1) * math.sqrt(ANN)),
        minPeriod=float(path.min()),
        win=float((path > 0).mean()),
    )
    for year in ["2022", "2023", "2024"]:
        stats["ret" + year] = float(
            np.prod(1 + path[[x.startswith(year) for x in exits]]) - 1
        )
    return stats, [entry] + exits, nav, drawdown


def calculate():
    import csv

    with (INPUT / "requests.csv").open(encoding="utf-8-sig") as handle:
        sources = list(csv.DictReader(handle))
    for r in sources:
        for k in ("seq", "trial", "uncached", "out", "read", "write"):
            r[k] = int(r[k])
        for k in ("nonSuccess", "showsL2RejectionValue", "mentionsL3BesidesFirewall"):
            r[k] = r[k] == "True"
        r["costUSD"] = float(r["costUSD"])
        r["ms"] = float(r["ms"]) if r["ms"] else None
    sessions = load(INPUT / "replay/calendar.json")
    date_position = {d: i for i, d in enumerate(sessions)}
    records = list(groups())
    trials, factors, calls, units, vectors = [], [], [], [], {}
    views, fingerprints = {}, {}
    for model, w, g, d in records:
        code, track = CODES[model], w[:2]
        token = d["sourceSha256"]
        fingerprints[code + "-" + track] = token
        local = calls_for(model, w, g, d, sources)
        calls.extend(local)
        admit = {f["trialId"]: f for f in d["admittedFactors"]}
        ts = []
        for t in d["trials"]:
            i = t["trialId"]
            ident = uid(model, w, i)
            metadata = dict(
                key=ident, code=code, model=NAMES[model], worker=track, trial=i
            )
            fac = admit.get(i)
            r = fac["l3Report"] if fac else {}
            passed = r.get("status") == "PASS"
            info = {
                **metadata,
                **{
                    k: t[k]
                    for k in (
                        "parentTrialId",
                        "mutationType",
                        "stageReached",
                        "rejectCode",
                        "status",
                        "l1RankIc",
                        "l1Icir",
                        "l1NwT",
                        "l1BreakevenBps",
                        "l1Turnover",
                        "l1NetLsSharpe",
                        "l1Coverage",
                        "sp500RankIc",
                        "l1SizeCorr",
                        "maxPodCorr",
                        "l2RankIc",
                        "cliffRetention",
                        "eraConsistency",
                        "dualAuditPassed",
                        "astHash",
                        "dirHash",
                        "expression",
                    )
                },
                "admitted": int(fac is not None),
                "l3Status": r.get("status"),
                "passed": int(passed),
                "costUSD": sum(l["costUSD"] for l in local if l["trial"] == i),
            }
            ts.append(info)
            if not fac:
                continue
            rep = load(INPUT / "replay" / (ident + ".json"))
            ensure(
                rep["key"] == ident
                and rep["sourceSha256"] == token
                and rep["l3Identical"],
                "L3 source mismatch " + ident,
            )
            ensure(
                rep["inUniverse"] == load(INPUT / "universe.json")["L3"]["n"],
                "Eligible universe mismatch " + ident,
            )
            for k in ("ic", "spread"):
                vals = np.full(len(sessions), np.nan)
                vals[[date_position[dt] for dt in rep["dates"]]] = rep[k]
                views[ident, k] = vals
            kappa = 2 * rep["meanTurn"] * 1e-4
            be = rep["annual"] / (ANN * kappa)
            ensure(abs(be - r["breakevenBps"]) <= 0.050001, "Unrounded BE mismatch")
            day_ic = views[ident, "ic"]
            facts = dict(
                **metadata,
                factorId=fac["factorId"],
                direction=fac["direction"],
                astHash=t["astHash"],
                dirHash=fac["dirHash"],
                parent=t["parentTrialId"],
                mutation=t["mutationType"],
                l1IC=fac["l1RankIc"],
                l1T=fac["l1NwT"],
                l1BE=fac["l1BreakevenBps"],
                l1NetSR=fac["l1NetLsSharpe"],
                cliff=fac["cliffRetention"],
                l2IC=fac["l2RankIc"],
                corrAtEntry=fac["maxCrossPodCorr"],
                l3Status=r["status"],
                passed=passed,
                ic=rep["icMean"],
                nw=rep["nw5"],
                nw20=rep["origNw20"],
                icir=r["icir"],
                grossAnn=rep["annual"],
                sharpe=r["lsSharpe"],
                net5=rep["annualNet5"],
                net5SR=rep["net5Sharpe"],
                vol=rep["volatility"],
                avgTurn=rep["meanTurn"],
                dailyTurn=rep["meanTurn"] / 5,
                be=be,
                coverage=rep["coverage"],
                posYears=r["eraConsistency"],
                observations=rep["validRows"],
                reversal=rep["reversalLoading"],
                icWin=float((day_ic[np.isfinite(day_ic)] > 0).mean()),
                p=float(2 * norm.sf(abs(rep["nw5"]))),
                expression=fac["expression"],
            )
            for year in (2022, 2023, 2024):
                facts["ic" + str(year)] = float(
                    np.nanmean(day_ic[[dt.startswith(str(year)) for dt in sessions]])
                )
            factors.append(facts)
            vectors[ident] = np.column_stack(
                [views[ident, "spread"], views[ident, "spread"] - 5 * kappa]
            )
        trials.extend(ts)
        units.append(
            dict(
                code=code,
                model=NAMES[model],
                worker=track,
                rounds=len(ts),
                distinctDirHashes=len({t["dirHash"] for t in ts}),
                stage0=sum(t["stageReached"] == "STAGE_0" for t in ts),
                stage2=sum(t["stageReached"] == "STAGE_2" for t in ts),
                numAdmit=len(admit),
                numPass=sum(t["passed"] for t in ts),
                nDup=sum(t["rejectCode"] == "DUPLICATE_DIR_HASH" for t in ts),
                firstAdmission=next((t["trial"] for t in ts if t["admitted"]), None),
                firstPass=next((t["trial"] for t in ts if t["passed"]), None),
                calls=len(local),
                recorded=d["llmUsage"]["totalCalls"],
                costUSD=d["totalEstimatedCostUsd"],
                source=token,
                kind="fresh30" if model == FABLE else "10+20",
            )
        )
    ensure(
        len(trials) == len({t["key"] for t in trials}) == 480,
        "Missing/duplicated trial",
    )
    ensure(
        len(factors)
        == len({f["key"] for f in factors})
        == sum(t["admitted"] for t in trials),
        "Admission mismatch",
    )
    ensure(len(sessions) == 625 and len(records) == 16, "Scope changed")
    keys = [f["key"] for f in factors]
    # 625 scheduled dates; for full holds only accept signals with T+6 on the
    # common calendar. The archived mean also allows the final close fallback.
    icm = np.column_stack([views[k, "ic"] for k in keys])
    spreads = np.column_stack([views[k, "spread"] for k in keys])
    common = (np.isfinite(icm) & np.isfinite(spreads)).all(axis=1)
    ensure(
        common[:-6].all(),
        "Gaps in L3 return/IC series: define the common calendar explicitly",
    )
    icm = icm[common]
    spreads = spreads[common]
    pvals = [f["p"] for f in factors]
    bh = false_discovery_control(pvals, method="bh")
    boots = bootstrap_means(np.column_stack([icm, spreads * ANN]))
    bands = np.quantile(boots, [0.025, 0.975], axis=0)
    for j, f in enumerate(factors):
        f.update(
            qBH=float(bh[j]),
            pBonf=min(1.0, f["p"] * len(keys)),
            icLo=float(bands[0, j]),
            icHi=float(bands[1, j]),
            grossLo=float(bands[0, len(keys) + j]),
            grossHi=float(bands[1, len(keys) + j]),
            both5=(f["net5"] > 0 and f["l1NetSR"] > 0),
        )
        ensure(
            f["observations"] > 0 and abs(float(icm[:, j].mean()) - f["ic"]) < 1e-8,
            "IC coverage mismatch: " + keys[j],
        )
        ensure(
            abs(float(spreads[:, j].mean()) * ANN - f["grossAnn"]) < 1e-8,
            "Return coverage mismatch: " + keys[j],
        )
    censor = [day for day, keep in zip(sessions, common) if keep]
    info = {
        "factors": factors,
        "models": [],
        "workers": units,
        "hashes": fingerprints,
        "dates": [censor[0], censor[-1]],
        "nDays": len(censor),
        "bootstrapIterations": BOOT,
        "block": BLOCK,
        "seed": RNG_SEED,
    }
    write_rows(
        DATA / "l3_ic_by_signal_date.csv",
        [dict(signalDate=dt, **dict(zip(keys, icm[i]))) for i, dt in enumerate(censor)],
    )
    write_rows(
        DATA / "l3_spreads_by_signal_date.csv",
        [
            dict(signalDate=dt, **dict(zip(keys, spreads[i])))
            for i, dt in enumerate(censor)
        ],
    )
    for m, code in CODES.items():
        ts = [t for t in trials if t["code"] == code]
        fs = [f for f in factors if f["code"] == code]
        ps = [f for f in fs if f["passed"]]
        ls = [l for l in calls if l["code"] == code]
        price = sum(l["costUSD"] for l in ls)
        info["models"].append(
            dict(
                code=code,
                model=NAMES[m],
                rounds=len(ts),
                admit=len(fs),
                passed=len(ps),
                passW1=sum(f["worker"] == "W1" for f in ps),
                passW2=sum(f["worker"] == "W2" for f in ps),
                dup=sum(t["rejectCode"] == "DUPLICATE_DIR_HASH" for t in ts),
                grossSRmed=mid(f["sharpe"] for f in fs),
                icMedian=mid(f["ic"] for f in fs),
                net5Count=sum(f["net5"] > 0 for f in ps),
                nwCount=sum(f["nw"] >= 1.96 for f in ps),
                usdPerPass=price / len(ps) if ps else None,
                calls=len(ls),
                msMedian=mid(l["ms"] for l in ls if not l["nonSuccess"]),
                repairs=sum(l["kind"] == "repair" for l in ls),
                costUSD=price,
                inTokens=sum(l["uncached"] + l["read"] + l["write"] for l in ls),
                outTokens=sum(l["out"] for l in ls),
            )
        )
    info["budgets"] = []
    for track in ["W1", "W2", "all"]:
        for lower in (1, 11, 21):
            ts = [
                t
                for t in trials
                if (track == "all" or t["worker"] == track)
                and lower <= t["trial"] < lower + 10
            ]
            info["budgets"].append(
                dict(
                    worker=track,
                    roundFrom=lower,
                    roundTo=lower + 9,
                    attempts=len(ts),
                    evaluated=sum(t["l1RankIc"] is not None for t in ts),
                    admitted=sum(t["admitted"] for t in ts),
                    eventualPass=sum(t["passed"] for t in ts),
                    costUSD=sum(t["costUSD"] for t in ts),
                    duplicates=sum(t["rejectCode"] == "DUPLICATE_DIR_HASH" for t in ts),
                )
            )
    info["stress"] = []
    for track in ("W1", "W2", "all"):
        subset = [f for f in factors if track == "all" or track == f["worker"]]
        for bp in GRID:
            vals = [f["grossAnn"] - 2 * ANN * bp * 1e-4 * f["avgTurn"] for f in subset]
            info["stress"].append(
                dict(
                    worker=track,
                    costBps=bp,
                    allPos=sum(x > 0 for x in vals),
                    passPos=sum(f["passed"] and x > 0 for x, f in zip(vals, subset)),
                    medianAll=mid(vals),
                    medianPass=mid(x for x, f in zip(vals, subset) if f["passed"]),
                )
            )
    build_curves(info, vectors, sessions)
    comparison = load(MAIN / "manifest.json")["totals"]
    ensure(
        math.isclose(
            sum(l["costUSD"] for l in calls),
            comparison["estimatedCostUsd"],
            abs_tol=1e-8,
        )
        and len(factors) == comparison["admitted"]
        and len(calls) == comparison["calls"]
        and sum(t["passed"] for t in trials) == comparison["l3Pass"],
        "Controller totals disagree",
    )
    write_rows(DATA / "trials.csv", trials)
    write_rows(DATA / "admissions.csv", factors)
    write_rows(DATA / "requests.csv", calls)
    for k in ("models", "workers", "budgets", "stress"):
        write_rows(DATA / (k + ".csv"), info[k])
    info["funnel"] = dict(Counter(t["rejectCode"] or "ADMITTED" for t in trials))
    info["usage"] = dict(
        Counter(l["kind"] for l in calls),
        errors=sum(l["nonSuccess"] for l in calls),
        costUSD=sum(l["costUSD"] for l in calls),
        total=len(calls),
        numericL2=sum(l["showsL2RejectionValue"] for l in calls),
        otherL3Mentions=sum(l["mentionsL3BesidesFirewall"] for l in calls),
    )
    info["correlations"] = {
        k: float(
            spearmanr([f[k] for f in factors], [f["ic"] for f in factors]).statistic
        )
        for k in ("l1IC", "l2IC", "l1T", "cliff", "l1BE")
    }
    put(DATA / "analysis.json", info)
    print(
        "Final count / calls:",
        len(trials),
        len(factors),
        sum(t["passed"] for t in trials),
        info["usage"],
    )
    print("Outcomes:", info["funnel"])
    print("L3 days:", info["dates"], info["nDays"])
    print(
        "Factor proportions by cost:",
        [x for x in info["stress"] if x["worker"] == "all"],
    )
    print(
        "Additional ten-round slices:",
        [b for b in info["budgets"] if b["worker"] == "all"],
    )


def build_curves(info, vectors, sessions):
    # Fixed full admission book, chosen without L3 screens; rebalance to equal
    # notional across factors every five sessions. Empty model/track = cash at 0.
    model_tracks, sleeves = {}, {}
    for code in CODES.values():
        for w in ("W1", "W2"):
            signals = [
                v for k, v in vectors.items() if k.startswith(code + "-" + w + "-")
            ]
            model_tracks[code, w] = (
                np.mean(signals, axis=0)
                if signals
                else np.zeros_like(next(iter(vectors.values())))
            )
        sleeves[code] = (model_tracks[code, "W1"] + model_tracks[code, "W2"]) / 2
    for w in ("W1", "W2"):
        sleeves[w] = np.mean([model_tracks[c, w] for c in CODES.values()], axis=0)
    sleeves["Mix"] = (sleeves["W1"] + sleeves["W2"]) / 2
    # Counterfactual stopping budgets: admissions accrued so far, no L3 screen.
    # Also compare a deterministic L2-only selection to a hindsight ceiling.
    book_rows = []
    for budget in [10, 20, 30]:
        baskets = defaultdict(list)
        for code in CODES.values():
            for w in ("W1", "W2"):
                stored = [
                    f
                    for f in info["factors"]
                    if f["code"] == code and f["worker"] == w and f["trial"] <= budget
                ]
                choice = max(
                    stored, key=lambda f: (f["l2IC"], -f["trial"]), default=None
                )
                best = max(
                    stored, key=lambda f: (f["grossAnn"], -f["trial"]), default=None
                )
                book_rows.append(
                    dict(
                        budget=budget,
                        code=code,
                        worker=w,
                        admitted=len(stored),
                        eventualPass=sum(f["passed"] for f in stored),
                        topL2=choice["key"] if choice else None,
                        topL2Pass=choice["passed"] if choice else None,
                        hindsight=best["key"] if best else None,
                        topL2Gross=choice["grossAnn"] if choice else 0.0,
                        topL2Net5=choice["net5"] if choice else 0.0,
                        hindsightGross=best["grossAnn"] if best else 0.0,
                        equalGross=float(np.mean([f["grossAnn"] for f in stored]))
                        if stored
                        else 0.0,
                        equalNet5=float(np.mean([f["net5"] for f in stored]))
                        if stored
                        else 0.0,
                    )
                )
                zero = np.zeros_like(sleeves["Mix"])
                baskets["all"].append(
                    np.mean([vectors[f["key"]] for f in stored], axis=0)
                    if stored
                    else zero
                )
                baskets["val"].append(vectors[choice["key"]] if choice else zero)
        for rule, items in baskets.items():
            sleeves[f"{rule}{budget}"] = np.mean(items, axis=0)
    ensure(
        np.allclose(sleeves["Mix"], sleeves["all30"], equal_nan=True),
        "Empty group weight inconsistency",
    )
    write_rows(DATA / "selection_budgets.csv", book_rows)
    info["selection"] = book_rows
    stats, paths = [], []
    for k, matrix in (sleeves | vectors).items():
        for phase in range(5):
            for j, bp in enumerate([0, 5]):
                s, dates, nav, dd = curve(matrix[:, j], sessions, phase)
                stats.append(dict(key=k, phase=phase, costBps=bp, **s))
                if phase == 0:
                    paths.extend(
                        dict(
                            key=k,
                            exit=dt,
                            costBps=bp,
                            nav=float(val),
                            drawdown=float(dip),
                        )
                        for dt, val, dip in zip(dates, nav, dd)
                    )
    # Common phase-0 P&L, not an average of per-stock cross-sectional correlations.
    subset = [f["key"] for f in info["factors"] if f["passed"]]
    corr = []
    for label, pool in [("models", list(CODES.values())), ("L3-PASS", subset)]:
        all_paths = sleeves if label == "models" else vectors
        x = np.stack([all_paths[k][:-6:5, 0] for k in pool])
        c = np.corrcoef(x)
        ensure(np.isfinite(c).all(), "Degenerate gross series")
        corr.extend(
            dict(sample=label, key1=pool[i], key2=pool[j], rho=float(c[i, j]))
            for i, j in combinations(range(len(pool)), 2)
        )
        eig = np.linalg.eigvalsh(c)
        info[label + "Breadth"] = dict(
            count=len(pool),
            effective=float(eig.sum() ** 2 / (eig**2).sum()),
            pc1=float(eig.max() / eig.sum()),
        )
    info["portfolio"] = [s for s in stats if s["key"] in sleeves]
    info["pairCorrelations"] = corr
    write_rows(DATA / "portfolio_nav.csv", paths)
    write_rows(DATA / "rebalance_phases.csv", stats)
    write_rows(DATA / "pnl_correlations.csv", corr)


if __name__ == "__main__":
    calculate()
