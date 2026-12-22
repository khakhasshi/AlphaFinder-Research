"""Recompute from the archived AlphaFinder experiment. Usage from this checkout: uv run --locked python evolution.py"""

from pathlib import Path
import sys, csv, json, re, hashlib, itertools
from collections import Counter, defaultdict
import numpy as np
import polars as pl
from scipy.stats import binomtest

base = Path(__file__).resolve().parent
out = base / "output"
out.mkdir(exist_ok=True)
sys.path.insert(0, str(base / "scripts"))
import dataset as ds


def read(file):
    return pl.read_csv(base / "data" / f"{file}.csv").to_dicts()


def save(name, rows):
    with (out / (name + ".csv")).open("w", encoding="utf-8-sig") as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


T = read("trials")
lookup = {r["key"]: r for r in T}
F = {r["key"]: r for r in read("admissions")}
names = {ds.CODES[k]: v for k, v in ds.NAMES.items()}
codes = list(names)
paths = list(itertools.product(codes, ["W1", "W2"]))
G = {g: [r for r in T if (r["code"], r["worker"]) == g] for g in paths}
X = {}
assert len(lookup) == len(T) == 480 and len(F) == 61
for model, worker, path, run in ds.groups():
    code = ds.CODES[model]
    w = worker[:2]
    sha = run["sourceSha256"]
    seen = set()
    for i, t in enumerate(run["trials"], 1):
        k = ds.uid(model, worker, i)
        r = lookup[k]
        assert (
            r["trial"] == i
            and r["expression"] == t["expression"]
            and r["status"] == t["status"]
        )
        assert r["parentTrialId"] == t["parentTrialId"] and (
            not r["parentTrialId"] or 0 < r["parentTrialId"] < i
        )
        r.update(
            phase=(i - 1) // 10 + 1,
            track=code + "-" + w,
            reason=r["rejectCode"] or "ADMIT",
            parent=k[:-2] + str(r["parentTrialId"]).zfill(2)
            if r["parentTrialId"]
            else None,
            evaluated=int(r["l1RankIc"] is not None),
            stage2=int(r["stageReached"] == "STAGE_2"),
            dup=int(r["rejectCode"] == "DUPLICATE_DIR_HASH"),
            hypothesis=t["hypothesis"],
            rejectReason=t["rejectReason"],
        )
        r["parentStatus"] = lookup[r["parent"]]["reason"] if r["parent"] else "ROOT"
        r["root"] = lookup[r["parent"]]["root"] if r["parent"] else k
        r["depth"] = lookup[r["parent"]]["depth"] + 1 if r["parent"] else 0
        r["absT"] = abs(r["l1NwT"]) if r["l1NwT"] is not None else None
        r["signalOK"] = int(
            r["evaluated"]
            and r["l1RankIc"] >= run["settings"]["thresholds"]["minL1AbsIc"]
            and r["absT"] >= run["settings"]["thresholds"]["minL1AbsTstat"]
        )
        r["netpos"] = int(k in F and F[k]["net5"] > 0)
        r["stat"] = int(k in F and F[k]["nw"] > 1.96)
        if k in F:
            a = F[k]
            v = ds.load(base / "data/replay" / (k + ".json"))
            assert (
                v["l3Identical"]
                and v["sourceSha256"] == sha
                and run["l3Reports"][a["factorId"]]["status"] == r["l3Status"]
            )
            assert len(v["spread"]) == 620 and (not X or v["dates"] == dates)
            dates = v["dates"]
            net = (np.array(v["spread"]) - 0.001 * v["meanTurn"]) * 252 / 5
            assert abs(net.mean() - a["net5"]) < 1e-8
            X[k] = np.column_stack([v["ic"], np.array(v["spread"]) * 252 / 5, net])
            assert abs(X[k][:, 0].mean() - a["ic"]) < 1e-8
assert len(X) == 61


def sumf(rs, k):
    return sum(r[k] for r in rs)


def avg(a):
    return float(np.mean(a)) if len(a) else None


def summ(a):
    s = dict(
        n=len(a),
        **{
            k: sumf(a, k)
            for k in [
                "evaluated",
                "dup",
                "signalOK",
                "stage2",
                "admitted",
                "passed",
                "netpos",
                "stat",
                "costUSD",
            ]
        },
    )
    for k in ("l1RankIc", "absT", "l1BreakevenBps", "l1Turnover", "l1NetLsSharpe"):
        y = [r[k] for r in a if r[k] is not None]
        s["med_" + k] = float(np.median(y)) if y else None
    for k in ("ic", "net5", "grossAnn", "nw", "be"):
        s["mean_" + k] = avg([F[r["key"]][k] for r in a if r["admitted"]])
    return s


panels = {
    **{"all": T},
    **{w: [r for r in T if r["worker"] == w] for w in ("W1", "W2")},
    **{c: [r for r in T if r["code"] == c] for c in codes},
    **{"-".join(g): v for g, v in G.items()},
}
phases = {"1-10": (1, 10), "11-20": (11, 20), "21-30": (21, 30), "1-30": (1, 30)}


def cut(a, i, j):
    return [r for r in a if i <= r["trial"] <= j]


segments = {
    (name, label): summ(cut(a, i, j))
    for name, a in panels.items()
    for label, (i, j) in phases.items()
}
if __name__ == "__main__":
    save("segments", [dict(scope=k, rounds=l, **s) for (k, l), s in segments.items()])
    for name, a in panels.items():
        print(
            name,
            " ".join(
                "/".join(
                    str(s[k])
                    for k in [
                        "evaluated",
                        "stage2",
                        "admitted",
                        "passed",
                        "netpos",
                        "dup",
                    ]
                )
                for s in [segments[name, h] for h in phases]
            ),
            " ".join(
                str(r["trial"]) + ("+" if r["netpos"] else "") for r in a if r["passed"]
            ),
        )
    for label in phases:
        print(label, segments["all", label])


def parents(a, reason=None):
    return [
        (lookup[r["parent"]], r)
        for r in a
        if r["parent"] and (reason is None or r["parentStatus"] == reason)
    ]


def diag(a):
    z = parents(a)
    bad = [(p, c) for p, c in z if not p["admitted"]]
    same = [(p, c) for p, c in z if p["admitted"] and c["admitted"]]
    from_bad = [c for p, c in bad]
    from_good = [c for p, c in z if p["admitted"]]
    weak = [(p, c) for p, c in z if p["reason"] == "WEAK_L1_SIGNAL"]
    cost = [(p, c) for p, c in z if p["reason"].startswith("HIGH_TURN")]
    return dict(
        edges=len(z),
        roots=len(a) - len(z),
        pass_roots=len({r["root"] for r in a if r["passed"]}),
        from_rejected=len(bad),
        same_fail=sum(p["reason"] == c["reason"] for p, c in bad),
        repair_admit=sumf(from_bad, "admitted"),
        repair_pass=sumf(from_bad, "passed"),
        repair_net=sumf(from_bad, "netpos"),
        from_admit=len(from_good),
        child_admit=len(same),
        child_pass=sumf(from_good, "passed"),
        child_net=sumf(from_good, "netpos"),
        pair_ic_improved=sum(F[c["key"]]["ic"] > F[p["key"]]["ic"] for p, c in same),
        pair_net_improved=sum(
            F[c["key"]]["net5"] > F[p["key"]]["net5"] for p, c in same
        ),
        weak=len(weak),
        weak_fixed=sum(c["signalOK"] for p, c in weak),
        cost=len(cost),
        cost_BE_higher=sum(
            c["evaluated"] and c["l1BreakevenBps"] > p["l1BreakevenBps"]
            for p, c in cost
        ),
        cost_admit=sum(c["admitted"] for p, c in cost),
        cost_net=sum(c["netpos"] for p, c in cost),
    )


D = {name: diag(a) for name, a in panels.items()}


def novelty(a):
    seen = set()
    roots = set()
    first = set()
    skel = set()
    for r in a:
        expr = re.sub(r"\s+", "", r["expression"])
        expr = re.sub(r"(?<![a-zA-Z_])\b\d+(?:\.\d+)?(?:e[-+]?\d+)?\b", "#", expr)
        r["newShape"] = int(expr not in seen)
        seen.add(expr)
        r["newPassingShape"] = int(r["passed"] and expr not in skel)
        r["newPassingRoot"] = int(r["passed"] and r["root"] not in roots)
        r["firstPass"] = int(r["passed"] and not first)
        if r["passed"]:
            roots.add(r["root"])
            first.add(r["track"])
            skel.add(expr)


for a in G.values():
    novelty(a)
if __name__ == "__main__":
    save("lineage_stats", [dict(scope=k, **v) for k, v in D.items()])
    for k in ["all"] + codes:
        print(k, *D[k].values())
    print(*D["all"].keys())
    for name in ["all", "W1", "W2"] + codes:
        print(
            name,
            [
                [
                    sumf([r for r in panels[name] if r["phase"] == i], k)
                    for i in (1, 2, 3)
                ]
                for k in [
                    "newShape",
                    "newPassingRoot",
                    "firstPass",
                    "newPassingShape",
                    "passed",
                ]
            ],
        )
    for p, c in parents(T):
        if p["admitted"] and c["admitted"]:
            print(
                p["key"],
                c["key"],
                *(
                    round((F[c["key"]][m] - F[p["key"]][m]) * 10000, 1)
                    for m in ("ic", "net5")
                ),
            )
    for name in ["all", "W1", "W2"] + codes:
        print(
            name,
            *[
                tuple(
                    round(segments[name, label][k] or 0, 3)
                    for k in [
                        "med_absT",
                        "med_l1Turnover",
                        "med_l1NetLsSharpe",
                        "mean_ic",
                        "mean_net5",
                    ]
                )
                for label in list(phases)[:3]
            ],
        )


def selected(a, b):
    pool = [r for r in a if r["admitted"] and r["trial"] <= b]
    return max(pool, key=lambda r: (r["l2RankIc"], -r["trial"]), default={}).get("key")


zero = np.zeros((620, 3))


def groupmean(a):
    return (
        np.mean([X[r["key"]] for r in a if r["admitted"]], axis=0)
        if any(r["admitted"] for r in a)
        else zero
    )


def avg_pick(groups, b):
    return np.mean([X.get(selected(G[g], b), zero) for g in groups], axis=0)


B = (10, 20, 30)
pick = []
for g in paths:
    for b in B:
        k = selected(G[g], b)
        pick.append(
            dict(
                track="-".join(g),
                budget=b,
                L2choice=k,
                passL3=lookup[k]["passed"] if k else None,
                **dict(zip(["ic", "gross", "net5"], X.get(k, zero).mean(0))),
                netpos=lookup[k]["netpos"] if k else 0,
            )
        )
for r, ref in zip(
    pick,
    sorted(
        read("selection_budgets"),
        key=lambda x: (codes.index(x["code"]), x["worker"], x["budget"]),
    ),
):
    assert ref["topL2"] == r["L2choice"] and abs(ref["topL2Net5"] - r["net5"]) < 1e-7
scenarios = {}
for name, gs in [("all", paths), ("W1", paths[::2]), ("W2", paths[1::2])]:
    for l, h in [(10, 30), (20, 30), (10, 20)]:
        scenarios[f"{name}_select_{h}-{l}"] = avg_pick(gs, h) - avg_pick(gs, l)
    for i in [11, 21]:
        a = [r for g in gs for r in G[g]]
        scenarios[f"{name}_cohort_{i}-1"] = groupmean(cut(a, i, i + 9)) - groupmean(
            cut(a, 1, 10)
        )
        same = [
            g
            for g in gs
            if sumf(G[g][:10], "admitted") and sumf(G[g][i - 1 : i + 9], "admitted")
        ]
        if same:
            scenarios[f"{name}_matched{len(same)}_{i}-1"] = np.mean(
                [groupmean(G[g][i - 1 : i + 9]) - groupmean(G[g][:10]) for g in same],
                axis=0,
            )
pairs = [(p["key"], c["key"]) for p, c in parents(T) if p["admitted"] and c["admitted"]]
scenarios["child-parent"] = np.mean([X[c] - X[p] for p, c in pairs], axis=0)
for p, c in pairs:
    scenarios[c + " minus " + p] = X[c] - X[p]
for k in X:
    if lookup[k]["netpos"]:
        scenarios[k] = X[k]


def bootstrap(L):
    # Synchronized circular moving-block bootstrap. Conditional on the observed proposals and screening decisions.
    rng = np.random.default_rng(1222 + L)
    n = 620
    M = 10000
    vals = np.column_stack(list(scenarios.values()))
    tot = vals.mean(0)
    K = (n + L - 1) // L
    cs = np.cumsum(np.vstack([np.zeros((1, len(tot))), vals, vals[:L]]), 0)
    draws = rng.integers(n, size=(M, K))
    partial = cs[draws[:, -1] + n - L * (K - 1)] - cs[draws[:, -1]]
    res = (cs[L : L + n] - cs[:n])[draws[:, :-1]].sum(axis=1) + partial
    lo, hi = np.quantile(res / n, [0.025, 0.975], axis=0)
    return [
        dict(comparison=k, block=L, metric=m, estimate=t, low=l, high=h)
        for (k, m), t, l, h in zip(
            itertools.product(scenarios, ["IC", "gross", "net5"]), tot, lo, hi
        )
    ]


if __name__ == "__main__":
    save("choices", pick)
    intervals = [r for l in (10, 20, 60) for r in bootstrap(l)]
    save("intervals", intervals)
    for r in intervals:
        if (
            r["block"] == 20
            and r["metric"] != "gross"
            and ("minus" not in r["comparison"] or "F52-W1-25" in r["comparison"])
        ):
            print(
                r["comparison"],
                r["metric"],
                *(
                    round(r[k] * (10000 if r["metric"] == "IC" else 100), 3)
                    for k in ("estimate", "low", "high")
                ),
            )
    for b in B:
        rows = [r for r in pick if r["budget"] == b]
        print(
            "budget",
            b,
            sum(bool(r["L2choice"]) for r in rows),
            sum(r["passL3"] or 0 for r in rows),
            sumf(rows, "netpos"),
            avg_pick(paths, b).mean(0),
        )
    for g in paths:
        print(
            "-".join(g),
            *[
                str(r["L2choice"]) + ":" + str(round(r["net5"] * 100, 3))
                for r in pick
                if r["track"] == "-".join(g)
            ],
        )
    for j in (10, 20):
        changes = [g for g in paths if selected(G[g], 30) != selected(G[g], j)]
        print("change", j, changes)
    for name, a in [("all", T), ("W1", panels["W1"]), ("W2", panels["W2"])]:
        for k in [
            "passed",
            "admitted",
            "netpos",
            "dup",
            "med_l1Turnover",
            "med_l1NetLsSharpe",
        ]:
            groups = [c if name == "all" else c + "-" + name for c in codes]
            dx = np.array(
                [segments[c, "21-30"][k] - segments[c, "1-10"][k] for c in groups]
            )
            print(
                name,
                k,
                dx.round(3),
                Counter(np.sign(dx)),
                round(binomtest(int((dx > 0).sum()), int((dx != 0).sum())).pvalue, 3)
                if any(dx)
                else "-",
            )
    for c in codes:
        excl = [g for g in paths if g[0] != c]
        print(
            "drop",
            c,
            100 * (avg_pick(excl, 30) - avg_pick(excl, 20)).mean(0)[2],
            sumf([r for r in T if r["code"] != c and r["phase"] == 3], "passed")
            - sumf([r for r in T if r["code"] != c and r["phase"] == 1], "passed"),
        )


def counterfactual():
    # Random-order benchmark for a fixed archive, with L2 ties resolved by original ID.
    from math import comb

    rows = []
    for g, a in G.items():
        pool = sorted(
            [r for r in a if r["admitted"]], key=lambda r: (-r["l2RankIc"], r["trial"])
        )
        for b in B:
            wt = np.array([comb(29 - i, b - 1) / comb(30, b) for i in range(len(pool))])
            idle = comb(30 - len(pool), b) / comb(30, b)
            assert abs(sum(wt) + idle - 1) < 1e-9
            k = selected(a, b)
            row = dict(group="-".join(g), budget=b, choice=k, random_active=1 - idle)
            for col in ["ic", "net5", "passed"]:
                row["random_" + col] = sum(
                    w * F[r["key"]][col] for w, r in zip(wt, pool)
                )
                row["actual_" + col] = F[k][col] if k else 0
            rows.append(row)
    return rows


if __name__ == "__main__":
    rows = counterfactual()
    save("order_control", rows)
    for b in B:
        print(
            b,
            {
                k: round(avg([t[k] for t in rows if t["budget"] == b]), 7)
                for k in list(rows[0])[3:]
            },
        )
    details = []
    for k, r in lookup.items():
        v = F.get(k, {})
        row = {
            x: r[x]
            for x in (
                "key",
                "model",
                "worker",
                "trial",
                "parent",
                "root",
                "depth",
                "mutationType",
                "reason",
                "parentStatus",
                "hypothesis",
                "expression",
                "rejectReason",
                "l1RankIc",
                "absT",
                "l1Turnover",
                "l1BreakevenBps",
                "l2RankIc",
                "l3Status",
                "newPassingRoot",
                "firstPass",
                "costUSD",
            )
        }
        row.update(
            {
                m: v.get(m)
                for m in ["direction", "ic", "nw", "grossAnn", "net5", "be", "qBH"]
            }
        )
        row.update({f"chosen{b}": selected(panels[r["track"]], b) == k for b in B})
        details.append(row)
    save("rounds", details)
    sensitivity = []
    for scope, a in panels.items():
        for block, (l, h) in phases.items():
            y = cut(a, l, h)
            f = [F[r["key"]] for r in y if r["passed"]]
            s = dict(
                scope=scope,
                rounds=block,
                passL3=len(f),
                **{
                    f"positive{c}bp": sum(x["be"] > c for x in f)
                    for c in (1, 2, 3, 5, 10)
                },
                **{
                    m: sumf(y, m)
                    for m in (
                        "newShape",
                        "newPassingShape",
                        "newPassingRoot",
                        "firstPass",
                    )
                },
                **{k: v for k, v in diag(y).items() if k not in ("pass_roots",)},
            )
            sensitivity.append(s)
    save("sensitivity", sensitivity)
    for r in sensitivity[:12]:
        print(*list(r.values())[:12])
    print("years")
    for k in X:
        if lookup[k]["netpos"]:
            print(
                k,
                (X[k][:501, 2].mean() * 100).round(3),
                (X[k][501:, 2].mean() * 100).round(3),
            )
    for w in ("W1", "W2"):
        for b in B:
            gs = [g for g in paths if g[1] == w]
            ks = [selected(G[g], b) for g in gs]
            print(
                w, b, sum(lookup[k]["passed"] for k in ks if k), avg_pick(gs, b).mean(0)
            )
if __name__ == "__main__":
    save(
        "pairs",
        [
            dict(
                parent=p,
                child=c,
                deltaIC=F[c]["ic"] - F[p]["ic"],
                deltaNet5=F[c]["net5"] - F[p]["net5"],
                spreadCorr=np.corrcoef(X[p][:, 1], X[c][:, 1])[0, 1],
            )
            for p, c in pairs
        ],
    )
    save(
        "timing",
        [
            dict(
                key=k,
                IC=F[k]["ic"],
                net5=F[k]["net5"],
                nw=F[k]["nw"],
                qBH=F[k]["qBH"],
                net5_2022_23=v[:501, 2].mean(),
                net5_2024H1=v[501:, 2].mean(),
                **{"net5offset" + str(i): v[i::5, 2].mean() for i in range(5)},
            )
            for k, v in X.items()
        ],
    )
    assert dates[500].startswith("2023") and dates[501].startswith("2024")
    save(
        "five_rounds",
        [
            dict(
                scope=name,
                first=i,
                last=i + 4,
                **summ(cut(a, i, i + 4)),
                firstPass=sumf(cut(a, i, i + 4), "firstPass"),
                newPassingRoot=sumf(cut(a, i, i + 4), "newPassingRoot"),
            )
            for name, a in panels.items()
            for i in range(1, 31, 5)
        ],
    )
    agg = []
    for g, a in G.items():
        for i in (1, 11, 21):
            subset = cut(a, i, i + 9)
            v = groupmean(subset).mean(0)
            agg.append(
                dict(
                    track="-".join(g),
                    first=i,
                    last=i + 9,
                    n=sumf(subset, "admitted"),
                    ic=v[0] if sumf(subset, "admitted") else None,
                    net5=v[2] if sumf(subset, "admitted") else None,
                )
            )
    save("by_track", agg)
    save(
        "repair_labels",
        [
            dict(label=m, **summ([r for r in T if r["mutationType"] == m]))
            for m in sorted(set(t["mutationType"] for t in T))
        ],
    )
    save(
        "l3_correlations",
        [
            dict(key=k, **{j: np.corrcoef(X[k][:, 1], X[j][:, 1])[0, 1] for j in X})
            for k in X
        ],
    )
