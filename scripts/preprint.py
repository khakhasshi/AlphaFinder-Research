"""Render numerical inputs for the preprint from the released observations."""

import csv
from pathlib import Path
from statistics import mean
import argparse

ROOT = Path(__file__).resolve().parents[1]


def read(name):
    with (ROOT / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def rows(values):
    return "\n".join(" & ".join(map(str, r)) + r"\\" for r in values)


def fixed(x, n=2):
    return f"\u0024{float(x):.{n}f}\u0024"


def pct(x):
    return fixed(100 * float(x))


def forest(intervals):
    # The axes use different scales. The row order is shared by the two panels.
    lines = [r"\begin{tikzpicture}[x=.975mm,y=1.14mm,font=\footnotesize]"]
    items = [
        ("all_select_30-10", r"\bilingual{首选，30 轮减 10 轮}{Top pick, 30 vs. 10}"),
        ("all_select_30-20", r"\bilingual{首选，30 轮减 20 轮}{Top pick, 30 vs. 20}"),
        ("W1_matched4_21-1", r"\bilingual{W1，末段减首段}{W1, late vs. early}"),
        ("W2_matched4_21-1", r"\bilingual{W2，末段减首段}{W2, late vs. early}"),
        ("child-parent", r"\bilingual{子项减父项}{Child vs. parent}"),
    ]
    for i, (_, name) in enumerate(items):
        lines.append(rf"\node[anchor=east] at (34,{43 - i * 9}) {{{name}}};")
    for x, metric, scale, unit, title in [
        (
            64,
            "IC",
            1000,
            2.35,
            r"\bilingual{秩相关系数差（$\times 10^{-3}$）}{IC change ($\times 10^{-3}$)}",
        ),
        (121, "net5", 100, 5.85, r"\bilingual{净年化差（百分点）}{Net change (pp)}"),
    ]:
        lines.append(rf"\node at ({x},53) {{{title}}};")
        lines.append(rf"\draw[thin] ({x - 24},2)--({x + 24},2);")
        lines.append(rf"\draw[dashed,gray] ({x},2)--({x},47);")
        for k in [-2, -1, 0, 1, 2]:
            val = k * (5 if metric == "IC" else 2)
            xx = x + val * unit
            lines.append(
                rf"\draw ({xx},2)--({xx},1) node[below] {{$\scriptstyle {val}$}};"
            )
        for i, (key, _) in enumerate(items):
            r = next(
                r
                for r in intervals
                if r["comparison"] == key
                and r["metric"] == metric
                and r["block"] == "20"
            )
            low, est, high = [
                round(x + unit * scale * float(r[k]), 3)
                for k in ("low", "estimate", "high")
            ]
            y = 43 - i * 9
            lines.append(
                rf"\draw[semithick] ({low},{y})--({high},{y});\fill ({est},{y}) circle (0.9);"
            )
    return "\n".join(lines + [r"\end{tikzpicture}"])


def scatter(factors):
    parts = [
        r"\begin{tikzpicture}[x=25mm,y=11mm,font=\footnotesize]",
        r"\draw[->] (0,-2)--(4.45,-2); \draw[->] (0,-2)--(0,4.65);",
        r"\draw[gray,thin] (0,0)--(4.36,0); \draw[dashed] (0,0)--(4.22,4.22);",
        r"\foreach \x in {0,...,4} \draw (\x,-2)--++(0,-.11)node[below]{$\x$};",
        r"\foreach \y in {-2,...,4} \draw (0,\y)--++(-.045,0)node[left]{$\y$};",
        r"\node[rotate=90] at (-.57,1.25){\bilingual{毛年化收益率（\%）}{Annualized gross return (\%)}};",
        r"\node at (2.2,-2.96){\bilingual{单边 5 bp 对应的年化成本（\%）}{Annual cost at 5 bp per side (\%)}};",
    ]
    for r in sorted(factors, key=lambda z: z["passed"]):
        x, y = (
            100 * (float(r["grossAnn"]) - float(r["net5"])),
            100 * float(r["grossAnn"]),
        )
        style = "fill=black" if r["passed"] == "True" else "draw=black!65,fill=white"
        parts.append(rf"\draw[{style}] ({x:.4f},{y:.4f}) circle[radius=1.75pt];")
        if r["key"] == "F52-W1-25":
            parts.append(rf"\node[right] at ({x + 0.035:.4f},{y:.4f}) {{F52-W1-25}};")
    return "\n".join(parts + [r"\end{tikzpicture}"])


def generate():
    a = read("data/admissions")
    models = read("data/models")
    trials = read("data/trials")
    t = read("study/tables/choices")
    rand = read("study/tables/order_control")
    timing = {r["key"]: r for r in read("study/tables/timing")}
    passing = [f for f in a if f["l3Status"] == "PASS"]
    net = sorted(
        (f for f in passing if float(f["net5"]) > 0), key=lambda r: -float(r["net5"])
    )
    assert (len(trials), len(a), len(passing), len(net)) == (480, 61, 29, 6)
    yield "scatter", scatter(a)
    intervals = read("study/tables/intervals")
    yield "effects", forest(intervals)
    sensitivity = []
    for block in ("10", "20", "60"):
        result = [block]
        for metric, factor, places in [("IC", 1, 5), ("net5", 100, 2)]:
            r = next(
                i
                for i in intervals
                if i["comparison"] == "all_select_30-10"
                and i["metric"] == metric
                and i["block"] == block
            )
            lo, pt, hi = [
                format(float(r[k]) * factor, f".{places}f")
                for k in ("low", "estimate", "high")
            ]
            result.extend([pt, "$[" + lo + r",\," + hi + "]$"])
        sensitivity.append(result)
    yield "sensitivity", rows(sensitivity)
    yield (
        "models",
        rows(
            [
                [
                    m["model"],
                    m["code"],
                    m["admit"],
                    m["passW1"],
                    m["passW2"],
                    m["passed"],
                    m["net5Count"],
                    m["dup"],
                    fixed(m["costUSD"]),
                ]
                for m in models
            ]
        ),
    )

    def count(rs, k):
        return sum(int(r[k] or 0) for r in rs)

    def avg(rs, k):
        return mean(float(r[k]) for r in rs)

    segments = []
    budgets = []
    for b in (10, 20, 30):
        group = [r for r in t if int(r["budget"]) == b]
        random = [r for r in rand if int(r["budget"]) == b]
        assert len(group) == len(random) == 16
        budgets.append(
            [
                b,
                sum(bool(r["L2choice"]) for r in group),
                count(group, "passL3"),
                count(group, "netpos"),
                fixed(avg(group, "ic"), 5),
                fixed(avg(random, "random_ic"), 5),
                pct(avg(group, "gross")),
                pct(avg(group, "net5")),
            ]
        )
        rs = [r for r in trials if b - 10 < int(r["trial"]) <= b]
        assert len(rs) == 160
        segments.append(
            [
                f"{b - 9}--{b}",
                sum(r["stageReached"] != "STAGE_0" for r in rs),
                sum(r["rejectCode"] == "DUPLICATE_DIR_HASH" for r in rs),
                count(rs, "admitted"),
                *[
                    count([r for r in rs if r["worker"] == w], "passed")
                    for w in ["W1", "W2"]
                ],
                count(rs, "passed"),
                sum(b - 10 < int(r["trial"]) <= b for r in net),
            ]
        )
    yield "blocks", rows(segments)
    yield "selection", rows(budgets)
    yield (
        "survivors",
        rows(
            [
                [
                    r["key"],
                    fixed(r["ic"], 5),
                    pct(r["grossAnn"]),
                    fixed(r["be"]),
                    pct(r["net5"]),
                    pct(timing[r["key"]]["net5_2022_23"]),
                    pct(timing[r["key"]]["net5_2024H1"]),
                ]
                for r in net
            ]
        ),
    )
    # Keep every model together on one appendix page. Both editions share the rows.
    for w, codes in [
        ("catalogue1", ("A63", "A62")),
        ("catalogue2", ("A60", "F52", "F51")),
        ("catalogue3", ("O55", "K31", "H55")),
    ]:
        yield (
            w,
            rows(
                [
                    [
                        r["key"],
                        "$+$" if r["direction"] == "1" else "$-$",
                        fixed(r["l2IC"], 4),
                        fixed(r["ic"], 5),
                        fixed(r["nw"]),
                        pct(r["grossAnn"]),
                        pct(r["net5"]),
                        fixed(r["qBH"], 3),
                        r"\bilingual{是}{Yes}"
                        if r["l3Status"] == "PASS"
                        else r"\bilingual{否}{No}",
                    ]
                    for r in a
                    if r["code"] in codes
                ]
            ),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for name, body in generate():
        dest = ROOT / "report" / "tables" / (name + ".tex")
        if args.check:
            if dest.read_text(encoding="utf-8") != body + "\n":
                raise ValueError(f"{dest} differs")
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(body + "\n", encoding="utf-8")
        print(name)
