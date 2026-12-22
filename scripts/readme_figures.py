"""Rebuild the English and Chinese README charts from published CSVs (stdlib)."""

from pathlib import Path
import csv
from html import escape

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/images"
NAVY = "#102940"
INK = "#183451"
GRAY = "#475e76"
TEAL = "#007963"
BLUE = "#305bc0"
GOLD = "#ffcb69"
LIGHT = "#e6edf4"


def rows(file):
    with (ROOT / file).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


class Chart:
    def __init__(self, height, title):
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 {height}" width="1080" height="{height}" role="img">',
            f"<title>{escape(title)}</title>",
            '<g font-family="Arial, PingFang SC, Microsoft YaHei, sans-serif">',
        ]
        self.rect(0, 0, 1080, height, "#f6f9fc", 18)

    def rect(self, x, y, w, h, col, r=0):
        self.parts.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{col}" rx="{r}"/>'
        )

    def text(self, x, y, string, size=19, color=INK, weight=500, anchor="start"):
        self.parts.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" text-anchor="{anchor}">{escape(str(string))}</text>'
        )

    def save(self, name):
        (OUT / name).write_text(
            "\n".join(self.parts + ["</g>", "</svg>", ""]), encoding="utf-8"
        )


def figures(zh):
    def tr(en, cn):
        return cn if zh else en

    suffix = tr(".svg", ".zh-CN.svg")
    models = sorted(rows("data/models.csv"), key=lambda r: -int(r["passed"]))
    segments = [
        r
        for r in rows("study/tables/segments.csv")
        if r["scope"] == "all" and r["rounds"] in ("1-10", "11-20", "21-30")
    ]
    costs = [r for r in rows("data/stress.csv") if r["worker"] == "all"]
    totals = [
        sum(int(m[k]) for m in models)
        for k in ["rounds", "admit", "passed", "net5Count"]
    ]
    assert totals == [
        sum(int(s[k]) for s in segments) for k in ["n", "admitted", "passed", "netpos"]
    ]
    assert totals[-1] == int(next(x for x in costs if x["costBps"] == "5")["passPos"])
    title = tr("New signals per 10 rounds", "每 10 轮新增因子")
    g = Chart(438, title)
    g.rect(0, 0, 1080, 145, NAVY, 18)
    g.rect(0, 120, 1080, 25, NAVY)
    for j, (v, lab) in enumerate(
        zip(
            totals,
            [
                tr("Proposals", "候选提案"),
                tr("Admitted", "晋级因子"),
                tr("L3 passes", "通过 L3"),
                tr("Pass + net positive¹", "通过且扣费后为正¹"),
            ],
        )
    ):
        x = 40 + j * 262
        if j:
            g.rect(x - 25, 30, 1, 84, "#365068")
        g.text(x, 72, v, 53, GOLD if j == 3 else "#ffffff", 700)
        g.text(x, 111, lab, 20, "#d0e4f3", 500)
    g.text(35, 193, title, 25, INK, 700)
    for x, color, label in [
        (492, BLUE, tr("L3 passes", "通过 L3")),
        (690, TEAL, tr("Pass + net positive¹", "通过且扣费后为正¹")),
    ]:
        g.rect(x, 177, 16, 16, color, 3)
        g.text(x + 26, 192, label, 19, INK)
    for j, s in enumerate(segments):
        y = 221 + j * 54
        g.text(
            36,
            y + 23,
            tr("Rounds ", "第 ") + s["rounds"].replace("-", "–") + tr("", " 轮"),
            19,
            INK,
            600,
        )
        for k, (field, col) in enumerate([("passed", BLUE), ("netpos", TEAL)]):
            v = int(s[field])
            width = 64 * v
            g.rect(203, y + 19 * k, width, 14, col, 3)
            g.text(213 + width, y + 14 + 19 * k, v, 18, col, 700)
    g.text(
        35,
        413,
        tr(
            "160 proposals per block   •   ¹ Positive annualized spread after 5 bp per side, among L3 passes.",
            "每段 160 次提案   •   ¹ 在通过 L3 的因子中，按单边 5 个基点计费后净年化为正。",
        ),
        18,
        GRAY,
    )
    g.save("rounds" + suffix)
    title = tr("Holdout passes by task", "分任务留出通过数")
    g = Chart(488, title)
    g.text(34, 49, title, 26, INK, 700)
    g.text(
        34,
        82,
        tr("30 proposals per task and model", "每个模型每项任务 30 次提案"),
        18,
        GRAY,
    )
    g.text(615, 49, tr("Cost sensitivity", "对交易成本的敏感性"), 26, INK, 700)
    g.text(
        615,
        82,
        tr(
            "Positive after costs among 29 passes",
            "29 个通过项中，成本后净年化为正的数量",
        ),
        18,
        GRAY,
    )
    g.rect(582, 28, 1, 430, "#d5e1ec")
    for x, col, label in [
        (35, BLUE, tr("W1   Momentum", "W1   动量趋势")),
        (291, TEAL, tr("W2   Reversal", "W2   短期反转")),
    ]:
        g.rect(x, 110, 16, 16, col, 3)
        g.text(x + 26, 125, label, 18, INK, 600)
    for j, m in enumerate(models):
        y = 152 + 39 * j
        g.text(34, y + 19, m["model"], 18, INK, 600)
        x = 204
        for key, col in [("passW1", BLUE), ("passW2", TEAL)]:
            n = int(m[key])
            if n:
                g.rect(x, y, 36 * n, 26, col, 3)
                g.text(x + 18 * n, y + 19, n, 17, "white", 700, "middle")
                x += 36 * n
        g.text(536, y + 19, m["passed"], 19, INK, 700, "end")
    g.text(615, 125, tr("One-way cost", "单边成本"), 18, GRAY, 600)
    for j, r in enumerate(costs):
        y = 152 + 50 * j
        n = int(r["passPos"])
        col = TEAL if r["costBps"] == "5" else "#526f93"
        g.text(615, y + 20, r["costBps"] + " bp", 18, col, 700)
        g.rect(704, y, 290, 25, LIGHT, 3)
        g.rect(704, y, 10 * n, 25, col, 3)
        g.text(1042, y + 20, n, 19, col, 700, "end")
    g.text(
        615,
        461,
        tr(
            "Turnover proxy, excluding impact and borrow.",
            "按换手估算，未计冲击和借券成本。",
        ),
        17,
        GRAY,
    )
    g.save("tasks-costs" + suffix)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for zh in (False, True):
        figures(zh)
