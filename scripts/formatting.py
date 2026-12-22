"""Small primitives used by the XeLaTeX exhibit writer."""

from dataset import TEX, INPUT as DATA, put, load


def txt(s):
    translate = {
        "&": r"\&",
        "%": r"\%",
        "_": r"\_",
        "#": r"\#",
        "$": r"\$",
        "{": r"\{",
        "}": r"\}",
        "^": r"\textasciicircum{}",
        "~": r"\textasciitilde{}",
        "\\": r"\textbackslash{}",
    }
    return "".join(translate.get(ch, ch) for ch in str(s))


def emit(name, text):
    put(TEX / (name + ".tex"), text + "\n")


def fmt(x, digits=2, *, sign=False, tail=""):
    if x is None:
        return r"\na"
    if round(x, digits) == 0:
        x = 0
    return format(x, ("+" if sign else "") + f".{digits}f") + tail


def pct(x, digits=1, **kw):
    return fmt(None if x is None else x * 100, digits, tail=r"\%", **kw)


def strong(s):
    return r"\key{" + str(s) + "}"


def table(headers, rows, spec=None, *, dense=False, tail=0, stretch=None):
    cols = spec or "l" + "r" * (len(headers) - 1)
    style = r"\densetab" if dense else r"\smalltab"
    if stretch:
        style += r"\renewcommand{\arraystretch}{" + str(stretch) + "}"
    h = [
        "{" + style + r"\setlength{\arrayrulewidth}{.3pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}" + cols + r"@{}}\toprule",
        " & ".join(r"\afth{" + k + "}" for k in headers) + r"\\\midrule",
    ]
    for i, row in enumerate(rows):
        assert len(row) == len(headers), (row, headers)
        if i == len(rows) - tail:
            h.append(r"\midrule")
        line = " & ".join(str(x) for x in row) + r"\\"
        if i < len(rows) - 1 and i + 1 != len(rows) - tail:
            line += r"\hline"
        h.append(line)
    h.append(r"\bottomrule\end{tabular*}\par}")
    return "\n".join(h)


def universe():
    import csv
    from collections import defaultdict
    from statistics import mean

    data = load(DATA / "universe.json")
    rows = []
    for tier, name in [("L1", "训练"), ("L2", "验证"), ("L3", "留出")]:
        r = data[tier]
        rows.append(
            [
                tier + " " + name,
                f"{r['days']:,}",
                f"{r['medianN']:,.0f}",
                f"{r['n']:,}",
                f"{r['n_valid']:,}",
                f"{r['fallback']:,}",
                str(r["clipped"]),
            ]
        )
    emit(
        "universe",
        table(
            [
                "区间",
                "交易日",
                "每日中位股数",
                "合格证券日",
                "有效标签",
                "收盘替代",
                "截尾",
            ],
            rows,
        ),
    )
    bymonth = defaultdict(list)
    with (DATA / "universe_by_date.csv").open(encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            bymonth[row["date"][:7]].append(int(row["n"]))
    months = sorted(bymonth)
    points = [mean(bymonth[m]) for m in months]
    chart = Drawing(36)
    x = lambda i: 13 + 154 * i / (len(points) - 1)
    y = lambda v: 6 + (v - 950) / 1000 * 28
    for a, b, c in [
        (0, 83.5, "Pale"),
        (83.5, 119.5, "Sky!70!white"),
        (119.5, 149, "PaleSea"),
    ]:
        chart.rect(x(a), 6, x(b) - x(a), 28, c)
    for num in [1000, 1400, 1800]:
        chart.line(13, y(num), 167, y(num), "Rule", 0.4)
        chart.label(11, y(num), str(num), "Slate", "east", True)
    for i in range(0, len(months), 24):
        chart.label(x(i), 2, months[i][:4], "Slate", small=True)
    chart.path([(x(i), y(v)) for i, v in enumerate(points)], "Sea", 1.1)
    chart.save("coverage")


class Drawing:
    def __init__(self, height):
        self.lines = [
            r"\begin{afpic}",
            rf"\path[use as bounding box] (0,0) rectangle (169,{height});",
        ]

    def rect(self, x, y, w, h, color):
        self.lines.append(
            rf"\fill[{color}] ({x:.2f},{y:.2f}) rectangle +({w:.2f},{h:.2f});"
        )

    def path(self, points, color="Rule", weight=0.55, extra=""):
        if extra:
            extra = "," + extra
        self.lines.append(
            rf"\draw[{color},line width={weight}pt{extra}] "
            + "--".join(f"({x:.3f},{y:.3f})" for x, y in points)
            + ";"
        )

    def line(self, x, y, x2, y2, *a, **kw):
        self.path([(x, y), (x2, y2)], *a, **kw)

    def dot(self, x, y, color="Sea", r=1.1):
        self.lines.append(rf"\fill[{color}] ({x:.3f},{y:.3f}) circle ({r}mm);")

    def label(self, x, y, body, color="Ink", anchor="center", small=False, bold=False):
        font = r"\tinyfig" if small else r"\figfont"
        if bold:
            font += r"\bfseries"
        self.lines.append(
            rf"\node[anchor={anchor},text={color},font={font}] at ({x:.2f},{y:.2f})"
            + "{"
            + body
            + "};"
        )

    def save(self, name):
        emit(name, "\n".join(self.lines + [r"\end{afpic}"]))


if __name__ == "__main__":
    universe()
