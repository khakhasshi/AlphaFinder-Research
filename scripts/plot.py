"""Draw one tile per attempt, preserving trial order in each track."""

import csv
from html import escape
from dataset import ROOT, INPUT, CODES, NAMES


def read(filename):
    with (INPUT / filename).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def draw():
    colors = ["#d9e2eb", "#d47c39", "#118476", "#154f91"]
    net = {
        r["key"]
        for r in read("admissions.csv")
        if r["l3Status"] == "PASS" and float(r["net5"]) > 0
    }
    trials = read("trials.csv")
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 616" role="img">',
        "<title>480 proposals by model, task and round</title>",
        '<rect width="1000" height="616" fill="#f8fafc" rx="12"/>',
    ]

    def label(x, y, text, size=14, bold=400):
        svg.append(
            f'<text x="{x}" y="{y}" fill="#16314c" font-family="Arial,sans-serif" font-size="{size}" font-weight="{bold}">{escape(text)}</text>'
        )

    def tile(x, y, color, title):
        svg.append(
            f'<rect x="{x}" y="{y}" width="20" height="19" rx="3" fill="{color}"><title>{escape(title)}</title></rect>'
        )

    label(26, 40, "480 proposals  /  16 search paths", 24, 700)
    for i, text in enumerate(
        [
            "Rejected",
            "Admitted, failed L3",
            "Passed L3",
            "Passed L3 and positive after 5 bp",
        ]
    ):
        x = [26, 185, 422, 613][i]
        tile(x, 61, colors[i], text)
        label(x + 28, 76, text, 16)

    def left(n):
        return 216 + 24 * n + 16 * (n // 10)

    for i in range(30):
        label(left(i) + 2, 116, str(i + 1), 13)
    for j, (model, code) in enumerate(CODES.items()):
        y = 130 + j * 59
        label(26, y + 27, NAMES[model], 16, 600)
        for k, track in enumerate(["W1", "W2"]):
            top = y + k * 23
            label(172, top + 15, track)
            for t in trials:
                if (t["code"], t["worker"]) != (code, track):
                    continue
                level = int(t["admitted"]) + int(t["passed"]) + int(t["key"] in net)
                tile(
                    left(int(t["trial"]) - 1),
                    top,
                    colors[level],
                    t["key"] + " " + (t["rejectCode"] or t["l3Status"]),
                )
    return "\n".join(svg + ["</svg>"]) + "\n"


if __name__ == "__main__":
    (ROOT / "study/paths.svg").write_text(draw(), encoding="utf-8")
