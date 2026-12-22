"""Build the publication tables and vector charts from the verified exports."""

from collections import Counter
import csv
import math
from statistics import median

import numpy as np

from dataset import (
    CODES,
    NAMES,
    WORKERS,
    INPUT,
    DATA,
    TEX,
    MAIN,
    ARCHIVE,
    FABLE,
    load,
    write_rows,
    ensure,
)
from formatting import Drawing, table, emit, fmt, txt, pct, strong, universe

ALL = list(CODES.values())
LABEL = {CODES[m]: NAMES[m] for m in NAMES}
TRACKS = ("W1", "W2")
TONE = {"W1": "Blue", "W2": "Sea"}
OUTCOMES = {
    "WEAK_L1_SIGNAL": "L1 信号不足",
    "HIGH_TURNOVER_OR_LOW_BREAKEVEN": "成本或换手",
    "COMPLEXITY_EXCEEDED": "算子过多",
    "CROSS_POD_REDUNDANT": "与库内高度相关",
    "DUPLICATE_DIR_HASH": "方向哈希重复",
    "SP500_CAPACITY_FLIP": "大盘子池反向",
    "DUAL_AUDIT_FAILED": "因果或重锚审计失败",
    "PARAMETER_CLIFF_FRAGILE": "参数扰动不稳",
    "L2_VAL_SIGN_FLIP": "L2 方向或强度",
    "GATE5_WINDOW_TOO_SHORT": "缺少足够长的窗口",
    "GATE5_MISSING_DOMAIN_FIELD": "缺少必需字段",
    "GATE5_DISALLOWED_FIELD": "越出字段范围",
    "ERA_INCONSISTENT": "年代一致性不足",
    "EXCESSIVE_SIZE_EXPOSURE": "规模暴露",
    "UNKNOWN_OPERATOR": "未注册算子",
    "ADMITTED": "晋级",
}


def csv_rows(filename):
    with (DATA / filename).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def signed(x, precision=2):
    return pct(x, precision, sign=True)


def hit(s):
    return sum(r["passed"] for r in s)


def small(x):
    return r"{\tinyfig " + str(x) + "}"


def card_row(name, cards):
    emit(
        name,
        r"\three"
        + "".join(
            "{\\card{" + a + "}{" + str(b) + "}{" + d + "}}" for a, b, d in cards
        ),
    )


def document_numbers(info, trials, factors):
    # Non-numeric data never enter a TeX command without escaping.
    ps = [f for f in factors if f["passed"]]
    data = {
        "NAdm": len(factors),
        "NPass": len(ps),
        "NFail": len(factors) - len(ps),
        "NHash": len({t["dirHash"] for t in trials}),
        "NComp": sum(t["stageReached"] != "STAGE_0" for t in trials),
        "NSec": sum(t["stageReached"] == "STAGE_2" for t in trials),
        "NDup": info["funnel"].get("DUPLICATE_DIR_HASH", 0),
        "NNT": sum(f["nw"] >= 1.96 for f in ps),
        "NSafe": sum(f["net5"] > 0 for f in ps),
        "NBroad": sum(f["nw"] >= 1.96 and f["net5"] > 0 for f in ps),
        "NBh": sum(f["qBH"] <= 0.05 for f in factors),
        "NBon": sum(f["pBonf"] <= 0.05 for f in factors),
        "NJoint": sum(f["both5"] for f in ps),
        "NStable": sum(f["posYears"] == 1 for f in ps),
        "NCalls": info["usage"]["total"],
        "NRepairs": info["usage"].get("repair", 0),
        "NReflections": info["usage"].get("reflection", 0),
        "NErr": info["usage"]["errors"],
        "LTwoNumeric": info["usage"]["numericL2"],
        "ApiUSD": fmt(info["usage"]["costUSD"]),
        "RateA": pct(len(factors) / len(trials)),
        "RateP": pct(len(ps) / len(trials)),
        "RateC": pct(len(ps) / len(factors)),
        "MedianIC": fmt(median(f["ic"] for f in ps), 4),
        "MedBE": fmt(median(f["be"] for f in ps), 2),
        "PnlPairs": len(ps) * (len(ps) - 1) // 2,
        "NewPass": sum(f["trial"] > 10 for f in ps),
        "NWOne": sum(f["worker"] == "W1" for f in ps),
        "NWTwo": sum(f["worker"] == "W2" for f in ps),
    }
    for worker, name in [("W1", "One"), ("W2", "Two")]:
        group = [f for f in ps if f["worker"] == worker]
        data["PassMinus" + name] = sum(f["direction"] == -1 for f in group)
        data["Exposure" + name] = fmt(median(f["reversal"] for f in group), 3)
    for label, select in [("Pass", "L3-PASS"), ("Model", "models")]:
        c = info[select + "Breadth"]
        corr = [r["rho"] for r in info["pairCorrelations"] if r["sample"] == select]
        data["Effective" + label] = fmt(c["effective"])
        data["First" + label] = pct(c["pc1"])
        data["Corr" + label] = fmt(median(corr), 2)
        data["High" + label] = sum(abs(x) > 0.70 for x in corr)
    emit(
        "numbers",
        "\n".join("\\newcommand{\\" + k + "}{" + str(v) + "}" for k, v in data.items()),
    )
    card_row(
        "headlines",
        [
            ("提交至晋级", f"{len(factors)} / 480", data["RateA"] + " 的候选晋级"),
            (
                "晋级至留出通过",
                f"{len(ps)} / {len(factors)}",
                data["RateC"] + " 的晋级候选通过",
            ),
            (
                "通过且扣 5 bp 后为正",
                f"{data['NSafe']} / {len(ps)}",
                "以 L3 算术年化计算",
            ),
        ],
    )


def scoreboards(info, trials, factors):
    models = info["models"]
    unit = {(u["code"], u["worker"]): u for u in info["workers"]}
    ordered = sorted(models, key=lambda r: (-r["passed"], ALL.index(r["code"])))
    chart = Drawing(59)
    peak = max(r["passed"] for r in ordered)
    for i, r in enumerate(ordered):
        y = 54.5 - i * 7.1
        chart.label(0, y, r["model"], anchor="west", bold=(i == 0))
        length = 108 / peak
        chart.rect(35, y - 2.35, 108, 4.7, "Pale")
        for val, pre, col in [
            (r["passW1"], 0, "Blue"),
            (r["passW2"], r["passW1"], "Sea"),
        ]:
            if val:
                chart.rect(35 + pre * length, y - 2.35, val * length, 4.7, col)
                chart.label(
                    35 + (pre + val / 2) * length,
                    y,
                    str(val),
                    "white",
                    small=True,
                    bold=True,
                )
        chart.label(149, y, str(r["passed"]), "Ink", "west", bold=True)
        chart.label(168, y, "/ " + str(r["admit"]), "Slate", "east", True)
    chart.save("leaders")
    rows = []
    for r in ordered:
        u1, u2 = [unit[r["code"], w] for w in TRACKS]
        rows.append(
            [
                r["model"],
                f"{u1['numPass']} / {u1['numAdmit']}",
                f"{u2['numPass']} / {u2['numAdmit']}",
                strong(r["passed"]),
                r["net5Count"],
                r["nwCount"],
                fmt(r["costUSD"]),
                fmt(r["usdPerPass"]),
            ]
        )
    emit(
        "scores",
        table(
            [
                "模型",
                "W1 过/晋",
                "W2 过/晋",
                "通过",
                "费后正",
                "强度",
                "费用",
                "每通过",
            ],
            rows,
            dense=True,
            stretch=1.42,
        ),
    )
    flow = []
    for w, label in [("W1", "W1 动量"), ("W2", "W2 反转"), ("all", "合计")]:
        ts = [t for t in trials if w == "all" or t["worker"] == w]
        fs = [f for f in factors if w == "all" or f["worker"] == w]
        flow.append(
            [
                label,
                len(ts),
                sum(t["stageReached"] != "STAGE_0" for t in ts),
                sum(t["stageReached"] == "STAGE_2" for t in ts),
                len(fs),
                strong(hit(ts)),
                pct(hit(ts) / len(ts)),
                pct(hit(ts) / len(fs)),
            ]
        )
    emit(
        "funnel",
        table(
            [
                "任务",
                "提交",
                "进入 L1",
                "进入 S2",
                "晋级",
                "通过",
                "通过/提交",
                "通过/晋级",
            ],
            flow,
            tail=1,
        ),
    )
    reasons = sorted(
        (k for k in info["funnel"] if k != "ADMITTED"), key=lambda k: -info["funnel"][k]
    )
    scale = 88 / max(info["funnel"][k] for k in reasons)
    chart = Drawing(len(reasons) * 6.7 + 10)
    top = len(reasons) * 6.7 + 6
    chart.label(0, top, "首个拦截原因", "Slate", "west", bold=True)
    for i, (h, c) in enumerate([("W1", "Blue"), ("W2", "Sea"), ("合计", "Ink")]):
        chart.label(143 + i * 12.4, top, h, c, "east", bold=True)
    rejects = []
    for j, k in enumerate(reasons):
        y = top - (j + 1) * 6.7
        a, b = [
            sum(t["rejectCode"] == k and t["worker"] == w for t in trials)
            for w in TRACKS
        ]
        name = OUTCOMES.get(k, txt(k))
        chart.label(0, y, name, "Ink", "west", small=True)
        chart.rect(40, y - 1.55, 88, 3.1, "Pale")
        chart.rect(40, y - 1.55, a * scale, 3.1, "Blue")
        chart.rect(40 + a * scale, y - 1.55, b * scale, 3.1, "Sea")
        for i, v in enumerate([a, b, a + b]):
            chart.label(
                143 + i * 12.4, y, str(v), "Ink", "east", small=True, bold=i == 2
            )
        rejects.append(dict(code=k, reason=name, W1=a, W2=b, all=a + b))
    chart.save("reasons")
    write_rows(DATA / "rejections.csv", rejects)
    rows = []
    for code in ALL:
        for w in TRACKS:
            u = unit[code, w]
            ts = [t for t in trials if t["code"] == code and t["worker"] == w]
            rows.append(
                [
                    LABEL[code] if w == "W1" else "",
                    w,
                    u["stage0"],
                    u["nDup"],
                    u["stage2"],
                    u["numAdmit"],
                    strong(u["numPass"]),
                    u["firstPass"] or r"\na",
                    u["calls"],
                    fmt(u["costUSD"], 3),
                ]
            )
    emit(
        "units",
        table(
            [
                "模型",
                "任务",
                "静态拒绝",
                "重复",
                "S2",
                "晋级",
                "通过",
                "首过轮",
                "请求",
                "美元",
            ],
            rows,
            dense=True,
            stretch=1.49,
        ),
    )


def timeline(info, trials, factors):
    pic = Drawing(113)

    def x(i):
        return 31 + 4.21 * (i - 1) + 2 * ((i - 1) // 10)

    for i in (1, 11, 21):
        pic.label(x(i) + 20.9, 109.5, f"{i}--{i + 9} 轮", "Slate", bold=True)
    pic.label(0, 109.5, "模型与任务", "Slate", "west", bold=True)
    pic.label(169, 109.5, "过", "Slate", "east", bold=True)
    for row, code in enumerate(ALL):
        for row2, w in enumerate(TRACKS):
            y = 102 - row * 12.5 - row2 * 5.2
            if not row2:
                pic.label(
                    0,
                    y - 2.6,
                    {"A63": "Astra 6.3", "A62": "Astra 6.2", "A60": "Astra 6"}.get(
                        code, LABEL[code]
                    ),
                    anchor="west",
                    small=True,
                    bold=True,
                )
            pic.label(28.8, y, w, TONE[w], "east", True, True)
            ts = [t for t in trials if t["code"] == code and t["worker"] == w]
            for t in ts:
                pos = x(t["trial"])
                color = (
                    "Sea"
                    if t["passed"]
                    else "Blue"
                    if t["admitted"]
                    else "Amber"
                    if t["rejectCode"] == "DUPLICATE_DIR_HASH"
                    else "Grey"
                    if t["stageReached"] == "STAGE_0"
                    else "Rule!75!white"
                )
                pic.rect(pos, y - 1.97, 3.76, 3.94, color)
                if t["passed"]:
                    pic.dot(pos + 1.88, y, "white", 0.58)
            pic.label(168.6, y, str(hit(ts)), anchor="east", small=True, bold=True)
        if row != 7:
            pic.line(0, y - 3.68, 169, y - 3.68, "Rule", 0.34)
    pic.save("timeline")
    rows = [
        [
            str(b["roundFrom"]) + "--" + str(b["roundTo"]),
            b["evaluated"],
            b["duplicates"],
            b["admitted"],
            strong(b["eventualPass"]),
            fmt(b["costUSD"]),
            fmt(b["costUSD"] / b["eventualPass"] if b["eventualPass"] else None),
        ]
        for b in info["budgets"]
        if b["worker"] == "all"
    ]
    emit(
        "thirds",
        table(
            ["轮次", "有 L1", "重复", "晋级", "最终通过", "费用", "每通过成本"], rows
        ),
    )
    rows = []
    for key, name in [
        ("EXPLORE", "独立探索"),
        ("NEAR_MISS_REPAIR", "临界修复"),
        ("CONTRASTIVE_REFINE", "对照改进"),
        ("ORTHOGONAL_BRANCH", "正交分支"),
    ]:
        s = [t for t in trials if t["mutationType"] == key]
        rows.append(
            [
                name,
                len(s),
                sum(t["stageReached"] == "STAGE_0" for t in s),
                sum(t["admitted"] for t in s),
                strong(hit(s)),
                pct(hit(s) / len(s)),
                pct(sum(t["parentTrialId"] is not None for t in s) / len(s)),
            ]
        )
    emit(
        "moves",
        table(
            ["声明的动作", "提交", "静态拒绝", "晋级", "通过", "通过/提交", "有父轮次"],
            rows,
        ),
    )
    parent = {t["key"]: t for t in trials}
    pair_rows = []
    for t in trials:
        if t["parentTrialId"] is None:
            continue
        pid = t["key"][:-2] + str(t["parentTrialId"]).zfill(2)
        earlier = parent.get(pid)
        if earlier is None or earlier["trial"] >= t["trial"]:
            continue
        pair_rows.append(
            dict(
                child=t["key"],
                parent=pid,
                base=earlier["rejectCode"] or "ADMITTED",
                result=t["rejectCode"] or "ADMITTED",
                admit=t["admitted"],
                passed=t["passed"],
            )
        )
    write_rows(DATA / "lineage.csv", pair_rows)
    totals = Counter(r["base"] for r in pair_rows)
    rows = []
    for key, n in totals.most_common(5):
        s = [r for r in pair_rows if r["base"] == key]
        rows.append(
            [
                OUTCOMES.get(key, txt(key)),
                n,
                sum(r["result"] == key for r in s),
                sum(r["admit"] for r in s),
                hit(s),
            ]
        )
    emit(
        "parents", table(["父轮次状态", "子提案", "相同状态", "子晋级", "子通过"], rows)
    )
    exposure = []
    for code in ALL:
        s = [t for t in trials if t["code"] == code]
        p = [f for f in factors if f["code"] == code and f["passed"]]
        exposure.append(
            [LABEL[code]]
            + [hit([t for t in s if t["trial"] <= k]) for k in (10, 20, 30)]
            + [
                sum(t["rejectCode"] == "DUPLICATE_DIR_HASH" for t in s),
                sum(t["rejectCode"] == "HIGH_TURNOVER_OR_LOW_BREAKEVEN" for t in s),
                fmt(median(f["be"] for f in p), 2) if p else r"\na",
            ]
        )
    emit(
        "progression",
        table(
            [
                "模型",
                "累计 10",
                "累计 20",
                "累计 30",
                "重复",
                "成本拦截",
                "通过项 BE 中位",
            ],
            exposure,
            dense=True,
            stretch=1.58,
        ),
    )


def case_tables(info, trials, factors):
    ps = [f for f in factors if f["passed"]]
    for w in TRACKS:
        rows = []
        for code in ALL:
            ss = [f for f in factors if f["worker"] == w and f["code"] == code]
            passed = [f for f in ss if f["passed"]]
            # No swapping objective by model: report the largest L3 IC among PASS only.
            if passed:
                lead = max(passed, key=lambda f: f["ic"])
                rows.append(
                    [
                        LABEL[code],
                        f"{len(passed)} / {len(ss)}",
                        f"{lead['trial']:02d}",
                        fmt(lead["ic"], 4),
                        fmt(lead["nw"]),
                        pct(lead["grossAnn"], 2),
                        fmt(lead["sharpe"]),
                        fmt(lead["be"], 2),
                        fmt(lead["reversal"], 2),
                    ]
                )
            else:
                rows.append([LABEL[code], f"0 / {len(ss)}"] + [r"\na"] * 7)
        emit(
            "leaders" + w,
            table(
                [
                    "模型",
                    "过/晋",
                    "轮",
                    "IC",
                    "NW $t$",
                    "毛年化",
                    "夏普",
                    "BE",
                    "反转相关",
                ],
                rows,
                dense=True,
                stretch=1.55,
            ),
        )
    # Trace exposure to a fixed five-day reversal proxy, not just DSL sign.
    graph = Drawing(43)

    def px(v):
        return 13 + (v + 1) * 75

    for level in [-1, -0.5, 0, 0.5, 1]:
        graph.line(px(level), 8, px(level), 41, "Grey" if level == 0 else "Rule", 0.6)
        graph.label(px(level), 3.5, fmt(level, 1), "Slate", small=True)
    for j, w in enumerate(TRACKS):
        y = 32 - j * 16
        graph.label(0, y, w, TONE[w], "west", bold=True)
        group = [f for f in ps if f["worker"] == w]
        xs = sorted(t["reversal"] for t in group)
        graph.line(px(min(xs)), y, px(max(xs)), y, TONE[w] + "!55!white", 1.0)
        for i, val in enumerate(xs):
            graph.dot(px(val), y + [-3, 1.3, -1.2, 3][i % 4], TONE[w], 1.04)
        graph.line(px(median(xs)), y - 5, px(median(xs)), y + 5, "Ink", 1.3)
    graph.save("revexposure")
    fresh = [f for f in factors if f["code"] == "F52"]
    hist = []
    for w in WORKERS:
        before = load(ARCHIVE / w / "result.json")
        first = load(ARCHIVE / w / "baseline10" / "result.json")
        ts = [t for t in trials if t["worker"] == w[:2] and t["code"] == "F52"]
        for description, ss, passn in [
            (
                "旧版前 10 轮",
                first["trials"],
                sum(r["status"] == "PASS" for r in first["l3Reports"].values()),
            ),
            ("新版前 10 轮", ts[:10], hit(ts[:10])),
            (
                "旧版最终",
                before["trials"],
                sum(
                    r["status"] == "PASS"
                    for r in (before.get("l3Reports") or first["l3Reports"]).values()
                ),
            ),
            ("新版最终", ts, hit(ts)),
        ]:
            hist.append(
                [
                    w[:2] + " · " + description,
                    len(ss),
                    sum(t["rejectCode"] == "DUPLICATE_DIR_HASH" for t in ss),
                    sum(t["status"] == "ADMITTED" for t in ss),
                    passn,
                    "主样本"
                    if description == "新版最终"
                    else "中断"
                    if len(ss) < 30 and description == "旧版最终"
                    else "对照",
                ]
            )
    emit(
        "history",
        table(["来源及窗口", "轮数", "重复", "晋级", "最终通过", "用途"], hist),
    )
    rows = []
    for f in fresh:
        rows.append(
            [
                f["key"],
                fmt(f["l1IC"], 4),
                fmt(f["l2IC"], 4),
                fmt(f["ic"], 4),
                fmt(f["nw"]),
                fmt(f["sharpe"]),
                fmt(f["be"]),
                signed(f["net5"]),
                strong("通过") if f["passed"] else r"\muted{未过}",
            ]
        )
    emit(
        "fresh",
        table(
            [
                "新样本编号",
                "L1 IC",
                "L2 IC",
                "L3 IC",
                "NW $t$",
                "夏普",
                "BE",
                "费后年化",
                "判定",
            ],
            rows,
            dense=True,
        ),
    )


def draw_scatter(
    name,
    group,
    xk,
    yk,
    xr,
    yr,
    ticksx,
    ticksy,
    decimals,
    labels,
    vline=None,
    hline=None,
    height=80,
):
    c = Drawing(height)
    l, r, b, t = 18, 165, 10, height - 8

    def x(v):
        return l + (r - l) * (v - xr[0]) / (xr[1] - xr[0])

    def y(v):
        return b + (t - b) * (v - yr[0]) / (yr[1] - yr[0])

    c.rect(l, b, r - l, t - b, "Pale")
    if hline is not None and vline is not None:
        c.rect(x(vline), y(hline), r - x(vline), t - y(hline), "PaleSea")
    for v in ticksx:
        c.line(x(v), b, x(v), t, "Rule", 0.4)
        c.label(x(v), 5, fmt(v, decimals[0]), "Slate", small=True)
    for v in ticksy:
        c.line(l, y(v), r, y(v), "Rule", 0.4)
        c.label(l - 2, y(v), fmt(v, decimals[1]), "Slate", "east", True)
    c.label(l, t + 4, labels[1], anchor="west", small=True, bold=True)
    c.label(r, t + 4, labels[0], anchor="east", small=True)
    if hline is not None:
        c.line(l, y(hline), r, y(hline), "Amber", 0.75, "dashed")
    if vline is not None:
        c.line(x(vline), b, x(vline), t, "Amber", 0.75, "dashed")
    for f in group:
        ensure(
            xr[0] <= f[xk] <= xr[1] and yr[0] <= f[yk] <= yr[1],
            f"Fix plot scales: {name} {f['key']}",
        )
        a, z = x(f[xk]), y(f[yk])
        c.dot(a, z, TONE[f["worker"]], 1.12)
        if not f["passed"]:
            c.dot(a, z, "white", 0.66)
    c.save(name)


def statistics(info, trials, factors):
    ps = [f for f in factors if f["passed"]]
    rows = []
    for name, subset in [
        ("全体晋级", factors),
        ("W1 晋级", [f for f in factors if f["worker"] == "W1"]),
        ("W2 晋级", [f for f in factors if f["worker"] == "W2"]),
        ("L3 通过", ps),
        ("L3 未过", [f for f in factors if not f["passed"]]),
    ]:
        med = lambda k: median(r[k] for r in subset)
        rows.append(
            [
                name,
                len(subset),
                fmt(med("l1IC"), 4),
                fmt(med("l2IC"), 4),
                fmt(med("ic"), 4),
                fmt(med("nw")),
                pct(med("coverage"), 1),
                pct(med("icWin"), 1),
            ]
        )
    emit(
        "retention",
        table(
            ["范围", "个数", "L1 IC", "L2 IC", "L3 IC", "L3 $t$", "覆盖", "正 IC 日"],
            rows,
            dense=True,
            stretch=1.53,
        ),
    )

    def limit(v, by, fn):
        return fn(v / by) * by

    y0 = min(-0.008, limit(min(r["ic"] for r in factors) - 0.0005, 0.004, math.floor))
    y1 = max(0.012, limit(max(r["ic"] for r in factors) + 0.0005, 0.004, math.ceil))
    xmax = max(0.014, limit(max(r["l2IC"] for r in factors) + 0.0005, 0.002, math.ceil))
    draw_scatter(
        "scatterIC",
        factors,
        "l2IC",
        "ic",
        (0, xmax),
        (y0, y1),
        np.arange(0, xmax + 0.0001, 0.002),
        np.arange(y0, y1 + 0.0001, 0.004),
        [3, 3],
        ("横轴：L2 IC", "纵轴：L3 IC"),
        hline=0.002,
        height=68,
    )
    corr = info["correlations"]
    emit(
        "predictors",
        table(
            ["排序依据", "L1 IC", "L1 $t$ 值", "L2 IC", "扰动保持率", "L1 盈亏平衡"],
            [
                ["与 L3 IC 的秩相关"]
                + [
                    fmt(corr[k], 3, sign=True)
                    for k in ["l1IC", "l1T", "l2IC", "cliff", "l1BE"]
                ]
            ],
            dense=True,
            stretch=1.6,
        ),
    )
    best = sorted(factors, key=lambda f: -f["nw"])[:8]
    graph = Drawing(72)
    x0 = math.floor(min(f["icLo"] for f in best) * 100) / 100
    x1 = math.ceil(max(f["icHi"] for f in best) * 100) / 100
    x = lambda v: 35 + (v - x0) / (x1 - x0) * 126
    for v in np.arange(x0, x1 + 0.00001, 0.005):
        graph.line(x(v), 8, x(v), 69, "Grey" if abs(v) < 1e-6 else "Rule", 0.65)
        graph.label(x(v), 3, fmt(v, 3), "Slate", small=True)
    for i, f in enumerate(best):
        y = 65 - i * 7.6
        col = TONE[f["worker"]]
        graph.label(0, y, f["key"], anchor="west", bold=True, small=True)
        graph.line(x(f["icLo"]), y, x(f["icHi"]), y, col, 1)
        for k in ("icLo", "icHi"):
            graph.line(x(f[k]), y - 1, x(f[k]), y + 1, col, 0.8)
        graph.dot(x(f["ic"]), y, col, 1.3)
    graph.save("intervals")
    emit(
        "strong",
        table(
            ["候选", "NW(5)", "NW(20)", "双侧 $p$", "BH $q$", "毛年化", "5 bp 后"],
            [
                [
                    r["key"],
                    fmt(r["nw"]),
                    fmt(r["nw20"]),
                    fmt(r["p"], 5),
                    fmt(r["qBH"], 4),
                    signed(r["grossAnn"]),
                    signed(r["net5"]),
                ]
                for r in best
            ],
            dense=True,
            stretch=1.37,
        ),
    )
    # The two large break-even values are easier to interpret in a separate
    # table; give the dense region below 10 bp the whole horizontal scale.
    tight = [r for r in ps if r["be"] <= 10]
    xmax = 10
    ymax = max(4, limit(max(f["nw"] for f in ps) + 0.2, 1, math.ceil))
    draw_scatter(
        "scatterCost",
        tight,
        "be",
        "nw",
        (0, xmax),
        (0, ymax),
        np.linspace(0, xmax, 6),
        np.arange(0, ymax + 0.01, 1),
        [0, 1],
        ("横轴：单边盈亏平衡（bp）", "纵轴：L3 的 NW(5) t 值"),
        vline=5,
        hline=1.96,
        height=72,
    )
    stress = {(f["worker"], f["costBps"]): f for f in info["stress"]}
    rows = []
    for bp in (0, 1.5, 3, 5, 10, 15):
        r = stress["all", bp]
        rows.append(
            [
                fmt(bp, 1),
                r["allPos"],
                stress["W1", bp]["passPos"],
                stress["W2", bp]["passPos"],
                strong(r["passPos"]),
                signed(r["medianPass"]),
            ]
        )
    emit(
        "friction",
        table(
            [
                "单边 bp",
                "晋级中为正",
                "W1 通过且正",
                "W2 通过且正",
                "合计通过且正",
                "通过组中位年化",
            ],
            rows,
            dense=True,
        ),
    )
    active = [f for f in sorted(ps, key=lambda f: -f["be"]) if f["net5"] > 0]
    phase_rows = csv_rows("rebalance_phases.csv")
    out = []
    for f in active:
        vals = [
            float(r["total"])
            for r in phase_rows
            if r["key"] == f["key"] and r["costBps"] == "5"
        ]
        out.append(
            [
                f["key"],
                fmt(f["l1BE"], 1),
                fmt(f["be"]),
                fmt(f["nw"]),
                signed(f["net5"]),
                signed(min(vals)),
                signed(max(vals)),
                str(sum(x > 0 for x in vals)) + "/5",
            ]
        )
    emit(
        "survive",
        table(
            [
                "候选",
                "L1 BE",
                "L3 BE",
                "NW $t$",
                "净年化",
                "最差起点",
                "最好起点",
                "正起点",
            ],
            out,
            dense=True,
            stretch=1.6,
        ),
    )

    # Calendar-year cross-section on the same signal dates, with the 2024
    # partial year also shown explicitly. Avoid annualising a half-year path.
    annual = []
    for f in factors:
        r = load(INPUT / "replay" / (f["key"] + ".json"))
        early = np.array([dt < "2024-01-01" for dt in r["dates"]])
        ic = np.array(r["ic"])
        ret = np.array(r["spread"])
        annual.append(
            dict(
                key=f["key"],
                first501IC=ic[early].mean(),
                last119IC=ic[~early].mean(),
                first501Annual=ret[early].mean() * 50.4,
                first501Net5=ret[early].mean() * 50.4
                - 2 * 50.4 * 0.0005 * r["meanTurn"],
                shareOfIcSum=ic[~early].sum() / ic.sum()
                if abs(ic.sum()) > 1e-10
                else None,
            )
        )
    write_rows(DATA / "time_split.csv", annual)
    chosen = [
        "F52-W1-25",
        "F52-W1-02",
        "K31-W1-21",
        "A63-W1-18",
        "A63-W2-02",
        "A60-W2-13",
    ]
    out = []
    for k in chosen:
        f = next(f for f in factors if f["key"] == k)
        t = next(r for r in annual if r["key"] == k)
        out.append(
            [
                k,
                fmt(f["ic2022"], 4),
                fmt(f["ic2023"], 4),
                fmt(f["ic2024"], 4),
                fmt(t["first501IC"], 4),
                fmt(f["ic"], 4),
                signed(t["first501Annual"]),
            ]
        )
    emit(
        "years",
        table(
            ["候选", "2022", "2023", "2024H1", "前两年", "全 L3", "前两年毛年化"],
            out,
            dense=True,
            stretch=1.47,
        ),
    )


def lines(name, paths, height, yr=None):
    pic = Drawing(height)
    left, right, top, bot = 15, 166, height - 5, 9
    all_values = [v for vs, col, weight in paths for v in vs]
    lo, hi = min(all_values), max(all_values)
    if not yr:
        delta = next(
            d
            for d in [
                0.0025,
                0.005,
                0.01,
                0.015,
                0.02,
                0.025,
                0.03,
                0.04,
                0.05,
                0.06,
                0.08,
                0.10,
                0.15,
                0.20,
            ]
            if (hi - lo) / d < 5.3
        )
        yr = [
            delta * i for i in range(math.floor(lo / delta), math.ceil(hi / delta) + 1)
        ]
    x = lambda i: left + (right - left) * i / (len(paths[0][0]) - 1)
    y = lambda v: bot + (v - yr[0]) / (yr[-1] - yr[0]) * (top - bot)
    for i in [0, 50, 100]:
        pic.line(x(i), bot, x(i), top, "Rule", 0.45)
    for v in yr:
        pic.label(left - 1.6, y(v), pct(v, 1), "Slate", "east", True)
        pic.line(
            left,
            y(v),
            right,
            y(v),
            "Grey" if abs(v) < 1e-7 else "Rule",
            0.6 if abs(v) < 1e-7 else 0.4,
        )
    for i in (0, 25, 50, 75, 100, 124):
        pic.label(x(i), 3.7, str(i), "Slate", small=True)
    for values, col, weight in paths:
        pic.path([(x(i), y(v)) for i, v in enumerate(values)], col, weight)
        pic.dot(x(len(values) - 1), y(values[-1]), col, 0.87)
    pic.save(name)


def portfolios(info, factors):
    stats = {(r["key"], r["costBps"], r["phase"]): r for r in info["portfolio"]}
    nav = {}
    for r in csv_rows("portfolio_nav.csv"):
        nav.setdefault((r["key"], int(r["costBps"])), []).append(float(r["nav"]) - 1)
    lines(
        "pnl",
        [
            (nav["W1", 0], "Blue", 1.03),
            (nav["W2", 0], "Sea", 1.03),
            (nav["Mix", 0], "Ink", 1.25),
            (nav["Mix", 5], "Amber", 1.25),
        ],
        81,
    )
    rows = []
    for code, label in [("W1", "动量"), ("W2", "反转"), ("Mix", "两组各半")]:
        for c in (0, 5):
            r = stats[code, c, 0]
            rows.append(
                [
                    label if c == 0 else "",
                    c,
                    signed(r["ret2022"]),
                    signed(r["ret2023"]),
                    signed(r["ret2024"]),
                    strong(signed(r["total"])),
                    signed(r["cagr"]),
                    pct(r["maxDD"], 2),
                ]
            )
    emit(
        "account",
        table(
            ["任务组合", "成本 bp", "2022", "2023", "2024H1", "累计", "CAGR", "回撤"],
            rows,
            dense=True,
            stretch=1.5,
        ),
    )
    rows = []
    budgetrows = []
    for budget in (10, 20, 30):
        bb = [r for r in info["selection"] if r["budget"] == budget]
        av = lambda key: sum(r[key] for r in bb) / len(bb)
        budgetrows.append(
            dict(
                rounds=budget,
                active=sum(r["admitted"] > 0 for r in bb),
                admitted=sum(r["admitted"] for r in bb),
                passed=sum(r["eventualPass"] for r in bb),
                topPass=sum(r["topL2Pass"] is True for r in bb),
                equalGross=av("equalGross"),
                equalNet5=av("equalNet5"),
                valGross=av("topL2Gross"),
                valNet5=av("topL2Net5"),
                hindsight=av("hindsightGross"),
            )
        )
        v = budgetrows[-1]
        rows.append(
            [
                str(budget) + " 轮",
                str(v["active"]) + "/16",
                v["admitted"],
                v["passed"],
                v["topPass"],
                signed(v["equalGross"]),
                signed(v["equalNet5"]),
                signed(v["valNet5"]),
            ]
        )
    write_rows(DATA / "budget_diagnostics.csv", budgetrows)
    emit(
        "stop",
        table(
            [
                "上限",
                "非空组",
                "晋级",
                "通过",
                "首选通过",
                "等权毛",
                "等权净",
                "首选净",
            ],
            rows,
            dense=True,
            stretch=1.6,
        ),
    )
    g = Drawing(68)
    fields = [
        ("equalGross", "Blue", "全体等权"),
        ("valGross", "Sea", "按 L2 首选"),
        ("hindsight", "Amber", "事后挑选"),
    ]
    vs = [r[k] for r in budgetrows for k, col, name in fields]
    high = math.ceil(max(vs) * 200) / 200
    low = min(0, math.floor(min(vs) * 200) / 200)
    xx = lambda i: 23 + 53 * i
    yy = lambda value: 10 + (value - low) * 53 / (high - low)
    for v in np.linspace(low, high, 5):
        g.line(16, yy(v), 131, yy(v), "Rule", 0.45)
        g.label(14, yy(v), pct(v, 2), "Slate", "east", True)
    for i, b in enumerate([10, 20, 30]):
        g.label(xx(i), 4, str(b) + " 轮", "Slate", small=True)
    prev = 66
    for p, col, lab in sorted(fields, key=lambda tup: -budgetrows[-1][tup[0]]):
        seq = [(xx(i), yy(r[p])) for i, r in enumerate(budgetrows)]
        g.path(seq, col, 1.05, "dashed" if p == "hindsight" else "")
        for x, y in seq:
            g.dot(x, y, col, 1.07)
        v = budgetrows[-1][p]
        pos = min(prev - 5.1, seq[-1][1])
        prev = pos
        g.line(130.5, seq[-1][1], 134, pos, col, 0.5)
        g.label(135, pos, lab + " " + pct(v, 2), col, "west", True, True)
    g.save("selection")
    rows = []
    for code in ALL + ["Mix"]:
        gross = stats[code, 0, 0]
        after = stats[code, 5, 0]
        phases = [stats[code, 5, p]["total"] for p in range(5)]
        rows.append(
            [
                LABEL.get(code, "整体组合"),
                signed(gross["total"]),
                signed(after["total"]),
                pct(after["maxDD"], 2),
                pct(min(phases), 2),
                pct(median(phases), 2),
                pct(max(phases), 2),
                sum(v > 0 for v in phases),
            ]
        )
    emit(
        "phases",
        table(
            ["模型", "毛累计", "费后累计", "费后回撤", "最差", "中位", "最好", "正数"],
            rows,
            dense=True,
            tail=1,
            stretch=1.5,
        ),
    )
    group = ["Mix", "W1", "W2", "A60-W2-13", "A63-W2-02", "A63-W1-18", "K31-W1-13"]
    # Each row is one series; every dot corresponds to a fixed offset, not
    # the single best offset selected after the fact.
    group_stats = {
        (r["key"], int(r["costBps"]), int(r["phase"])): float(r["total"])
        for r in csv_rows("rebalance_phases.csv")
    }
    rows = []
    for code in group:
        vals = [group_stats[code, 0, i] for i in range(5)]
        rows.append(
            [{"Mix": "整体组合", "W1": "W1 组合", "W2": "W2 组合"}.get(code, code)]
            + [signed(v) for v in vals]
            + [pct(max(vals) - min(vals))]
        )
    emit(
        "five",
        table(
            ["毛收益", "偏移 0", "偏移 1", "偏移 2", "偏移 3", "偏移 4", "极差"],
            rows,
            dense=True,
            stretch=1.49,
        ),
    )
    lines(
        "exampleCurves",
        [
            (nav[k, 0], color, 1.08)
            for k, color in [
                ("A60-W2-13", "Blue"),
                ("K31-W1-13", "Amber"),
                ("A63-W2-02", "Slate"),
                ("A63-W1-18", "Sea"),
            ]
        ],
        64,
    )
    lines(
        "shortlist",
        [
            (nav[k, 5], color, 1.2)
            for k, color in [
                ("F52-W1-25", "Sea"),
                ("F52-W1-02", "Blue"),
                ("K31-W1-21", "Amber"),
                ("Mix", "Grey"),
            ]
        ],
        73,
    )
    # Correlations are for the eight full, equal-task gross paths. Never
    # replace a missing sleeve with a winning signal from a different task.
    cor = {
        (r["key1"], r["key2"]): r["rho"]
        for r in info["pairCorrelations"]
        if r["sample"] == "models"
    }
    pic = Drawing(96)
    for i, code in enumerate(ALL):
        y = 80 - i * 10.6
        pic.label(33.5, y, LABEL[code], "Ink", "east", True, True)
        pic.label(43 + i * 15.4, 90, code, "Slate", small=True, bold=True)
        for j, other in enumerate(ALL):
            x = 43 + j * 15.4
            r = 1.0 if i == j else cor.get((code, other), cor.get((other, code)))
            blend = round(abs(r) * 100)
            color = (
                ("Sea" if r >= 0 else "Amber") + f"!{blend}!white" if i != j else "Ink"
            )
            pic.rect(x - 7.47, y - 5.08, 14.94, 10.16, color)
            pic.label(
                x,
                y,
                fmt(r),
                "white" if abs(r) >= 0.65 else "Ink",
                small=True,
                bold=True,
            )
    pic.save("heatmap")
    pairs = sorted(
        (
            r
            for r in info["pairCorrelations"]
            if r["sample"] == "L3-PASS" and r["key1"][:3] != r["key2"][:3]
        ),
        key=lambda x: -abs(x["rho"]),
    )[:4]
    emit(
        "pairs",
        table(
            ["候选甲", "候选乙", "收益相关", "任务组合"],
            [
                [
                    p["key1"],
                    p["key2"],
                    fmt(p["rho"], 3, sign=True),
                    p["key1"][4:6] + " / " + p["key2"][4:6],
                ]
                for p in pairs
            ],
            dense=True,
        ),
    )


def costs(info):
    rows = []
    ordered = sorted(info["models"], key=lambda r: r["costUSD"])
    for m in ordered:
        rows.append(
            [
                m["model"],
                m["calls"],
                m["repairs"],
                f"{m['inTokens'] / 1000:.1f}",
                f"{m['outTokens'] / 1000:.1f}",
                fmt(m["msMedian"] / 1000, 1),
                fmt(m["costUSD"], 3),
                fmt(m["usdPerPass"], 3),
            ]
        )
    emit(
        "usage",
        table(
            [
                "模型",
                "请求",
                "修复",
                "输入 k",
                "输出 k",
                "中位秒",
                "费用 USD",
                "每通过 USD",
            ],
            rows,
            dense=True,
            stretch=1.55,
        ),
    )
    pic = Drawing(73)
    for i, m in enumerate(ordered):
        y = 63 - i * 8.3
        pic.label(0, y, m["model"], anchor="west", small=True, bold=True)
        parts = [b for b in csv_rows("requests.csv") if b["code"] == m["code"]]
        start = 34
        for kind, col in [
            ("proposal", "Blue"),
            ("reflection", "Sea"),
            ("repair", "Sun"),
        ]:
            value = sum(float(b["costUSD"]) for b in parts if b["kind"] == kind)
            width = 112 * value / max(s["costUSD"] for s in ordered)
            if width > 0:
                pic.rect(start, y - 2.3, width, 4.6, col)
            start += width
        pic.label(166, y, fmt(m["costUSD"], 3), anchor="east", bold=True)
    pic.label(166, 70, "USD", "Slate", "east", True)
    pic.save("pricebars")
    profiles = load(MAIN / "manifest.json")["models"]
    rows = []
    for m, code in CODES.items():
        modelid, *prices = profiles[m]
        rows.append(
            [code, r"\texttt{" + txt(modelid) + "}"]
            + [fmt(v, 3).rstrip("0").rstrip(".") for v in prices]
        )
    emit(
        "prices",
        table(
            ["代码", "Bedrock 模型 ID", "输入", "输出", "缓存读", "缓存写"],
            rows,
            spec="llrrrr",
            dense=True,
            stretch=1.46,
        ),
    )


def catalog(info, factors):
    # Keep rejected L3 factors in the appendix to show the full denominator.
    # A two-page numerical directory adjacent to the full expressions CSV.
    for track in TRACKS:
        subset = [f for f in factors if f["worker"] == track]
        out = []
        for f in subset:
            out.append(
                [
                    f["key"],
                    "+1" if f["direction"] == 1 else "$-1$",
                    fmt(f["l1IC"], 4),
                    fmt(f["l2IC"], 4),
                    fmt(f["ic"], 4),
                    fmt(f["nw"]),
                    fmt(f["sharpe"]),
                    fmt(f["be"]),
                    signed(f["net5"]),
                    strong("通过") if f["passed"] else r"\muted{未过}",
                ]
            )
        emit(
            "all" + track,
            table(
                [
                    "候选编号",
                    "方向",
                    "L1 IC",
                    "L2 IC",
                    "L3 IC",
                    "NW $t$",
                    "夏普",
                    "BE",
                    "5 bp 后",
                    "L3",
                ],
                out,
                dense=True,
                stretch=1.255 if track == "W1" else 1.38,
            ),
        )
    rows = []
    for code in ALL:
        sub = [f for f in factors if f["code"] == code]
        rows.append(
            [LABEL[code], len(sub), hit(sub)]
            + [sum(f["ic" + str(year)] > 0 for f in sub) for year in (2022, 2023, 2024)]
            + [sum(f["posYears"] == 1.0 for f in sub)]
        )
    emit(
        "annualIC",
        table(
            ["模型", "晋级", "通过", "2022 正", "2023 正", "2024H1 正", "三段皆正"],
            rows,
            dense=True,
            stretch=1.45,
        ),
    )
    rows = []
    for worker in TRACKS:
        for block in (1, 11, 21):
            b = next(
                b
                for b in info["budgets"]
                if b["worker"] == worker and b["roundFrom"] == block
            )
            rows.append(
                [
                    worker,
                    f"{block}--{block + 9}",
                    b["evaluated"],
                    b["duplicates"],
                    b["admitted"],
                    b["eventualPass"],
                    fmt(b["costUSD"]),
                ]
            )
    emit(
        "increments",
        table(
            ["任务", "轮次", "有 L1", "重复", "晋级", "最终通过", "费用 USD"],
            rows,
            stretch=1.27,
        ),
    )


def main():
    universe()
    info = load(DATA / "analysis.json")
    factors = info["factors"]
    trials = []
    for row in csv_rows("trials.csv"):
        for key in ("trial", "parentTrialId", "admitted", "passed"):
            row[key] = int(row[key]) if row[key] else None
        trials.append(row)
    ensure(
        len(trials) == 480 and len(info["workers"]) == 16 and len(info["models"]) == 8,
        "Need complete cohort",
    )
    document_numbers(info, trials, factors)
    scoreboards(info, trials, factors)
    timeline(info, trials, factors)
    case_tables(info, trials, factors)
    statistics(info, trials, factors)
    portfolios(info, factors)
    costs(info)
    catalog(info, factors)
    print(len(list(TEX.glob("*.tex"))), "exhibits in", TEX)


if __name__ == "__main__":
    main()
