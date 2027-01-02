"""Render the five-axis scorecard. Run after precision_score.py on Windows with matplotlib and Pillow."""

import json
import math
import sys

import matplotlib as mpl
from PIL import Image

from cueshift.precision16.precision_sweep import ROOT, RULES

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

combined = "--combined" in sys.argv
root = ROOT.parent / "precision-comparison" if combined else ROOT / "report"
n_tr = 32 if combined else 16
opp = 8 if combined else 4
radius = RULES["radius_mm"]
payload = json.loads((root / "summary.json").read_text(encoding="utf8"))
data = payload["dims"]
stats = payload["summary"]
keys = ["agent2act", "openskydive"]
names = ["Agent2Act", "OpenSkyDive"]
assert len(data) == 10 and all(t["planned"] == opp * t["atoms"] for t in data)
labels = [row["dim"] for row in data[::2]]
sub = [
    "指令解析、归属指认",
    "参考系、信号、跟踪与更新",
    "夹持区域、碰撞预测、通行前提",
    "换序、技能、观测与澄清",
    "载荷核验、脱抓恢复与终止",
]
cols = ["#13579E", "#C54C0E"]
ink = "#122F44"
muted = "#425E72"
line = "#D9E4EB"


def font(b):
    return FontProperties(
        fname="C:/Windows/Fonts/msyhbd.ttc" if b else "C:/Windows/Fonts/msyh.ttc"
    )


def tx(x, y, s, sz=12, c=ink, b=False, align="left", z=25):
    return fig.text(
        x / W,
        1 - y / H,
        s,
        ha=align,
        va="center",
        color=c,
        fontproperties=font(b),
        fontsize=sz,
        zorder=z,
    )


def segment(x1, y1, x2, y2, c=line, w=1, ls="-", z=4):
    fig.add_artist(
        Line2D(
            [x1 / W, x2 / W],
            [1 - y1 / H, 1 - y2 / H],
            transform=fig.transFigure,
            color=c,
            lw=w,
            ls=ls,
            zorder=z,
        )
    )


def rect(x, y, w, h, c, z=0):
    fig.add_artist(
        Rectangle(
            (x / W, 1 - (y + h) / H),
            w / W,
            h / H,
            transform=fig.transFigure,
            fc=c,
            ec="none",
            zorder=z,
        )
    )


def mark(x, y, k):
    fig.add_artist(
        Line2D(
            [x / W],
            [1 - y / H],
            transform=fig.transFigure,
            marker="o" if not k else "D",
            mec=cols[k],
            mew=2.0 if not k else 1.5,
            ms=11 if not k else 5.8,
            mfc="white" if not k else cols[k],
            zorder=17 + k,
        )
    )


def series(pts, k):
    px = [q[0] / W for q in pts]
    py = [1 - q[1] / H for q in pts]
    fig.add_artist(
        Line2D(
            px,
            py,
            transform=fig.transFigure,
            lw=3.6 if not k else 2.4,
            linestyle="solid" if not k else (0, (5, 3)),
            color=cols[k],
            solid_capstyle="round",
            zorder=12 + k,
        )
    )


W, H = 1480, 900
with plt.rc_context(
    {
        "pdf.fonttype": 42,
        "svg.fonttype": "path",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "text.antialiased": True,
    }
):
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    rect(0, 0, W, 7, "#13579E")
    tx(
        58,
        48,
        "CueShift     /     GPT 视觉闭环评测     /     Precision16",
        12.5,
        cols[0],
        True,
    )
    tx(1422, 48, "gpt-6.3-astra     /     Codex CLI", 11, muted, False, "right")
    tx(
        56,
        101,
        "3 毫米与 4 毫米任务等量混合的五维得分"
        if combined
        else f"{radius} 毫米交付精度下的五维能力得分",
        25,
        ink,
        True,
    )
    tx(
        58,
        153,
        "每项原子能力有 8 次预定机会，每维 20 分。两档各 16 对任务，按各自的落点容差验收。物理达标率单独统计。"
        if combined
        else f"每个原子能力有 4 次预定机会，每维 20 分。物理达标另计，要求完成原任务且每件物体中心都在盘心 {radius} 毫米内。",
        13,
        muted,
    )
    segment(58, 188, 1422, 188)
    for j, x in enumerate([98, 366]):
        series([(x, 228), (x + 55, 228)], j)
        mark(x + 27, 228, j)
        tx(x + 70, 228, names[j], 13.3, cols[j], True)
    cx, cy, R = 348, 481, 177

    def polar(i, rr):
        a = 2 * math.pi * i / 5
        return cx + math.sin(a) * rr, cy - math.cos(a) * rr

    for v in [5, 10, 15, 20]:
        pts = [polar(i, R * v / 20) for i in range(5)]
        for i in range(5):
            segment(*pts[i - 1], *pts[i], c="#B9CCD9", w=0.95)
    for i in range(5):
        segment(cx, cy, *polar(i, R), c="#C2D3DE", w=0.9)
    for v in [0, 5, 10, 15, 20]:
        x, y = polar(0, R * v / 20)
        tx(x - 14 if v else x - 6, y + 1, str(v), 9.2, muted, False, "right")
    for i, (x, y, ha) in enumerate(
        [
            (cx, 270, "center"),
            (538, 424, "left"),
            (474, 664, "center"),
            (222, 664, "center"),
            (158, 424, "right"),
        ]
    ):
        tx(x, y, labels[i], 14, ink, True, ha)
    for k in range(2):
        pts = [polar(i, R * row["achieved"] / 20) for i, row in enumerate(data[k::2])]
        series(pts + [pts[0]], k)
        for p in pts:
            mark(*p, k)
    tx(
        cx,
        707,
        "从中心到外圈为 0 至 20 分。圆圈和菱形重合表示同分。",
        10.5,
        muted,
        False,
        "center",
    )
    tx(698, 228, "维度与考察内容", 13, ink, True)
    for k, x in enumerate([1118, 1323]):
        tx(x, 228, names[k], 13, cols[k], True, "center")
    segment(698, 255, 1422, 255, c="#A7BCCB")
    for i, l in enumerate(labels):
        yy = 255 + 80 * i
        if i in (0, 2, 4):
            rect(690, yy, 732, 80, "#F3F7FB")
        tx(698, yy + 25, l, 13, ink, True)
        tx(698, yy + 55, sub[i], 10.8, muted)
        for k, x in enumerate([1118, 1323]):
            rec = data[2 * i + k]
            tx(
                x,
                yy + 38,
                format(rec["achieved"], ".2f"),
                16.3,
                cols[k],
                True,
                "center",
            )
        segment(698, yy + 80, 1422, yy + 80)
    tx(698, 687, "五维合计   /   100", 13, ink, True)
    for k, x in enumerate([1118, 1323]):
        tx(
            x,
            687,
            format(stats[keys[k]]["achieved"], ".2f"),
            16.3,
            cols[k],
            True,
            "center",
        )
    tx(698, 723, "未触发不计得分。严格完成还须在预算内正式结束且无违规。", 10.8, muted)
    rect(0, 750, W, 150, "#ECF3F7")
    for i, (title, key, unit) in enumerate(
        [
            (
                "物理达标" if combined else f"{radius} 毫米物理达标",
                "physics",
                f" / {n_tr}",
            ),
            ("严格完成", "strict", f" / {n_tr}"),
            ("有效请求数", "calls", " 次"),
        ]
    ):
        x = [58, 528, 1010][i]
        if i:
            segment(x - 35, 775, x - 35, 873, c="#C9D9E2")
        tx(x, 788, title, 12, muted, True)
        for j in [0, 1]:
            X = x + j * 193
            mark(X + 9, 839, j)
            tx(X + 29, 839, str(stats[keys[j]][key]) + unit, 16.5, cols[j], True)
    fig.savefig(root / "radar.png", dpi=300)
    fig.savefig(
        root / "radar.pdf",
        metadata={
            "Title": "CueShift 五维行为对比",
            "Subject": f"五维 16 项原子能力，{n_tr} 个配对场景",
        },
    )
    fig.savefig(root / "preview.png", dpi=100)
    plt.close(fig)
print("PNG", Image.open(root / "radar.png").size)
if combined:
    raise SystemExit(0)


def percent(x):
    return f"{x:.3f}".rstrip("0").rstrip(".") + "%"


def export(fig, name):
    fig.savefig(root / (name + ".png"), dpi=200)
    fig.savefig(root / (name + "-preview.png"), dpi=100)
    fig.savefig(
        root / (name + ".pdf"), metadata={"Title": "CueShift 落点精度与物理达标率"}
    )
    plt.close(fig)


# A common scale and an unbroken 0–100% axis expose the target and any deviations.
W, H = 1480, 920
with plt.rc_context(
    {"pdf.fonttype": 42, "figure.facecolor": "white", "savefig.facecolor": "white"}
):
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    rect(0, 0, W, 7, cols[0])
    tx(
        58,
        46,
        "CueShift     /     GPT 视觉闭环评测     /     Precision16",
        12.5,
        cols[0],
        True,
    )
    tx(W - 58, 46, "gpt-6.3-astra     /     Codex CLI", 11, muted, False, "right")
    n = sum(stats[k]["physics"] for k in keys)
    tx(56, 104, f"落点精度收紧至 {radius} 毫米后的任务完成率", 25, ink, True)
    tx(
        58,
        151,
        "每种模式 16 局，使用相同的任务、首帧和请求预算。每件物体均须满足落点要求，且通过原有物理检查。",
        12.8,
        muted,
    )
    tx(W - 58, 96, percent(100 * n / 32), 26, ink, True, "right")
    tx(W - 58, 144, f"合计  {n} / 32      目标  50%–60%", 12.3, muted, False, "right")
    segment(58, 185, W - 58, 185)
    tx(58, 224, "各模式的物理达标率", 16, ink, True)
    tx(770, 224, "同一批轨迹在不同容差下的达标率", 16, ink, True)
    rect(464, 215, 25, 17, "#CBE9DC")
    tx(499, 224, "目标区间", 11, muted)
    # Bars and count labels.
    for i, k in enumerate(keys):
        x, y = 58, 283 + i * 148
        e = stats[k]
        mark(x + 10, y, i)
        tx(x + 33, y, names[i], 14, cols[i], True)
        tx(
            x + 592,
            y,
            f"{e['physics']} / 16     " + percent(100 * e["physics"] / 16),
            15.5,
            cols[i],
            True,
            "right",
        )
        rect(x, y + 33, 592, 18, "#E8EFF4")
        rect(x + 296, y + 21, 59.2, 42, "#CBE9DC", 2)
        rect(x, y + 33, 592 * e["physics"] / 16, 18, cols[i], 3)
        tx(
            x,
            y + 86,
            f"原条件通过 {e['gross']} 局，精度超限 {e['precision_misses']} 局，严格完成 {e['strict']} 局。",
            11.6,
            muted,
        )
    segment(702, 210, 702, 545)
    # A step function uses actual scalar errors, not linear interpolation.
    left, right, top, bottom = 837, 1397, 276, 508

    def X(mm):
        return left + mm / 10 * (right - left)

    def Y(pct):
        return bottom - pct / 100 * (bottom - top)

    rect(left, Y(60), right - left, Y(50) - Y(60), "#CBE9DC")
    for p in range(0, 101, 25):
        segment(left, Y(p), right, Y(p), "#CDDCE5", 0.9)
        tx(left - 14, Y(p), str(p) + "%", 10.5, muted, False, "right")
    for mm in sorted(set(range(0, 11, 2)) | {radius}):
        tx(
            X(mm),
            bottom + 27,
            str(mm),
            11,
            ink if mm == radius else muted,
            mm == radius,
            "center",
        )
    tx(right + 24, bottom + 27, "mm", 10, muted)
    segment(X(radius), top - 4, X(radius), bottom, muted, 1, (0, (3, 3)))
    tx(X(radius), top - 20, "正式容差", 10.2, ink, True, "center")
    for i, k in enumerate(keys):
        errs = sorted(
            e["error_mm"]
            for e in payload["episodes"]
            if e["mode"] == k and e["gross"] and e["error_mm"] <= 10
        )
        pts = [(left, Y(0))]
        for j, err in enumerate(errs):
            pts.extend([(X(err), Y(j * 6.25)), (X(err), Y((j + 1) * 6.25))])
        pts.append((right, pts[-1][1]))
        series(pts, i)
        mark(X(radius), Y(stats[k]["physics"] * 6.25), i)
    segment(58, 570, W - 58, 570)
    tx(58, 610, "16 个配对场景的终局偏差", 15.5, ink, True)
    tx(
        1419,
        610,
        "单位为毫米，深色格表示物理达标。双件取最大偏差。",
        11.3,
        muted,
        False,
        "right",
    )
    for j, (family, label) in enumerate(
        [
            ("dispatch", "工单分拣"),
            ("sense", "动态信号"),
            ("route", "双件搬运"),
            ("feedback", "连续脱抓"),
        ]
    ):
        x0 = 232 + 301 * j
        tx(x0 + 142, 660, label, 12.8, ink, True, "center")
        seeds = sorted({row["seed"] for row in payload["episodes"]})
        assert len(seeds) == 2
        for t, (v, seed) in enumerate((v, seed) for seed in seeds for v in ("A", "B")):
            x = x0 + t * 72
            tx(x + 34, 698, f"{v} · {seed}", 10.6, muted, False, "center")
            for i, k in enumerate(keys):
                item = next(
                    e
                    for e in payload["episodes"]
                    if e["mode"] == k
                    and e["family"] == family
                    and e["condition"] == v
                    and e["seed"] == seed
                )
                y = 719 + i * 54
                if not t and not j:
                    mark(68, y + 24, i)
                    tx(90, y + 24, names[i], 13, cols[i], True)
                hit = item["physics"]
                rect(x, y, 68, 48, cols[i] if hit else "#E9EFF3")
                val = f"{item['error_mm']:.2f}" if item["gross"] else "×"
                tx(x + 34, y + 24, val, 12, "white" if hit else ink, True, "center")
    rect(0, 851, W, 69, "#EFF4F7")
    tx(
        58,
        884,
        "× 表示未满足原物理条件。结果按未舍入值判定。严格完成还需无额外违规，且在预算内通过结束确认。",
        11.6,
        muted,
    )
    export(fig, "completion")
