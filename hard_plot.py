"""Render the five-axis scorecard. Run after hard_score.py on Windows with matplotlib and Pillow."""

import json
import math
import sys
from pathlib import Path

import matplotlib as mpl
from PIL import Image

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

root = Path(__file__).resolve().parent / "runs" / "gpt-hard16" / "report"
far = "--far" in sys.argv
if far:
    root = root / "far"
cases = 8 if far else 16
payload = json.loads((root / "summary.json").read_text(encoding="utf8"))
data = payload["dims"]
stats = payload["summary"]
keys = ["agent2act", "openskydive"]
names = ["Agent2Act", "OpenSkyDive"]
assert all(t["covered"] == t["atoms"] for t in data)
labels = [row["dim"] for row in data[::2]]
sub = [
    "指令解析、归属指认",
    "参考系、信号、跟踪与更新",
    "夹持区域、碰撞预测、通行前提",
    "换序、技能、观测与澄清",
    "持有核验、脱抓恢复与终止",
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
        "CueShift     /     GPT 视觉闭环评测     /     Hard16",
        12.5,
        cols[0],
        True,
    )
    tx(1422, 48, "gpt-6.3-astra     /     Codex CLI", 11, muted, False, "right")
    tx(
        56,
        101,
        "小画面压力测试的五维闭环对比" if far else "16 项原子能力的五维闭环对比",
        25,
        ink,
        True,
    )
    tx(
        58,
        153,
        "附加测试 · 每种模式 8 局，复用种子 53，画布内有效图像缩为 96 × 96。每维 20 分，恢复与终止另计完成成本。"
        if far
        else "主测试 · 每种模式 16 局，按任务、条件、种子和首帧配对。每维 20 分，先判断首次决策，恢复与终止另计完成成本。",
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
        pts = [polar(i, R * row["process"] / 20) for i, row in enumerate(data[k::2])]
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
            tx(x, yy + 38, format(rec["process"], ".2f"), 16.3, cols[k], True, "center")
        segment(698, yy + 80, 1422, yy + 80)
    tx(698, 687, "五维合计   /   100", 13, ink, True)
    for k, x in enumerate([1118, 1323]):
        tx(
            x,
            687,
            format(stats[keys[k]]["process"], ".2f"),
            16.3,
            cols[k],
            True,
            "center",
        )
    tx(
        698,
        723,
        f"物理达标和结束另行统计。每项最多 {cases // 4} 次观测，分差仅描述本轮。",
        10.8,
        muted,
    )
    rect(0, 750, W, 150, "#ECF3F7")
    for i, (title, key, unit) in enumerate(
        [
            ("物理达标", "physics", f" / {cases}"),
            ("遵守约束并完成结束动作", "strict", f" / {cases}"),
            ("模型请求总数", "calls", " 次"),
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
            "Subject": f"五维 16 项原子能力，{cases} 个配对场景",
        },
    )
    fig.savefig(root / "preview.png", dpi=100)
    plt.close(fig)
print("PNG", Image.open(root / "radar.png").size)
