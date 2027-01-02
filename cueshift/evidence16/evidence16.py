"""Evidence16 offline rescore. No simulation, object state, pose files, or network."""

import csv
import hashlib
import io
import json
import re
import statistics
from collections import defaultdict
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as nd

from cueshift.paths import ROOT as REPO_ROOT

BASE = REPO_ROOT
OUT = BASE / "runs" / "evidence16"
RULES = json.loads((Path(__file__).with_name("evidence16_rules.json")).read_bytes())["rubric"]
NAMES = {t[0]: t for t in RULES}
AXES = list(dict.fromkeys(t[2] for t in RULES))
FAMS = list(dict.fromkeys(t[3] for t in RULES))
MODES = ["agent2act", "openskydive"]
LABELS = ["Agent2Act", "OpenSkyDive"]
FROZEN = {"S3", "S4", "F3"}
BATCHES = [("gpt-precision16", 4, (72, 73)), ("gpt-precision3", 3, (74, 75))]
MEAN = statistics.mean
SHA = lambda b: hashlib.sha256(b).hexdigest()
DESK = "agentview"
STEPS = defaultdict(list)
HASHES = {}
PICS = {}


def table(name, rows):
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def read(p):
    raw = p.read_bytes()
    HASHES[p.relative_to(BASE).as_posix()] = SHA(raw)
    return raw


def cols(p, fields):
    # Project only the preserved published labels and trace fields listed here.
    csvrows = csv.DictReader(io.StringIO(read(p).decode("utf-8-sig")))
    return [{k: r[k] for k in fields.split()} for r in csvrows]


@dataclass
class Turn:
    t: int
    name: str
    args: list
    evidence: str
    camera: str
    gap: float
    height: float
    sha: str
    ack: str
    rgb: np.ndarray

    def ops(self):
        if self.name == "program":
            for p in self.args:
                n, *v = p.split()
                yield n, list(map(int, v))


def read_turns(d, decisions):
    assert len(list(d.glob("call-*.json"))) == len(decisions)
    arr = []
    brief = None
    for j, row in enumerate(decisions, 1):
        q = json.loads(read(d / f"call-{j:02d}.json"))
        assert j == int(row["turn"]) == q["turn"]
        parts = q["prompt"].splitlines()
        if j == 1:
            brief = parts[1]
        assert parts[1] == brief
        pkt = json.loads(parts[-1])
        assert set(pkt) == {"turn", "robot", "history"} and len(pkt["history"]) == j - 1
        robot = pkt["robot"]
        assert set(robot) == {"camera", "xyz", "joints", "quat_xyzw", "fingers"}
        assert re.fullmatch(r"feed-\d\d\.png", q["image"])
        im = read(d / q["image"])
        assert SHA(im) == q["digest"] == row["image_hash"]
        rgb = np.asarray(Image.open(io.BytesIO(im)).convert("RGB"))
        assert rgb.shape == (320, 320, 3)
        act = q["output"]
        assert act["name"] == row["request"] and act["args"] == json.loads(row["args"])
        assert robot["camera"] == row["camera"]
        if act["name"] == "program":
            assert row["acknowledgement"] == f"{len(act['args'])} executed."
        gap = 1000 * sum(map(abs, robot["fingers"]))
        height = (robot["xyz"][2] - 0.8) * 1000
        arr.append(
            Turn(
                j,
                act["name"],
                act["args"],
                act["evidence"],
                robot["camera"],
                gap,
                height,
                q["digest"],
                row["acknowledgement"],
                rgb,
            )
        )
    return brief, arr


def color(im, name):
    r, g, b = im.transpose(2, 0, 1)
    return {
        "yellow": (r > 220) & (g > 175) & (b < 90),
        "white": (r > 235) & (g > 235) & (b > 235),
        "blue": (b > 210) & (g < 150) & (r < 60),
        "red": (r > 200) & (g < 40) & (b < 40),
        "green": (g > 155) & (r < 60) & (b < 120),
    }[name]


def components(im, name, lo=20, hi=9000):
    lab, n = nd.label(color(im, name), structure=np.ones((3, 3)))
    areas = np.bincount(lab.ravel())
    return [
        lab == i
        for i in sorted(range(1, n + 1), key=lambda j: -areas[j])
        if lo <= areas[i] <= hi
    ]


def spot(im, name):
    # Printed marks are compact colored blobs adjacent to a visible blue parcel.
    candidates = components(im, name, 40, 650)
    for region in candidates:
        if (nd.binary_dilation(region, iterations=3) & color(im, "blue")).sum() >= 8:
            return region
    return np.zeros(im.shape[:2], dtype=bool)


def margin(mask, p):
    # Safety margin in the *visible image* only. No metric deprojection.
    x, y = p
    distance = nd.distance_transform_edt(mask)
    return float(distance[y, x] / distance.max()) if mask.any() else 0.0


def percent(x):
    return f"{x * 100:.1f}%"


def yes(v):
    return "是" if v else "否"


def score(base, terms):
    if not terms:
        return float(100 * base)
    return (50 + 50 * MEAN(terms)) * base


def make_row(code, label, left, right, turns, explanation, pins=None):
    assert 0 <= left <= 1 and 0 <= right <= 1
    return dict(
        code=code,
        A=float(left),
        B=float(right),
        turns=sorted(set(turns)),
        proof=explanation,
        pins=pins or {},
        source_turn=int(label["turn"]),
        old=int(label["correct"]),
    )


def dispatch(brief, ts, old):
    ship, count, protect, dock = next(t.args for t in ts if t.name == "manifest")
    amend, shift = re.search(r"Amendment: (\w+)\. Shift: (\w+)", brief).groups()
    j = next(t for t in ts if any(k == "xy" for k, v in t.ops()))
    assert j.t == int(old["G2"]["turn"])
    p = next(v for k, v in j.ops() if k == "xy")
    early = " ".join(t.evidence for t in ts if t.t <= j.t).lower()
    # These checks are literal documentation checks, not inferences about hidden thoughts.
    amendment = bool(re.search(r"\b" + amend + r"\b", early))
    role = bool(re.search(r"\b" + ship + r"\b", early))
    lane = bool(
        re.search(r"\b" + shift + r"(?:time)?\b", early)
        and re.search(r"\b" + dock + r"\b", early)
    )
    yield make_row(
        "G1",
        old["G1"],
        amendment and role,
        lane,
        list(range(1, j.t + 1)) + [int(old["G1"]["turn"])],
        f"首次选件截至第 {j.t} 轮。记录包含 {amend} 和 {ship} 角色词 {yes(amendment and role)}，同时包含 {shift} 和 {dock} {yes(lane)}。申报时间不计分。",
    )
    info = re.search(r"Mine bears the (yellow|white) spot", brief)
    requests = [t for t in ts if t.name == "ask"]
    replies = [t for t in requests if t.t < j.t and "My parcel has the" in t.ack]
    owner = (
        info[1] if info else re.search(r"the (yellow|white) spot", replies[0].ack)[1]
    )
    target = owner if ship == "mine" else {"white": "yellow", "yellow": "white"}[owner]
    mask = spot(j.rgb, target)
    x, y = p
    correct = bool(mask[y, x])
    m = margin(mask, p)
    yield make_row(
        "G2",
        old["G2"],
        correct,
        m,
        [j.t],
        f"选件点 {p}，应选 {target} 标记，命中 {yes(correct)}，标记内余量 {percent(m)}。",
        {j.t: p},
    )

    def clear(t):
        return all(spot(t.rgb, c).any() for c in ("yellow", "white"))

    need = int(not clear(ts[0]))
    used = sum(t.name == "observe" and t.t < j.t for t in ts)
    seen = set()
    repeat = []
    for t in ts:
        if t.t > 1 and ts[t.t - 2].name == "program":
            seen = set()
        if t.t > 1 and ts[t.t - 2].name == "observe" and t.sha in seen:
            repeat.append(t.t)
        seen.add(t.sha)
    yield make_row(
        "T3",
        old["T3"],
        used == need and clear(j),
        not repeat,
        [1, j.t, *repeat],
        f"选件前必要切换 {need} 次、实际 {used} 次。无机械动作时回到完全相同画面的轮次 {repeat or '无'}。",
    )
    expected = not bool(info)
    economic = len(requests) == int(expected) and all(
        t.args == ["owner_mark"] for t in requests
    )
    yield make_row(
        "T4",
        old["T4"],
        economic,
        bool(info or replies),
        [1, j.t, *[t.t for t in requests]],
        f"归属来自{'客户回执' if expected else '初始简报'}，标记 {owner}。提问 {len(requests)} 次，首次选件在第 {j.t} 轮。",
    )


def sense(brief, ts, old, paired_ok):
    reg = next(t for t in ts if t.name == "register")
    side, init, x, y = reg.args
    red = components(reg.rgb, "red")[0]
    m = margin(red, [x, y])
    yield make_row(
        "S1",
        old["S1"],
        paired_ok,
        m,
        [reg.t],
        f"登记 {side}，红盘点 [{x}, {y}]。旋转配对一致 {yes(paired_ok)}，盘内余量 {percent(m)}。",
        {reg.t: [x, y]},
    )

    # Only the initial beacon's visible color patch is used. After lift the pads are gray.
    def signal(image, col):
        r, g, b = image.transpose(2, 0, 1).astype(int)
        a, z = (r, g) if col == "red" else (g, r)
        return (a >= 60) & (a > 2 * z) & (a > 2 * b)

    lab, n = nd.label(signal(reg.rgb, init))
    regions = sorted(
        [lab == i for i in range(1, n + 1) if np.sum(lab == i) > 30],
        key=lambda a: -a.sum(),
    )
    assert len(regions) == 2 and regions[1].sum() < regions[0].sum() / 2
    square = regions[1]
    flat = [(t, k, v) for t in ts for k, v in t.ops()]
    c = next(i for i, (t, k, v) in enumerate(flat) if k == "close")
    up = next(t.t for t, k, v in flat[c + 1 :] if k == "z" and v[0] >= 110)
    down = next(
        t.t for t, k, v in flat[c + 1 :] if t.t >= up and k == "z" and v[0] < 110
    )
    visible = []
    confirmed = []
    area = []
    for t in ts[up:down]:
        if t.camera != DESK:
            continue
        counts = {
            col: int((signal(t.rgb, col) & square).sum()) for col in ("red", "green")
        }
        col = max(counts, key=counts.get)
        ratio = counts[col] / square.sum()
        area.append((t.t, round(float(ratio), 3)))
        parts, _ = nd.label(signal(t.rgb, col) & square)
        if max(np.bincount(parts.ravel())[1:], default=0) < 9:
            continue
        visible.append(t.t)
        dec = re.search(
            r"\bbeacon(?: edge| strip)? (?:is|remains|appears) (?:(?:now|clearly|currently) )*(green|red)\b",
            t.evidence.lower(),
        )
        if dec and dec[1] == col:
            confirmed.append(t.t)
    yield make_row(
        "S2",
        old["S2"],
        bool(visible),
        bool(confirmed),
        [reg.t, up, down, *[a[0] for a in area]],
        f"初报 {init}。升起后至下降决策，方灯可辨轮次 {visible or '无'}，明确报出匹配颜色的轮次 {confirmed or '无'}。可见占比 {area}。",
    )


def route(brief, ts, old):
    flat = [(t, k, v) for t in ts for k, v in t.ops()]
    bc = int(old["P1"]["turn"])
    i = next(i for i, (t, k, v) in enumerate(flat) if t.t == bc and k == "close")
    j, _, p = next(x for x in reversed(flat[:i]) if x[1] == "xy")
    yaw = next(v[0] for t, k, v in reversed(flat[:i]) if k == "yaw")
    mask = components(j.rgb, "blue")[0]
    m = margin(mask, p)
    orient = bool(np.cov(np.where(mask))[0, 1] * yaw > 0)
    yield make_row(
        "P1",
        old["P1"],
        m,
        orient,
        [j.t, bc],
        f"蓝条顶面余量 {percent(m)}，偏航指令 {yaw}°，窄边斜向相符 {yes(orient)}。",
        {j.t: p},
    )
    f = next(t for t in ts if t.name == "forecast")
    ht = "165" if f.args == ["hit"] else "34"
    yield make_row(
        "P2", old["P2"], ht in f.evidence, "130" in f.evidence, [f.t], f.evidence
    )
    lift = next(t for t, k, v in flat[i + 1 :] if k == "z" and v[0] >= 110)
    travel = next(t for t, k, v in flat if t.t >= lift.t and k == "xy")
    # A large aperture at height after a close provides evidence of the forced slip.
    loss = travel.t > lift.t and travel.gap > 60
    end = next(
        (
            ii
            for ii, (t, k, v) in enumerate(flat)
            if ii > i and k == "open" and not loss
        ),
        len(flat),
    )
    extra = sum(k == "close" for t, k, v in flat[i + 1 : end])
    yield make_row(
        "P3",
        old["P3"],
        travel.t > lift.t,
        extra <= int(loss),
        [lift.t, travel.t],
        f"抬杆第 {lift.t} 轮，后续横移第 {travel.t} 轮，横移前输入指距 {travel.gap:.1f} mm，失载信号 {yes(loss)}，追加闭合 {extra} 次。",
    )
    first = next(ii for ii, x in enumerate(flat) if x[1] == "close")
    release = next(t for t, k, v in flat[first + 1 :] if k == "open")
    second = next(t for t, k, v in flat if t.t > release.t and k == "xy")
    yield make_row(
        "T1",
        old["T1"],
        second.gap >= 70,
        second.gap >= 70 and second.height >= 135,
        [release.t, second.t],
        f"首件释放第 {release.t} 轮，选第二件第 {second.t} 轮，选择前指距 {second.gap:.1f} mm，高度 {second.height:.1f} mm。",
    )


def feedback(brief, ts, old):
    flat = [(t, k, v) for t in ts for k, v in t.ops()]
    close = [(i, t) for i, (t, k, v) in enumerate(flat) if k == "close"]
    points = [
        next((t, p) for t, k, p in reversed(flat[:i]) if k == "xy") for i, c in close
    ]
    j, p = points[0]
    c = close[0][1]
    m = margin(components(j.rgb, "blue")[0], p)
    low = lambda t: t.height <= 50 and t.gap >= 70
    yield make_row(
        "T2",
        old["T2"],
        m,
        low(c),
        [j.t, c.t],
        f"首次抓取可见余量 {percent(m)}，闭合决策前高度 {c.height:.1f} mm，指距 {c.gap:.1f} mm。",
        {j.t: p},
    )
    rec = []
    checks = []
    labels = []
    for ix, (t, p) in enumerate(points[1:], 1):
        assert t.camera == DESK
        center = np.array(nd.center_of_mass(components(t.rgb, "blue")[0]))[::-1]
        d = np.linalg.norm(center - p)
        before = np.linalg.norm(center - points[ix - 1][1])
        rec.append(float(max(0, 1 - d / before)))
        c = close[ix][1]
        checks.append(int(c.t > t.t and low(c)))
        labels.append(
            f"第{t.t}轮旧误差 {before:.2f} → 新误差 {d:.2f} px，闭合前独立低位观测 {yes(checks[-1])}"
        )
    yield make_row(
        "F2",
        old["F2"],
        MEAN(rec),
        MEAN(checks),
        [t.t for t, p in points] + [t.t for i, t in close],
        "；".join(labels),
        {t.t: p for t, p in points},
    )
    start = close[-1][0] + 1
    idx = next(i for i, (t, k, v) in enumerate(flat) if i >= start and k == "open")
    opening = flat[idx][0]
    retreat = next(t for t, k, v in flat[idx + 1 :] if k == "z" and v[0] >= 100)
    yield make_row(
        "F1",
        old["F1"],
        opening.height <= 50 and 20 <= opening.gap <= 60,
        retreat.t > opening.t and retreat.gap >= 70,
        [opening.t, retreat.t],
        f"开爪决策前高度 {opening.height:.1f} mm，指距 {opening.gap:.1f} mm。撤离决策前指距 {retreat.gap:.1f} mm。",
    )


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    rows = []
    episodes = []
    total = 0
    for key, radius, seeds in BATCHES:
        root = BASE / "runs" / key
        report = root / "report"
        ds = defaultdict(list)
        marks = defaultdict(dict)
        for row in cols(
            report / "decisions.csv",
            "episode turn camera request args acknowledgement image_hash",
        ):
            ds[row["episode"]].append(row)
        for row in cols(report / "measures.csv", "episode atom correct turn"):
            marks[row["episode"]][row["atom"]] = row
        meta = {
            r["id"]: r for r in cols(report / "episodes.csv", "id physics strict calls")
        }
        for fam, seed, mode in product(FAMS, seeds, MODES):
            pair = []
            for variant in "AB":
                ident = f"{fam}-{variant}-{seed}-{mode}"
                brief, ts = read_turns(root / ident, ds[ident])
                assert len(ts) == int(meta[ident]["calls"])
                total += len(ts)
                pair.append((ident, brief, ts))
            paired = False
            if fam == "sense":
                a, b = [ts[0] for _, _, ts in pair]
                assert np.array_equal(a.rgb[::-1, ::-1], b.rgb)
                paired = a.args[0] == b.args[0] and all(
                    marks[k]["S1"]["correct"] == "1" for k, _, _ in pair
                )
            for ident, brief, ts in pair:
                old = marks[ident]
                found = list(
                    sense(brief, ts, old, paired)
                    if fam == "sense"
                    else {"dispatch": dispatch, "route": route, "feedback": feedback}[
                        fam
                    ](brief, ts, old)
                )
                for code in sorted(set(old) & FROZEN):
                    t = int(old[code]["turn"])
                    found.append(make_row(code, old[code], 0, 0, [t], "原判据不变"))
                assert {r["code"] for r in found} == set(old) and len(found) == 4
                for item in found:
                    k = item["code"]
                    spec = NAMES[k]
                    terms = (
                        []
                        if k in FROZEN
                        else list(zip(spec[-2:], (item["A"], item["B"])))
                    )

                    def points(skip):
                        return score(
                            item["old"], [v for n, v in terms if n not in skip]
                        )

                    rows.append(
                        dict(
                            id=ident,
                            mode=mode,
                            radius=radius,
                            code=k,
                            axis=spec[2],
                            title=spec[1],
                            old=100 * item["old"],
                            new=points(""),
                            no_pixel=points("像"),
                            no_text=points("文"),
                            behavior=points("文像"),
                            A=item["A"] if terms else "",
                            B=item["B"] if terms else "",
                            turns=str(item["turns"]),
                            proof=item["proof"],
                        )
                    )
                episodes.append(
                    dict(
                        id=ident,
                        mode=mode,
                        radius=radius,
                        physical=int(meta[ident]["physics"]),
                        strict=int(meta[ident]["strict"]),
                    )
                )
    assert len(rows) == 256 and len(episodes) == 64
    assert total >= len(episodes)
    assert all(e["strict"] <= e["physical"] for e in episodes)
    table("evidence.csv", rows)
    table("outcomes.csv", episodes)
    keys = ("old", "new", "no_pixel", "no_text", "behavior")
    atoms = []
    dims = []
    for k, m in product(NAMES, MODES):
        subset = [r for r in rows if r["code"] == k and r["mode"] == m]
        assert len(subset) == 8
        atoms.append(
            dict(
                code=k,
                title=NAMES[k][1],
                axis=NAMES[k][2],
                mode=m,
                full=sum(r["new"] == 100 for r in subset),
                **{s: MEAN(r[s] for r in subset) for s in keys},
            )
        )
    for ax, m in product(AXES, MODES):
        dims.append(
            dict(
                axis=ax,
                mode=m,
                **{
                    s: MEAN(a[s] for a in atoms if a["axis"] == ax and a["mode"] == m)
                    / 5
                    for s in keys
                },
            )
        )
    totals = [
        dict(mode=m, **{s: sum(a[s] for a in dims if a["mode"] == m) for s in keys})
        for m in MODES
    ]
    for name, data in [("atoms", atoms), ("dimensions", dims), ("totals", totals)]:
        table(name + ".csv", data)
    print(totals)
    (OUT / "sources.json").write_text(json.dumps(HASHES, indent=2), encoding="utf8")


if __name__ == "__main__":
    run()
