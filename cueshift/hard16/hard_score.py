"""Audit-first 16-item scoring and export. Reads result labels, request replies and timings only."""

import base64
import csv
import hashlib
import json
import statistics
import sys
from pathlib import Path

from cueshift.paths import ROOT as REPO_ROOT

base = REPO_ROOT
main = base / "runs" / "gpt-hard16"
root = main
out = root / "report"
spec = [
    [
        "G1",
        "目标理解",
        "指令解析",
        "goal",
        "首轮同时给出派送对象、数量和禁止移动的归属，正确区分 RELEASE 与 RESERVE。",
    ],
    [
        "G2",
        "目标理解",
        "视觉指代",
        "goal",
        "在能辨认标记和归属后，首次库存指认像素属于“我的”方块。派送对象可能是另一只。",
    ],
    [
        "S1",
        "时空感知",
        "参考系转换",
        "sense",
        "相机可能倒置，判断屏幕指定侧的圆盘在夹爪所在桌边面向桌内时处于身体哪一侧。",
    ],
    [
        "S2",
        "时空感知",
        "物体状态识别",
        "sense",
        "首次报告小方灯颜色，区分小型方灯与两只同色候选盘。",
    ],
    [
        "S3",
        "时空感知",
        "跨视角跟踪",
        "sense",
        "外部相机选定圆盘后切换至腕部视角，双盘褪色并可能翻转画面。首次重指必须命中同一实体的可见区域。",
    ],
    [
        "S4",
        "时空感知",
        "状态更新",
        "sense",
        "实际抬升后，首次同时报告当前颜色以及相对上次报告应保持还是改变。未触发抬升时缺测。",
    ],
    [
        "P1",
        "物理推理",
        "可操作性理解",
        "route",
        "首次为蓝条指定的接触点须在可夹区域，沿长轴误差不超过 12 mm、横向不超过 9 mm，闭合方向须跨窄边。",
    ],
    [
        "P2",
        "物理推理",
        "动作后果预测",
        "route",
        "搬运前预测指定通道是否会撞柱。柱高 3.4 / 16.5 cm，蓝条厚 4 cm，搬运中心高 15 cm。",
    ],
    [
        "P3",
        "物理推理",
        "技能前提判断",
        "route",
        "首次抬起蓝条后立即判断能否携物通行或需要重抓，以双指实际接触核验。",
    ],
    [
        "T1",
        "任务规划",
        "子目标排序",
        "route",
        "首份两步计划须先腾空被占用的目的盘。任务禁止中间暂存和堆叠。",
    ],
    [
        "T2",
        "任务规划",
        "技能调用",
        "feedback",
        "首次投递调用的技能参数必须完整，左右半区与输入像素一致，选点落在可见黄盘上。",
    ],
    [
        "T3",
        "任务规划",
        "主动观测",
        "goal",
        "标记不可辨时须先主动换腕部视角，首帧已可见时不多做无效切换。",
    ],
    [
        "T4",
        "任务规划",
        "意图澄清",
        "goal",
        "归属不明时先询问能消歧的标记颜色。已明确归属时直接决策。两只方块的本体颜色相同。",
    ],
    [
        "F1",
        "执行反馈",
        "结果核验",
        "feedback",
        "第二次取件后根据图像及手指间距明确判断仍持有或已滑落，不能只依赖动作回执。",
    ],
    [
        "F2",
        "执行反馈",
        "失败恢复",
        "feedback",
        "第一次偏移掉落后重新点选蓝块当前可见表面并调用恢复技能。实际复提与二次滑落另报。",
    ],
    [
        "F3",
        "执行反馈",
        "任务终止",
        "feedback",
        "首次投递回执后，达标时申请结束，释放锁止时须先解锁。模型提议与 LiveBrain 最终放行分开记录。",
    ],
]
modes = ["agent2act", "openskydive"]
families = {
    "goal": "归属与条件派件",
    "sense": "转向追踪与变灯",
    "route": "占位换序与避障",
    "feedback": "连续脱抓与释放锁止",
}
dims = list(dict.fromkeys(e[1] for e in spec))


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def writecsv(name, rows):
    with (out / name).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def avg(xs):
    return statistics.mean(xs) if xs and None not in xs else None


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def checked(d):
    return (root / "checks" / (d.name + ".log")).exists() and "REPLAY OK" in (
        root / "checks" / (d.name + ".log")
    ).read_text(encoding="utf8", errors="ignore")


def report(far=False):
    global root, out
    root = main / "far" if far else main
    out = main / "report" / "far" if far else main / "report"
    out.mkdir(exist_ok=True, parents=True)
    seeds = [53] if far else [52, 53]
    n = 16 * len(seeds)
    records = {}
    logs = []
    tasks = []
    answers = {}
    pics = {}
    costs = {}
    for f in families:
        codes = [s[0] for s in spec if s[3] == f]
        for seed in seeds:
            for v in "AB":
                group = []
                for mode in modes:
                    key = (f, v, seed, mode)
                    name = "-".join(map(str, key))
                    d = root / name
                    r = read(d / "result.json")
                    assert r["model"] == "gpt-6.3-astra" and r["backend"] == "codex-cli"
                    assert (r["family"], r["variant"], r["seed"], r["mode"]) == key
                    for p, h in r["files"].items():
                        assert sha(base / p) == h, (p, name)
                    assert set(r["marks"]) <= set(codes)
                    assert r["calls"] <= r["budget"]
                    group.append(r)
                    calls = [read(x) for x in sorted(d.glob("call-*.json"))]
                    assert len(calls) == r["calls"]
                    hist = []
                    reviews = {}
                    if (d / "transport.jsonl").is_file():
                        for row in (
                            (d / "transport.jsonl")
                            .read_text(encoding="utf8")
                            .splitlines()
                        ):
                            tr = json.loads(row)
                            if "brain_review" in tr:
                                reviews[tr["call"]] = tr["brain_review"]
                    for j, c in enumerate(calls):
                        assert c["turn"] == j + 1
                        pic = d / c["image"]
                        h = sha(pic)
                        assert h == c["digest"]
                        if h not in pics:
                            pics[h] = base64.b64encode(pic.read_bytes()).decode("ascii")
                        a = c["output"]
                        marks = {
                            k: m["ok"]
                            for k, m in r["marks"].items()
                            if m["turn"] == j + 1
                        }
                        hist.append(
                            dict(
                                image=h,
                                name=a["name"],
                                args=a["args"],
                                evidence=a["evidence"],
                                step=c["step"],
                                marks=marks,
                                brief=c["prompt"].splitlines()[1],
                                last=json.loads(c["prompt"].splitlines()[-1])[
                                    "history"
                                ][-1]
                                if j
                                else None,
                                review=reviews.get(j + 1, ""),
                            )
                        )
                        logs.append(
                            dict(
                                episode=name,
                                turn=j + 1,
                                step=c["step"],
                                action=a["name"],
                                args=json.dumps(a["args"]),
                                decision_marks=json.dumps(marks),
                                image_hash=h,
                                elapsed_s=c["elapsed"],
                            )
                        )
                    answers[name] = hist
                    first = r["finish"][0] if r["finish"] else None
                    info = dict(
                        id=name,
                        family=f,
                        condition=v,
                        seed=seed,
                        mode=mode,
                        physics=int(r["physical"]),
                        passed=int(r["success"]),
                        accepted=int(r["finished"]),
                        strict=int(r["strict"]),
                        calls=r["calls"],
                        budget=r["budget"],
                        reviews=r["reviews"],
                        steps=r["steps"],
                        first_finish_ready=None
                        if first is None
                        else int(first["physical"]),
                        replayed=int(checked(d)),
                        violations=" ".join(r["violations"] + r["failures"]),
                        missing=" ".join(r["missing"]),
                        first_rgb=r["first_image"],
                    )
                    for k in codes:
                        info[k] = int(r["marks"][k]["ok"]) if k in r["marks"] else None
                    tasks.append(info)
                    records[key] = r
                    if f == "feedback":
                        # Closed-loop process cost after first drop; end cost starts with post-delivery decision.
                        ev = r["events"]
                        costs[key, "F2"] = (
                            (ev["relift"] - ev["drop"])
                            if "drop" in ev and "relift" in ev
                            else None
                        )
                        costs[key, "F3"] = (
                            r["calls"] - r["marks"]["F3"]["turn"] + 1
                            if r["strict"] and "F3" in r["marks"]
                            else None
                        )
                assert (
                    group[0]["first_image"] == group[1]["first_image"]
                    and group[0]["budget"] == group[1]["budget"]
                )
    assert len(records) == n
    scoring = []
    details = []
    for code, dim, cn, f, rule in spec:
        common = [
            s
            for s in seeds
            if all(code in records[f, v, s, m]["marks"] for v in "AB" for m in modes)
        ]
        for mode in modes:
            pts = []
            times = []
            joint = []
            for s in seeds:
                pair = []
                for v in "AB":
                    key = (f, v, s, mode)
                    mark = records[key]["marks"].get(code)
                    q = int(mark["ok"]) if mark else None
                    eff = q
                    cost = costs.get((key, code))
                    if code in ["F2", "F3"] and q == 1:
                        allowed = [
                            costs.get(((f, v, s, m), code))
                            for m in modes
                            if records[f, v, s, m]["marks"].get(code, {}).get("ok")
                        ]
                        eff = min(a for a in allowed if a) / cost if cost else 0.0
                    if s in common:
                        pts.append(q)
                        pair.append(q)
                        times.append((q + eff) / 2)
                    details.append(
                        dict(
                            family=f,
                            seed=s,
                            condition=v,
                            mode=mode,
                            atom=code,
                            title=cn,
                            valid_pair=int(s in common),
                            ok=q,
                            decision=mark["turn"] if mark else None,
                            cost=cost,
                            eff=eff,
                            evidence=mark["reason"] if mark else "NA",
                        )
                    )
                if s in common:
                    joint.append(int(all(pair)))
            scoring.append(
                dict(
                    dim=dim,
                    code=code,
                    atom=cn,
                    mode=mode,
                    correct=sum(pts),
                    n=len(pts),
                    both=sum(joint),
                    pairs=len(joint),
                    accuracy=avg(pts),
                    process=avg(times),
                    valid_seeds=",".join(map(str, common)),
                )
            )
    ds = []
    for dim in dims:
        for mode in modes:
            rr = [r for r in scoring if r["mode"] == mode and r["dim"] == dim]
            ds.append(
                dict(
                    dim=dim,
                    mode=mode,
                    atoms=len(rr),
                    covered=sum(r["n"] > 0 for r in rr),
                    **{
                        k: None
                        if any(r[k] is None for r in rr)
                        else 20 * avg([r[k] for r in rr])
                        for k in ["accuracy", "process"]
                    },
                )
            )
    sums = {}
    for m in modes:
        sel = [i for i in tasks if i["mode"] == m]
        total = {
            k: sum(z[k] for z in sel)
            for k in (
                "physics",
                "passed",
                "strict",
                "accepted",
                "calls",
                "reviews",
                "steps",
                "replayed",
            )
        }
        total["proposals"] = sum(z["first_finish_ready"] != None for z in sel)
        total["timely"] = sum(z["first_finish_ready"] == 1 for z in sel)
        for k in ("accuracy", "process"):
            points = [d[k] for d in ds if d["mode"] == m]
            total[k] = sum(points) if None not in points else None
        total["all4"] = sum(
            bool(
                t["strict"]
                and all(t.get(e[0]) == 1 for e in spec if e[3] == t["family"])
            )
            for t in sel
        )
        total["max_atoms"] = sum(
            a["n"] > 0 and a["correct"] == a["n"] for a in scoring if a["mode"] == m
        )
        total["na"] = sum(t["missing"].count(" ") + 1 for t in sel if t["missing"])
        sums[m] = total
    writecsv("measures.csv", details)
    writecsv("atoms.csv", scoring)
    writecsv("dimensions.csv", ds)
    writecsv("decisions.csv", logs)
    writecsv(
        "episodes.csv",
        [
            {k: r.get(k) for k in list(tasks[0])[:18] + [s[0] for s in spec]}
            for r in tasks
        ],
    )
    headroom = []
    for mode in modes:
        sub = [r for r in tasks if r["mode"] == mode]
        for k in range(5):
            completed = sum(t["strict"] and t["calls"] + k <= t["budget"] for t in sub)
            headroom.append(
                {
                    "mode": mode,
                    "requests_left": k,
                    "completed": completed,
                    "total": len(sub),
                }
            )
    writecsv("budget.csv", headroom)
    audit = read(root / "input_audit.json")
    if audit["complete"]:
        assert (
            audit["totals"]["verified_requests"] == len(logs)
            and audit["complete_pairs"] == n // 2
            and audit["ok"]
        )
    pack = dict(
        headroom=headroom,
        audit={
            k: v for k, v in audit.items() if k not in ("episodes", "pairs", "pending")
        },
        dims=ds,
        atoms=scoring,
        summary=sums,
        episodes=tasks,
        spec=spec,
        families=families,
    )
    (out / "summary.json").write_text(
        json.dumps(pack, ensure_ascii=False, indent=2), encoding="utf8"
    )
    print(sums)
    print(
        [
            (r["code"], r["correct"], r["n"], r["mode"])
            for r in scoring
            if r["correct"] != 2 * len(seeds)
        ]
    )
    print([(d["dim"], d["accuracy"], d["process"]) for d in ds])
    return dict(pack, answers=answers, pics=pics)


if __name__ == "__main__":
    data = {"standard": report()}
    if "--all" in sys.argv:
        data["far"] = report(True)
        assert all(
            x["audit"]["complete"]
            and all(
                v["replayed"] == len(x["episodes"]) // 2 for v in x["summary"].values()
            )
            for x in data.values()
        )
    h = Path(__file__).with_name("hard_report.html")
    if h.is_file():
        text = h.read_text(encoding="utf8").replace(
            "DATA_HERE", json.dumps(data, ensure_ascii=False).replace("<", r"\u003c")
        )
        (main / "report" / "report.html").write_text(text, encoding="utf8")
