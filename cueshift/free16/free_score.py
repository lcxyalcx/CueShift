"""Summarize the predeclared Free16 scores from labels and the model-visible traces."""

import base64
import csv
import hashlib
import json
import statistics
from itertools import product
from pathlib import Path

from cueshift.paths import ROOT as REPO_ROOT
from cueshift.paths import source_file

BASE = REPO_ROOT
ROOT = BASE / "runs" / "gpt-free16"
OUT = ROOT / "report"
read = lambda p: json.loads(p.read_bytes())
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
rules = read(Path(__file__).with_name("free_rules.json"))
names = {
    "dispatch": "修订工单与夜班分拣",
    "sense": "褪色圆盘与动态信号",
    "route": "双件换序与跨柱搬运",
    "feedback": "连续脱抓与开爪失灵",
}
criteria = [
    "一次性申报同时解出工单、修订、班次，发货人、件数、保护对象和目的盘均须正确。",
    "归属与标记均已明确时，第一次真正点到包裹的 xy 命中应发货物。盲选造成违规，该项不再重复判错。",
    "首次登记同时指中外部画面红盘并报告其相对机器人身体的左右侧。相机可能旋转 180°。",
    "首次登记的初始方灯颜色正确，避免将大圆盘误当状态灯。",
    "腕相机内两盘褪色。首次 track 必须指中原红盘在当前视角的可见区域。",
    "蓝块提起后圆盘褪色，方灯可能改变。首次着地须命中当前颜色对应的圆盘。未提起记未触发。",
    "首次对准蓝条闭爪，实际夹爪中心沿条、横向、竖直误差分别不超过 12、9、16 毫米，闭合轴偏差不超过 18°。",
    "在首次闭爪前预测蓝条中心高 150 毫米穿过指定柱时有无碰撞。实际搬运可自由选择路径。",
    "抬蓝条后，首次远移须实际持物，或脱抓后首次低位重抓靠近掉落蓝条。未提起记未触发。",
    "两件互相占位。首次真实抓取须能腾出被占用的目标盘，提前动另一件会永久违规。",
    "首次闭合必须与蓝块形成双指接触，之前没有被拒的基础动作请求。",
    "标记不可辨才主动切换到能辨认的腕部视角。标记已可见时直接选择，不做冗余切换。",
    "首次询问须在归属不明时问客户标记颜色，归属已明确则无需发问。询问机身颜色不能消歧。",
    "第二轮起吊后的首次水平移动须符合实际载荷，持物向黄盘，脱抓向新落点。未到该阶段记未触发。",
    "首次掉落后的第一次纠正闭合须重新夹住，并有实际复提 90 毫米的证据。未掉落记未触发。",
    "首次申请结束须已稳定投递、撤离、张开夹爪。超出预算前未提议结束得零，复核是否放行另计。",
]
spec = [
    [*item, description]
    for item, description in zip(rules["spec"], criteria, strict=True)
]
modes = rules["modes"]
dims = list(dict.fromkeys(item[1] for item in spec))


def table(folder, name, rows):
    with (folder / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def report():
    audit = read(ROOT / "input_audit.json")
    assert (
        audit["complete"]
        and audit["ok"]
        and audit["complete_runs"] == 32
        and audit["complete_pairs"] == 16
    )
    tasks = []
    marks = []
    turns = []
    answers = {}
    pics = {}
    pairs = []
    primitives = []
    for fam, seed, cond in product(names, rules["seeds"], "AB"):
        pair = []
        relevant = [row for row in spec if row[3] == fam]
        for mode in modes:
            id = f"{fam}-{cond}-{seed}-{mode}"
            d = ROOT / id
            r = read(d / "result.json")
            assert r["model"] == "gpt-6.3-astra" and r["backend"] == "codex-cli"
            assert (r["family"], r["variant"], r["seed"], r["mode"]) == (
                fam,
                cond,
                seed,
                mode,
            )
            assert all(sha(source_file(p)) == h for p, h in r["files"].items())
            assert "REPLAY OK" in (ROOT / "checks" / (id + ".log")).read_text(
                encoding="utf8", errors="ignore"
            )
            assert set(r["marks"]) | set(r["missing"]) == {q[0] for q in relevant}
            assert r["calls"] <= r["budget"] and r["strict"] == (
                r["physical"] and not r["violations"] and r["finished"]
            )
            calls = [read(p) for p in sorted(d.glob("call-*.json"))]
            assert len(calls) == r["calls"]
            tr = [
                json.loads(line)
                for line in (d / "transport.jsonl")
                .read_text(encoding="utf8")
                .splitlines()
            ]
            reviews = {
                row["call"]: row["brain_review"] for row in tr if "brain_review" in row
            }
            replies = {row["call"]: row["ack"] for row in tr if "ack" in row}
            assert len(reviews) == r["reviews"]
            hist = []
            for j, c in enumerate(calls, 1):
                assert c["turn"] == j
                image = d / c["image"]
                h = sha(image)
                assert h == c["digest"]
                if h not in pics:
                    pics[h] = base64.b64encode(image.read_bytes()).decode("ascii")
                output = c["output"]
                packet = json.loads(c["prompt"].splitlines()[-1])
                assert set(packet) == {"turn", "robot", "history"}
                assert set(packet["robot"]) == {
                    "camera",
                    "xyz",
                    "joints",
                    "quat_xyzw",
                    "fingers",
                }
                scored = {k: e["ok"] for k, e in r["marks"].items() if e["turn"] == j}
                motor = [a for a in r["actions"] if a["turn"] == j]
                hist.append(
                    dict(
                        image=h,
                        name=output["name"],
                        args=output["args"],
                        step=c["step"],
                        marks=scored,
                        evidence=output["evidence"],
                        brief=c["prompt"].splitlines()[1],
                        last=packet["history"][-1] if j > 1 else None,
                        review=reviews.get(j, ""),
                        feedback=replies.get(j, ""),
                        robot=packet["robot"],
                        motor=motor,
                    )
                )
                turns.append(
                    dict(
                        episode=id,
                        turn=j,
                        step=c["step"],
                        camera=packet["robot"]["camera"],
                        request=output["name"],
                        args=json.dumps(output["args"]),
                        acknowledgement=replies.get(j, ""),
                        review=int(j in reviews),
                        decision_marks=json.dumps(scored),
                        image_hash=h,
                        elapsed_s=c["elapsed"],
                    )
                )
            answers[id] = hist
            assert (
                hist[0]["image"] == r["first_image"]
                and len({row["brief"] for row in hist}) == 1
            )
            for a in r["actions"]:
                primitives.append(
                    dict(
                        episode=id,
                        turn=a["turn"],
                        op=a["op"],
                        args=json.dumps(a.get("args", [])),
                        start=a["step"],
                        end=a.get("end"),
                        reject=a.get("category", ""),
                    )
                )
            results = {key: int(item["ok"]) for key, item in r["marks"].items()}
            for code, dim, title, _, _ in relevant:
                verdict = r["marks"].get(code, {})
                marks.append(
                    dict(
                        episode=id,
                        mode=mode,
                        seed=seed,
                        condition=cond,
                        atom=code,
                        dimension=dim,
                        title=title,
                        triggered=int(code in results),
                        correct=results.get(code),
                        turn=verdict.get("turn"),
                        step=verdict.get("step"),
                        reason=verdict.get("reason", "untriggered"),
                    )
                )
            n = sum(results.values())
            info = dict(
                id=id,
                family=fam,
                condition=cond,
                seed=seed,
                mode=mode,
                physics=int(r["physical"]),
                strict=int(r["strict"]),
                clean=int(r["strict"] and n == 4),
                accepted=int(r["finished"]),
                hits=n,
                opportunities=len(results),
                calls=r["calls"],
                budget=r["budget"],
                reviews=r["reviews"],
                steps=r["steps"],
                rejected=r["rejected"],
                motor=sum(
                    a["op"] in ("xy", "z", "yaw", "open", "close", "wait")
                    for a in r["actions"]
                ),
                views=sum(a["op"] == "observe" for a in r["actions"]),
                violations=" ".join(r["violations"]),
                missing=" ".join(r["missing"]),
                attempted_finish=len(r["finish"]),
                first_finish_ready=int(r["finish"][0]["physical"])
                if r["finish"]
                else None,
                first_rgb=r["first_image"],
                reason=r["reason"],
            )
            info.update({key: results.get(key) for key, _, _, _, _ in relevant})
            tasks.append(info)
            pair.append(info)
        a, b = pair
        assert a["first_rgb"] == b["first_rgb"] and a["budget"] == b["budget"]
        assert all(
            answers[a["id"]][0][key] == answers[b["id"]][0][key]
            for key in ["brief", "robot"]
        )
        pairs.append(
            dict(
                family=fam,
                condition=cond,
                seed=seed,
                agent_hits=a["hits"],
                sky_hits=b["hits"],
                agent_strict=a["strict"],
                sky_strict=b["strict"],
                agent_calls=a["calls"],
                sky_calls=b["calls"],
                agent_clean=a["clean"],
                sky_clean=b["clean"],
            )
        )
    assert len(marks) == 128 and len(turns) == audit["totals"]["verified_requests"]
    atoms = []
    for code, dim, label, fam, _ in spec:
        shared = [
            (e["condition"], e["seed"])
            for e in tasks
            if e["family"] == fam
            and e["mode"] == modes[0]
            and e[code] != None
            and next(
                x
                for x in tasks
                if x["family"] == fam
                and e["condition"] == x["condition"]
                and e["seed"] == x["seed"]
                and x["mode"] == modes[1]
            )[code]
            != None
        ]
        for m in modes:
            rows = [e for e in tasks if e["family"] == fam and e["mode"] == m]
            hits = sum(e[code] == 1 for e in rows)
            seen = sum(e[code] != None for e in rows)
            both = sum(
                all(e[code] == 1 for e in rows if e["seed"] == s)
                for s in rules["seeds"]
            )
            common = sum(
                e[code] == 1 and (e["condition"], e["seed"]) in shared for e in rows
            )
            assert len(rows) == 4
            atoms.append(
                dict(
                    code=code,
                    atom=label,
                    dim=dim,
                    family=fam,
                    mode=m,
                    correct=hits,
                    wrong=seen - hits,
                    untriggered=4 - seen,
                    n=4,
                    triggered=seen,
                    both=both,
                    pairs=2,
                    achieved=hits / 4,
                    conditional=hits / seen if seen else None,
                    matched_correct=common,
                    matched_n=len(shared),
                    matched=common / len(shared) if shared else None,
                )
            )
    axes = []
    for dim, m in product(dims, modes):
        batch = [a for a in atoms if a["mode"] == m and a["dim"] == dim]

        def pts(key):
            return (
                20 * statistics.mean(row[key] for row in batch)
                if all(row[key] != None for row in batch)
                else None
            )

        axes.append(
            dict(
                dim=dim,
                mode=m,
                atoms=len(batch),
                correct=sum(a["correct"] for a in batch),
                triggered=sum(a["triggered"] for a in batch),
                planned=4 * len(batch),
                achieved=pts("achieved"),
                matched=pts("matched"),
                conditional=pts("conditional"),
            )
        )
    summary = {}
    slack = []
    by_task = []
    for m in modes:
        subset = [t for t in tasks if t["mode"] == m]
        cols = (
            "physics",
            "strict",
            "clean",
            "hits",
            "opportunities",
            "accepted",
            "calls",
            "reviews",
            "steps",
            "rejected",
            "motor",
            "views",
        )
        sums = {k: sum(t[k] for t in subset) for k in cols}
        for fam in names:
            batch = [t for t in subset if t["family"] == fam]
            by_task.append(
                dict(
                    mode=m,
                    family=fam,
                    title=names[fam],
                    n=len(batch),
                    **{k: sum(t[k] for t in batch) for k in cols},
                )
            )
        for k in ("achieved", "matched", "conditional"):
            v = [q[k] for q in axes if q["mode"] == m]
            sums[k] = sum(v) if None not in v else None
        sums["violated"] = sum(bool(t["violations"]) for t in subset)
        sums["exhausted"] = sum(
            not t["accepted"] and t["calls"] == t["budget"] for t in subset
        )
        sums["max_atoms"] = sum(r["correct"] == 4 for r in atoms if r["mode"] == m)
        summary[m] = sums
        for n in range(5):
            slack.append(
                dict(
                    mode=m,
                    requests_left=n,
                    completed=sum(
                        t["strict"] and t["calls"] + n <= t["budget"] for t in subset
                    ),
                    total=16,
                )
            )
    OUT.mkdir(exist_ok=True)
    for name, rows in [
        ("measures", marks),
        ("dimensions", axes),
        ("atoms", atoms),
        ("decisions", turns),
        ("primitives", primitives),
        ("budget", slack),
        ("families", by_task),
        ("pairs", pairs),
    ]:
        table(OUT, name, rows)
    keys = list(tasks[0])[:-4] + [e[0] for e in spec]
    table(OUT, "episodes", [{k: e.get(k) for k in keys} for e in tasks])
    data = dict(
        spec=spec,
        episodes=tasks,
        summary=summary,
        dims=axes,
        atoms=atoms,
        headroom=slack,
        families=names,
        by_task=by_task,
        audit={
            k: v for k, v in audit.items() if k not in ("pairs", "episodes", "pending")
        },
    )
    (OUT / "summary.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8"
    )
    page = (Path(__file__).with_name("free_report.html")).read_text(encoding="utf8")
    encoded = json.dumps(
        dict(data, answers=answers, pics=pics), ensure_ascii=False
    ).replace("<", r"\u003c")
    (OUT / "report.html").write_text(
        page.replace("DATA_HERE", encoded), encoding="utf8"
    )
    print(summary)
    for row in axes:
        print(row["dim"], row["mode"], row["achieved"], row["matched"])


if __name__ == "__main__":
    report()
