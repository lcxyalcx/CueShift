"""Offline paired diagnostics for a batch or a pair.cmd directory."""

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

FAMILIES = {
    "Mark": ("MarkVisible", "MarkWrist", "标记仅在腕部视角可辨"),
    "Cue": ("CueSteady", "CueSwitch", "抓取后目标灯变色"),
    "Grip": ("GripClean", "GripSlip", "抓取后短暂失手"),
    "Swap": ("SwapFree", "SwapGate", "两物换位时增加禁运区"),
    "Recall": ("RecallLit", "RecallDark", "两组均脱抓一次，挑战版信号随之熄灭"),
    "Flash": ("CueLit", "CueFlash", "先等待再搬运，挑战版等待后熄灯"),
    "Gate": ("StaticGate", "ShiftGate", "固定禁区变为会移位的禁区"),
    "Slip": ("SingleSlip", "DoubleSlip", "一次脱抓变为两次偏移脱抓"),
    "Budget": ("BudgetWide", "BudgetTight", "同一任务缩减决策次数上限"),
}
TASKS = {task: key for key, spec in FAMILIES.items() for task in spec[:2]}
TRIGGERS = {
    "Cue": "light_changed",
    "Grip": "drop",
    "Recall": "blackout",
    "Flash": "blackout",
    "Gate": "gate_shift",
    "Slip": "drop_2",
}
MODES = {
    "agent2act": "Agent2Act",
    "openskydive": "OpenSkyDive",
    "reference": "脚本基线",
}
CLASSES = {
    (True, True): "保持",
    (True, False): "退化",
    (False, True): "反向",
    (False, False): "双败",
}
FIRST_KEYS = (
    "first_success_step",
    "first_success_control_step",
    "first_success_at_step",
)


def task_info(task, diag=None):
    """Shared by both reports and players. Keep ordinary robosuite tasks unpaired."""
    family = TASKS.get(task)
    if not family:
        return {}
    base, challenge, _ = FAMILIES[family]
    trigger = TRIGGERS.get(family) if task == challenge else None
    events = (diag or {}).get("events")
    known = bool(trigger) and isinstance(events, dict)
    step = events.get(trigger) if known else None
    return {
        "family": family,
        "variant": "base" if task == base else "challenge",
        "partner_task": challenge if task == base else base,
        "trigger_event": trigger,
        "triggered": (step is not None and step is not False) if known else None,
        "trigger_step": step if type(step) is int else None,
    }


def decision_budget(row, first_prompt):
    """Read the recorded budget, never substitute today's defaults for old runs."""
    match = re.search(r"Budget (\d+) decisions\b", first_prompt or "")
    if match:
        return int(match[1])
    limit = row.get("decision_budget")
    return limit if type(limit) is int and limit > 0 else None


def read_episode(root, row):
    mode = row["planner"]
    mode = "agent2act" if mode == "codex-cli" else mode
    model = row.get("model")
    diag = row.get("diag") or {}
    metrics = diag.get("metrics") or {}
    reason = (row.get("reason") or "").strip()
    budget = bool(re.fullmatch(r"\d+ (?:decisions exhausted|control steps)", reason))
    excluded = None
    if not budget and reason not in ("", "goal not satisfied"):
        excluded = "异常中断"
    if type(row.get("success")) is not bool:
        excluded = "缺少终局判定"
    path = root / f"{row['task']}-{row['seed']}" / "events.jsonl"
    first = None
    source = None
    for obj in (metrics, diag, row):
        for key in FIRST_KEYS:
            if key in obj:
                first, source = obj[key], key
                break
        if source:
            break
    models = set()
    calls = 0
    first_prompt = None
    if path.is_file():
        with path.open(encoding="utf-8-sig") as f:
            for line in f:
                if not line.strip():
                    continue
                e = json.loads(line)
                if "request_text" in e:
                    if not calls:
                        first_prompt = e["request_text"]
                    calls += 1
                if e.get("model") and "output" in e:
                    models.add(e["model"])
                if not source and e.get("success") and "step" in e:
                    first, source = e["step"], "events.jsonl"
    if mode == "reference":
        model = model or "reference"
    elif len(models) > 1 or (model and models and model not in models):
        excluded = "回合内模型不一致"
    elif not model:
        model = next(iter(models), None)
        excluded = excluded or (None if model else "模型未记录")
    return {
        "task": row["task"],
        "seed": row["seed"],
        **task_info(row["task"], diag),
        "mode": mode,
        "model": model,
        "backend": row.get("backend") or "—",
        "success": row.get("success"),
        "finished": row.get("finished"),
        "reason": reason,
        "decision_budget": decision_budget(row, first_prompt),
        "budget_exhausted": budget,
        "excluded": excluded,
        "first_success_step": first,
        "first_success_source": source,
        "milestones": diag.get("milestones") or {},
        "violations": diag.get("violations") or [],
        "metrics": metrics,
        "steps": row.get("steps"),
        "actions": row.get("actions"),
        "calls": calls or None,
        "events": diag.get("events") or {},
    }


def grouped(rows, *keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    for group in groups.values():
        yield {k: group[0][k] for k in keys}, group


def pair_trials(rows):
    for key, group in grouped(rows, "backend", "model", "family", "seed", "mode"):
        base, challenge, _ = FAMILIES[key["family"]]
        sides = []
        errors = []
        for task in (base, challenge):
            choices = [r for r in group if r["task"] == task]
            if len(choices) != 1:
                errors.append(task + (" 重复" if choices else " 缺失"))
                sides.append(None)
            else:
                row = choices[0]
                if row["excluded"]:
                    errors.append(task + " " + row["excluded"])
                sides.append(row)
        left, right = (side or {} for side in sides)
        a, b = left.get("success"), right.get("success")
        wide, tight = left.get("decision_budget"), right.get("decision_budget")
        if not errors and wide is not None and tight is not None:
            if key["family"] == "Budget" and wide <= tight:
                errors.append("挑战版的决策上限未降低")
            elif key["family"] != "Budget" and wide != tight:
                errors.append("基础与挑战的决策上限不一致")

        changes = {}
        if not errors:
            for field in ("actions", "calls", "steps"):
                value = {r["task"]: r.get(field) for r in group}
                if None not in value.values():
                    changes[field] = value[challenge] - value[base]

        yield {
            **key,
            "base_task": base,
            "challenge_task": challenge,
            "base_success": a,
            "challenge_success": b,
            "base_finished": left.get("finished"),
            "challenge_finished": right.get("finished"),
            "base_budget": wide,
            "challenge_budget": tight,
            "classification": None if errors else CLASSES[a, b],
            "delta": None if errors else int(b) - int(a),
            "delta_actions": changes.get("actions"),
            "delta_calls": changes.get("calls"),
            "delta_steps": changes.get("steps"),
            "trigger_event": TRIGGERS.get(key["family"]),
            "triggered": right.get("triggered"),
            "trigger_step": right.get("trigger_step"),
            "excluded": "、".join(errors) or None,
        }


def compare_modes(pairs):
    for key, group in grouped(pairs, "backend", "model", "family", "seed"):
        modes = {p["mode"]: p for p in group}
        if not ({"agent2act", "openskydive"} & modes.keys()):
            continue
        a = modes.get("agent2act", {})
        b = modes.get("openskydive", {})
        x, y = a.get("delta"), b.get("delta")
        complete = x is not None and y is not None
        reason = None if complete else "配对不完整"
        for field in ("base_budget", "challenge_budget"):
            if complete and a.get(field) != b.get(field):
                reason = "两模式同题预算不同或缺失"
                complete = False
            if complete and key["family"] == "Budget" and a.get(field) is None:
                reason = "缺少决策上限"
                complete = False
        yield {
            **key,
            "agent2act_delta": x,
            "openskydive_delta": y,
            "difference_in_differences": y - x if complete else None,
            "both_base_success": a["base_success"] and b["base_success"]
            if complete
            else None,
            "excluded": reason,
            "both_challenges_triggered": (
                key["family"] not in TRIGGERS
                or all(r.get("triggered") is True for r in [a, b])
            )
            if complete
            else None,
        }


def summarize(pairs):
    for key, group in grouped(pairs, "backend", "model", "family", "mode"):
        valid = [r for r in group if not r["excluded"]]
        counts = Counter(r["classification"] for r in valid)
        yield {
            **key,
            "pairs": len(valid),
            "unpaired": len(group) - len(valid),
            "counts": {label: counts[label] for label in CLASSES.values()},
            "mean_delta": mean(r["delta"] for r in valid) if valid else None,
            "base_passed": counts["保持"] + counts["退化"],
        }


def summarize_modes(contrasts):
    for key, group in grouped(contrasts, "backend", "model", "family"):
        all_deltas = [
            r["difference_in_differences"]
            for r in group
            if r["difference_in_differences"] is not None
        ]
        common = [
            r["difference_in_differences"]
            for r in group
            if r["both_base_success"] and r["both_challenges_triggered"]
        ]
        yield {
            **key,
            "complete": len(all_deltas),
            "both_passed": len(common),
            "mean_difference": mean(all_deltas) if all_deltas else None,
            "mean_when_both_passed": mean(common) if common else None,
        }


def cell(x):
    if x is None:
        return "—"
    if isinstance(x, bool):
        return "是" if x else "否"
    return (
        str(x)
        .replace("|", "｜")
        .replace("\n", " ")
        .replace("\r", " ")
        .replace("<", "&lt;")
    )


def table(headers, data):
    head = headers.split()
    lines = ["|" + "|".join(head) + "|", "|" + "---|" * len(head)]
    for row in data:
        lines.append("|" + "|".join(cell(x) for x in row) + "|")
    return lines + [""] if len(lines) > 2 else ["暂无记录。", ""]


def signed(x):
    if x is None:
        return "—"
    return f"{x:+.3f}".rstrip("0").rstrip(".") if x else "0"


def details(items):
    return "，".join(f"{k}={cell(v)}" for k, v in items.items()) or "—"


def arm(r):
    return MODES.get(r["mode"], r["mode"])


def first_step(row):
    if row["first_success_step"] is None:
        return "未达标" if row["first_success_source"] and not row["excluded"] else "—"
    suffix = "（观测）" if row["first_success_source"] == "events.jsonl" else ""
    return f"{row['first_success_step']}{suffix}"


def markdown(report):
    lines = [
        "# 机器人任务差分诊断",
        "",
        "终局成功记 1，失败记 0。配对差值为挑战减基础。两项均成功为保持，仅基础成功为退化，仅挑战成功为反向，两项均失败为双败。",
        "差分为 OpenSkyDive 的配对差值减 Agent2Act 的配对差值。两边基础均成功时，正值表示本次仅 OpenSkyDive 通过挑战，负值表示仅 Agent2Act 通过。基础已失败时，原始差分不能单独解释为抗干扰能力。样本少时只描述本批结果。",
        "终局判分取仿真器的稳定达标结果。finish 仅表示主动结束，未执行 finish 也可以达标。首次达标后仍可能失败。",
        "变灯、熄灯、禁区移位与脱抓需先核对触发记录。没有触发的回合无法检验事后应变。决策预算组无需触发事件。",
        "相同后端、模型和种子内配对。预算耗尽按终局判分，比较两种模式时同题决策上限应相同。异常、重复和缺失回合不进均值。— 表示缺失或不适用。",
        "",
    ]
    present = {r["family"] for r in report["episodes"]}
    lines += table(
        "家族 基础 挑战 变化 挑战触发事件",
        [(k, *v, TRIGGERS.get(k)) for k, v in FAMILIES.items() if k in present],
    )
    if report["ignored"]:
        lines += [f"本批另有 {report['ignored']} 个非差分任务回合，未计入。", ""]
    if not report["episodes"]:
        lines += ["尚无差分任务的评测记录。", ""]
    for key, rows in grouped(report["episodes"], "model", "backend"):

        def select(name, selected=key):
            return [
                x for x in report[name] if all(x[k] == v for k, v in selected.items())
            ]

        lines += [
            f"## {cell(key['model'])} · {cell(key['backend'])}",
            "",
            "### 基础通过后能否保持成功",
            "",
        ]
        lines += table(
            "家族 模式 有效对 排除对 保持 退化 反向 双败 保持/基础通过 平均差值",
            [
                (
                    r["family"],
                    arm(r),
                    r["pairs"],
                    r["unpaired"],
                    *r["counts"].values(),
                    f"{r['counts']['保持']}/{r['base_passed']}"
                    if r["base_passed"]
                    else None,
                    signed(r["mean_delta"]),
                )
                for r in select("summary")
            ],
        )
        lines += ["### 同种子配对", "", "基础与挑战两列表示终局是否成功。", ""]
        lines += table(
            "家族 种子 模式 基础 挑战 分类 差值 决策上限(基础→挑战) 调用变化 动作变化 控制步变化 扰动触发 触发步 排除原因",
            [
                (
                    r["family"],
                    r["seed"],
                    arm(r),
                    r["base_success"],
                    r["challenge_success"],
                    r["classification"],
                    signed(r["delta"]),
                    f"{cell(r['base_budget'])} → {cell(r['challenge_budget'])}",
                    signed(r["delta_calls"]),
                    signed(r["delta_actions"]),
                    signed(r["delta_steps"]),
                    r["triggered"],
                    r["trigger_step"],
                    r["excluded"],
                )
                for r in select("pairs")
            ],
        )
        if select("contrasts"):
            lines += ["### 两种模式的差分", ""]
            lines += table(
                "家族 种子 Agent2Act差值 OpenSkyDive差值 原始差分 两边基础均成功 排除原因",
                [
                    (
                        r["family"],
                        r["seed"],
                        signed(r["agent2act_delta"]),
                        signed(r["openskydive_delta"]),
                        signed(r["difference_in_differences"]),
                        r["both_base_success"],
                        r["excluded"],
                    )
                    for r in select("contrasts")
                ],
            )
            lines += table(
                "家族 四回合齐全种子数 平均原始差分 基础均通过且适用扰动均触发 仅该子集平均差分",
                [
                    (
                        r["family"],
                        r["complete"],
                        signed(r["mean_difference"]),
                        r["both_passed"],
                        signed(r["mean_when_both_passed"]),
                    )
                    for r in select("mode_summary")
                ],
            )
        if select("twins"):
            lines += [
                "### 相反指令能否同时做对",
                "",
                "相邻偶数、奇数种子共享布局，初始灯色相反。只有两题都成功才算通过本组。",
                "",
            ]
            lines += table(
                "模式 任务 种子组合 前者通过 后者通过 同时通过",
                [
                    (
                        arm(x),
                        x["task"],
                        str(x["seed"]) + " / " + str(x["seed"] + 1),
                        x["a"],
                        x["b"],
                        x["both"],
                    )
                    for x in select("twins")
                ],
            )
        lines += [
            "### 过程与终局",
            "",
            "首次成功仅表示任务曾达标，终局可能已失败。标注「观测」的步数来自动作边界日志，可能晚于实际首次达标。里程碑和违规项按任务记录列出。",
            "",
        ]
        lines += table(
            "任务 种子 模式 首次成功步 终局成功 主动finish 预算耗尽 里程碑 违规 过程指标 备注",
            [
                (
                    r["task"],
                    r["seed"],
                    arm(r),
                    first_step(r),
                    r["success"],
                    r["finished"],
                    r["budget_exhausted"],
                    details(r["milestones"]),
                    "、".join(map(str, r["violations"])) or None,
                    details(
                        {k: v for k, v in r["metrics"].items() if k not in FIRST_KEYS}
                    ),
                    r["excluded"],
                )
                for r in rows
            ],
        )
    return "\n".join(lines)


def recall_twins(rows):
    for key, group in grouped(rows, "backend", "model", "task", "mode"):
        if TASKS.get(key["task"]) not in {"Recall", "Flash"}:
            continue
        for seed in sorted({x["seed"] // 2 * 2 for x in group}):
            scores = []
            for n in (seed, seed + 1):
                matches = [r for r in group if r["seed"] == n]
                scores.append(
                    matches[0]["success"]
                    if len(matches) == 1 and not matches[0]["excluded"]
                    else None
                )
            a, b = scores
            yield {
                **key,
                "seed": seed,
                "a": a,
                "b": b,
                "both": (a and b) if None not in [a, b] else None,
            }


def build(folder: Path):
    folder = Path(folder)
    paths = (
        [folder / "summary.json"]
        if (folder / "summary.json").is_file()
        else [
            folder / mode / "summary.json"
            for mode in ("agent2act", "openskydive")
            if (folder / mode / "summary.json").is_file()
        ]
    )
    if not paths:
        raise FileNotFoundError(f"没有找到评测汇总文件 {folder}")
    rows = []
    ignored = 0
    for path in paths:
        for row in json.loads(path.read_text(encoding="utf-8-sig")):
            if row["task"] in TASKS:
                rows.append(read_episode(path.parent, row))
            else:
                ignored += 1
    pairs = list(pair_trials(rows))
    contrasts = list(compare_modes(pairs))
    report = {
        "episodes": rows,
        "pairs": pairs,
        "contrasts": contrasts,
        "summary": list(summarize(pairs)),
        "mode_summary": list(summarize_modes(contrasts)),
        "twins": list(recall_twins(rows)),
        "ignored": ignored,
    }
    text = markdown(report)
    (folder / "contrast.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf8",
    )
    (folder / "contrast.md").write_text(text, encoding="utf8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    build(folder)
    print(folder / "contrast.md")
