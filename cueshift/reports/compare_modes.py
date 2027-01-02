"""Compare completed batches offline. Pass batch directories, then --out <folder>."""

import argparse
import hashlib
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from cueshift.reports.contrast_report import decision_budget, task_info

MODES = {"agent2act": "Agent2Act 直接决策", "openskydive": "OpenSkyDive"}
TOKENS = ("input_tokens", "output_tokens", "cached_input_tokens")


def initial_hash(folder, events):
    """Hash the first model image, falling back to the initial selected camera."""
    frame = next((e for e in events if "frames" in e), {})
    request = next((e for e in events if "image" in e), {})
    selected = frame.get("observation", {}).get("camera", "agentview")
    name = request.get("image") or frame.get("frames", {}).get(selected)
    if not name or Path(name).name != name or not (folder / name).is_file():
        return None
    digest = hashlib.sha256((folder / name).read_bytes()).hexdigest()
    if request.get("image_sha256", digest) != digest:
        return None
    return digest


def read_batch(root):
    summaries = json.loads((root / "summary.json").read_text(encoding="utf-8-sig"))
    for s in summaries:
        if s["planner"] == "codex-cli":
            s["planner"] = "agent2act"
        s.setdefault("backend", "codex-cli")
        s.setdefault("parts", [])
        s.setdefault("finished", None)
        s.setdefault("reason", "")
        if s["planner"] not in MODES:
            raise ValueError(f"{root} 无法比较模式 {s['planner']}")
        folder = root / f"{s['task']}-{s['seed']}"
        with (folder / "events.jsonl").open(encoding="utf-8-sig") as stream:
            events = [json.loads(line) for line in stream if line.strip()]
        outputs = [e for e in events if "output" in e]
        models = sorted({e["model"] for e in outputs if e.get("model")})
        calls = max(
            len(outputs),
            sum("request_text" in e for e in events),
            max((e.get("model_calls", 0) for e in events), default=0),
        )
        times = [e["elapsed_s"] for e in outputs if e.get("elapsed_s") is not None]
        complete = calls > 0 and calls == len(outputs)
        usage = [e.get("usage") or {} for e in outputs]
        tokens = {
            key: sum(u[key] for u in usage)
            if complete and all(u.get(key) is not None for u in usage)
            else None
            for key in TOKENS
        }
        issued = Counter(e["issued"][0] for e in events if "issued" in e)
        first_prompt = next(
            (e["request_text"] for e in events if "request_text" in e), ""
        )
        stability_file = folder / "stability.json"
        stable = None
        if stability_file.is_file():
            proof = json.loads(stability_file.read_text(encoding="utf8"))
            if (
                proof.get("matched_controls") == s["steps"]
                and proof.get("final_success") == s["success"]
                and proof.get("final_parts", []) == s["parts"]
            ):
                if s["parts"]:
                    stable = proof.get("extra_2s_same_parts")
                elif "extra_2s_success_steps" in proof:
                    stable = proof["extra_2s_success_steps"] == (
                        40 if s["success"] else 0
                    )
        yield {
            **s,
            **task_info(s["task"], s.get("diag")),
            "batch": root.name,
            "models": models,
            "model": models[0]
            if len(models) == 1 and all(e.get("model") for e in outputs)
            else None,
            "first_image_sha256": initial_hash(folder, events),
            "decision_budget": decision_budget(s, first_prompt),
            "same_after_2s": stable,
            "upstream_commit": next(
                (e["upstream_commit"] for e in events if "upstream_commit" in e), None
            ),
            "action_counts": dict(issued),
            "issued_actions": issued.total(),
            "brain_reviews": sum("brain_review" in e for e in events),
            "rejections": sum("invalid" in e for e in events),
            "calls": calls,
            "responses": len(outputs),
            "timed_calls": len(times),
            "elapsed_s": round(sum(times), 3)
            if calls and len(times) == calls
            else None,
            "mean_s": round(statistics.mean(times), 3) if times else None,
            "median_s": round(statistics.median(times), 3) if times else None,
            "tokens": tokens,
        }


def compare(rows):
    groups = defaultdict(lambda: defaultdict(list))
    for index, r in enumerate(rows):
        groups[r["backend"], r["model"], r["task"], r["seed"]][r["planner"]].append(
            index
        )
    pairs = []
    for (backend, model, task, seed), group in groups.items():
        info = task_info(task)
        first, second = (group[mode] for mode in MODES)
        same = None
        delta = {}
        if not model:
            status = "模型名缺失或混用"
        elif not first or not second:
            status = "缺少直接决策" if not first else "缺少 OpenSkyDive"
        elif len(first) != 1 or len(second) != 1:
            status = "重复回合，未配对"
        else:
            a, b = rows[first[0]], rows[second[0]]
            if any(
                r["responses"] != r["calls"]
                or not r["calls"]
                or type(r.get("success")) is not bool
                or (r.get("reason") or "")
                not in (
                    "",
                    "goal not satisfied",
                    f"{r['decision_budget']} decisions exhausted",
                    "4000 control steps",
                )
                for r in (a, b)
            ):
                status = "请求或执行中断，未配对"
            elif not (a["first_image_sha256"] and b["first_image_sha256"]):
                status = "首帧无法核验"
            else:
                same = a["first_image_sha256"] == b["first_image_sha256"]
                status = "首帧一致" if same else "首帧不同，未配对"
                if same and (
                    a["decision_budget"] is None
                    or a["decision_budget"] != b["decision_budget"]
                ):
                    status = "首帧一致，预算不同或缺失"
                elif same:
                    for f in (
                        "calls",
                        "issued_actions",
                        "steps",
                        "reward",
                        "elapsed_s",
                        "mean_s",
                    ):
                        if a[f] is not None and b[f] is not None:
                            delta[f] = round(b[f] - a[f], 3)
        pairs.append(
            {
                "backend": backend,
                "model": model,
                "task": task,
                "family": info.get("family"),
                "variant": info.get("variant"),
                "seed": seed,
                "indices": dict(group),
                "status": status,
                "same_initial_rgb": same,
                "opensky_minus_direct": delta,
            }
        )
    return pairs


def totals(rows, pairs):
    """Use only comparable trials; never mix backends or different models."""
    groups = defaultdict(list)
    for pair in pairs:
        if pair["opensky_minus_direct"]:
            for mode in MODES:
                key = (pair["model"], pair["backend"], mode)
                groups[key].append(rows[pair["indices"][mode][0]])
    return [
        {
            "model": model,
            "backend": backend,
            "planner": mode,
            "episodes": len(group),
            "successes": sum(bool(r["success"]) for r in group),
            "finished": sum(r["finished"] for r in group)
            if all(type(r.get("finished")) is bool for r in group)
            else None,
            "calls": sum(r["calls"] for r in group),
            "issued_actions": sum(r["issued_actions"] for r in group),
            "brain_reviews": sum(r["brain_reviews"] for r in group),
            "elapsed_s": round(sum(r["elapsed_s"] for r in group), 3)
            if all(r["elapsed_s"] is not None for r in group)
            else None,
            "tokens": {
                k: sum(r["tokens"][k] for r in group)
                if all(r["tokens"][k] is not None for r in group)
                else None
                for k in TOKENS
            },
        }
        for (model, backend, mode), group in groups.items()
    ]


def safe(value):
    return (
        str(value)
        .replace("|", "｜")
        .replace("\n", " ")
        .replace("\r", " ")
        .replace("<", "&lt;")
    )


def number(value):
    return "—" if value is None else f"{value:,}"


def markdown(rows, pairs):
    matched = [p for p in pairs if p["opensky_minus_direct"]]
    lines = [
        "# 机器人闭环评测对照",
        "",
        f"共 {len(rows)} 个回合，按模型名称、任务、种子和初始画面核对后有 {len(matched)} 对。",
        "配对时还要求模型接入方式和同题决策上限一致。初始画面按 PNG 文件的 SHA-256 核对，决策预算取自首条提示或回合记录。仅凭首帧一致无法确认提示、可用工具和模型版本完全相同。",
        "成功取自仿真器的终局判分，差分任务要求稳定达标。主动执行 finish 单独计数。BudgetWide 与 BudgetTight 的决策上限分别核对。",
        "每个任务若只有一对回合，结果仅描述该场景，不能估计稳定成功率或框架增益。",
        "",
        "## 已配对回合的合计",
        "",
        "|模型和接入方式|模式|成功回合|主动结束回合|调用次数|已发动作|框架复核|累计秒|输入 token|输出 token|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for group in totals(rows, pairs):
        values = [
            group["model"] + " / " + group["backend"],
            MODES[group["planner"]],
            f"{group['successes']}/{group['episodes']}",
            number(group["finished"]),
            group["calls"],
            group["issued_actions"],
            group["brain_reviews"],
            number(group["elapsed_s"]),
            *(number(group["tokens"][k]) for k in TOKENS[:2]),
        ]
        lines.append("|" + "|".join(map(safe, values)) + "|")
    lines += [
        "",
        "## 同场景结果",
        "",
        "|模型|分组|任务|种子|配对检查|直接决策|OpenSkyDive|调用次数差|累计耗时差（秒）|",
        "|---|---|---|---:|---|---|---|---:|---:|",
    ]
    for pair in pairs:
        outcomes = []
        for mode in MODES:
            values = []
            for idx in pair["indices"][mode]:
                r = rows[idx]
                result = {True: "成功", False: "失败"}.get(r.get("success"), "—")
                if r["parts"]:
                    result += f"（{sum(r['parts'])}/{len(r['parts'])}）"
                values.append(result)
            outcomes.append("、".join(values) or "—")
        diff = pair["opensky_minus_direct"]
        changes = [f"{diff[k]:+}" if k in diff else "—" for k in ("calls", "elapsed_s")]
        lines.append(
            "|"
            + "|".join(
                map(
                    safe,
                    [
                        (pair["model"] or "未知") + " / " + pair["backend"],
                        (
                            pair["family"]
                            + " · "
                            + ("基础" if pair["variant"] == "base" else "挑战")
                        )
                        if pair.get("family")
                        else "—",
                        pair["task"],
                        pair["seed"],
                        pair["status"],
                        *outcomes,
                        *changes,
                    ],
                )
            )
            + "|"
        )
    lines.extend(
        [
            "",
            "差值按 OpenSkyDive 减直接决策计算。括号内为满足目标的子项数与总数。",
            "",
            "## 调用与执行",
            "",
            "|编号|模式|任务与种子|奖励|已发动作|控制步|回复/调用|累计秒|平均秒|中位秒|输入 token|输出 token|",
            "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for i, r in enumerate(rows, 1):
        values = [
            i,
            MODES[r["planner"]],
            f"{r['task']} · {r['seed']}",
            r["reward"],
            r["issued_actions"],
            r["steps"],
            f"{r['responses']}/{r['calls']}",
        ]
        values.extend(number(r[k]) for k in ("elapsed_s", "mean_s", "median_s"))
        values.extend(number(r["tokens"][k]) for k in TOKENS[:2])
        lines.append("|" + "|".join(map(safe, values)) + "|")
    lines.extend(
        [
            "",
            "耗时取自每次模型调用日志，包含 CLI 启动开销。平均值与中位数只计有时间记录的回复。缺失或无法核验的数据用 — 表示。调用、动作和仿真控制步分别计数。",
            "",
            "## 动作与复核",
            "",
            "|编号|测深|切换视角|移动|旋转|开爪|闭爪|等待|结束|框架复核|",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for i, r in enumerate(rows, 1):
        keys = (
            "query_depth",
            "observe",
            "move_to",
            "rotate",
            "open_gripper",
            "close_gripper",
            "wait",
            "finish",
        )
        counts = [r["action_counts"].get(key, 0) for key in keys]
        lines.append("|" + "|".join(map(str, [i, *counts, r["brain_reviews"]])) + "|")
    lines.extend(
        [
            "",
            "框架复核按日志中的 brain_review 事件计数。模型提出结束后，框架可能要求进一步检查，因此回复次数与已发动作数可能不同。",
            "",
            "## 回合索引",
            "",
            "|编号|模型|来源批次|决策上限|主动结束|拒绝动作|结束原因|额外 2 秒判分不变|",
            "|---:|---|---|---:|---|---:|---|---|",
        ]
    )
    for i, r in enumerate(rows, 1):
        reason = r.get("reason") or {True: "已满足目标", False: "未满足目标"}.get(
            r.get("success"), "—"
        )
        if reason == "goal not satisfied":
            reason = "未满足目标"
        values = [
            i,
            r["model"] or "未知",
            r["batch"],
            number(r["decision_budget"]),
            {True: "是", False: "否"}.get(r["finished"], "—"),
            r["rejections"],
            reason,
            {True: "是", False: "否", None: "—"}[r["same_after_2s"]],
        ]
        lines.append("|" + "|".join(map(safe, values)) + "|")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    write_comparison(args.runs, args.out)


def write_comparison(roots, folder):
    rows = [
        dict(r, batch_index=i) for i, root in enumerate(roots) for r in read_batch(root)
    ]
    if not rows:
        raise ValueError("没有已完成的回合")
    pairs = compare(rows)
    report = markdown(rows, pairs)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "comparison.json").write_text(
        json.dumps(
            {"runs": rows, "pairs": pairs, "totals": totals(rows, pairs)},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (folder / "comparison.md").write_text(report, encoding="utf-8")
    print(folder / "comparison.md")
    from cueshift.reports.review_modes import build_view

    build_view(roots, folder)


if __name__ == "__main__":
    main()
