"""Build a portable, offline side-by-side viewer for matching vision trials."""

import base64
import hashlib
import json
from pathlib import Path


def frames(directory, images):
    timeline = []
    current = None
    pending = None

    def image(name):
        content = (directory / name).read_bytes()
        key = hashlib.sha256(content).hexdigest()
        if key not in images:
            images[key] = base64.b64encode(content).decode()
        return key

    for line in (directory / "events.jsonl").read_text(encoding="utf8").splitlines():
        event = json.loads(line)
        if "frames" in event:
            current = {
                "step": event["step"],
                "reward": event["reward"],
                "after": image(event["frames"]["agentview"]),
            }
            if pending is not None:
                pending.update(current)
                pending = None
        if "request_text" in event:
            name = event["image"]
            request = image(name)
            if request != event["image_sha256"]:
                raise ValueError("Image changed")
        if "output" in event:
            pending = {
                **current,
                "before": request,
                "wrist": "eye_in_hand" in name,
                "seconds": event.get("elapsed_s"),
                "act": event["output"],
            }
            timeline.append(pending)
        if "issued" in event:
            pending["feedback"] = event["feedback"]
        if "invalid" in event or "brain_review" in event:
            if "invalid" in event:
                pending["error"] = event["invalid"]["error"]
            else:
                pending["review"] = event["brain_review"]
            pending = None
    return timeline


def build_view(roots, folder):
    data = json.loads((folder / "comparison.json").read_text(encoding="utf8"))
    images = {}
    cases = []
    for pair in data["pairs"]:
        if not pair["opensky_minus_direct"]:
            continue
        a, b = (
            data["runs"][pair["indices"][mode][0]]
            for mode in ("agent2act", "openskydive")
        )
        for row in [a, b]:
            path = roots[row["batch_index"]] / f"{row['task']}-{row['seed']}"
            row["frames"] = frames(path, images)
        if a["frames"] and b["frames"]:
            cases.append({"a": a, "b": b})
    if not cases:
        (folder / "comparison.html").write_text(
            '<!doctype html><meta charset="utf-8"><p>没有可回放的完整配对。'
            '<a href="comparison.md">查看配对检查结果</a></p>',
            encoding="utf8",
        )
        return
    template = Path(__file__).with_name("modes.html").read_text(encoding="utf8")
    payload = json.dumps(
        {"cases": cases, "images": images}, ensure_ascii=False, separators=(",", ":")
    ).replace("<", r"\u003c")
    (folder / "comparison.html").write_text(
        template.replace("__TRIALS__", payload), encoding="utf8"
    )
    print(folder / "comparison.html", len(cases), "pairs")
