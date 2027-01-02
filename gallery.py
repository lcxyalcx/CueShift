"""Offline demonstration of the task controls and adversarial replay checks."""

import argparse
import json
import os
from pathlib import Path

from cueshift.core.challenges import PAIRS
from cueshift.paths import ROOT as REPO_ROOT


def clips(folder, prefix):
    scenes = {}
    for row in json.loads((folder / "summary.json").read_text(encoding="utf8")):
        name = f"{row['task']}-{row['seed']}"
        events = (
            (folder / name / "events.jsonl").read_text(encoding="utf8").splitlines()
        )
        frames = []
        action = "reset"
        for event in map(json.loads, events):
            if "issued" in event:
                action = event["issued"][0]
            if "frames" in event:
                stem = prefix + name + "/"
                frames.append(
                    [
                        stem + event["frames"]["agentview"],
                        stem + event["frames"]["robot0_eye_in_hand"],
                        action,
                        event["step"],
                        event["success"],
                    ]
                )
        scenes[name] = {"frames": frames, "ok": row["success"], "diag": row["diag"]}
    return scenes


def gallery(folder, recall=None):
    pos = clips(folder, "")
    neg = clips(folder / "frozen", "frozen/")
    seeds = sorted({int(name.split("-")[1]) for name in neg})
    cases = []
    for seed in seeds:
        for left, right in PAIRS:
            if left == "RecallLit":
                continue
            a = pos[f"{left}-{seed}"]
            b = neg[f"{right}-{seed}"]
            c = pos[f"{right}-{seed}"]
            cases.append(
                {"seed": str(seed), "group": len(cases) % 4, "trials": [a, b, c]}
            )
    if recall is None and (folder / "twins.json").exists():
        recall = folder
    if recall:
        block = clips(recall, Path(os.path.relpath(recall, folder)).as_posix() + "/")
        for item in json.loads((recall / "twins.json").read_text(encoding="utf8")):
            a, b = item["seeds"]
            cases.append(
                {
                    "seed": f"{a} / {b}",
                    "group": 4,
                    "trials": [
                        block[f"RecallLit-{a}"],
                        block[f"RecallDark-{a}"],
                        block[f"RecallDark-{b}"],
                    ],
                }
            )
    data = json.dumps(cases, ensure_ascii=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    page = (REPO_ROOT / "cueshift/reports/contrast.html").read_text(encoding="utf8")
    (folder / "lab.html").write_text(page.replace("__TRIALS__", data), encoding="utf8")
    print(folder / "lab.html")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--recall", type=Path)
    args = p.parse_args()
    gallery(args.folder, args.recall)
