"""Replay a fixed base action sequence on the paired challenge. No model calls."""

import argparse
import json
from pathlib import Path

import numpy as np

from cueshift.core.challenges import LIMITS, PAIRS
from cueshift.core.engine import Control
from cueshift.reports.replay import build


def read_events(folder):
    return [
        json.loads(line)
        for line in (folder / "events.jsonl").read_text(encoding="utf8").splitlines()
    ]


def verify(root, seeds):
    out = root / "frozen"
    out.mkdir(exist_ok=False)
    rows = []
    for seed in seeds:
        for base, hard in PAIRS:
            if base == "RecallLit":
                # Recall uses opposite-cue twins, checked separately by check_recall.py.
                continue
            source = root / f"{base}-{seed}"
            res = read_events(source)
            if not res[-1].get("success"):
                raise ValueError(f"No valid reference {source}")
            actions = [r["issued"] for r in res if "issued" in r]
            assert len(actions) <= LIMITS[base] and actions[-1] == ["finish"]
            path = out / f"{hard}-{seed}"
            path.mkdir()
            c = Control(hard, seed, path)
            try:
                # Match physical initialization, including cube orientation through the seed.
                init = read_events(path)[0]
                assert (
                    init["objects"] == res[0]["objects"]
                    and init["observation"] == res[0]["observation"]
                )
                for act in actions:
                    c.act(*act)
                diag = c.judge.report(c)
                checks = {
                    "MarkWrist": "blind_grasp" in diag["violations"]
                    and diag["metrics"]["first_grasp_correct"],
                    "CueSwitch": "wrong_first_landing" in diag["violations"]
                    and "light_changed" in diag["events"],
                    "GripSlip": "drop" in diag["events"]
                    and "regrasp" not in diag["events"],
                    "SwapGate": "red_zone" in diag["violations"]
                    and diag["milestones"].get("orange_home"),
                }
                diagnostic = bool(not c.success() and c.finished and checks[hard])
                row = {
                    "task": hard,
                    "seed": seed,
                    "planner": "frozen",
                    "success": c.success(),
                    "finished": c.finished,
                    "steps": c.n,
                    "actions": c.k,
                    "reward": c.r,
                    "parts": [],
                    "diag": diag,
                    "detected": diagnostic,
                    "reason": "" if c.success() else "requirements unmet",
                }
                print(hard, seed, diagnostic, diag["violations"], flush=True)
                np.savetxt(
                    path / "controls.csv",
                    c.trace,
                    delimiter=",",
                    header="action,dx,dy,dz,rx,ry,rz,grip,x,y,z,reward",
                    comments="",
                )
                rows.append(row)
                (out / "summary.json").write_text(
                    json.dumps(rows, indent=2), encoding="utf8"
                )
            finally:
                c.e.close()
    build(out)
    if not all(r["detected"] for r in rows):
        raise AssertionError("See frozen/summary.json for unexpected outcomes")
    print(f"PASS {len(rows)} fixed-plan tests")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--seeds", type=int, nargs="+")
    args = p.parse_args()
    records = json.loads((args.root / "summary.json").read_text(encoding="utf8"))
    if not all(r["planner"] == "reference" for r in records):
        p.error("Only use a reference batch")
    verify(args.root, args.seeds or sorted({r["seed"] for r in records}))
