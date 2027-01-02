import argparse
import json
import time
import traceback
from pathlib import Path

import numpy as np

from cueshift.core.baseline import solve
from cueshift.core.challenges import PROBES
from cueshift.core.engine import CLASSIC, TASKS, Control
from cueshift.stress.stress_suite import TASKS as STRESS


def main():
    p = argparse.ArgumentParser()
    group = p.add_mutually_exclusive_group()
    group.add_argument("--tasks", nargs="+", choices=TASKS)
    group.add_argument(
        "--contrast", action="store_true", help="all five diagnostic pairs"
    )
    group.add_argument("--stress", action="store_true", help="four stress pairs")
    p.add_argument("--seeds", nargs="+", type=int, default=[1])
    p.add_argument(
        "--planner",
        choices=["reference", "direct", "brain", "codex-cli", "openskydive"],
        default="reference",
    )
    p.add_argument(
        "--out",
        type=Path,
        help="new directory for this batch (default: runs/<timestamp>-<mode>)",
    )
    a = p.parse_args()
    if a.out is not None and a.out.exists():
        p.error(
            "Output directory already exists. Choose a new path to preserve previous trials."
        )
    if any(not 0 <= s < 2**32 for s in a.seeds):
        p.error("Seeds must be unsigned 32-bit integers")
    if a.stress:
        a.tasks = list(STRESS)
    a.tasks = a.tasks or list(PROBES if a.contrast else CLASSIC)
    if len(set(a.tasks)) != len(a.tasks) or len(set(a.seeds)) != len(a.seeds):
        p.error("Duplicate tasks or seeds")
    root = a.out or Path("runs") / (time.strftime("%Y%m%d-%H%M%S") + "-" + a.planner)
    rows = batch(root, a.tasks, a.seeds, a.planner)
    return int(any(not r["success"] or r["reason"] for r in rows))


def batch(root, tasks, seeds, planner, predict=None, backend=None):
    from cueshift.agents.codex_vision import infer

    if predict is None:
        predict = infer
    print(root.resolve(), flush=True)
    rows = []
    for seed in seeds:
        for task in tasks:
            path = root / f"{task}-{seed}"
            path.mkdir(parents=True)
            c = Control(task, seed, path)
            reason = ""
            try:
                if planner == "reference":
                    solve(c)
                elif planner == "openskydive":
                    from cueshift.agents.sky_robot import plan_sky

                    plan_sky(c, predict)
                elif planner in {"codex-cli", "agent2act"}:
                    from cueshift.agents.codex_vision import plan_cli

                    plan_cli(c, predict)
                else:
                    from cueshift.agents.planners import plan

                    plan(c, planner)
            except Exception as ex:  # noqa: BLE001 - preserve failures and continue the batch
                reason = str(ex)
                traceback.print_exc()
            finally:
                ok = c.success()
                parts = getattr(
                    c.e, "objects_in_bins", getattr(c.e, "objects_on_pegs", [])
                )
                row = {
                    "task": task,
                    "seed": seed,
                    "planner": planner,
                    "steps": c.n,
                    "actions": c.k,
                    "reward": float(c.r),
                    "success": ok,
                    "finished": c.finished,
                    "parts": list(map(int, parts)),
                    "reason": reason or ("" if ok else "goal not satisfied"),
                }
                if backend or planner in {"codex-cli", "openskydive"}:
                    row["backend"] = backend or "codex-cli"
                if c.judge:
                    row["diag"] = c.judge.report(c)
                    events = (
                        (path / "events.jsonl").read_text(encoding="utf8").splitlines()
                    )
                    models = {
                        entry["model"]
                        for line in events
                        if (entry := json.loads(line)).get("model")
                    }
                    row["model"] = next(iter(models)) if len(models) == 1 else None
                c.e.close()
                np.savetxt(
                    path / "controls.csv",
                    c.trace,
                    delimiter=",",
                    header="action,dx,dy,dz,rx,ry,rz,grip,x,y,z,reward",
                    comments="",
                )
                rows.append(row)
                print(row, flush=True)
                (root / "summary.json").write_text(json.dumps(rows, indent=2))
    from cueshift.reports.replay import build

    build(root)
    if any(task in PROBES or task in STRESS for task in tasks):
        from cueshift.reports.contrast_report import build as contrasts

        contrasts(root)
    return rows


if __name__ == "__main__":
    raise SystemExit(main())
