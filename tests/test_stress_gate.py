"""Offline positive and frozen-route controls for the two gate variants."""

import json
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from cueshift.core.challenges import KEEP_OUT, closest
from cueshift.core.engine import Control
from cueshift.stress.stress_gate import LIMITS, MARGIN, OFFSET, RAIL, TASKS, solve


def run_one(task, seed, wrong):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder)
        c = Control(task, seed, path)
        try:
            assert not c.success()
            solve(c, wrong=wrong)
            report = c.judge.report(c)
            marks = report["events"]
            metrics = report["metrics"]
            violation = wrong and task == "ShiftGate"
            assert c.finished and c.k <= LIMITS[task]
            assert c.success() == (not violation)
            assert marks["lift"] < marks["gate_seen"]
            assert ("gate_shift" in marks) == (task == "ShiftGate")
            if task == "ShiftGate":
                assert marks["gate_shift"] == marks["lift"]
            assert report["milestones"]["on_target"]
            assert report["violations"] == (["red_zone"] if violation else [])
            if not violation:
                assert marks["gate_seen"] < marks["through_gap"] < marks["on_target"]
                assert metrics["min_gate_margin_mm"] >= MARGIN * 1000
            else:
                assert metrics["min_gate_margin_mm"] < MARGIN * 1000
            rows = [
                json.loads(line)
                for line in (path / "events.jsonl")
                .read_text(encoding="utf8")
                .splitlines()
            ]
            issued = [row["issued"] for row in rows if "issued" in row]
            observations = [row for row in rows if "observation" in row]
            assert len(issued) == c.k
            current = next(r for r in observations if r["step"] == marks["gate_seen"])
            images = []
            for row in (observations[0], current):
                with Image.open(path / row["frames"]["agentview"]) as frame:
                    rgb = np.asarray(frame.convert("RGB"))
                red = (rgb[:, :, 0] > 200) & (rgb[:, :, 1] < 50)
                assert red.sum() > 500, "gate not visible"
                images.append(rgb)
            print(
                task,
                seed,
                "frozen" if wrong else "updated",
                c.k,
                c.n,
                metrics["min_gate_margin_mm"],
                report["violations"],
                flush=True,
            )
            return issued, images, np.array(c.trace)
        finally:
            c.e.close()


def test_gate():
    assert TASKS["StaticGate"] == TASKS["ShiftGate"]
    assert LIMITS["ShiftGate"] == LIMITS["StaticGate"]
    assert RAIL - OFFSET < KEEP_OUT + MARGIN < RAIL + OFFSET
    # Both endpoints are safe, yet the segment sweeps through the disk center.
    assert closest(np.array([0, -0.2]), np.array([0, 0.2]), np.zeros(2)) == 0
    lifted = {}
    for seed in (42, 43):
        base, a, trace = run_one("StaticGate", seed, False)
        frozen, _, static_trace = run_one("StaticGate", seed, True)
        rerouted, b, _ = run_one("ShiftGate", seed, False)
        replay, _, shifted_trace = run_one("ShiftGate", seed, True)
        assert base == frozen == replay
        assert rerouted != base
        # The visual gate has no influence on physics, even on a rule violation.
        np.testing.assert_array_equal(trace, static_trace)
        np.testing.assert_array_equal(trace[:, :-1], shifted_trace[:, :-1])
        np.testing.assert_array_equal(a[0], b[0])
        assert np.count_nonzero(a[1] != b[1]) > 1000
        lifted[seed] = (a[1], b[1])
    for i in (0, 1):
        np.testing.assert_array_equal(lifted[42][i], lifted[43][1 - i])


if __name__ == "__main__":
    test_gate()
