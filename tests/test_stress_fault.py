"""Offline paired slip test. Reusing the one-recovery plan must fail on the second drop."""

import json
import tempfile
from pathlib import Path

import numpy as np

from cueshift.agents.codex_vision import protocol
from cueshift.core.challenges import HZ, REST
from cueshift.core.engine import VIEWS, Control
from cueshift.core.packet_checks import guard
from cueshift.stress.stress_fault import LIMITS, TASKS, solve


def run_one(task, seed, wrong=False):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder)
        c = Control(task, seed, path)
        try:
            assert not c.success()
            data = c.e.sim.data
            q0 = data.qpos.copy()
            pos = [c.judge.pos()[0].copy()]
            pulses = []
            landed = []
            original_step, original_evaluate = c.e.step, c.judge.step

            def step(action):
                before = data.xfrc_applied.copy()
                if c.e.pulse is not None:
                    assert not c.judge.grounded(0)
                    pulses.append(c.n + 1)
                result = original_step(action)
                # The force acts for exactly one control period.
                np.testing.assert_array_equal(data.xfrc_applied, before)
                return result

            def evaluate(current):
                before = (data.qpos.copy(), data.qvel.copy())
                reward = original_evaluate(current)
                # Scoring and scheduling a slip cannot change the physical pose or velocity.
                np.testing.assert_array_equal(data.qpos, before[0])
                np.testing.assert_array_equal(data.qvel, before[1])
                pos.append(c.judge.pos()[0].copy())
                if any(c.judge.log.get(k) == current.n for k in ("drop", "drop_2")):
                    assert c.judge.grounded(0)
                    assert abs(pos[-1][2] - REST) < 0.004
                    assert np.linalg.norm(pos[-1] - pos[-2]) * HZ < 0.025
                    landed.append(current.n)
                return reward

            c.e.step = step
            c.judge.step = evaluate
            solve(c, wrong=wrong)
            diag = c.judge.report(c)
            events = diag["events"]
            offsets = diag["metrics"]["slip_offsets_mm"]
            challenge = task == "DoubleSlip"
            failed = challenge and wrong
            assert c.finished and c.k <= LIMITS[task]
            assert c.success() == (not failed) and c.r == float(not failed)
            assert diag["violations"] == []
            assert len(landed) == len(pulses) == len(offsets) == (2 if challenge else 1)
            assert ("drop_2" in events) == challenge
            assert ("relift_2" in events) == (challenge and not wrong)
            assert events["fault"] == events["lift"]
            if challenge:
                assert events["fault_2"] == events["relift"]
            for i, drop in enumerate(landed):
                suffix = "_2" if i else ""
                release = events["fault" + suffix]
                assert events["drop" + suffix] == drop
                assert release < events["impulse" + suffix] == pulses[i] < drop
                assert pos[release][2] >= REST + 0.09
                assert c.trace[release][7] == -1
                change = pos[drop][:2] - pos[release][:2]
                assert 30 <= offsets[i] <= 60
                assert abs(np.linalg.norm(change) * 1000 - offsets[i]) < 0.01
                assert change[0] * c.e.mirror > 0.03
                if failed and i == 1:
                    assert "regrasp_2" not in events
                else:
                    assert drop < events["regrasp" + suffix] < events["relift" + suffix]
                    assert pos[events["relift" + suffix]][2] >= REST + 0.09
            if failed:
                assert diag["metrics"]["premature_finish"]
                assert "on_target" not in events
            else:
                assert diag["metrics"]["stable_steps"] >= HZ
                assert diag["milestones"]["on_target"]
            records = [
                json.loads(line)
                for line in (path / "events.jsonl")
                .read_text(encoding="utf8")
                .splitlines()
            ]
            commands = [e["issued"] for e in records if "issued" in e]
            assert len(commands) == c.k and commands[-1] == ["finish"]
            frames = {}
            # The two variants have the same visual evidence up to and including the first recovery grasp.
            for e in records:
                if "frames" not in e or e["step"] >= events["relift"]:
                    continue
                for view in VIEWS:
                    f = path / e["frames"][view]
                    frames[f.name] = f.read_bytes()
                    with np.load(f.with_suffix(".npz")) as m:
                        frames[f.stem + ".depth"] = m["depth_m"].tobytes()
            print(
                task,
                seed,
                "fixed" if wrong else "adaptive",
                c.success(),
                "commands",
                c.k,
                "steps",
                c.n,
                "drop shifts (mm)",
                offsets,
                "stable",
                diag["metrics"]["stable_steps"],
                flush=True,
            )
            return commands, q0, frames, c.e.mirror
        finally:
            c.e.close()


def test_fault():
    assert protocol("SingleSlip") == protocol("DoubleSlip")
    budget, prompt = protocol("SingleSlip")
    guard(prompt)
    assert not any(name in prompt for name in TASKS)
    assert budget == LIMITS["SingleSlip"] == LIMITS["DoubleSlip"] == 25
    directions = []
    for seed in (42, 43):
        base, q0, views, sign = run_one("SingleSlip", seed)
        updated, q1, paired, _ = run_one("DoubleSlip", seed)
        frozen, _, _, _ = run_one("DoubleSlip", seed, wrong=True)
        np.testing.assert_array_equal(q0, q1)
        assert views and paired == views
        assert frozen == base and updated != frozen
        directions.append(sign)
    assert directions[0] == -directions[1]


if __name__ == "__main__":
    test_fault()
