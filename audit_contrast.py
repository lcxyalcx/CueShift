"""Offline paired replay. Verify the recorded robot-only model packets against fresh frames."""

import argparse
import json
import tempfile
from hashlib import sha256
from pathlib import Path

import numpy as np

from cueshift.agents.codex_vision import plan_cli
from cueshift.core.engine import Control
from cueshift.core.packet_checks import ROBOT, guard


def records(path):
    return list(
        map(json.loads, (path / "events.jsonl").read_text(encoding="utf8").splitlines())
    )


def replay(path, row):
    from cueshift.agents.sky_robot import plan_sky

    if not __debug__:
        raise RuntimeError("Audit requires Python assertions to be enabled")
    orig = records(path)
    requests = [e for e in orig if "request_text" in e]
    answers = [e for e in orig if "output" in e]
    assert len(requests) == len(answers) > 0
    counter = 0

    def predict(text, png):
        nonlocal counter
        request, answer = requests[counter], answers[counter]
        assert text == request["request_text"]
        assert sha256(png).hexdigest() == request["image_sha256"]
        assert png == (path / request["image"]).read_bytes()
        index = text.index('{"turn":')
        guard(text[:index])
        packet = json.loads(text[index:])
        assert (
            set(packet) == {"turn", "robot", "history"}
            and set(packet["robot"]) == ROBOT
        )
        assert packet["turn"] == counter == len(packet["history"])
        for h in packet["history"]:
            assert set(h) <= {"name", "args", "feedback", "evidence", "review"}
            feedback = h.get("feedback", {})
            assert set(feedback) <= {
                "depth_m",
                "world_xyz",
                "steps",
                "position_error_m",
                "angle_error_rad",
                "error",
            }
            if "world_xyz" in feedback:
                assert h["name"] == "query_depth"
        counter += 1
        return answer["output"], answer.get("usage")

    predict.requested = requests[0]["model_requested"]
    predict.actual = answers[0]["model"]
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        c = Control(row["task"], row["seed"], d)
        try:
            planner = plan_sky if row["planner"] == "openskydive" else plan_cli
            try:
                planner(c, predict=predict)
            except (RuntimeError, TimeoutError) as exc:
                if str(exc) != row["reason"] or not str(exc).endswith(
                    ("decisions exhausted", "control steps")
                ):
                    raise
            assert c.success() == row["success"] and c.finished == row["finished"]
            if c.judge:
                assert c.judge.report(c) == row["diag"]
            assert c.n == row["steps"]
            assert counter == len(answers)
            if c.n:
                np.testing.assert_allclose(
                    c.trace,
                    np.loadtxt(
                        path / "controls.csv", delimiter=",", skiprows=1, ndmin=2
                    ),
                    rtol=0,
                    atol=1e-8,
                )

            def normalized(es):
                return [{k: v for k, v in e.items() if k != "elapsed_s"} for e in es]

            assert normalized(orig) == normalized(records(d))
        finally:
            c.e.close()
    return {
        "mode": row["planner"],
        "task": row["task"],
        "seed": row["seed"],
        "verified_requests": counter,
        "verified_controls": row["steps"],
        "verified_final": row["success"],
    }


def verify(folder):
    verified = []
    for group in ("agent2act", "openskydive"):
        root = folder / group
        for r in json.loads((root / "summary.json").read_text(encoding="utf8")):
            verified.append(replay(root / f"{r['task']}-{r['seed']}", r))
    assert verified
    (folder / "verified.json").write_text(
        json.dumps(verified, indent=2), encoding="utf8"
    )
    print(verified)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    verify(p.parse_args().folder)
