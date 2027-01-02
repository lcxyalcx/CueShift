"""Prove the cue memory boundary with scripted responses and no network calls."""

import json
import tempfile
from pathlib import Path

from cueshift.agents.codex_vision import plan_cli, protocol
from cueshift.core.engine import Control
from cueshift.core.packet_checks import guard


def collect(root, task, seed, planner):
    path = root / f"{task}-{seed}-{planner.__name__}"
    path.mkdir()
    c = Control(task, seed, path)
    sent = []

    def predict(text, png):
        i = text.index('{"turn":')
        guard(text[:i])
        packet = json.loads(text[i:])
        assert len(sent) == packet["turn"]
        sent.append((text, png))
        if len(sent) == 1:
            # Synthetic note chosen by the test harness to distinguish two
            # observations. No evaluator data is passed into either planner.
            return {
                "name": "wait",
                "args": [0.5],
                "evidence": "note A" if seed == 42 else "note B",
            }, {}
        return {"name": "finish", "args": [], "evidence": "done"}, {}

    try:
        planner(c, predict=predict)
        assert c.finished and not c.success()
    finally:
        c.e.close()
    return sent[:2]


def test_history_boundary():
    from cueshift.agents.sky_robot import plan_sky

    with tempfile.TemporaryDirectory() as d:
        for planner in (plan_cli, plan_sky):
            for task in ("CueFlash", "CueLit"):
                left, right = [collect(Path(d), task, s, planner) for s in (42, 43)]
                assert left[0][0] == right[0][0]
                assert left[0][1] != right[0][1]
                assert (left[1][1] == right[1][1]) == (task == "CueFlash")
                if planner == plan_cli:
                    assert left[1][0] == right[1][0]
                    assert "note A" not in left[1][0]
                else:
                    assert "note A" in left[1][0] and "note B" in right[1][0]
                    assert left[1][0].replace("note A", "note B") == right[1][0]
    print("PASS cue memory channel")


def test_deadline():
    from cueshift.agents.sky_robot import plan_sky

    with tempfile.TemporaryDirectory() as d:
        for planner in (plan_cli, plan_sky):
            for task in ("BudgetWide", "BudgetTight"):
                limit, _ = protocol(task)
                folder = Path(d) / (task + planner.__name__)
                folder.mkdir()
                c = Control(task, 42, folder)
                replies = []

                def predict(text, png, replies=replies):
                    replies.append(True)
                    return {
                        "name": "query_depth",
                        "args": [10, 10],
                        "evidence": "surface",
                    }, {}

                try:
                    try:
                        planner(c, predict=predict)
                    except (RuntimeError, TimeoutError) as exc:
                        assert str(exc) == f"{limit} decisions exhausted"
                    else:
                        raise AssertionError("planner skipped deadline")
                    assert len(replies) == c.k == limit and c.n == 0
                    assert not c.finished and not c.success()
                finally:
                    c.e.close()
    print("PASS both planners enforce both deadlines")


if __name__ == "__main__":
    test_history_boundary()
    test_deadline()
