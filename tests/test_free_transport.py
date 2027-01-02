"""End-to-end camera and transport regression. The scripted replies never contact GPT."""

import json
import tempfile
from pathlib import Path

from cueshift.free16 import free_runner as runner


def check(mode):
    frames = []

    def scripted(raw, png):
        entry = json.loads(raw.splitlines()[-1])
        frames.append((entry["robot"]["camera"], runner.sha(png)))
        n = len(frames)
        name, args = (
            ("observe", ["hand"])
            if n == 1
            else (("observe", ["desk"]) if n == 2 else ("finish", []))
        )
        return dict(name=name, args=args, evidence="The image shows the table."), {}

    original = runner.cv.infer
    try:
        runner.cv.infer = scripted
        with tempfile.TemporaryDirectory() as d:
            runner.run("sense", "A", 70, mode, root=Path(d))
            result = runner.read(Path(d) / ("sense-A-70-" + mode) / "result.json")
            assert result["rejected"] == 0
            assert [x[0] for x in frames[:3]] == [
                "agentview",
                "robot0_eye_in_hand",
                "agentview",
            ]
            assert frames[0] == frames[2] and frames[0] != frames[1]
            assert runner.FIELDS["observe"] == ["camera"]
            # Replay from saved responses to catch broken paths or changed source checks.
            with tempfile.TemporaryDirectory() as replay:
                source = Path(d) / ("sense-A-70-" + mode)
                runner.run("sense", "A", 70, mode, source=source, root=Path(replay))
            assert len(frames) == result["calls"]
            print("Camera transport and replay OK", mode, flush=True)
    finally:
        runner.cv.infer = original


if __name__ == "__main__":
    import os

    os.environ.pop("CUESHIFT_PRIOR_VISUAL_TRIALS", None)
    for m in ("agent2act", "openskydive"):
        check(m)
