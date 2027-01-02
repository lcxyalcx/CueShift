import asyncio
import json
import tempfile
from pathlib import Path

from cueshift.agents.sky_robot import episode
from cueshift.core.engine import Control


def test_live():
    with tempfile.TemporaryDirectory() as tmp:
        c = Control("Lift", 17, Path(tmp))
        seq = iter(
            [
                ("query_depth", [160, 160]),
                ("observe", ["robot0_eye_in_hand"]),
                ("wait", [0.25]),
                ("move_to", [0.1, 0, 1]),
                ("finish", []),
                ("finish", []),
            ]
        )

        def fake(prompt, png):
            assert "cube_pos" not in prompt
            name, args = next(seq)
            return {"name": name, "args": args, "evidence": "checked"}, {}

        try:
            asyncio.run(episode(c, fake))
            assert c.finished
            events = [
                json.loads(x)
                for x in (c.path / "events.jsonl").read_text().splitlines()
            ]
            assert sum("brain_review" in e for e in events) == 1
            assert sum("output" in e for e in events) == 6
            assert sum("issued" in e for e in events) == 5
            print("LiveBrain test passed")
        finally:
            c.e.close()


if __name__ == "__main__":
    test_live()
