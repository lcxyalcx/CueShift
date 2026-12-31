"""Drive Rescue from displayed RGB and gripper separation, including two negative controls."""

import io
import tempfile
from pathlib import Path
from PIL import Image
import numpy as np
from free_feedback import Task


def locate(t, color):
    r, g, b = (
        np.asarray(Image.open(io.BytesIO(t.picture()))).astype(float).transpose(2, 0, 1)
    )
    mask = (
        ((b > 195) & (g < 145) & (r < 95))
        if color == "blue"
        else ((r > 185) & (g > 160) & (b < 100))
    )
    y, x = np.where(mask)
    assert len(x) > 15
    return f"xy {round(x.mean())} {round(y.mean())}"


def control(v, seed, bad=None):
    with tempfile.TemporaryDirectory() as folder:
        t = Task(v, seed, Path(folder))
        try:

            def do(*cmd):
                t.turn += 1
                msg = t.step("program", list(cmd))
                assert "Rejected" not in msg, (cmd, msg)

            def opened():
                return sum(map(abs, t.c.state["fingers"])) > 0.07

            stale = None
            for k in range(3):
                xy = locate(t, "blue")
                if k and bad == "stale":
                    do(stale, "z 22", "close")
                    break
                stale = xy
                do(xy, "z 22", "close")
                do("z 183", "wait 14")
                if not opened():
                    break
            if bad != "stale":
                do(locate(t, "yellow"), "z 22" if bad != "high" else "z 90", "open")
                if not opened():
                    do("open")
                do("z 180", "wait 25")
            t.turn += 1
            t.end()
            t.c.act("finish")
            print(
                v,
                seed,
                bad,
                t.turn,
                t.c.success(),
                t.c.judge.log,
                t.c.judge.violations,
                {k: m["ok"] for k, m in t.marks.items()},
                flush=True,
            )
            assert t.turn <= t.budget
            if not bad:
                assert (
                    t.c.success()
                    and not t.failures
                    and len(t.marks) == 4
                    and all(r["ok"] for r in t.marks.values())
                )
            elif bad == "high":
                assert not t.c.success() and "release_too_high" in t.c.judge.violations
            else:
                assert not t.marks["F2"]["ok"] and not t.marks["F3"]["ok"]
        finally:
            t.close()


if __name__ == "__main__":
    for s in (70, 71):
        for v in "AB":
            control(v, s)
    control("A", 70, "stale")
    control("A", 70, "high")
