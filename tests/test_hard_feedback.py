import io
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from cueshift.hard16.hard_feedback import Task


def pixel(task, mode):
    r, g, b = np.array(Image.open(io.BytesIO(task.picture()))).transpose(2, 0, 1)
    y, x = np.where(
        ((b > 195) & (g < 145) & (r < 95))
        if mode == "blue"
        else ((r > 185) & (g > 160) & (b < 100))
    )
    return [round(x.mean().item()), round(y.mean().item())]


def run(v, s, neg, root):
    p = Path(root) / (v + str(s) + str(neg))
    t = Task(v, s, p)
    try:

        def cmd(n, a=[]):
            t.turn += 1
            t.step(n, a)

        cmd("take", pixel(t, "blue"))
        cmd("recover", pixel(t, "blue"))
        cmd("check", ["held" if v == "A" else "lost"])
        if v == "B":
            cmd("recover", pixel(t, "blue"))
        x, y = pixel(t, "yellow")
        cmd("deliver", ["left" if x < 160 else "right", x, y])
        if s % 2 and not neg:
            cmd("unlatch")
        t.turn += 1
        t.end()
        print(v, s, neg, t.marks, t.c.judge.log, t.failures, t.c.success(), flush=True)
        return (
            (
                len(t.marks) == 4
                and all(d["ok"] for d in t.marks.values())
                and t.c.success()
                and not t.failures
            )
            if not neg
            else not t.marks["F3"]["ok"] and not t.c.success()
        )
    finally:
        t.close()


if __name__ == "__main__":
    with TemporaryDirectory() as root:
        checks = [run(v, s, False, root) for v in "AB" for s in [52, 53]]
        checks.append(run("A", 53, True, root))
    print(checks)
    assert all(checks)
