"""Eight offline RGB controls for the 96-pixel viewport. Run python -B -m tests.test_hard_far."""

import io
import re
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from scipy.ndimage import binary_fill_holes, label

from cueshift.hard16.hard_far import PIXELS, far_class
from tests.test_hard_feedback import pixel
from tests.test_hard_goal import issue
from tests.test_hard_route import transfer
from tests.test_hard_sense import drive

EXPECTED = {
    "goal": {"G1", "G2", "T3", "T4"},
    "sense": {"S1", "S2", "S3", "S4"},
    "route": {"P1", "P2", "P3", "T1"},
    "feedback": {"F1", "F2", "F3", "T2"},
}


def crop(task):
    """Read only the displayed pixels from the far-camera task."""
    with Image.open(io.BytesIO(task.picture())) as frame:
        assert frame.size == (320, 320) and frame.getpixel((0, 0)) == (27, 39, 53)
        return frame.crop((112, 112, 208, 208))


class ExpandedView:
    """Let existing 320px image pilots operate on the magnified 96px crop."""

    def __init__(self, group, task):
        self.group = group
        self.task = task

    def __getattr__(self, name):
        return getattr(self.task, name)

    @property
    def turn(self):
        return self.task.turn

    @turn.setter
    def turn(self, value):
        self.task.turn = value

    def picture(self):
        buf = io.BytesIO()
        crop(self.task).resize((320, 320), Image.Resampling.NEAREST).save(buf, "PNG")
        return buf.getvalue()

    def step(self, name, args):
        # Preserve original history and non-pixel arguments (axis, lane, side).
        args = list(args)
        offset = PIXELS[self.group].get(name)
        if offset is not None:
            for i in (offset, offset + 1):
                assert 0 <= args[i] < 320
                args[i] = 112 + int((args[i] + 0.5) * 96 // 320)
        return self.task.step(name, args)


def spots(task):
    """At 96px the blue rim is thin. Fill it before classifying each spot."""
    r, g, b = np.asarray(crop(task), dtype=int).transpose(2, 0, 1)
    cubes, count = label(binary_fill_holes((b - r > 40) & (b - g > 25)))
    found = {}
    for i in range(1, count + 1):
        cube = cubes == i
        if cube.sum() < 20:
            continue
        for color, mask in (
            ("white", (r > 205) & (g > 205) & (b > 210)),
            ("yellow", (r > 170) & (g > 145) & (b < 105)),
        ):
            y, x = np.where(cube & mask)
            if len(x) >= 3:
                found[color] = [
                    112 + round(float(x.mean())),
                    112 + round(float(y.mean())),
                ]
    return found


def goal(task):
    # These clicks already use display coordinates; do not rescale them again.
    text = task.prompt()
    ticket = re.search(r"Dispatch ticket: (RELEASE|RESERVE) (mine|guest)", text)
    assert ticket
    mine = (ticket[1] == "RELEASE") == (ticket[2] == "mine")
    take, protect = ("mine", "guest") if mine else ("guest", "mine")
    issue(task, "plan", take, 1, protect)
    if "My cube has the" not in text:
        text = issue(task, "ask", "owner_mark")
    owner = re.search(r"My cube has the (white|yellow)", text)
    assert owner
    points = spots(task)
    if len(points) != 2:
        issue(task, "wrist")
        points = spots(task)
    assert set(points) == {"white", "yellow"}, points
    issue(task, "identify", *points[owner[1]])
    guest = "white" if owner[1] == "yellow" else "yellow"
    issue(task, "collect", *points[owner[1] if mine else guest])


def feedback(task):
    def held():
        return sum(map(abs, task.c.state["fingers"])) < 0.06

    issue(task, "take", *pixel(task, "blue"))
    issue(task, "recover", *pixel(task, "blue"))
    carrying = held()
    issue(task, "check", "held" if carrying else "lost")
    if not carrying:
        issue(task, "recover", *pixel(task, "blue"))
    x, y = pixel(task, "yellow")
    issue(task, "deliver", "left" if x < 160 else "right", x, y)
    if held():
        issue(task, "unlatch")


def play(group, task):
    if group == "goal":
        goal(task)
    elif group == "sense":
        drive(ExpandedView(group, task), "done", {})
    elif group == "route":
        transfer(ExpandedView(group, task))  # Includes the finish decision.
        return
    elif group == "feedback":
        feedback(ExpandedView(group, task))
    else:
        raise AssertionError(group)
    task.turn += 1
    task.end()
    task.c.act("finish")


class FarControls(unittest.TestCase):
    def test_far(self):
        for group, keys in EXPECTED.items():
            for variant in ("A", "B"):
                with (
                    self.subTest(group=group, variant=variant, seed=53),
                    TemporaryDirectory() as tmp,
                    closing(far_class(group)(variant, 53, Path(tmp))) as task,
                ):
                    play(group, task)
                    scores = {k: mark["ok"] for k, mark in task.marks.items()}
                    print(
                        group,
                        variant,
                        53,
                        scores,
                        "physical",
                        task.c.success(),
                        "turns",
                        task.turn,
                        "failures",
                        task.failures,
                        flush=True,
                    )
                    self.assertLessEqual(task.turn, task.budget)
                    self.assertTrue(task.c.finished)
                    self.assertEqual(scores, dict.fromkeys(keys, True), task.marks)
                    self.assertFalse(task.failures)
                    self.assertTrue(task.c.success(), task.c.judge.violations)


if __name__ == "__main__":
    unittest.main(verbosity=2)
