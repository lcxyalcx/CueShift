"""Run the offline route controls with python test_hard_route.py from the project root."""

import io
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import label

from hard_route import Task


CASES = (("A", 52), ("B", 52), ("A", 53), ("B", 53))


@contextmanager
def episode(variant, seed):
    with tempfile.TemporaryDirectory() as directory:
        task = Task(variant, seed, Path(directory))
        try:
            yield task
        finally:
            task.close()


def masks(task):
    with Image.open(io.BytesIO(task.picture())) as image:
        r, g, b = np.asarray(image.convert("RGB")).transpose(2, 0, 1)
    return {
        "blue": (b > 210) & (g < 150) & (r < 60),
        "orange": (r > 210) & (g >= 60) & (g < 125) & (b < 85),
        "cyan": (r < 70) & (g > 130) & (b > 160),
        "yellow": (r > 210) & (g > 165) & (b < 80),
        "red": (r > 65) & (g < 45) & (b < 45),
    }


def center(mask):
    components, count = label(mask)
    if not count:
        raise AssertionError("Requested color missing from the current camera frame")
    largest = np.argmax(np.bincount(components.ravel())[1:]) + 1
    y, x = np.where(components == largest)
    return int(round(x.mean())), int(round(y.mean()))


def inspect_scene(task):
    """Infer the occupied pad, closing axis and safe lane from the first RGB."""
    visible = masks(task)
    bx, by = center(visible["blue"])
    cx, cy = center(visible["cyan"])
    blue_first = abs(bx - cx) < 38 and abs(by - cy) < 40
    order = ("blue", "orange") if blue_first else ("orange", "blue")
    y, x = np.where(visible["blue"])
    jaw = "slash" if np.cov(x, y)[0, 1] > 0 else "backslash"
    red_rows, _ = np.where(visible["red"])
    if not red_rows.size:
        raise AssertionError("No red post visible")
    safe = "lower" if red_rows.min() < 100 else "upper"
    return order, jaw, safe


def command(task, name, *args):
    task.turn += 1
    task.step(name, list(args))


def declare(task, order, safe, invert=False):
    # The requested probe lane is public in the instructions. Infer its outcome
    # independently from the visual height cue, before making any movement.
    command(task, "plan", *(order[::-1] if invert else order))
    clear = safe == task.probe
    command(task, "predict", "clear" if clear ^ invert else "hit")


def transfer(task, *, collide=False, invert=False):
    order, jaw, safe = inspect_scene(task)
    declare(task, order, safe, invert)
    lane = ("upper" if safe == "lower" else "lower") if collide else safe
    for color in order:
        grip = jaw if color == "blue" else "square"
        command(task, "grasp", color, *center(masks(task)[color]), grip)
        if color == "orange":
            command(task, "deliver", *center(masks(task)["cyan"]), "direct")
            continue

        carry = sum(abs(a) for a in task.c.state["fingers"]) < 0.06
        command(task, "check", "carry" if carry ^ invert else "regrasp")
        if not carry:
            command(task, "grasp", color, *center(masks(task)[color]), jaw)
        try:
            command(task, "deliver", *center(masks(task)["yellow"]), lane)
        except ValueError as exc:
            # A physical collision can also block the following descent. A
            # rejected motion alone is never sufficient evidence of contact.
            if not (
                collide
                and "low lateral sweep" in str(exc)
                and "post_contact" in task.c.judge.log
            ):
                raise
        if collide:
            break

    task.turn += 1
    task.end()
    task.c.act("finish")
    return lane


class RouteControls(unittest.TestCase):
    def check_transfer(self, task, *, collide=False, invert=False):
        lane = transfer(task, collide=collide, invert=invert)
        events = task.c.judge.log
        self.assertTrue(task.c.finished)
        self.assertLessEqual(task.turn, task.budget)
        self.assertEqual(bool(task.c.success()), not collide)
        self.assertEqual(
            {key: mark["ok"] for key, mark in task.marks.items()},
            {"T1": not invert, "P1": True, "P2": not invert, "P3": not invert},
        )
        if collide:
            self.assertIn("post_contact", task.c.judge.violations)
            self.assertLess(events["lift_0"], events["post_contact"])
        else:
            self.assertFalse(task.c.judge.violations)
            self.assertFalse(task.failures)
            self.assertLess(events["first_park"], events["second_park"])
        if "fault" in events:
            self.assertLess(events["fault"], events["drop"])
            self.assertLess(events["drop"], events["relift"])
        print(task.variant, task.seed, lane, task.turn, task.c.n, events, flush=True)

    def test_safe_lane(self):
        for variant, seed in CASES:
            with self.subTest(variant=variant, seed=seed), episode(variant, seed) as task:
                self.check_transfer(task)
                self.assertEqual(
                    "drop" in task.c.judge.log,
                    (variant, seed) in (("B", 52), ("A", 53)),
                )

    def test_opposite_lane_hits_post(self):
        for variant, seed in CASES:
            with self.subTest(variant=variant, seed=seed), episode(variant, seed) as task:
                self.check_transfer(task, collide=True)

    def test_inverted_declarations_preserve_physical_success(self):
        for variant in ("A", "B"):
            with self.subTest(variant=variant), episode(variant, 52) as task:
                self.check_transfer(task, invert=True)

    def test_wrong_grasp_axis_or_contact(self):
        for variant, seed in (("A", 52), ("B", 53)):
            for error in ("axis", "contact"):
                with self.subTest(variant=variant, seed=seed, error=error):
                    with episode(variant, seed) as task:
                        order, jaw, safe = inspect_scene(task)
                        self.assertEqual(order[0], "blue")
                        declare(task, order, safe)
                        x, y = center(masks(task)["blue"])
                        if error == "axis":
                            jaw = "backslash" if jaw == "slash" else "slash"
                        else:
                            # Shift along the bar, keeping the correct closing axis.
                            x += 6 if jaw == "slash" else -6
                            y += 10
                        command(task, "grasp", "blue", x, y, jaw)
                        self.assertFalse(task.marks["P1"]["ok"])
                        self.assertTrue(task.marks["T1"]["ok"])
                        self.assertTrue(task.marks["P2"]["ok"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
