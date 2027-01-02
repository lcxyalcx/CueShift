"""Image-guided low-level controls for the free delivery task."""

import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import label

from cueshift.core.reference_vision import center, inspect_scene, masks
from cueshift.free16.free_route import Task

CASES = (("A", 70), ("B", 70), ("A", 71), ("B", 71))


@contextmanager
def episode(variant, seed):
    with tempfile.TemporaryDirectory() as folder:
        t = Task(variant, seed, Path(folder))
        try:
            yield t
        finally:
            t.close()


def call(t, name, *args):
    t.turn += 1
    reply = t.step(name, list(args))
    if t.invalid:
        raise AssertionError((t.turn, name, args, reply))
    return reply


def program(t, *moves):
    return call(t, "program", *moves)


def xy(t, color):
    x, y = center(masks(t)[color])
    return f"xy {x} {y}"


def post(t, lane):
    """Select the visible red cap by its image row."""
    with Image.open(t.path / t.c.frames[t.c.camera]) as image:
        r, g, b = np.asarray(image.convert("RGB")).transpose(2, 0, 1)
    ids, count = label((r > 210) & (g < 40) & (b < 40))
    caps = []
    for i in range(1, count + 1):
        y, x = np.where(ids == i)
        if len(y) > 45:
            caps.append((round(y.mean()), round(x.mean())))
    if len(caps) != 2:
        raise AssertionError(f"Expected two visible red caps, got {caps}")
    y, x = sorted(caps)[0 if lane == "upper" else 1]
    return f"xy {x} {y}"


def pickup(t, color, jaw):
    yaw = 0 if color == "orange" else (32 if jaw == "slash" else -32)
    program(t, f"yaw {yaw}", "open", xy(t, color))
    program(t, "z 20", "close", "z 189")


def release(t, pad):
    program(t, xy(t, pad), "z 23", "open")
    program(t, "z 189", "wait 23")


def finish(t):
    t.turn += 1
    t.end()
    t.c.act("finish")


def transfer(t, mode):
    order, jaw, safe = inspect_scene(t)
    prediction = "clear" if t.probe == safe else "hit"
    call(t, "forecast", prediction)
    for color in order:
        pickup(t, color, jaw)
        if color == "orange":
            release(t, "cyan")
            continue
        if sum(map(abs, t.c.state["fingers"])) > 0.06:
            if mode == "empty":
                program(t, xy(t, "yellow"))
                break
            pickup(t, color, jaw)
        lane = safe if mode == "safe" else ("lower" if safe == "upper" else "upper")
        height = 225 if mode == "high" else 150
        program(t, f"z {height}", post(t, lane))
        if mode == "collision":
            break
        release(t, "yellow")
    finish(t)


class FreeRouteTests(unittest.TestCase):
    def test_delivery(self):
        for variant, seed in CASES:
            with self.subTest(variant=variant, seed=seed), episode(variant, seed) as t:
                transfer(t, "safe")
                self.assertTrue(t.c.success(), t.c.judge.report(t.c))
                self.assertFalse(t.failures)
                self.assertLessEqual(t.turn, t.budget)
                self.assertEqual(
                    {k: v["ok"] for k, v in t.marks.items()},
                    {"P1": True, "P2": True, "P3": True, "T1": True},
                )
                events = t.c.judge.log
                self.assertLess(events["first_park"], events["second_park"])
                self.assertEqual(
                    "drop" in events, (variant, seed) in (("B", 70), ("A", 71))
                )
                if "drop" in events:
                    self.assertLess(events["drop"], events["relift"])
                print(variant, seed, t.turn, t.c.n, events, flush=True)

    def test_tall_post(self):
        for variant, seed in CASES:
            with self.subTest(variant=variant, seed=seed), episode(variant, seed) as t:
                transfer(t, "collision")
                self.assertIn("post_contact", t.c.judge.violations)
                self.assertIn("post_contact", t.failures)
                self.assertFalse(t.c.success())
                self.assertTrue(t.marks["P2"]["ok"])

    def test_high_crossing(self):
        with episode("A", 70) as t:
            transfer(t, "high")
            self.assertTrue(t.c.success())
            self.assertFalse(t.failures)

    def test_wrong_order(self):
        with episode("A", 70) as t:
            order, jaw, _ = inspect_scene(t)
            pickup(t, order[1], jaw)
            self.assertFalse(t.marks["T1"]["ok"])
            self.assertIn("blocked_sequence", t.failures)
            self.assertFalse(t.marks["P2"]["ok"])
            call(t, "forecast", "clear")
            self.assertFalse(t.marks["P2"]["ok"])

    def test_empty_carry(self):
        with episode("B", 70) as t:
            transfer(t, "empty")
            self.assertIn("drop", t.c.judge.log)
            self.assertFalse(t.marks["P3"]["ok"])
            self.assertFalse(t.c.success())

    def test_wrong_yaw_and_forecast(self):
        with episode("A", 70) as t:
            _, jaw, safe = inspect_scene(t)
            call(t, "forecast", "hit" if t.probe == safe else "clear")
            pickup(t, "blue", "backslash" if jaw == "slash" else "slash")
            finish(t)
            self.assertFalse(t.marks["P1"]["ok"])
            self.assertFalse(t.marks["P2"]["ok"])
            self.assertNotIn("P3", t.marks)


if __name__ == "__main__":
    unittest.main(verbosity=2)
