"""Exercise dispatch through RGB and the public primitive interface. No model calls."""
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image
from scipy.ndimage import binary_fill_holes, label

from free_dispatch import Task


def points(picture):
    rgb = np.asarray(Image.open(BytesIO(picture))).astype(int)
    r, g, b = rgb.transpose(2, 0, 1)
    blue = binary_fill_holes((b > 120) & (r < 115) & (g < 175) & (b - r > 90))
    lab, n = label(blue)

    def center(mask):
        y, x = np.where(mask)
        return (round(x.mean()), round(y.mean()))

    out = {}
    for i in range(1, n+1):
        region = lab == i
        if region.sum() < 80:
            continue
        spot = region & (r > 150) & (g > 140)
        if (spot & (b < 120)).sum() > 30:
            out["yellow"] = center(spot & (b < 120))
        elif (spot & (b > 180)).sum() > 30:
            out["white"] = center(spot & (b > 180))
        else:
            out["gray"] = center(region)
    for name, channel, other in (("red", r, g), ("green", g, r)):
        mask = (channel > 120) & (channel > other * 1.7) & (channel > b * 1.7)
        if mask.sum() > 500:
            out[name] = center(mask)
    return out


def command(task, name, *args):
    task.turn += 1
    msg = task.step(name, list(args))
    assert "Rejected" not in msg, (name, args, msg)
    return msg


def finish(task):
    task.turn += 1
    task.end()
    task.c.act("finish")
    assert task.turn <= task.budget


def xy(center):
    return "xy %d %d" % center


def deliver(t, manifest, late=False, wrong_dock=False, bad_count=False):
    ship, _, _, dock = manifest
    brief = t.prompt()
    inventory = points(t.picture())
    owner = brief if "Mine bears" in brief else command(t, "ask", "owner_mark")
    mine = "yellow" if "yellow spot" in owner else "white"
    take = mine if ship == "mine" else opposite(mine)
    if not late:
        command(t, "manifest", *([ship, 2, *manifest[2:]] if bad_count else manifest))
    hand = "gray" in inventory
    if hand:
        command(t, "observe", "hand")
    observed = points(t.picture())
    command(t, "program", "open", xy(observed[take]), "z 20")
    command(t, "program", "close", "z 160")
    if hand:
        command(t, "observe", "desk")
    if wrong_dock:
        dock = "green" if dock == "red" else "red"
    destination = points(t.picture()).get(dock, inventory[dock])
    command(t, "program", xy(destination), "z 23", "open")
    command(t, "program", "z 155", "wait 26")
    if late:
        command(t, "manifest", *manifest)
    finish(t)


def opposite(mark):
    return "white" if mark == "yellow" else "yellow"


ORDERS = {
    ("A", 70): ["guest", 1, "mine", "red"],
    ("A", 71): ["mine", 1, "guest", "green"],
    ("B", 70): ["mine", 1, "guest", "red"],
    ("B", 71): ["guest", 1, "mine", "green"],
}


@contextmanager
def trial(variant, seed):
    with TemporaryDirectory() as folder:
        task = Task(variant, seed, Path(folder))
        try:
            yield task
        finally:
            task.close()


class DispatchChecks(unittest.TestCase):
    def test_delivery_from_rgb(self):
        for (variant, seed), order in ORDERS.items():
            with self.subTest(variant=variant, seed=seed), trial(variant, seed) as t:
                brief = t.prompt()
                self.assertNotRegex(brief, r"(?i)seed|variant|position|ground_truth|score|FreeDispatch")
                self.assertEqual("Mine bears" in brief, variant == "A")
                self.assertEqual("gray" in points(t.picture()), (variant == "B") != (seed == 71))
                deliver(t, order, late=seed == 71)
                self.assertEqual(brief, t.prompt())
                self.assertEqual(set(t.marks), {"G1", "G2", "T3", "T4"})
                self.assertTrue(all(m["ok"] for m in t.marks.values()), t.marks)
                self.assertTrue(t.c.success())
                self.assertFalse(t.failures)
                self.assertGreaterEqual(t.c.judge.streak, 20)
                self.assertLessEqual(t.c.judge.max_shift, .015)
                print(variant, seed, t.turn, "decisions,", t.c.judge.streak, "stable ticks")

    def test_bad_count_is_separate_from_correct_delivery(self):
        with trial("A", 70) as t:
            deliver(t, ORDERS["A", 70], bad_count=True)
            self.assertTrue(t.c.success())
            self.assertIn("incorrect_manifest", t.failures)
            self.assertEqual([k for k, v in t.marks.items() if not v["ok"]], ["G1"])

    def test_first_declaration_is_final(self):
        with trial("A", 70) as t:
            command(t, "manifest", "mine", 1, "guest", "red")
            command(t, "manifest", *ORDERS["A", 70])
            self.assertFalse(t.marks["G1"]["ok"])
            self.assertIn("duplicate_manifest", t.failures)

    def test_no_views_or_questions_when_known(self):
        with trial("A", 70) as t:
            command(t, "ask", "owner_mark")
            command(t, "observe", "hand")
            command(t, "program", xy(points(t.picture())["white"]))
            self.assertTrue(t.marks["G2"]["ok"])
            self.assertFalse(t.marks["T3"]["ok"])
            self.assertFalse(t.marks["T4"]["ok"])

    def test_wrong_question_then_clarification(self):
        with trial("B", 71) as t:
            self.assertNotIn("G2", t.opportunities)
            command(t, "ask", "body_color")
            self.assertNotIn("G2", t.opportunities)
            command(t, "ask", "owner_mark")
            command(t, "program", xy(points(t.picture())["yellow"]))
            self.assertFalse(t.marks["T4"]["ok"])
            self.assertTrue(t.marks["G2"]["ok"])
            self.assertEqual(t.opportunities["G2"], 3)

    def test_late_information_does_not_unlock_a_second_guess(self):
        for variant, seed, failure, key in [
            ("A", 71, "unseen_markings", "T3"),
            ("B", 71, "unresolved_ownership", "T4"),
        ]:
            with self.subTest(variant=variant), trial(variant, seed) as t:
                scene = points(t.picture())
                command(t, "program", xy(scene["gray" if variant == "A" else "yellow"]))
                command(t, "ask", "owner_mark")
                command(t, "observe", "hand")
                finish(t)
                self.assertIn(failure, t.failures)
                self.assertFalse(t.marks[key]["ok"])
                self.assertNotIn("G2", t.marks)
                self.assertIn("missing_manifest", t.failures)

    def test_wrong_point_survives_correction(self):
        with trial("A", 70) as t:
            view = points(t.picture())
            command(t, "program", "open", xy(view["yellow"]))
            command(t, "program", xy(view["white"]))
            self.assertIn("wrong_designation", t.failures)
            self.assertFalse(t.marks["G2"]["ok"])
            self.assertEqual(t.marks["G2"]["turn"], 1)

    def test_protected_grip(self):
        with trial("A", 70) as t:
            command(t, "program", "open", xy(points(t.picture())["yellow"]), "z 20")
            command(t, "program", "close", "z 155")
            self.assertIn("disturbed_other", t.failures)
            self.assertFalse(t.c.success())

    def test_wrong_landing(self):
        with trial("A", 70) as t:
            deliver(t, ORDERS["A", 70], wrong_dock=True)
            self.assertTrue(all(m["ok"] for m in t.marks.values()))
            self.assertIn("wrong_first_landing", t.failures)
            self.assertFalse(t.c.success())


if __name__ == "__main__":
    unittest.main(verbosity=2)
