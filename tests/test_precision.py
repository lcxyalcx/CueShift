"""Regression tests for the common radius, hidden measurements and sampling plan."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from cueshift.precision16 import precision_runner as runner
from cueshift.precision16.precision_judge import miss_mm
from cueshift.precision16.precision_sweep import FAMILIES, MODES, select_radius, sweep


class MockTask:
    def __init__(self):
        self.setup()

    def setup(self):
        self.c = SimpleNamespace(success=lambda: self.gross)
        self.gross = True

    def prompt(self):
        return "Move parcel."


class TestPrecision(unittest.TestCase):
    def test_mechanical_conditions_and_inclusive_edge(self):
        for group in runner.GROUPS:
            instance = runner.precise_task(MockTask, group, 4)()
            self.assertNotIn("error_mm", instance.prompt())
            self.assertTrue(
                instance.prompt().endswith(
                    "within 4 mm horizontally of its pad center at rest."
                )
            )
            with patch.object(runner, "miss_mm", return_value=4.0) as error:
                self.assertTrue(instance.c.success())
                error.return_value = 4.000001
                self.assertFalse(instance.c.success())
                error.return_value = 0
                instance.gross = False
                self.assertFalse(instance.c.success())
                self.assertEqual(error.call_count, 2)

    def test_maximum_and_current_pad(self):
        judge = SimpleNamespace(pos=lambda: ["one", "two"], target=1)
        env = SimpleNamespace(
            pads=["r", "g"],
            dest=["yellow", "cyan"],
            light=1,
            order=SimpleNamespace(dock=0),
        )
        task = SimpleNamespace(c=SimpleNamespace(judge=judge, e=env))
        with patch("cueshift.precision16.precision_judge.separation", side_effect=[0.002, 0.006]) as dist:
            self.assertEqual(miss_mm(task, "route"), 6.0)
            self.assertEqual(
                [i.args for i in dist.call_args_list],
                [("one", "yellow"), ("two", "cyan")],
            )
        for family, pair in [
            ("feedback", ("one", "r")),
            ("dispatch", ("two", "r")),
            ("sense", ("one", "g")),
        ]:
            with patch("cueshift.precision16.precision_judge.separation", return_value=0.002) as dist:
                self.assertEqual(miss_mm(task, family), 2.0)
                dist.assert_called_once_with(*pair)

    def test_calibration(self):
        rows = [
            dict(
                mode=m,
                family=f,
                condition=v,
                seed=seed,
                gross=True,
                error_mm=2 if v == "A" else 5,
            )
            for f in FAMILIES
            for m in MODES
            for v in "AB"
            for seed in (70, 71)
        ]
        curve = sweep(rows, [70, 71])
        self.assertEqual(select_radius(curve)["radius_mm"], 2)
        self.assertEqual(curve[-1]["pooled"], 32)
        with self.assertRaises(AssertionError):
            sweep(rows[:-1], [70, 71])
        with self.assertRaises(AssertionError):
            sweep(rows, [72, 73])


if __name__ == "__main__":
    unittest.main()
