"""Synthetic Free16 exports for testing cross-model and cross-mode alignment."""

import csv
import io
import unittest
from contextlib import redirect_stderr
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from free_counts import ATOMS, FAMILIES, HEADER, MODES, aggregate, load_episodes


class CountTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "episodes.csv"
        self.rows = [
            dict(
                family=f,
                condition=c,
                seed=70,
                mode=m,
                physics=1,
                strict=0,
                **{atom: 1 if owner == f else "" for atom, owner in ATOMS.items()},
            )
            for f, c, m in product(FAMILIES, "AB", MODES)
        ]

    def load(self, scene_checks=None):
        with self.path.open("w", encoding="utf-8-sig", newline="") as dst:
            writer = csv.DictWriter(dst, fieldnames=list(self.rows[0]))
            writer.writeheader()
            writer.writerows(self.rows)
        return load_episodes(self.path, scene_checks)

    def test_cohorts(self):
        a = self.load()
        self.rows[0].update(G1="", G2=0)
        self.rows.pop()  # feedback B missing for one model and one mode only
        b = self.load()
        diagnostics = io.StringIO()
        with redirect_stderr(diagnostics):
            rows = aggregate({"a": a, "b": b}, ["sense-A-70"])
        self.assertIn("1 untriggered", diagnostics.getvalue())
        self.assertEqual(len(rows), 6)
        first, second, *matched = [dict(zip(HEADER, row, strict=True)) for row in rows]
        self.assertEqual((first["physical"], first["strict"], first["G1"]), (15, 0, 4))
        self.assertEqual((second["dispatch_n"], second["G1"], second["G2"]), (4, 3, 3))
        self.assertEqual((second["sense_n"], second["feedback_n"]), (4, 3))
        self.assertEqual([r["G1"] for r in matched], [2, 1, 2, 2])
        for row in matched:
            self.assertEqual((row["sense_n"], row["feedback_n"]), (1, 1))
            self.assertEqual((row["physical"], row["strict"]), ("", ""))
        with self.assertRaisesRegex(ValueError, "not a common pair"):
            aggregate({"a": a, "b": b}, ["feedback-B-70"])

    def test_scene_checks(self):
        for row in self.rows:
            row.update(first_rgb="original", budget=10, hits=4, opportunities=4)
        reference = {}
        self.load(reference)
        for field in ("first_rgb", "budget", "hits", "opportunities"):
            with self.subTest(field=field):
                updated = self.rows[0]
                self.rows[0] = updated | {field: "3"}
                with self.assertRaisesRegex(ValueError, field):
                    self.load(reference)
                self.rows[0] = updated

    def test_invalid_trials(self):
        valid = self.rows[0]
        for change in (
            {"P1": 0},
            {"G1": 2},
            {"physics": 0, "strict": 1},
            {"seed": -1},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.rows[0] = valid | change
                self.load()
        self.rows[0] = valid
        self.rows.append(self.rows[0])
        with self.assertRaisesRegex(ValueError, "duplicate trial"):
            self.load()


if __name__ == "__main__":
    unittest.main()
