"""Offline regression tests for the Free16 comparison and its published tables."""

import csv
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

from free_summary import DEFAULT, HEADER, ROOT, display, read_counts, scores, tables


class SummaryTests(unittest.TestCase):
    def test_scores(self):
        groups = read_counts(DEFAULT)
        totals = {
            "DeepSeek": ["40.56", "39.58", "39.03"],
            "GPT": ["95.90", "95.56", "98.33"],
            "Claude": ["84.03", "83.89", "88.33"],
        }
        for model, expected in totals.items():
            actual = [
                display(scores(groups[mode][model])[-1])
                for mode in ("all", "agent2act", "openskydive")
            ]
            self.assertEqual(actual, expected)
        # T1 has 6 opportunities, T2-T4 have 8. Weight items, not trials.
        ds = scores(groups["all"]["DeepSeek"])
        self.assertEqual(ds[3], Fraction(40, 3))
        # Half-up display, then sum using original fractions, not printed values.
        gpt = scores(groups["all"]["GPT"])
        self.assertEqual(display(gpt[1]), "18.13")
        self.assertEqual(display(gpt[-1]), "95.90")

    def test_published_tables(self):
        groups = read_counts(DEFAULT)
        report = (ROOT / "docs/FREE16-RESULTS.zh-CN.md").read_text(encoding="utf-8")
        for block in tables(groups):
            self.assertEqual(report.count(block), 1)
        for name in ("README.md", "README.zh-CN.md"):
            readme = (ROOT / name).read_text(encoding="utf-8")
            for model, label in {
                "DeepSeek": "DeepSeek V4.1 Flash Local",
                "GPT": "GPT-6.3 Astra",
                "Claude": "Claude Opus 5.5",
            }.items():
                row = groups["all"][model]
                total = display(scores(row)[-1])
                self.assertIn(label, report)
                self.assertIn(
                    f"| {label} | {total} | {row['physical']}/30 | {row['strict']}/30 |",
                    readme,
                )

    def test_bad_counts(self):
        with DEFAULT.open(encoding="utf-8") as src:
            rows = list(csv.DictReader(src))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "counts.csv"
            for reason, changes in {
                "inconsistent denominators": {"sense_n": 9},
                "invalid count": {"G1": -1},
                "exceeds": {"P1": 7},
                "strict <=": {"strict": 2},
                "inconsistent matched": {"G1": 0},
                "duplicate": {"model": "GPT"},
                "both matched rows": {"model": "other"},
            }.items():
                with self.subTest(reason=reason):
                    with path.open("w", encoding="utf-8", newline="") as dst:
                        writer = csv.DictWriter(dst, fieldnames=HEADER)
                        writer.writeheader()
                        writer.writerow(rows[0] | changes)
                        writer.writerows(rows[1:])
                    with self.assertRaisesRegex(ValueError, reason):
                        read_counts(path)


if __name__ == "__main__":
    unittest.main()
