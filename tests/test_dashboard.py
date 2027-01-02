"""Offline checks for the embedded dashboard and private local exports."""

import csv
import json
import re
import tempfile
import unittest
from pathlib import Path

from build_dashboard import DATA, DEFAULT, PAGE, render


def dataset(html):
    tag = DATA.search(html)
    return json.loads(html[tag.end(1) : tag.start(2)])


class DashboardTests(unittest.TestCase):
    def test_public_page_is_current(self):
        html = PAGE.read_text(encoding="utf-8")
        self.assertEqual(html, render(DEFAULT), "Run python build_dashboard.py")
        self.assertNotRegex(html, r'\b(?:src|href)="https?://')
        data = dataset(html)
        self.assertTrue(data["public"])
        self.assertEqual(len(data["axes"]), 5)
        self.assertEqual(len(data["spec"]), 16)
        for code, *rest in data["spec"]:
            self.assertRegex(html, rf"(?m)^\s*{re.escape(code)}:\[")
        totals = {}
        for model in data["models"]:
            self.assertEqual(set(model["runs"]), {"all", *data["modes"]})
            for mode, row in model["runs"].items():
                self.assertEqual("strict" in row, mode == "all")
                self.assertEqual("physical" in row, mode == "all")
                self.assertEqual(len(row["scores"]), 6)
                totals[mode] = totals.get(mode, 0) + row["n"]
        self.assertEqual(totals, {"all": 90, "agent2act": 42, "openskydive": 42})

    def test_paired_ablations(self):
        from free_counts import HEADER
        from free_experiment import ATOMS, BUDGETS

        rows = []
        for variant in ("agent2act", "openskydive", "no-review"):
            for task, budget in BUDGETS.items():
                strict = int(task == ("route" if variant == "no-review" else "sense"))
                rows.append(
                    {
                        "family": task,
                        "condition": "A",
                        "seed": 70,
                        "mode": "agent2act"
                        if variant == "agent2act"
                        else "openskydive",
                        "experiment": variant,
                        "first_rgb": "secret-" + task,
                        "physics": 1,
                        "strict": strict,
                        "budget": budget,
                        "calls": 2 if variant == "openskydive" else 1,
                        "reviews": int(variant == "openskydive"),
                        **{
                            code: int(code == "G1") if task == owner else ""
                            for code, owner in ATOMS.items()
                        },
                    }
                )
        with tempfile.TemporaryDirectory() as tmp:
            local = Path(tmp) / "counts.csv"
            trials = Path(tmp) / "trials.csv"
            with local.open("w", encoding="utf-8", newline="") as dst:
                out = csv.writer(dst)
                out.writerow(HEADER)
                for mode in ("all", "agent2act", "openskydive"):
                    n = 2 if mode == "all" else 1
                    out.writerow(
                        [
                            "overall" if n == 2 else "matched",
                            mode,
                            "local",
                            n,
                            n,
                            n,
                            n,
                            8 if n == 2 else "",
                            2 if n == 2 else "",
                            n,
                            *([0] * 15),
                        ]
                    )

            def generate(records):
                with trials.open("w", encoding="utf-8", newline="") as dst:
                    writer = csv.DictWriter(dst, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(records)
                return render(local, trials)

            page = generate(rows[::-1])
            self.assertNotIn("secret-", page)
            effects = dataset(page)["effects"]
            self.assertEqual(
                effects["all"]["no-review"],
                {
                    "pairs": 4,
                    "strict": 1,
                    "gains": 1,
                    "losses": 1,
                    "calls": 4,
                    "reviews": 0,
                },
            )
            self.assertEqual(effects["route"]["no-review"]["gains"], 1)
            self.assertEqual(effects["sense"]["no-review"]["losses"], 1)
            self.assertEqual(effects["all"]["openskydive"]["calls"], 8)
            for invalid in (
                rows[:-1],
                rows + rows[:1],
                *[
                    [rows[0] | bad, *rows[1:]]
                    for bad in (
                        {"G1": 0},
                        {"strict": 1},
                        {"physics": 0},
                        {"first_rgb": "other"},
                    )
                ],
            ):
                with self.assertRaises(ValueError):
                    generate(invalid)
        with self.assertRaises(ValueError):
            render(DEFAULT, trials)

    def test_local_labels_are_data(self):
        name = "</script><script>alert('XSS')</script>"
        with tempfile.TemporaryDirectory() as tmp:
            local = Path(tmp) / "local.csv"
            with DEFAULT.open(encoding="utf-8") as src:
                rows = list(csv.reader(src))
            for row in rows[1:]:
                if row[2] == "GPT":
                    row[2] = name
            with local.open("w", encoding="utf-8", newline="") as dst:
                csv.writer(dst).writerows(rows)
            page = render(local)
            self.assertNotIn(name, page)
            data = dataset(page)
            self.assertFalse(data["public"])
            self.assertEqual(data["models"][1]["label"], name)
            self.assertEqual(data["models"][0]["label"], "DeepSeek")


if __name__ == "__main__":
    unittest.main()
