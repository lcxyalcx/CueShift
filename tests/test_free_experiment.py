"""Offline tests for controlled Free16 comparisons. No simulator import required."""

import csv
import io
import json
import subprocess
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

from cueshift.paths import ROOT as REPO_ROOT
from free_experiment import Experiment, summarize


class ExperimentTests(unittest.TestCase):
    def test_one_change_at_a_time(self):
        prior = [
            {
                "name": "ask",
                "args": ["client"],
                "evidence": "mark",
                "feedback": {"message": "yellow"},
            },
            {
                "name": "program",
                "args": ["close"],
                "evidence": "box",
                "feedback": {"message": "rejected"},
            },
            {"name": "finish", "args": [], "evidence": "done", "review": "verify"},
        ]
        packet = {"turn": 3, "robot": {"camera": "desk"}, "history": prior}
        raw = "brief\n" + json.dumps(packet)
        for variant in ("openskydive", "no-notes", "no-feedback", "no-review"):
            cfg = Experiment(variant, "scripted")
            self.assertEqual(cfg.mode, "openskydive")
            self.assertEqual(cfg.review, variant != "no-review")
            actual = json.loads(cfg.filter_request(raw).splitlines()[-1])
            expected = json.loads(json.dumps(packet))
            if variant == "no-notes":
                for item in expected["history"]:
                    del item["evidence"]
            if variant == "no-feedback":
                del expected["history"][1]["feedback"]
            self.assertEqual(actual, expected)

    def test_plan(self):
        runner = REPO_ROOT / "free_experiment.py"
        for variants, trials, limit in [
            ([], 80, 1060),
            (["--variants", "agent2act", "openskydive"], 32, 424),
        ]:
            out = subprocess.check_output(
                [sys.executable, runner, "--plan", "--full", *variants]
            )
            plan = json.loads(out)
            self.assertEqual(plan["trials"], trials)
            self.assertEqual(plan["max_decisions"], limit)

    def test_effects(self):
        scenes = [("sense", v, 70) for v in "AB"]
        variants = ["openskydive", "no-notes"]
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            folder = Path(tmp)
            for variant in variants:
                for family, cond, seed in scenes:
                    d = folder / variant / f"sense-{cond}-70-openskydive"
                    d.mkdir(parents=True)
                    base = variant == "openskydive"
                    passed = base == (cond == "A")
                    result = {
                        "backend": "scripted",
                        "model": "camera-check",
                        "reported_models": [],
                        "experiment": variant,
                        "family": family,
                        "variant": cond,
                        "seed": seed,
                        "mode": "openskydive",
                        "physical": passed,
                        "strict": passed,
                        "budget": 12,
                        "calls": 4 if base else 5,
                        "reviews": 1,
                        "first_image": cond,
                        "marks": {"S1": {"ok": base}},
                    }
                    path = d / "result.json"
                    path.write_text(json.dumps(result), encoding="utf-8")
            summarize(folder, scenes, variants)
            with (folder / "effects.csv").open(encoding="utf-8") as f:
                (effect,) = csv.DictReader(f)
            self.assertEqual(
                (effect["strict_gains"], effect["strict_losses"]), ("1", "1")
            )
            self.assertEqual(
                (effect["calls_delta"], effect["S1_delta"], effect["G1_delta"]),
                ("2", "-2", ""),
            )
            with (folder / "episodes.csv").open(encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["S2"], "")
            result["first_image"] = "unexpected"
            path.write_text(json.dumps(result), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "initial images"):
                summarize(folder, scenes, variants)
            result.update(first_image="B", model="other")
            path.write_text(json.dumps(result), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "model IDs"):
                summarize(folder, scenes, variants)


if __name__ == "__main__":
    unittest.main()
