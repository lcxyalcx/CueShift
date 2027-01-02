"""Integration test for real simulator + LiveBrain with scripted, offline actions."""

import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from cueshift.paths import ROOT as REPO_ROOT
from free_experiment import VARIANTS


class AblationSimulation(unittest.TestCase):
    def test_matched_camera_checks(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "trials"
            runner = REPO_ROOT / "free_experiment.py"
            subprocess.run([sys.executable, runner, "--out", root], check=True)
            images = set()
            for name in VARIANTS:
                mode = "agent2act" if name == "agent2act" else "openskydive"
                folder = root / name / f"sense-A-70-{mode}"
                result = json.loads(
                    (folder / "result.json").read_text(encoding="utf-8")
                )
                images.add(result["first_image"])
                self.assertEqual(result["backend"], "scripted")
                review = name not in ("agent2act", "no-review")
                self.assertEqual(result["reviews"], int(review))
                self.assertEqual(result["calls"], 3 + int(review))
                call = json.loads((folder / "call-02.json").read_text(encoding="utf-8"))
                packet = json.loads(call["prompt"].splitlines()[-1])
                self.assertEqual(packet["robot"]["camera"], "robot0_eye_in_hand")
                (first,) = packet["history"]
                self.assertEqual(first["args"], ["hand"])
                self.assertEqual(
                    "evidence" in first, name not in ("agent2act", "no-notes")
                )
                self.assertEqual("feedback" in first, name != "no-feedback")
            self.assertEqual(len(images), 1)


if __name__ == "__main__":
    unittest.main()
