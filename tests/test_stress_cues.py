"""Offline checks for cue masking, matched budgets and invalid trials."""

import tempfile
from hashlib import sha256
from pathlib import Path

import numpy as np

from cueshift.agents.codex_vision import protocol
from cueshift.core.engine import Control
from cueshift.core.packet_checks import guard
from cueshift.stress.stress_cues import solve


def test_cues():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        preview = {}
        for task in ("CueFlash", "CueLit", "BudgetTight", "BudgetWide"):
            budget, prompt = protocol(task)
            guard(prompt)
            for seed in [42, 43]:
                for wrong in (False, True):
                    if wrong and task in ("BudgetWide", "CueLit"):
                        continue
                    folder = root / f"{task}-{seed}-{wrong}"
                    folder.mkdir()
                    c = Control(task, seed, folder)
                    try:
                        solve(c, wrong=wrong)
                        d = c.judge.report(c)
                        print(
                            task, seed, wrong, c.k, c.success(), d["events"], flush=True
                        )
                        assert c.success() != wrong
                        assert c.k <= budget
                        if wrong:
                            assert "wrong_first_landing" in d["violations"]
                        if not wrong:

                            def snapshot(i, folder=folder):
                                p = folder / f"{i:03}-agentview.png"
                                return sha256(p.read_bytes()).digest()

                            preview[task, seed] = (snapshot(0), snapshot(1))
                            if task.startswith("Budget"):
                                assert "light_changed" in d["events"]
                            if task == "CueFlash":
                                assert d["events"]["blackout"] == 0
                                with np.load(folder / "001-agentview.npz") as z:
                                    if seed == 42:
                                        depth = z["depth_m"].copy()
                                    else:
                                        np.testing.assert_array_equal(
                                            depth, z["depth_m"]
                                        )
                    finally:
                        c.e.close()
        for seed in (42, 43):
            assert preview["CueFlash", seed][0] == preview["CueLit", seed][0]
            assert preview["BudgetTight", seed] == preview["BudgetWide", seed]
        assert preview["CueFlash", 42][0] != preview["CueFlash", 43][0]
        assert preview["CueFlash", 42][1] == preview["CueFlash", 43][1]
        assert preview["CueLit", 42][1] != preview["CueLit", 43][1]
        assert protocol("CueFlash") == protocol("CueLit")
        assert (
            protocol("BudgetTight")[1].replace("Budget 12 ", "Budget 20 ")
            == protocol("BudgetWide")[1]
        )
        path = root / "bad"
        path.mkdir()
        c = Control("CueFlash", 42, path)
        try:
            try:
                c.act("query_depth", 90, 170)
            except ValueError:
                assert "invalid_preview" in c.judge.violations
                assert not c.success() and c.k == 0
            else:
                raise AssertionError("early query was accepted")
        finally:
            c.e.close()
        print("PASS cue masking and deadlines")


if __name__ == "__main__":
    test_cues()
