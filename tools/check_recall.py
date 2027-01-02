"""Verify opposite-signal twin scenes and replay the other twin's delivery offline."""

import argparse
import json
from pathlib import Path

import numpy as np

from cueshift.core.engine import Control
from tools.frozen_probe import read_events


def observations(path):
    es = read_events(path)
    return [e for e in es if "observation" in e], [
        e["issued"] for e in es if "issued" in e
    ]


def compare(folder, seed):
    a, b = (folder / f"RecallDark-{s}" for s in (seed, seed + 1))
    x, acts = observations(a)
    y, twin = observations(b)
    assert x[-1]["success"] and y[-1]["success"]
    assert x[0]["objects"] == y[0]["objects"]
    assert (a / x[0]["frames"]["agentview"]).read_bytes() != (
        b / y[0]["frames"]["agentview"]
    ).read_bytes()
    start = next(i for i, e in enumerate(x) if "blackout" in e["diag"]["events"])
    end = next(
        i
        for i, (left, right) in enumerate(zip(acts, twin, strict=True))
        if left != right
    )
    assert end > start and "relift" in x[end]["diag"]["events"]
    for i in range(start, end + 1):
        assert x[i]["observation"] == y[i]["observation"]
        for cam in x[i]["frames"]:
            left, right = a / x[i]["frames"][cam], b / y[i]["frames"][cam]
            assert left.read_bytes() == right.read_bytes()
            with (
                np.load(left.with_suffix(".npz")) as l,
                np.load(right.with_suffix(".npz")) as r,
            ):
                for k in ("depth_m", "unproject"):
                    np.testing.assert_array_equal(l[k], r[k])
    crossed = []
    for plan, s in [(acts, seed + 1), (twin, seed)]:
        tmp = folder / "crossed" / f"RecallDark-{s}"
        tmp.mkdir(parents=True, exist_ok=False)
        c = Control("RecallDark", s, tmp)
        try:
            for action in plan:
                c.act(*action)
            assert c.finished and not c.success()
            assert c.judge.violations == ["wrong_first_landing"]
            crossed.append(c.judge.report(c))
        finally:
            c.e.close()
    return {
        "seeds": [seed, seed + 1],
        "first_blackout_frame": start,
        "last_identical_frame": end,
        "matching_observations": end - start + 1,
        "different_first_commands": [acts[end], twin[end]],
        "crossed": crossed,
    }


def build(folder):
    rows = json.loads((folder / "summary.json").read_text(encoding="utf8"))
    seeds = {
        r["seed"]
        for r in rows
        if r["task"] == "RecallDark" and r["planner"] == "reference"
    }
    assert seeds and all(s ^ 1 in seeds for s in seeds), (
        "Use even + following odd recall seeds"
    )
    results = [compare(folder, s) for s in sorted(seeds) if s % 2 == 0]
    (folder / "twins.json").write_text(json.dumps(results, indent=2), encoding="utf8")
    for item in results:
        print(
            item["seeds"],
            item["matching_observations"],
            "matching frame pairs. Both opposite deliveries failed.",
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    build(p.parse_args().folder)
