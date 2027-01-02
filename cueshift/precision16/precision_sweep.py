"""Plan the common radius on the historical split. No simulator or model import."""

import json
import sys
from itertools import product
from pathlib import Path

from cueshift.paths import ROOT as REPO_ROOT

BASE = REPO_ROOT
CONFIRM = "--confirm" in sys.argv
PILOT = BASE / "runs" / "gpt-precision16"
ROOT = BASE / "runs" / "gpt-precision3" if CONFIRM else PILOT
RULES = json.loads((Path(__file__).with_name("precision_rules.json")).read_bytes())
if CONFIRM:
    RULES.update(json.loads((Path(__file__).with_name("precision_confirm.json")).read_bytes()))
MODES = RULES["modes"]
FAMILIES = RULES["families"]


def historical():
    rows = []
    for family in FAMILIES:
        path = PILOT / "calibration" / (family + ".json")
        for row in json.loads(path.read_bytes()):
            assert row["family"] == family
            rows.append(
                dict(
                    family=family,
                    mode=row["mode"],
                    seed=row["seed"],
                    condition=row["variant"],
                    gross=int(row["physical"]),
                    error_mm=row["mm"],
                )
            )
    return rows


def sweep(rows, seeds):
    assert len(rows) == 32
    assert {(r["mode"], r["family"], r["condition"], r["seed"]) for r in rows} == set(
        product(MODES, FAMILIES, "AB", seeds)
    )
    counts = []
    for mm in range(1, 31):
        hit = {
            mode: sum(
                r["mode"] == mode and r["gross"] and r["error_mm"] <= mm for r in rows
            )
            for mode in MODES
        }
        counts.append(dict(radius_mm=mm, **hit, pooled=sum(hit.values())))
    return counts


def select_radius(curve):
    return min(
        curve, key=lambda row: (abs(100 * row["pooled"] - 55 * 32), row["radius_mm"])
    )


def check_freeze():
    assert not set(RULES["seeds"]).intersection({70, 71})
    curve = sweep(historical(), [70, 71])
    # The task protocol stays fixed across new calibration samples.
    if CONFIRM:
        assert RULES["seeds"] == [74, 75] and RULES["radius_mm"] == 3
    else:
        assert RULES["seeds"] == [72, 73] and RULES["radius_mm"] == 4
    return curve


if __name__ == "__main__":
    print("Historical calibration", select_radius(check_freeze()))
