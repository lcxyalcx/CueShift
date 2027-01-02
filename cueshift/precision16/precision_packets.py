"""Offline audit of Precision16 CLI inputs, provenance and executed primitives.

Run .venv/Scripts/python.exe -B -m cueshift.precision16.precision_packets from the project root.
This reads recorded packets only. Fresh counts refer to the local origin
records, not to any caching internal to an external model provider.
"""

import json
import math
import time
import zipfile
from collections import Counter
from itertools import product

from cueshift.free16 import free_packets as free
from cueshift.hard16.hard_packets import MODES, decode, digest, require
from cueshift.paths import source_file
from cueshift.precision16.precision_sweep import CONFIRM, ROOT, RULES

SEEDS = tuple(RULES["seeds"])
SOURCES = ("precision_runner.py", "precision_rules.json", "precision_judge.py")
if CONFIRM:
    SOURCES += ("precision_confirm.py", "precision_confirm.json")


def acceptance(radius_mm):
    require(
        type(radius_mm) in (int, float) and math.isfinite(radius_mm) and radius_mm > 0,
        "invalid precision radius",
    )
    return (
        " Final acceptance additionally requires each delivered object's center"
        f" within {radius_mm:g} mm horizontally of its pad center at rest."
    )


class Episode(free.Episode):
    def __init__(self, family, variant, seed, mode, radius_mm, hashes):
        super().__init__(family, variant, seed, mode)
        self.path = ROOT / self.key
        self.hashes = hashes
        self.radius = radius_mm
        self.suffix = acceptance(radius_mm)
        # The approved Free16 base instructions depend on seed parity.
        self.base_brief = self.brief

    def verify_input(self, row, response):
        _, brief, _ = row["prompt"].split("\n", 2)
        require(
            brief.endswith(self.suffix)
            and digest(brief[: -len(self.suffix)]) == self.base_brief,
            "unapproved base instruction or precision clause",
        )
        # Retain the original full text for the history, packet and pair hashes.
        if self.turn == 1:
            self.brief = digest(brief)
        super().verify_input(row, response)

    def check_result(self, r, total):
        require(
            type(r["radius_mm"]) in (int, float) and r["radius_mm"] == self.radius,
            "result and instruction radii differ",
        )
        files = r["files"].copy()
        for name, expected in self.hashes.items():
            require(files.pop(name, None) == expected, "precision source hash drift")
        super().check_result({**r, "files": files}, total)

        # The runner writes the origin immediately after the result.
        path = self.path / "origin.json"
        try:
            origin = decode(path.read_bytes())
        except (FileNotFoundError, json.JSONDecodeError):
            time.sleep(0.1)
            origin = decode(path.read_bytes())
        require(
            origin == {"prefix": [], "fresh": total} and type(origin["fresh"]) is int,
            "reused prefix or inconsistent fresh count",
        )
        self.count["fresh"] = total


def audit():
    sources = {name: source_file(name).read_bytes() for name in SOURCES}
    hashes = {name: digest(data) for name, data in sources.items()}
    radius = decode(
        sources["precision_confirm.json" if CONFIRM else "precision_rules.json"]
    )["radius_mm"]
    cases = list(product(free.LIMIT, "AB", SEEDS))
    episodes, pairs, pending, errors = [], [], [], []
    totals = Counter(verified_requests=0, fresh=0)
    for family, variant, seed in cases:
        pair = []
        for mode in MODES:
            ep = Episode(family, variant, seed, mode, radius, hashes)
            try:
                ep.audit()
            except (
                ValueError,
                LookupError,
                TypeError,
                OSError,
                OverflowError,
                zipfile.BadZipFile,
            ) as exc:
                errors.append(
                    {
                        "episode": ep.key,
                        "turn": ep.turn,
                        "reason": str(exc)
                        if type(exc) is ValueError
                        else type(exc).__name__,
                    }
                )
                continue
            if not ep.done:
                pending.append(ep.key)
            totals.update(ep.count)
            episodes.append(ep.report())
            pair.append(ep)
        if len(pair) == 2 and all(e.first for e in pair):
            key = f"{family}-{variant}-{seed}"
            if pair[0].first != pair[1].first:
                errors.append(
                    {
                        "episode": key,
                        "reason": "paired initial state or protocol mismatch",
                    }
                )
            else:
                pairs.append({"episode": key, "complete": all(e.done for e in pair)})
    return {
        "ok": not errors,
        "complete": not errors and not pending,
        "radius_mm": radius,
        "expected_runs": len(cases) * len(MODES),
        "complete_runs": sum(e["complete"] for e in episodes),
        "matched_pairs": len(pairs),
        "complete_pairs": sum(p["complete"] for p in pairs),
        "totals": dict(totals),
        "errors": errors,
        "pending": pending,
        "pairs": pairs,
        "episodes": episodes,
    }


if __name__ == "__main__":
    result = audit()
    (ROOT / "input_audit.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf8"
    )
    print(
        json.dumps(
            {
                k: v
                for k, v in result.items()
                if k not in {"episodes", "pairs", "pending"}
            }
        )
    )
    raise SystemExit(0 if result["ok"] else 1)
