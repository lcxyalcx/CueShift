"""Aggregate local Free16 episodes.csv files on common trials, without traces."""

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

from cueshift.paths import ROOT as REPO_ROOT

RULES = json.loads((REPO_ROOT / "cueshift/free16/free_rules.json").read_bytes())
MODES = RULES["modes"]
ATOMS = {code: family for code, _, _, family in RULES["spec"]}
FAMILIES = ("dispatch", "sense", "route", "feedback")
HEADER = [
    "cohort",
    "mode",
    "model",
    *(f"{f}_n" for f in FAMILIES),
    "physical",
    "strict",
    *ATOMS,
]


def load_episodes(path, scene_checks=None):
    """Return only fields needed for counting. A blank eligible mark is untriggered."""
    if scene_checks is None:
        scene_checks = {}
    trials = {}
    required = {"family", "condition", "seed", "mode", "physics", "strict", *ATOMS}
    with Path(path).open(encoding="utf-8-sig", newline="") as src:
        reader = csv.DictReader(src, strict=True)
        fields = reader.fieldnames or []
        if not required.issubset(fields) or len(fields) != len(set(fields)):
            raise ValueError(f"{path}: missing or duplicate columns")
        for row in reader:
            where = f"{path}:{reader.line_num}"
            if None in row or None in row.values():
                raise ValueError(f"{where}: row length does not match header")
            family, cond, seed, mode = (
                row[k] for k in ("family", "condition", "seed", "mode")
            )
            if family not in FAMILIES or cond not in ("A", "B") or mode not in MODES:
                raise ValueError(f"{where}: invalid family, condition or mode")
            if not seed.isascii() or not seed.isdecimal():
                raise ValueError(f"{where}: invalid seed")
            key = (f"{family}-{cond}-{int(seed)}", mode)
            if key in trials:
                raise ValueError(f"{where}: duplicate trial {key}")
            # Native exports include these fields. A scene label alone does not
            # guarantee that models were given the same initial image and budget.
            for field in ("first_rgb", "budget"):
                if field in row:
                    value = row[field]
                    if (
                        not value
                        or scene_checks.setdefault((key[0], field), value) != value
                    ):
                        raise ValueError(f"{where}: inconsistent {field} for {key[0]}")
            if (row["physics"], row["strict"]) not in {
                ("0", "0"),
                ("1", "0"),
                ("1", "1"),
            }:
                raise ValueError(f"{where}: invalid completion flags")
            values = {
                f"{family}_n": 1,
                "physical": int(row["physics"]),
                "strict": int(row["strict"]),
            }
            observed = []
            for atom, owner in ATOMS.items():
                mark = row[atom]
                if mark not in ("", "0", "1") or (owner != family and mark):
                    raise ValueError(f"{where}: invalid {atom} mark for {family}")
                if owner == family:
                    values[atom] = int(mark == "1")
                    observed.append(mark)
            values["untriggered"] = observed.count("")
            totals = {
                "hits": observed.count("1"),
                "opportunities": len(observed) - values["untriggered"],
            }
            for field, expected in totals.items():
                if field in row and row[field] != str(expected):
                    raise ValueError(f"{where}: {field} conflicts with atom marks")
            trials[key] = values
    return trials


def aggregate(models, exclude=()):
    """Intersect across labels first, then match identical scenes across modes."""
    common = set.intersection(*(set(trials) for trials in models.values()))
    pairs = {s for s, _ in common if all((s, mode) in common for mode in MODES)}
    unknown = set(exclude) - pairs
    if unknown:
        raise ValueError(f"not a common pair: {sorted(unknown)}")
    pairs.difference_update(exclude)
    groups = [("overall", "all", common)]
    groups.extend(("matched", mode, {(s, mode) for s in pairs}) for mode in MODES)
    rows = []
    for cohort, mode, keys in groups:
        for model, trials in models.items():
            counts = Counter()
            for key in keys:
                counts.update(trials[key])
            missing = [f for f in FAMILIES if not counts[f"{f}_n"]]
            if missing:
                raise ValueError(f"{cohort}/{mode}: no common trials for {missing}")
            print(
                f"{model} {cohort}/{mode}: {len(keys)} of {len(trials)} trials, "
                f"{counts['untriggered']} untriggered checks",
                file=sys.stderr,
            )
            if cohort == "matched":
                counts["physical"] = counts["strict"] = ""
            rows.append([cohort, mode, model, *(counts[k] for k in HEADER[3:])])
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", action="append", required=True, metavar="LABEL=PATH")
    parser.add_argument(
        "--exclude-pair",
        action="append",
        default=[],
        metavar="FAMILY-A-SEED",
        help="omit this scene only in the matched comparison (repeatable)",
    )
    parser.add_argument(
        "--output", type=Path, help="create a new UTF-8 CSV (default: stdout)"
    )
    args = parser.parse_args()
    models = {}
    scene_checks = {}
    try:
        for item in args.input:
            label, _, path = item.partition("=")
            label = label.strip()
            if not path or not label or not label.isprintable() or label[0] in "+-@":
                parser.error("expected LABEL=PATH with a plain model label")
            if label in models:
                parser.error(f"duplicate label: {label}")
            models[label] = load_episodes(path, scene_checks)
        rows = [HEADER, *aggregate(models, args.exclude_pair)]
        if args.output:
            with args.output.open("x", encoding="utf-8", newline="") as dst:
                csv.writer(dst, lineterminator="\n").writerows(rows)
        else:
            csv.writer(sys.stdout, lineterminator="\n").writerows(rows)
    except (ValueError, OSError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
