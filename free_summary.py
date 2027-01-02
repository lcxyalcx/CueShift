"""Recompute Free16 comparison tables from counts. No simulator or model required."""

import argparse
import csv
from decimal import ROUND_HALF_UP, Decimal
from fractions import Fraction
from pathlib import Path

from free_counts import FAMILIES, HEADER, RULES

ROOT = Path(__file__).resolve().parent
DEFAULT = ROOT / "docs" / "free16-counts.csv"
SPEC = RULES["spec"]
AXES = list(dict.fromkeys(axis for _, axis, _, _ in SPEC))
ATOMS = {code: f"{family}_n" for code, _, _, family in SPEC}
SIZES = [f"{family}_n" for family in FAMILIES]
MODES = {"agent2act": "Agent2Act", "openskydive": "OpenSkyDive"}


def read_counts(path):
    """Validate denominators and check that matched counts can fit in overall."""
    groups = {"all": {}, **{mode: {} for mode in MODES}}
    sizes = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if reader.fieldnames != HEADER:
            raise ValueError(f"expected columns: {','.join(HEADER)}")
        for row in reader:
            line = f"line {reader.line_num}"
            if None in row or None in row.values():
                raise ValueError(f"{line}: wrong column count")
            mode, model = row["mode"], row["model"]
            cohort = "overall" if mode == "all" else "matched"
            if mode not in groups or row["cohort"] != cohort:
                raise ValueError(f"{line}: invalid cohort or mode")
            if not model.strip() or not model.isprintable() or model in groups[mode]:
                raise ValueError(f"{line}: blank or duplicate model in {mode}")
            counts = {}
            for key in HEADER[3:]:
                if cohort == "matched" and key in ("physical", "strict"):
                    if row[key]:
                        raise ValueError(f"{line}: {key} is for overall only")
                    continue
                if not row[key].isdecimal():
                    raise ValueError(f"{line}: invalid count for {key}")
                counts[key] = int(row[key])
            ns = [counts[k] for k in SIZES]
            if min(ns) == 0 or sizes.setdefault(cohort, ns) != ns:
                raise ValueError(f"{line}: missing task or inconsistent denominators")
            if mode == "all" and not counts["strict"] <= counts["physical"] <= sum(ns):
                raise ValueError(f"{line}: expected strict <= physical <= trials")
            for code, size in ATOMS.items():
                if counts[code] > counts[size]:
                    raise ValueError(f"{line}: {code} exceeds {size}")
            groups[mode][model] = counts

    overall = groups["all"]
    if not overall or any(groups[m].keys() != overall.keys() for m in MODES):
        raise ValueError("each model needs one overall and both matched rows")
    for model, row in overall.items():
        for code, size in ATOMS.items():
            extra_hits = row[code] - sum(groups[m][model][code] for m in MODES)
            extra_trials = row[size] - sum(groups[m][model][size] for m in MODES)
            if not 0 <= extra_hits <= extra_trials:
                raise ValueError(f"{model}: inconsistent matched counts for {code}")
    return groups


def scores(row):
    """Equal weight per atom within each axis, even with unequal task sizes."""
    rates = {axis: [] for axis in AXES}
    for code, axis, _, _ in SPEC:
        rates[axis].append(Fraction(row[code], row[ATOMS[code]]))
    points = [20 * sum(values) / len(values) for values in rates.values()]
    return [*points, sum(points)]


def display(value, places=2):
    number = Decimal(value.numerator) / value.denominator
    return str(number.quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP))


def table(header, rows):
    def line(values):
        return "| " + " | ".join(values) + " |"

    return "\n".join([line(header), line(["---"] * len(header)), *map(line, rows)])


def tables(groups):
    """Return the four Markdown tables in report order."""
    models = list(groups["all"])
    labels = [name.replace("|", r"\|") for name in models]
    points, by_mode = [], []
    for model, label in zip(models, labels):
        row = groups["all"][model]
        n = sum(row[k] for k in SIZES)
        points.append(
            [
                label,
                *map(display, scores(row)),
                f"{row['physical']}/{n}",
                f"{row['strict']}/{n}",
                display(Fraction(100 * row["strict"], n), 1) + "%",
            ]
        )
        for mode, title in MODES.items():
            by_mode.append([label, title, *map(display, scores(groups[mode][model]))])

    def atoms(modes):
        rows = []
        for code, axis, title, _ in SPEC:
            line = [axis, f"{code} {title}"]
            for model in models:
                ratios = []
                for mode in modes:
                    row = groups[mode][model]
                    ratios.append(f"{row[code]}/{row[ATOMS[code]]}")
                line.append(" → ".join(ratios))
            rows.append(line)
        return table(["维度", "原子能力", *labels], rows)

    return [
        table(
            ["模型", *AXES, "合计", "完成操作", "严格完成", "严格完成率"],
            points,
        ),
        atoms(["all"]),
        table(["模型", "决策模式", *AXES, "合计"], by_mode),
        atoms(MODES),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("counts", type=Path, nargs="?", default=DEFAULT)
    args = parser.parse_args()
    try:
        groups = read_counts(args.counts)
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))
    headers = [
        "总体得分",
        "各项通过次数",
        "共同场景得分",
        "共同场景通过次数（Agent2Act → OpenSkyDive）",
    ]
    for title, block in zip(headers, tables(groups)):
        print(f"## {title}\n\n{block}\n")


if __name__ == "__main__":
    main()
