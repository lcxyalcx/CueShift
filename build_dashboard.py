"""Refresh the self-contained Free16 dashboard or generate a local copy."""

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

from free_summary import AXES, DEFAULT, MODES, SIZES, SPEC, display, read_counts, scores

PAGE = DEFAULT.with_name("index.html")
DATA = re.compile(
    r'(<script id="dataset" type="application/json">).*?(</script>)', re.DOTALL
)
LABELS = {
    "DeepSeek": "DeepSeek V4.1 Flash Local",
    "GPT": "GPT-6.3 Astra",
    "Claude": "Claude Opus 5.5",
}


def ablation(path, runs):
    """Validate paired trials against baseline counts. Embed aggregate effects only."""
    from free_experiment import ATOMS, BUDGETS, FAMILIES, VARIANTS

    rows = {}
    first_frames = {}
    fields = {
        "family",
        "condition",
        "seed",
        "experiment",
        "mode",
        "physics",
        "strict",
        "calls",
        "reviews",
        "budget",
        "first_rgb",
        *ATOMS,
    }
    with path.open(encoding="utf-8-sig", newline="") as src:
        reader = csv.DictReader(src, strict=True)
        header = reader.fieldnames or []
        if not fields.issubset(header) or len(set(header)) != len(header):
            raise ValueError("missing or duplicate trial fields")
        for r in reader:
            if None in r or None in r.values():
                raise ValueError("malformed trial")
            variant, task = r["experiment"], r["family"]
            expected_mode = "agent2act" if variant == "agent2act" else "openskydive"
            if (
                variant not in VARIANTS
                or r["mode"] != expected_mode
                or task not in FAMILIES
                or r["condition"] not in ("A", "B")
                or not r["seed"].isdecimal()
            ):
                raise ValueError("invalid trial identity")
            key = task, r["condition"], int(r["seed"])
            trials = rows.setdefault(variant, {})
            if key in trials:
                raise ValueError("duplicate trial")
            if (
                not r["first_rgb"]
                or first_frames.setdefault(key, r["first_rgb"]) != r["first_rgb"]
            ):
                raise ValueError("initial images differ")
            for field in ("calls", "reviews", "budget", "physics", "strict"):
                r[field] = int(r[field])
            if not (
                0 <= r["strict"] <= r["physics"] <= 1
                and 0 <= r["reviews"] <= r["calls"]
                and 1 <= r["calls"] <= r["budget"] == BUDGETS[task]
            ):
                raise ValueError("invalid outcome or call counts")
            for atom, owner in ATOMS.items():
                if r[atom] not in ("", "0", "1") or (owner != task and r[atom]):
                    raise ValueError(f"invalid {atom} value")
            trials[key] = r
    if not rows.keys() > MODES.keys():
        raise ValueError("both baselines and at least one ablation are required")
    ref = rows["openskydive"]
    if any(group.keys() != ref.keys() for group in rows.values()):
        raise ValueError("all variants must have the same scenes")
    # Counts contain per-mode skill totals but only combined completion totals.
    overall = Counter()
    for mode in MODES:
        hits = Counter()
        for r in rows[mode].values():
            hits[r["family"] + "_n"] += 1
            hits.update({code: int(r[code] or 0) for code in ATOMS})
            overall.update(physical=r["physics"], strict=r["strict"])
        if any(hits[k] != runs[mode][k] for k in (*SIZES, *ATOMS)):
            raise ValueError(f"{mode} trial counts do not match the supplied CSV")
        overall.update(hits)
    if any(
        overall[k] != runs["all"][k] for k in (*SIZES, *ATOMS, "physical", "strict")
    ):
        raise ValueError("overall trial counts do not match the supplied CSV")

    effects = {}
    for task in ("all", *FAMILIES):
        keys = [k for k in ref if task == "all" or k[0] == task]
        effects[task] = {}
        for name, group in rows.items():
            if name == "agent2act":
                continue
            metrics = {
                k: sum(group[key][k] for key in keys)
                for k in ("strict", "calls", "reviews")
            }
            metrics["pairs"] = len(keys)
            metrics["gains"] = sum(group[k]["strict"] > ref[k]["strict"] for k in keys)
            metrics["losses"] = sum(group[k]["strict"] < ref[k]["strict"] for k in keys)
            effects[task][name] = metrics
    return effects


def payload(source, trials=None):
    public = source.resolve() == DEFAULT.resolve()
    groups = read_counts(source)
    models = []
    for model in groups["all"]:
        runs = {}
        for mode, rows in groups.items():
            row = rows[model]
            runs[mode] = dict(
                **row,
                n=sum(row[k] for k in SIZES),
                scores=[display(v) for v in scores(row)],
            )
        label = LABELS.get(model, model) if public else model
        models.append({"name": model, "label": label, "runs": runs})
    result = {
        "public": public,
        "models": models,
        "axes": AXES,
        "spec": SPEC,
        "modes": MODES,
    }

    if trials:
        if public or len(models) != 1:
            raise ValueError("ablations require a single model in a local counts file")
        result["effects"] = ablation(trials, models[0]["runs"])
        plan = trials.with_name("plan.json")
        if plan.exists():
            metadata = json.loads(plan.read_text(encoding="utf-8"))
            result["scripted"] = (
                isinstance(metadata, dict) and metadata.get("provider") == "scripted"
            )
    return result


def render(source, trials=None):
    template = PAGE.read_text(encoding="utf-8")
    data = json.dumps(
        payload(source, trials), ensure_ascii=False, separators=(",", ":")
    )
    data = data.replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")
    page, count = DATA.subn(lambda m: m[1] + data + m[2], template)
    if count != 1:
        raise ValueError("expected exactly one dataset in docs/index.html")
    return page


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("counts", type=Path, nargs="?", default=DEFAULT)
    parser.add_argument("--output", type=Path, help="new local HTML file")
    parser.add_argument(
        "--ablation",
        type=Path,
        help="matching local trials.csv with both baselines and ablations",
    )
    args = parser.parse_args()
    if args.counts.resolve() != DEFAULT.resolve() and not args.output:
        parser.error("supply --output for local data to keep the public page intact")
    try:
        page = render(args.counts, args.ablation)
        dest = args.output or PAGE
        with dest.open(
            "x" if args.output else "w", encoding="utf-8", newline="\n"
        ) as f:
            f.write(page)
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
