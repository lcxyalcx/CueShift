"""Run paired Free16 trials or controlled OpenSkyDive ablations, one fresh process per trial."""

import argparse
import csv
import json
import multiprocessing
import sys
import time
from dataclasses import dataclass
from itertools import product
from pathlib import Path

from cueshift.agents.model_gateway import PROVIDERS, make_predictor
from free_counts import ATOMS, FAMILIES, MODES, RULES

VARIANTS = (*MODES, "no-notes", "no-feedback", "no-review")
BUDGETS = {"dispatch": 10, "sense": 12, "route": 17, "feedback": 14}


class Scripted:
    """Exercise observation, tool feedback and completion. Never access an API."""

    provider = "scripted"
    model = "camera-check"

    def __call__(self, prompt, png):
        turn = json.loads(prompt.splitlines()[-1])["turn"]
        name, args = (
            ("observe", [["hand"], ["desk"]][turn]) if turn < 2 else ("finish", [])
        )
        return {"name": name, "args": args, "evidence": "Camera check."}, {}


@dataclass(frozen=True)
class Experiment:
    variant: str
    provider: str
    model: str | None = None
    base_url: str | None = None

    @property
    def mode(self):
        return "agent2act" if self.variant == "agent2act" else "openskydive"

    @property
    def review(self):
        return self.variant not in ("agent2act", "no-review")

    def predictor(self, commands):
        if self.provider == "scripted":
            return Scripted()
        return make_predictor(
            self.provider, self.model, base_url=self.base_url, allowed_actions=commands
        )

    def filter_request(self, raw):
        """Only remove selected text from the model's copy, never from the judge."""
        if self.variant not in ("no-notes", "no-feedback"):
            return raw
        prefix, packet = raw.rsplit("\n", 1)
        data = json.loads(packet)
        for entry in data["history"]:
            if self.variant == "no-notes":
                entry.pop("evidence", None)
            elif entry["name"] in ("program", "observe"):
                # Preserve replies to task questions (for example, parcel ownership).
                entry.pop("feedback", None)
        return prefix + "\n" + json.dumps(data, allow_nan=False)


def trial(folder, cfg, scene):
    # The legacy simulator configures the transport globally, so isolate each episode.
    from cueshift.free16 import free_runner

    free_runner.run(*scene, cfg.mode, root=folder, experiment=cfg)


def row_for(record):
    family = record["family"]
    marks = record["marks"]
    if not set(marks) <= {code for code, task in ATOMS.items() if task == family}:
        raise ValueError("Unexpected mark for this task")
    row = {
        "family": family,
        "condition": record["variant"],
        "seed": record["seed"],
        "mode": record["mode"],
        "experiment": record["experiment"],
        "physics": int(record["physical"]),
        "strict": int(record["strict"]),
        "calls": record["calls"],
        "reviews": record["reviews"],
        "budget": record["budget"],
        "first_rgb": record["first_image"],
    }
    for code in ATOMS:
        row[code] = int(marks[code]["ok"]) if code in marks else ""
    return row


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(folder, scenes, variants):
    """Compare only identical scenes. A failed process cannot count as a failed task."""
    groups = {name: [] for name in variants}
    baseline = []
    model_ids, versions = set(), set()
    for family, condition, seed in scenes:
        frames = set()
        for name in variants:
            mode = "agent2act" if name == "agent2act" else "openskydive"
            path = folder / name / f"{family}-{condition}-{seed}-{mode}" / "result.json"
            rec = json.loads(path.read_text(encoding="utf-8"))
            if (
                rec["family"],
                rec["variant"],
                rec["seed"],
                rec["mode"],
                rec["experiment"],
            ) != (family, condition, seed, mode, name):
                raise ValueError(f"Trial identity mismatch at {path}")
            model_ids.add((rec["backend"], rec["model"]))
            versions.update(rec["reported_models"])
            frames.add(rec["first_image"])
            if (
                rec["budget"] != BUDGETS[family]
                or not 1 <= rec["calls"] <= rec["budget"]
            ):
                raise ValueError(f"Unexpected decision count or budget at {path}")
            row = row_for(rec)
            groups[name].append(row)
            if name in MODES:
                baseline.append(row)
        if len(frames) != 1:
            raise ValueError(
                f"Mismatched initial images for {family}-{condition}-{seed}"
            )
    if len(model_ids) != 1 or len(versions) > 1:
        raise ValueError(
            "Cannot pair different providers, model IDs or reported versions"
        )
    summary, effects = [], []
    for name, rows in groups.items():
        summary.append(
            dict(
                experiment=name,
                trials=len(rows),
                **{
                    key: sum(r[key] for r in rows)
                    for key in ("physics", "strict", "calls", "reviews")
                },
            )
        )
        if name in MODES:
            continue
        ref = groups["openskydive"]
        pairs = list(zip(rows, ref, strict=True))
        effects.append(
            dict(
                experiment=name,
                reference="openskydive",
                pairs=len(pairs),
                strict_gains=sum(a["strict"] > b["strict"] for a, b in pairs),
                strict_losses=sum(a["strict"] < b["strict"] for a, b in pairs),
                calls_delta=sum(a["calls"] - b["calls"] for a, b in pairs),
                **{
                    f"{code}_delta": sum(
                        (a[code] or 0) - (b[code] or 0)
                        for a, b in pairs
                        if a["family"] == task
                    )
                    if any(a["family"] == task for a in rows)
                    else ""
                    for code, task in ATOMS.items()
                },
            )
        )
    write_csv(
        folder / "trials.csv", [row for group in groups.values() for row in group]
    )
    if baseline:
        write_csv(folder / "episodes.csv", baseline)
    if effects:
        write_csv(folder / "effects.csv", effects)
    write_csv(folder / "summary.csv", summary)
    print("Provider/model:", *next(iter(model_ids)), "reported:", sorted(versions))
    print((folder / "summary.csv").read_text(encoding="utf-8").strip())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--provider", choices=("scripted", *PROVIDERS), default="scripted"
    )
    parser.add_argument("--model", help="Vision model ID for an HTTP provider")
    parser.add_argument("--base-url", help="Custom API root, including version prefix")
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=VARIANTS)
    parser.add_argument("--tasks", nargs="+", choices=FAMILIES)
    parser.add_argument("--conditions", nargs="+", choices=("A", "B"))
    parser.add_argument("--seeds", nargs="+", type=int, choices=RULES["seeds"])
    parser.add_argument(
        "--full",
        action="store_true",
        help="Both conditions and seeds for all four tasks",
    )
    parser.add_argument("--out", type=Path, help="New local output directory")
    parser.add_argument(
        "--plan",
        action="store_true",
        help="Print the schedule without running any trials",
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run with assertions enabled")
    if args.full and any([args.tasks, args.conditions, args.seeds]):
        parser.error("--full cannot be combined with a scene selection")
    if args.provider in ("scripted", "codex-cli") and (args.model or args.base_url):
        parser.error(
            "HTTP options require an HTTP provider. Set CUESHIFT_CODEX_MODEL for codex-cli."
        )
    if args.provider not in ("scripted", "codex-cli") and not args.model:
        parser.error("Specify the vision model using --model")
    if "openskydive" not in args.variants and any(
        v not in MODES for v in args.variants
    ):
        parser.error("Include openskydive as the reference for ablations")
    tasks = FAMILIES if args.full else args.tasks or ["sense"]
    conditions = ["A", "B"] if args.full else args.conditions or ["A"]
    seeds = RULES["seeds"] if args.full else args.seeds or [70]
    if any(
        len(set(items)) != len(items)
        for items in (tasks, conditions, seeds, args.variants)
    ):
        parser.error("Duplicate task, condition, seed or variant")
    scenes = list(product(tasks, conditions, seeds))
    plan = {
        "provider": args.provider,
        "model": args.model,
        "scenes": scenes,
        "variants": args.variants,
        "trials": len(scenes) * len(args.variants),
        "max_decisions": sum(BUDGETS[f] for f, _, _ in scenes) * len(args.variants),
    }
    print(json.dumps(plan), flush=True)
    if args.plan:
        return
    folder = args.out or Path("runs") / time.strftime("free-%Y%m%d-%H%M%S")
    if folder.exists():
        parser.error("Use a new directory. Existing trials will not be replaced.")
    folder.mkdir(parents=True)
    (folder / "plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    print(folder.resolve(), flush=True)
    # Rotate condition order between scenes. Each process has an empty model history.
    context = multiprocessing.get_context("spawn")
    for i, scene in enumerate(scenes):
        start = i % len(args.variants)
        for name in args.variants[start:] + args.variants[:start]:
            cfg = Experiment(name, args.provider, args.model, args.base_url)
            p = context.Process(target=trial, args=(folder / name, cfg, scene))
            p.start()
            try:
                p.join()
            except KeyboardInterrupt:
                p.terminate()
                p.join()
                raise
            if p.exitcode:
                sys.exit(
                    f"Stopped at {scene} / {name}. Partial traces are local; no comparison was scored."
                )
    summarize(folder, scenes, args.variants)


if __name__ == "__main__":
    main()
