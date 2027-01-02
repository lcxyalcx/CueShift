"""Run one Precision16 episode. Both planners have the identical motor vocabulary."""

import os

from cueshift.paths import source_file

for variable in [
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMBA_NUM_THREADS",
]:
    os.environ[variable] = "1"
import importlib
import sys
import tempfile
from pathlib import Path

import numpy as np

from cueshift.free16.free_runner import GROUPS, Adapter, prefix
from cueshift.free16.free_runner import sources as base_sources
from cueshift.hard16 import hard_runner as hr
from cueshift.hard16.hard_runner import BASE, FIELDS, MODEL, cv, dump, read, sha, sky
from cueshift.precision16.precision_judge import miss_mm

ROOT = BASE / "runs" / "gpt-precision16"
RULES = read(Path(__file__).with_name("precision_rules.json"))


def sources(f):
    return base_sources(f) + [
        "precision_runner.py",
        "precision_rules.json",
        "precision_judge.py",
    ]


def precise_task(base, family, radius):
    class Task(base):
        def prompt(self):
            return super().prompt().strip() + (
                f" Final acceptance additionally requires each delivered object's center within {radius:g} mm horizontally of its pad center at rest."
            )

        def setup(self):
            super().setup()
            self.gross_success = self.c.success
            self.c.success = self.accepted

        def accepted(self):
            return bool(self.gross_success() and miss_mm(self, family) <= radius)

    return Task


def run(fam, v, seed, mode, source=None, root=ROOT):
    assert (
        fam in GROUPS
        and v in ("A", "B")
        and seed in RULES["seeds"]
        and mode in ("agent2act", "openskydive")
    )
    code = {p: sha(source_file(p).read_bytes()) for p in sources(fam)}
    dest = root / f"{fam}-{v}-{seed}-{mode}"
    dest.mkdir(exist_ok=False, parents=True)
    mod = importlib.import_module("cueshift.free16.free_" + fam)
    radius = RULES["radius_mm"]
    t = precise_task(mod.Task, fam, radius)(v, seed, dest)
    try:
        t.brief = t.prompt().strip()
        assert "\n" not in t.brief
        hr.prefix = prefix
        cv.SCHEMA["properties"]["name"]["enum"] = [*t.commands, "finish"]
        cv.MODEL = sky.MODEL = MODEL
        # The model transport needs a name whitelist; never mutate engine signatures.
        cv.FIELDS = sky.FIELDS = {k: [] for k in (*t.commands, "finish")}
        assert FIELDS["observe"] == ["camera"] and "program" not in FIELDS
        cv.SENSOR = sky.SENSOR = ("message",)
        cv.protocol = sky.protocol = lambda task: (t.budget, "Robot task.\n")
        a = Adapter(t, mode, dest, source)
        a.cache = None
        a.reused = []
        a.actual = a.requested = MODEL
        result = "finished"
        try:
            if mode == "agent2act":
                cv.plan_cli(a, a)
            else:
                sky.plan_sky(a, a)
        except (TimeoutError, sky.BudgetReached) as ex:
            result = str(ex)
            t.exhaust()
        assert set(t.marks) <= set(GROUPS[fam])
        physical = bool(t.c.success())
        diag = t.c.judge.report(t.c)
        violations = list(dict.fromkeys(diag.get("violations", []) + t.failures))
        success = physical and not violations
        rec = dict(
            family=fam,
            variant=v,
            seed=seed,
            mode=mode,
            model=MODEL,
            sky_commit=sky.COMMIT if mode == "openskydive" else None,
            backend="codex-cli",
            budget=t.budget,
            calls=a.calls,
            steps=t.c.n,
            finished=a.finished,
            reason=result,
            physical=physical,
            gross_physical=bool(t.gross_success()),
            final_error_mm=miss_mm(t, fam),
            radius_mm=radius,
            success=success,
            strict=success and a.finished,
            marks=t.marks,
            missing=sorted(set(GROUPS[fam]) - set(t.marks)),
            failures=t.failures,
            reviews=a.reviews,
            finish=a.proposals,
            first_image=a.requests[0]["digest"],
            events=diag.get("events", {}),
            violations=violations,
            trace_hash=sha(np.asarray(t.c.trace, dtype="<f8").tobytes()),
            files=code,
            rejected=t.invalid,
            actions=t.attempts,
            commands=list(t.commands),
        )
        assert all(code[p] == sha(source_file(p).read_bytes()) for p in code)
        if source:
            expected = read(source / "result.json")
            assert rec == expected, (
                "audit disagreement",
                [k for k in rec if rec[k] != expected[k]],
            )
        dump(dest / "result.json", rec)
        if not source:
            dump(
                dest / "origin.json",
                dict(prefix=a.reused, fresh=a.calls - len(a.reused)),
            )
        print(fam, v, seed, mode, result, physical, a.calls, flush=True)
    finally:
        t.close()


if __name__ == "__main__":
    fam, var, seed, mode = sys.argv[1:5]
    key = f"{fam}-{var}-{seed}-{mode}"
    if "--replay" in sys.argv:
        with tempfile.TemporaryDirectory() as temp:
            run(fam, var, int(seed), mode, ROOT / key, Path(temp))
        print("REPLAY OK", flush=True)
    else:
        run(fam, var, int(seed), mode)
