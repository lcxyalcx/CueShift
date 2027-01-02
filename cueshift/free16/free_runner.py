"""Run one Free16 episode. Both planners have the identical motor vocabulary."""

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
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

from cueshift.free16.free_common import HEADER
from cueshift.hard16 import hard_runner as hr
from cueshift.hard16.hard_runner import BASE, FIELDS, MODEL, cv, dump, read, sha, sky

ROOT = BASE / "runs" / "gpt-free16"
GROUPS = {
    "dispatch": ["G1", "G2", "T3", "T4"],
    "sense": ["S1", "S2", "S3", "S4"],
    "route": ["P1", "P2", "P3", "T1"],
    "feedback": ["F1", "F2", "F3", "T2"],
}
SHARED = [
    "free_runner.py",
    "free_common.py",
    "hard_runner.py",
    "hard_common.py",
    "codex_vision.py",
    "sky_robot.py",
    "setup_sky.py",
    "engine.py",
    "challenges.py",
    "stress_suite.py",
    "stress_fault.py",
    "free_rules.json",
]


def sources(f):
    return SHARED + ["free_" + f + ".py"] + (["hard_route.py"] if f == "route" else [])


def prefix(t):
    assert t.prompt().strip() == t.brief
    return HEADER + str(t.budget) + ".\n" + t.brief + "\n"


class Adapter(hr.Adapter):
    def __call__(self, raw, png):
        if getattr(self, "experiment", None):
            # Apply the mask before the shared adapter validates and saves the actual request.
            raw = self.experiment.filter_request(raw)
        if self.source or not self.cache:
            return super().__call__(raw, png)
        request = self.cache / f"call-{self.calls + 1:02d}.json"
        packet = json.loads(raw[raw.index('{"turn":') :])
        prompt = (
            prefix(self.t)
            + (sky.GUIDE if self.mode == "openskydive" else "")
            + json.dumps(packet, allow_nan=False)
        )
        old = read(request) if request.exists() else {}
        if not (
            old.get("prompt") == prompt
            and old.get("digest") == sha(png)
            and old.get("step") == self.t.c.n
            and old.get("model") == MODEL
            and old.get("turn") == self.calls + 1
            and (self.cache / old["image"]).read_bytes() == png
        ):
            self.cache = None
            return super().__call__(raw, png)
        self.source = self.cache
        try:
            result = super().__call__(raw, png)
            self.reused.append(
                dict(turn=self.calls, prior_sha256=sha(request.read_bytes()))
            )
            return result
        finally:
            self.source = None

    def act(self, name, *args):
        if name == "finish":
            self.finished = True
            self.t.c.act("finish")
            return {}
        try:
            msg = self.t.step(name, list(args))
        except (ValueError, TypeError, IndexError, KeyError) as exc:
            self.record(skill_error=type(exc).__name__, detail=str(exc)[:200])
            msg = "Rejected arguments."
        assert type(msg) is str and len(msg) < 300
        self.record(ack=msg)
        self.refresh()
        return {"message": msg}


def run(fam, v, seed, mode, source=None, root=ROOT, *, experiment=None):
    if experiment and (source or experiment.mode != mode):
        raise ValueError("Use a fresh run and the mode selected by the experiment")
    assert (
        fam in GROUPS
        and v in ("A", "B")
        and seed in (70, 71)
        and mode in ("agent2act", "openskydive")
    )
    files = sources(fam)
    if experiment:
        files += ["free_experiment.py", "model_gateway.py"]
    code = {p: sha(source_file(p).read_bytes()) for p in files}
    dest = root / f"{fam}-{v}-{seed}-{mode}"
    dest.mkdir(exist_ok=False, parents=True)
    mod = importlib.import_module("cueshift.free16.free_" + fam)
    t = mod.Task(v, seed, dest)
    try:
        t.brief = t.prompt().strip()
        assert "\n" not in t.brief
        hr.prefix = prefix
        cv.SCHEMA["properties"]["name"]["enum"] = [*t.commands, "finish"]
        if experiment:
            predictor = experiment.predictor([*t.commands, "finish"])
        model = predictor.model if experiment else MODEL
        cv.MODEL = sky.MODEL = model
        # The model transport needs a name whitelist; never mutate engine signatures.
        cv.FIELDS = sky.FIELDS = {k: [] for k in (*t.commands, "finish")}
        assert FIELDS["observe"] == ["camera"] and "program" not in FIELDS
        cv.SENSOR = sky.SENSOR = ("message",)
        cv.protocol = sky.protocol = lambda task: (t.budget, "Robot task.\n")
        a = Adapter(t, mode, dest, source)
        prior = os.environ.get("CUESHIFT_PRIOR_VISUAL_TRIALS")
        a.cache = (Path(prior) / dest.name) if prior and not source else None
        a.reused = []
        a.actual = a.requested = model
        if experiment:
            a.cache = None
            a.experiment = experiment
            a.predict = predictor
        result = "finished"
        try:
            if mode == "agent2act":
                cv.plan_cli(a, a)
            else:
                sky.plan_sky(a, a, finish_check=not experiment or experiment.review)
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
            model=model,
            sky_commit=sky.COMMIT if mode == "openskydive" else None,
            backend=predictor.provider if experiment else "codex-cli",
            budget=t.budget,
            calls=a.calls,
            steps=t.c.n,
            finished=a.finished,
            reason=result,
            physical=physical,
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
        if experiment:
            rec["experiment"] = experiment.variant
            rec["reported_models"] = sorted(
                {
                    item["usage"]["actual_model"]
                    for item in a.requests
                    if (item["usage"] or {}).get("actual_model")
                }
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
