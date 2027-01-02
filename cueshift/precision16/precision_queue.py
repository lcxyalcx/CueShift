"""Bounded concurrent trial launcher; no replacement of completed or partial results."""

import subprocess
import sys
import time

from cueshift.paths import ROOT as REPO_ROOT

base = REPO_ROOT
confirm = "--confirm" in sys.argv
out = base / "runs" / ("gpt-precision3" if confirm else "gpt-precision16")
script = "cueshift.precision16.precision_confirm" if confirm else "cueshift.precision16.precision_runner"
even, odd = (74, 75) if confirm else (72, 73)
out.mkdir(exist_ok=True, parents=True)
parts = [x for x in sys.argv[1:] if x != "--confirm"] or [
    "feedback",
    "dispatch",
    "sense",
    "route",
]
modes = ["agent2act", "openskydive"]
tasks = [
    (f, v, str(seed), m)
    for v, seed in [("A", even), ("B", odd), ("B", even), ("A", odd)]
    for f in parts
    for m in (modes if seed == even else modes[::-1])
]
tasks = [t for t in tasks if not (out / "-".join(t)).exists()]
live = {}
while tasks or live:
    for k, p in list(live.items()):
        if p.poll() is not None:
            print(time.strftime("%H:%M:%S"), k, p.returncode, flush=True)
            del live[k]
    limit = int((out / "limit").read_text().strip())
    if len(live) < limit and tasks:
        idx = next(
            (i for i, t in enumerate(tasks) if (out / (t[0] + ".ready")).exists()), None
        )
        if idx is not None:
            t = tasks.pop(idx)
            k = "-".join(t)
            if (out / k).exists():
                continue
            with (out / (k + ".log")).open("w", encoding="utf-8") as log:
                live[k] = subprocess.Popen(
                    [sys.executable, "-u", "-m", script, *t],
                    cwd=base,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            print(time.strftime("%H:%M:%S"), "start", k, flush=True)
            time.sleep(0.8)
            continue
    if limit == 0 and not live:
        break
    time.sleep(1.4)
