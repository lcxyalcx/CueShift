"""Bounded concurrent trial launcher; no replacement of completed or partial results."""

import subprocess
import sys
import time

from cueshift.paths import ROOT as REPO_ROOT

base = REPO_ROOT
out = base / "runs" / "gpt-free16"
out.mkdir(exist_ok=True, parents=True)
parts = sys.argv[1:] or ["feedback", "dispatch", "sense", "route"]
modes = ["agent2act", "openskydive"]
tasks = [
    (f, v, str(seed), m)
    for v, seed in [("A", 70), ("B", 71), ("B", 70), ("A", 71)]
    for f in parts
    for m in (modes if seed == 70 else modes[::-1])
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
                    [sys.executable, "-u", "-m", "cueshift.free16.free_runner", *t],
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
