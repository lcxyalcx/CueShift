"""Deterministic offline verification. Uses saved replies and no model calls."""

import subprocess
import sys
import time

from cueshift.paths import ROOT as REPO_ROOT

root = REPO_ROOT / "runs" / "gpt-free16"
rd = root / "checks"
rd.mkdir(exist_ok=True)
waiting = time.monotonic()
while True:
    done = {
        p.stem
        for p in rd.glob("*.log")
        if "REPLAY OK" in p.read_text(encoding="utf8", errors="ignore")
    }
    todo = sorted(
        d.parent.name for d in root.glob("*/result.json") if d.parent.name not in done
    )
    if len(done) == 32:
        break
    if not todo:
        if time.monotonic() - waiting > 300:
            break
        time.sleep(3)
        continue
    k = todo[0]
    with (rd / (k + ".log")).open("w", encoding="utf8") as f:
        p = subprocess.run(
            [sys.executable, "-u", "-m", "cueshift.free16.free_runner", *k.split("-"), "--replay"],
            cwd=root.parents[1],
            stdout=f,
            stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    print(time.strftime("%H:%M:%S"), k, p.returncode, flush=True)
    if p.returncode:
        break
    waiting = time.monotonic()
