"""Reproduce the completed Free16 episodes exactly before extracting scalar errors."""

import sys
import tempfile
from pathlib import Path

from cueshift.free16 import free_runner as previous
from cueshift.free16.free_common import FreeTask
from cueshift.precision16.precision_judge import miss_mm


def collect(family, output):
    rows = []
    close = FreeTask.close

    def record(task):
        try:
            row.update(mm=miss_mm(task, family), first=task.c.judge.first)
        finally:
            close(task)

    FreeTask.close = record
    try:
        with tempfile.TemporaryDirectory() as temp:
            for path in sorted(previous.ROOT.glob(f"{family}-*/result.json")):
                r = previous.read(path)
                row = {
                    k: r[k]
                    for k in (
                        "family",
                        "variant",
                        "seed",
                        "mode",
                        "physical",
                        "strict",
                        "steps",
                    )
                }
                previous.run(
                    family, r["variant"], r["seed"], r["mode"], path.parent, Path(temp)
                )
                rows.append(row)
    finally:
        FreeTask.close = close
    assert len(rows) == 8
    output.mkdir(parents=True, exist_ok=True)
    previous.dump(output / (family + ".json"), rows)


def initial_frames(output):
    table = {}
    for p in sorted(previous.ROOT.glob("*-*/result.json")):
        r = previous.read(p)
        source = p.parent / "call-01.json"
        c = previous.read(source)
        assert (
            r["first_image"]
            == c["digest"]
            == previous.sha((p.parent / c["image"]).read_bytes())
        )
        table[p.parent.name] = c["digest"]
    assert len(table) == 32
    previous.dump(output / "initial_frames.json", table)


if __name__ == "__main__":
    if sys.argv[1] == "--index":
        initial_frames(Path(sys.argv[2]))
    else:
        collect(sys.argv[1], Path(sys.argv[2]))
