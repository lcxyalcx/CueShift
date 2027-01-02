"""Frozen 3 mm follow-up cohort. Identical policy harness. Separate output directories."""

import sys
import tempfile
from pathlib import Path

from cueshift.precision16 import precision_runner as runner

EXTRA = ("precision_confirm.py", "precision_confirm.json")
ROOT = runner.BASE / "runs" / "gpt-precision3"


def main():
    fam, var, seed, mode = sys.argv[1:5]
    key = f"{fam}-{var}-{seed}-{mode}"
    config = runner.read(Path(__file__).with_name(EXTRA[1]))
    assert config["seeds"] == [74, 75] and config["radius_mm"] == 3
    runner.RULES = {**runner.RULES, **config}
    original = runner.sources
    runner.sources = lambda family: original(family) + list(EXTRA)
    if "--replay" in sys.argv:
        with tempfile.TemporaryDirectory() as temp:
            runner.run(fam, var, int(seed), mode, ROOT / key, Path(temp))
        print("REPLAY OK", flush=True)
    else:
        runner.run(fam, var, int(seed), mode, root=ROOT)


if __name__ == "__main__":
    main()
