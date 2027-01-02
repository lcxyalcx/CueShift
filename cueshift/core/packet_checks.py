"""Independent checks for benchmark request fields."""

import re

from cueshift.core.challenges import PAIRS as ORIGINAL
from cueshift.stress.stress_suite import PAIRS as STRESS

PAIRS = ORIGINAL + STRESS

ROBOT = {"camera", "xyz", "quat_xyzw", "joints", "fingers"}
FORBIDDEN = re.compile(
    r"\b(?:seed|reward|success|score|ground_truth|sim\.data|object-state|target_bin_placements)\b"
    r"|(?:^|\W)\w*_(?:pos|quat|xpos|xquat)\b"
    r'|"(?:objects|parts|variant|task|hidden|target|target_xyz)"\s*:',
    re.IGNORECASE,
)


def guard(prompt):
    assert not FORBIDDEN.search(prompt), "privileged field in prompt"
    for pair in PAIRS:
        for task in pair:
            assert task.lower() not in prompt.lower(), f"visible task identifier {task}"
