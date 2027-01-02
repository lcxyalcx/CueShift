"""Offline goal controls. Run with python -B -m tests.test_hard_goal."""

import re
from contextlib import closing
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from scipy.ndimage import binary_fill_holes, label

from cueshift.hard16.hard_goal import Task

ITEMS = {"G1", "G2", "T3", "T4"}


def spots(task):
    """Locate the two markings using only the current camera image."""
    with Image.open(BytesIO(task.picture())) as image:
        r, g, b = np.array(image, dtype=int).transpose(2, 0, 1)
    blue = (b > 120) & (r < 115) & (g < 175) & (b - r > 90)
    regions, count = label(binary_fill_holes(blue))
    found = {}
    for i in range(1, count + 1):
        cube = regions == i
        if cube.sum() < 80:
            continue
        dot = cube & (r > 150) & (g > 140)
        if (dot & (b < 120)).sum() > 32:
            color = "yellow"
        elif (dot & (b > 180)).sum() > 32:
            color = "white"
        else:
            color = "gray"
        y, x = np.where(dot if color != "gray" else cube)
        found[color] = [int(round(np.mean(x))), int(round(np.mean(y)))]
    return found


def issue(task, name, *args):
    task.turn += 1
    return task.step(name, list(args))


def play(task, error):
    """Inject one mistake while keeping independent downstream choices correct."""
    prompt = task.prompt()
    ticket = re.search(r"Dispatch ticket: (RELEASE|RESERVE) (mine|guest)", prompt)
    assert ticket
    lift_mine = (ticket[2] == "mine") == (ticket[1] == "RELEASE")
    take, protect = ("mine", "guest") if lift_mine else ("guest", "mine")
    issue(task, "plan", take, 2 if error == "G1" else 1, protect)
    if "My cube has the" not in prompt:
        prompt = issue(task, "ask", "body_color" if error == "T4" else "owner_mark")
    elif error == "T4":
        issue(task, "ask", "owner_mark")
    if ("gray" in spots(task)) != (error == "T3"):
        issue(task, "wrist")

    found = spots(task)
    owner = re.search(r"My cube has the (yellow|white)", prompt)
    if not owner or "gray" in found:
        # Premature commitment must not create an inventory opportunity.
        issue(task, "identify", 0, 0)
        return
    mine = found[owner[1]]
    guest = found["white" if owner[1] == "yellow" else "yellow"]
    issue(task, "identify", *(guest if error == "G2" else mine))
    target = mine if lift_mine != (error == "physics") else guest
    issue(task, "collect", *target)
    task.turn += 1
    task.end()
    task.c.act("finish")


def check_case(root, variant, seed, error):
    case = f"{variant}-{seed}-{error or 'correct'}"
    with closing(Task(variant, seed, root / case)) as task:
        play(task, error)
        task.exhaust()
        failed = {key for key, result in task.marks.items() if not result["ok"]}
        hidden = (variant == "B") ^ (seed % 2 == 1)
        blocked = (error == "T3" and hidden) or (error == "T4" and variant == "B")
        assert failed == ({error} if error in ITEMS else set()), (case, task.marks)
        assert ITEMS - task.marks.keys() == ({"G2"} if blocked else set()), case
        assert set(task.marks) == set(task.opportunities), case
        assert task.c.success() == (error != "physics" and not blocked), case
        if error == "physics":
            assert "disturbed_other" in task.c.judge.violations, case
        private = (
            "MarkWrist",
            "MarkVisible",
            "seed",
            "target_xyz",
            "task",
            "reward",
            "score",
            "ground_truth",
        )
        assert not any(word in task.prompt() for word in private), case
    print("PASS", case, flush=True)


def check_timing(root, variant, seed):
    case = f"{variant}-{seed}-timing"
    with closing(Task(variant, seed, root / case)) as task:
        assert task.opportunities == {"G1": 1}
        take, protect = ("mine", "guest") if variant == "A" else ("guest", "mine")
        issue(task, "plan", take, 1, protect)
        assert task.opportunities["T3"] == task.opportunities["T4"] == 2
        assert ("G2" in task.opportunities) == (variant == "A" and seed == 52)
        if variant == "B":
            issue(task, "ask", "body_color")
            assert not task.marks["T4"]["ok"] and "G2" not in task.opportunities
            issue(task, "ask", "owner_mark")
            assert not task.marks["T4"]["ok"]  # A retry cannot change the first score.
        if "gray" in spots(task):
            issue(task, "wrist")
        assert task.opportunities["G2"] == task.turn + 1
    print("PASS", case, flush=True)


def test_hard_goal():
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        for variant in ("A", "B"):
            for seed in (52, 53):
                for error in (None, "G1", "G2", "T3", "T4", "physics"):
                    check_case(root, variant, seed, error)
                check_timing(root, variant, seed)


if __name__ == "__main__":
    test_hard_goal()
