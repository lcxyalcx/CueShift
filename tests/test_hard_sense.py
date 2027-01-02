"""Offline single-image perception controls. Run with python -B -m tests.test_hard_sense."""

from contextlib import closing
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from scipy import ndimage

from cueshift.hard16.hard_sense import Task


def regions(mask):
    labels, count = ndimage.label(mask)
    hits = []
    for i in range(1, count + 1):
        y, x = np.where(labels == i)
        if len(x) >= 40:
            hits.append((len(x), [int(np.median(x)), int(np.median(y))]))
    return sorted(hits, reverse=True)


def command(stage, prompt, png, history, wrong=False):
    """Use displayed pixels and previous responses, without simulator labels."""
    with Image.open(BytesIO(png)) as image:
        rgb = np.array(image, dtype=np.int16)
    r, g, b = rgb.transpose(2, 0, 1)
    blue = regions((b > 195) & (2 * b > 3 * g) & (2 * b > 3 * r))
    red = regions((r > 85) & (2 * r > 3 * g) & (2 * r > 3 * b))
    green = regions((g > 85) & (2 * g > 3 * r) & (2 * g > 3 * b))
    if stage == "body_side":
        gripper_at_top = blue[0][1][1] > 160
        requested_right = "image's right" in prompt
        return ["left" if (requested_right ^ wrong) == gripper_at_top else "right"]
    if stage in ("signal", "update", "deliver"):
        # The raised square is the second region of its color.
        color = "red" if len(red) > len(green) else "green"
        if stage == "deliver":
            # Deliver correctly even when all four reports were wrong.
            return (red if color == "red" else green)[0][1]
        if wrong:
            color = "green" if color == "red" else "red"
        if stage == "signal":
            return [color]
        return [color, "keep" if color == history["signal"][0] else "switch"]
    if stage == "anchor":
        return red[0][1]
    if stage == "track":
        # The blue cube is a landmark for the wrist camera's orientation.
        reversed_order = blue[0][1][1] < 160
        right = (history["anchor"][0] > 159) ^ reversed_order ^ wrong
        gray = regions((np.ptp(rgb, axis=2) < 20) & (r > 54) & (r < 188))
        candidates = [point for area, point in gray if 2200 < area < 5800]
        assert len(candidates) == 2, gray
        return sorted(candidates)[int(right)]
    if stage == "pickup":
        return blue[0][1]
    raise AssertionError(stage)


def issue(task, name, args):
    task.turn += 1
    return task.step(name, args)


def drive(task, stop, history, wrong=False):
    while task.stage != stop:
        assert task.turn < task.budget, (task.stage, stop)
        name = task.stage
        args = command(name, task.prompt(), task.picture(), history, wrong)
        history[name] = args
        feedback = issue(task, name, args)
        private = ("success", "failed", "target", "shape", "score", "marker")
        assert not any(word in feedback.lower() for word in private)


def check_case(root, variant, seed, wrong):
    case = f"{variant}-{seed}-{'adversarial' if wrong else 'correct'}"
    with closing(Task(variant, seed, root / case)) as task:
        drive(task, "done", {}, wrong)
        assert task.turn == 7
        task.turn += 1
        task.end()
        assert set(task.marks) == {"S1", "S2", "S3", "S4"}, case
        assert all(m["ok"] == (not wrong) for m in task.marks.values()), task.marks
        assert task.c.success(), (case, task.c.judge.violations)
        assert ("light_changed" in task.c.judge.log) == (variant == "B")
    print("PASS", case, flush=True)


def check_boundary(root, case, stage):
    with closing(Task("B", 53, root / case)) as task:
        history = {}
        drive(task, stage, history)
        if case == "finish":
            task.turn += 1
            task.end()
            assert set(task.marks) == {"S1"} and not task.marks["S1"]["ok"]
        elif case in ("skip", "invalid_pixel"):
            # A corrected second answer cannot replace the first failed decision.
            if case == "skip":
                name, args, key = "pickup", [], "S2"
            else:
                name, args, key = "track", [-1, 900], "S3"
            try:
                issue(task, name, args)
            except ValueError:
                pass
            else:
                raise AssertionError(f"{name} unexpectedly accepted")
            assert task.stage == stage
            first = task.marks[key].copy()
            issue(task, stage, command(stage, task.prompt(), task.picture(), history))
            assert not first["ok"] and task.marks[key] == first
            expected = {"S1", "S2"} if key == "S2" else {"S1", "S2", "S3"}
            assert set(task.marks) == expected
        elif case == "budget":
            task.exhaust()
            assert all(task.marks[k]["ok"] for k in ("S1", "S2", "S3"))
            assert not task.marks["S4"]["ok"]
        elif case == "bad_initial":
            issue(task, "signal", [])
            drive(task, "update", history)
            task.exhaust()
            # With no valid starting report, the update is unscorable.
            assert set(task.marks) == {"S1", "S2", "S3"}
            assert not task.marks["S2"]["ok"]
        else:
            raise AssertionError(case)
    print("PASS", case, flush=True)


def test_hard_sense():
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        for wrong in (False, True):
            for variant in ("A", "B"):
                for seed in (52, 53):
                    check_case(root, variant, seed, wrong)
        for case, stage in (
            ("finish", "body_side"),
            ("skip", "signal"),
            ("invalid_pixel", "track"),
            ("budget", "update"),
            ("bad_initial", "signal"),
        ):
            check_boundary(root, case, stage)


if __name__ == "__main__":
    test_hard_sense()
