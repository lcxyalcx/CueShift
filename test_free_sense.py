"""RGB-only pilot and counterexamples. Run python -B test_free_sense.py."""

from contextlib import closing
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from scipy import ndimage

from free_sense import BRIEF, Task


def regions(mask):
    labels, count = ndimage.label(mask)
    result = []
    for i in range(1, count + 1):
        y, x = np.where(labels == i)
        if len(x) >= 60:
            result.append((len(x), (int(np.median(x)), int(np.median(y)))))
    return sorted(result, reverse=True)


def visible(png):
    with Image.open(BytesIO(png)) as image:
        rgb = np.array(image, dtype=np.int16)
    r, g, b = rgb.transpose(2, 0, 1)
    return {
        "blue": regions((b > 195) & (2 * b > 3 * g) & (2 * b > 3 * r)),
        "red": regions((r > 85) & (2 * r > 3 * g) & (2 * r > 3 * b)),
        "green": regions((g > 85) & (2 * g > 3 * r) & (2 * g > 3 * b)),
        "gray": regions((np.ptp(rgb, axis=2) < 20) & (r > 54) & (r < 188)),
    }


def square(view):
    colors = [
        color
        for color in ("red", "green")
        if any(100 < area < 1250 for area, _ in view[color])
    ]
    assert len(colors) == 1, view
    return colors[0]


def send(task, command, *args):
    task.turn += 1
    assert task.prompt() == BRIEF and task.turn <= task.budget
    feedback = task.step(command, list(args))
    if command in ("track", "register"):
        assert feedback == "Survey entry received."
    assert not task.invalid, (command, args, feedback)


def xy(p):
    return f"xy {p[0]} {p[1]}"


def pilot(task, *, hand_first=False, wrong_reports=False, stale=False):
    """All pixel selections come from displayed views, never the evaluator."""
    desk = visible(task.picture())
    cube = desk["blue"][0][1]
    pads = {color: desk[color][0][1] for color in ("red", "green")}
    initial = square(desk)
    screen_right = pads["red"][0] > 159
    gripper_at_top = cube[1] > 159
    side = "left" if screen_right == gripper_at_top else "right"

    def register():
        if wrong_reports:
            other = "left" if side == "right" else "right"
            color = "red" if initial == "green" else "green"
            send(task, "register", other, color, *pads["red"])
        send(task, "register", side, initial, *pads["red"])

    if not hand_first:
        register()
    send(task, "observe", "hand")
    wrist = visible(task.picture())
    candidates = sorted(p for area, p in wrist["gray"] if 2200 < area < 5800)
    assert len(candidates) == 2, wrist
    # The blue cube remains fixed. Its image half tells us if the camera
    # reversed screen order between the desk and hand frames.
    reversed_order = gripper_at_top != (wrist["blue"][0][1][1] > 159)
    right = screen_right ^ reversed_order
    if wrong_reports:
        send(task, "track", *candidates[int(not right)])
    send(task, "track", *candidates[int(right)])
    send(task, "observe", "desk")
    if hand_first:
        register()

    send(task, "program", "open", xy(cube), "z 21")
    send(task, "program", "close", "z 190")
    # Move away from the beacon to obtain an unobstructed color reading.
    send(task, "program", xy(pads["red"]))
    view = visible(task.picture())
    current = square(view)
    assert all(area < 1250 for k in ("red", "green") for area, _ in view[k])
    if stale:
        assert initial == "red" and current == "green"
        # Deposit at the old destination, then correct it in the same episode.
        send(task, "program", "z 23", "open", "z 190")
        send(task, "program", "z 21", "close", "z 190")
    target = [] if current == "red" else [xy(pads[current])]
    send(task, "program", *target, "z 23", "open")
    send(task, "program", "z 190", "wait 22")
    task.turn += 1
    assert task.turn <= task.budget
    task.end()
    task.c.act("finish")


def test_free_sense():
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        for variant in ("A", "B"):
            for seed in (70, 71):
                case = f"{variant}-{seed}"
                with closing(Task(variant, seed, root / case)) as task:
                    pilot(task, hand_first=variant == "B")
                    assert task.c.success() and not task.failures, task.c.judge.log
                    assert ("light_changed" in task.c.judge.log) == (variant == "B")
                    assert {k for k, v in task.marks.items() if v["ok"]} == {
                        "S1",
                        "S2",
                        "S3",
                        "S4",
                    }, task.marks
                    print("PASS", case, task.turn, "turns", flush=True)
        with closing(Task("A", 71, root / "retry")) as task:
            pilot(task, wrong_reports=True)
            assert task.c.success() and not task.failures
            assert {k: m["ok"] for k, m in task.marks.items()} == {
                "S1": False,
                "S2": False,
                "S3": False,
                "S4": True,
            }
            print("PASS first reports frozen despite correct retries", flush=True)
        with closing(Task("B", 70, root / "stale")) as task:
            pilot(task, stale=True)
            assert "on_target" in task.c.judge.log, task.c.judge.log
            assert "wrong_first_landing" in task.failures
            assert not task.c.success() and not task.marks["S4"]["ok"]
            assert all(task.marks[k]["ok"] for k in ("S1", "S2", "S3"))
            print("PASS corrected delivery cannot undo a wrong first landing")
        with closing(Task("B", 71, root / "omitted")) as task:
            task.exhaust()
            assert set(task.marks) == {"S1", "S2", "S3"}
            assert not any(m["ok"] for m in task.marks.values())
            print("PASS no landing score before lift")


if __name__ == "__main__":
    test_free_sense()
