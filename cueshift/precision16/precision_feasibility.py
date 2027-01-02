"""Independent 3 mm feasibility check, one fixed pass over 16 cases.

The policy has a displayed image, a task brief, an action channel and gripper
opening. The evaluator is called only after the final action. No previous run,
model transcript, world pose or judgement enters the policy.
"""
from __future__ import annotations

import os

from cueshift.paths import ROOT as REPO_ROOT

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"

import json
import re
from contextlib import closing
from importlib import import_module
from io import BytesIO
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from scipy.ndimage import binary_fill_holes, label

from cueshift.core.reference_vision import (
    inspect_scene,
    masks,
    opposite,
    points,
    square,
    visible,
    xy,
)

OUTPUT = REPO_ROOT / "runs" / "gpt-precision3" / "feasibility.json"
SETTLE = "wait 8"
GRIP = "z 20"
DROP = "z 22"
RAISE = "z 185"


def biggest(mask):
    labels, n = label(mask)
    if not n:
        raise ValueError("Missing visible color")
    return labels == np.argmax(np.bincount(labels.ravel())[1:]) + 1


def horizon(disk):
    """Estimate a tabletop vanishing row from one projected circular pad.

    For a camera with zero roll the shear of horizontal ellipse chords is
    the horizontal offset of the ellipse center from the principal point
    divided by its distance to the vanishing row. Reject nearly vertical,
    clipped or otherwise unreliable estimates.
    """
    y, x = np.where(disk)
    dx = x.mean() - (disk.shape[1] - 1) / 2
    shear = np.mean((x - x.mean()) * (y - y.mean())) / max(1, y.var())
    if abs(dx) < 10 or abs(shear) < .01:
        return None
    row = y.mean() - dx / shear
    return row if -3000 < row < 0 else None


def planar_center(region, row=None, inverted=False):
    """Project an area centroid instead of taking the center of a silhouette.

    A screen sample represents physical area proportional to depth cubed.
    Reprojection of its planar coordinates contributes one extra depth factor.
    On a horizontal plane, depth is proportional to 1/(y - horizon). The
    unknown scale cancels. Pixel centers have a half-pixel raster offset.
    """
    y, x = np.where(region)
    if not len(x):
        raise ValueError("No visible pixels")
    weight = None if row is None else (y - row) ** -4.0
    u, v = (int(round(np.average(a, weights=weight) + .5)) for a in (x, y))
    return (319 - u, 319 - v) if inverted else (u, v)


def top_mask(r, g, b):
    # Keep the illuminated horizontal face, excluding the darker side walls.
    return binary_fill_holes((b > 195) & (b > 1.5 * g) & (b > 1.5 * r))


def color_disk(rgb, color):
    r, g, b = rgb
    if color == "yellow":
        return biggest((r > 185) & (g > 160) & (b < 100))
    main, other = (r, g) if color == "red" else (g, r)
    return biggest((main > 110) & (main > 1.5 * other) & (main > 1.5 * b))


class Operator:
    def __init__(self, brief, picture, fingers, send):
        self.brief = brief
        self.picture = picture
        self.fingers = fingers
        self.send = send

    def rgb(self, inverted=False):
        with Image.open(BytesIO(self.picture())) as image:
            rgb = np.asarray(image.convert("RGB"), dtype=np.int16)
        if inverted:
            rgb = rgb[::-1, ::-1]
        return rgb.transpose(2, 0, 1)

    def move(self, *args):
        self.send("program", *args)

    def pick(self, pixel, yaw=None):
        if yaw is None:
            self.move("open", xy(pixel), GRIP)
            self.move(SETTLE, "close", RAISE)
        else:
            self.move(f"yaw {yaw}", "open", xy(pixel))
            self.move(GRIP, SETTLE, "close")
            self.move(RAISE, "wait 14")

    def loaded(self):
        return .015 < self.fingers() < .062

    def place(self, pixel, *, sticky=False):
        self.move(xy(pixel), DROP, SETTLE)
        if sticky:
            self.move("open")
            if self.fingers() > .07:
                self.move(RAISE, "wait 25")
                return
        self.move("open", RAISE, "wait 25")


def dispatch(op):
    ticket, named, amendment, shift = re.search(
        r"Ticket: (HOLD|RELEASE) (mine|guest)\. Amendment: (signed|unsigned)\. Shift: (day|night)",
        op.brief,
    ).groups()
    guest = (ticket == "HOLD") ^ (named == "guest") ^ (amendment == "signed")
    take, keep = ("guest", "mine") if guest else ("mine", "guest")
    color = "red" if guest ^ (shift == "night") else "green"
    desk = points(op.picture())
    disk = color_disk(op.rgb(), color)
    vanishing = horizon(disk)
    destination = planar_center(disk, vanishing)
    info = op.brief if "Mine bears" in op.brief else op.send("ask", "owner_mark")
    mine = "yellow" if "yellow spot" in info else "white"
    op.send("manifest", take, 1, keep, color)
    if "gray" in desk:
        op.send("observe", "hand")
        vanishing = None  # overhead view
    x, y = points(op.picture())[opposite(mine) if guest else mine]
    regions, _ = label(top_mask(*op.rgb()))
    target = regions[y, x]
    # A dot touching the silhouette may not be enclosed by blue pixels.
    pick = planar_center(regions == target, vanishing) if target else (x, y)
    op.pick(pick)
    if "gray" in desk:
        op.send("observe", "desk")
    op.place(destination)


def sense(op):
    desk = visible(op.picture())
    inverted = desk["blue"][0][1][1] < 160
    native = op.rgb(inverted)
    disks = {c: color_disk(native, c) for c in ("red", "green")}
    row = horizon(max(disks.values(), key=lambda a: a.sum()))
    pads = {c: planar_center(d, row, inverted) for c, d in disks.items()}
    pickup = planar_center(biggest(top_mask(*native)), row, inverted)
    right = pads["red"][0] > 159
    side = "left" if right != inverted else "right"
    op.send("register", side, square(desk), *pads["red"])
    op.send("observe", "hand")
    wrist = visible(op.picture())
    candidates = sorted(p for area, p in wrist["gray"] if 2200 < area < 5800)
    reversed_order = inverted != (wrist["blue"][0][1][1] < 160)
    op.send("track", *candidates[int(right ^ reversed_order)])
    op.send("observe", "desk")
    op.pick(pickup)
    # Clear the view of the beacon before choosing the actual landing spot.
    op.move(xy(pads["red"]))
    current = square(visible(op.picture()))
    if current == "red":
        # Already over this target. A new click would hit the gripper.
        op.move(DROP, SETTLE)
        op.move("open", RAISE, "wait 25")
    else:
        op.place(pads[current])


def feedback(op):
    disk = color_disk(op.rgb(), "yellow")
    row = horizon(disk)
    for _ in range(3):
        op.pick(planar_center(biggest(top_mask(*op.rgb())), row))
        op.move("wait 14")
        if op.loaded():
            break
    op.place(planar_center(disk, row), sticky=True)


def route(op):
    order, jaw, safe = inspect_scene(op)
    requested = re.search(r"centerline of the (upper|lower) red post", op.brief)[1]
    op.send("forecast", "clear" if requested == safe else "hit")
    best = {}

    def survey():
        view = masks(op)
        for dock in ("yellow", "cyan"):
            if view[dock].any():
                region = biggest(view[dock])
                if dock not in best or region.sum() > best[dock].sum():
                    best[dock] = region
        return view

    for item in order:
        dock = "cyan" if item == "orange" else "yellow"
        yaw = 0 if item == "orange" else (32 if jaw == "slash" else -32)
        for _ in range(2):
            scene = survey()
            row = horizon(max(best.values(), key=lambda a: a.sum()))
            op.pick(planar_center(biggest(scene[item]), row), yaw)
            survey()
            if op.loaded() or item == "orange":
                break
        if item == "blue":
            r, g, b = op.rgb()
            lab, n = label((r > 210) & (g < 40) & (b < 40))
            caps = sorted(
                (planar_center(lab == i) for i in range(1, n + 1) if (lab == i).sum() > 45),
                key=lambda p: p[1],
            )
            op.move("z 150", xy(caps[0 if safe == "upper" else -1]))
        view = survey()
        point = planar_center(best[dock], horizon(best[dock]))
        if not view[dock][point[1], point[0]]:
            op.move("z 250")
            survey()
            point = planar_center(best[dock], horizon(best[dock]))
        op.place(point)


POLICY = {"dispatch": dispatch, "sense": sense, "feedback": feedback, "route": route}


def trial(family, variant, seed):
    task_type = import_module("cueshift.free16.free_" + family).Task
    with TemporaryDirectory() as folder, closing(task_type(variant, seed, Path(folder))) as task:
        actions = []

        def send(name, *args):
            if task.turn >= task.budget:
                raise TimeoutError("request limit")
            task.turn += 1
            actions.append({"name": name, "args": list(args)})
            if name == "finish":
                task.end()
                task.c.act("finish")
            else:
                return task.step(name, list(args))

        def finger_span():
            return sum(abs(v) for v in task.c.state["fingers"])

        operator = Operator(task.prompt(), task.picture, finger_span, send)
        failure = None
        try:
            POLICY[family](operator)
            send("finish")
        except (ValueError, TimeoutError, IndexError, KeyError, AssertionError) as exc:
            # Keep failed trials in the same denominator. No retries or tuning.
            failure = type(exc).__name__
            task.exhaust()

        # Explicit terminal boundary: no further commands or feedback.
        from cueshift.precision16.precision_judge import miss_mm

        return dict(family=family, variant=variant, seed=seed, physical=bool(task.c.success()),
                    mm=float(miss_mm(task, family)), calls=len(actions), actions=actions,
                    finished=bool(task.c.finished), policy_error=failure)


def main():
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    if OUTPUT.exists():
        raise FileExistsError("Refusing to replace the completed feasibility set")
    rows = []
    for family, variant, seed in product(POLICY, "AB", (74, 75)):
        rows.append(trial(family, variant, seed))
        print("Completed", family, variant, seed, flush=True)
    OUTPUT.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("Physical", sum(r["physical"] for r in rows),
          "within 3 mm", sum(r["physical"] and r["mm"] <= 3 for r in rows))


if __name__ == "__main__":
    main()
