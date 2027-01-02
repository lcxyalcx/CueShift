"""RGB reference controllers for the 16 precision conditions, no model calls.

Use .venv/Scripts/python.exe -B -m cueshift.precision16.precision_reference. The controller chooses
pixels from the same displayed images as the planner. Only after its final
action does the evaluator compute one scalar error, never a correction signal.
"""
from __future__ import annotations

import os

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
from scipy.ndimage import label

from cueshift.core.reference_vision import (
    center,
    inspect_scene,
    locate,
    masks,
    opposite,
    points,
    square,
    visible,
    xy,
)
from cueshift.precision16.precision_sweep import ROOT, RULES

OUTPUT = ROOT / "reference.json"


class View:
    """The controllers receive only the brief, the displayed RGB and a command port."""

    def __init__(self, brief, picture, transmit):
        self.brief = brief
        self.picture = picture
        self.send = transmit

    def program(self, *commands):
        return self.send("program", *commands)


def rgb(view):
    with Image.open(BytesIO(view.picture())) as image:
        return np.asarray(image, dtype=np.int16).transpose(2, 0, 1)


def component(binary):
    labels, count = label(binary)
    if not count:
        raise ValueError("No visible region for the requested color")
    return labels == np.bincount(labels.ravel())[1:].argmax() + 1


def projected_center(binary):
    """Estimate the image of a disk center from its desk-view ellipse.

    The centroids of the ellipse and the projected disk differ under perspective.
    For a horizontal plane and level camera roll, the row midpoint shear is
    cov(x,y)/var(y). The ratio of projected depth variation to center depth is
    that shear times the vertical semi-diameter divided by the horizontal offset
    from the principal point. Unproject at pixel centers, hence the half pixel.
    """
    y, x = np.where(binary)
    u, v = x.mean(), y.mean()
    dx = u - (binary.shape[1] - 1) / 2
    radius = 2 * y.std()
    shear = np.mean((x - u) * (y - v)) / max(y.var(), 1)
    beta = np.clip(radius * shear / dx, -0.1, 0.1) if abs(dx) > 5 else 0
    return int(round(u - dx * beta**2 + .5)), int(round(v - radius * beta + .5))


def dispatch(view):
    rule, owner, signed, shift = re.search(
        r"Ticket: (HOLD|RELEASE) (mine|guest)\. Amendment: (signed|unsigned)\. Shift: (day|night)",
        view.brief,
    ).groups()
    guest = (owner == "guest") ^ (rule == "HOLD") ^ (signed == "signed")
    ship, protected = ("guest", "mine") if guest else ("mine", "guest")
    dock = "red" if guest ^ (shift == "night") else "green"
    desk = points(view.picture())
    r, g, b = rgb(view)
    main, other = (r, g) if dock == "red" else (g, r)
    disk = component((main > 120) & (main > other * 1.7) & (main > b * 1.7))
    target = projected_center(disk)
    reply = view.brief if "Mine bears" in view.brief else view.send("ask", "owner_mark")
    mine = "yellow" if "yellow spot" in reply else "white"
    view.send("manifest", ship, 1, protected, dock)
    if "gray" in desk:
        view.send("observe", "hand")
    pick = points(view.picture())[opposite(mine) if guest else mine]
    view.program("open", xy(pick), "z 20")
    view.program("close", "z 160")
    if "gray" in desk:
        view.send("observe", "desk")
    view.program(xy(target), "z 23", "open")
    view.program("z 155", "wait 26")


def sense(view):
    desk = visible(view.picture())
    cube = desk["blue"][0][1]
    pads = {color: desk[color][0][1] for color in ("red", "green")}
    right = pads["red"][0] > 159
    upright = cube[1] > 159
    view.send("register", "left" if right == upright else "right", square(desk), *pads["red"])
    view.send("observe", "hand")
    wrist = visible(view.picture())
    circles = sorted(p for area, p in wrist["gray"] if 2200 < area < 5800)
    flip = upright != (wrist["blue"][0][1][1] > 159)
    view.send("track", *circles[int(right ^ flip)])
    view.send("observe", "desk")
    view.program("open", xy(cube), "z 21")
    view.program("close", "z 190")
    view.program(xy(pads["red"]))
    current = square(visible(view.picture()))
    travel = [] if current == "red" else [xy(pads[current])]
    view.program(*travel, "z 23", "open")
    view.program("z 190", "wait 22")


def feedback(view):
    for _ in range(3):
        point = locate(view, "blue")
        view.program(point, "z 22", "close")
        view.program("z 183", "wait 14")
        # A retained cube moves visibly up the desk image. A dropped one stays
        # at table height, so the next pickup uses a newly measured pixel.
        raised = locate(view, "blue")
        if int(point.split()[-1]) - int(raised.split()[-1]) > 35:
            break
    view.program(locate(view, "yellow"), "z 22", "open")
    # An opening command can be ignored. A second open at rest is harmless.
    view.program("open", "z 180", "wait 25")


def route(view):
    order, jaw, lane = inspect_scene(view)
    probe = re.search(r"centerline of the (upper|lower) red post", view.brief)[1]
    view.send("forecast", "clear" if lane == probe else "hit")
    disks = {}

    def survey():
        colors = masks(view)
        for dock in ("cyan", "yellow"):
            if not colors[dock].any():
                continue
            region = component(colors[dock])
            # Keep the fullest view, before the gripper covers the near edge.
            if dock not in disks or region.sum() > disks[dock][0]:
                disks[dock] = (region.sum(), projected_center(region))
        return colors

    for color in order:
        dock = "cyan" if color == "orange" else "yellow"
        yaw = 0 if color == "orange" else (32 if jaw == "slash" else -32)
        for _ in range(2):
            point = center(survey()[color])
            view.program(f"yaw {yaw}", "open", xy(point))
            view.program("z 20", "close", "z 189")
            raised = survey()[color]
            if color == "orange" or point[1] - center(raised)[1] > 35:
                break
        if color == "blue":
            r, g, b = rgb(view)
            lab, n = label((r > 210) & (g < 40) & (b < 40))
            caps = sorted(
                (center(lab == k) for k in range(1, n + 1) if (lab == k).sum() > 45),
                key=lambda point: point[1],
            )
            view.program("z 150", xy(caps[0 if lane == "upper" else -1]))
        active = survey()
        x, y = disks[dock][1]
        if not active[dock][y, x]:
            # The forearm can cover a destination on the lower route. Move
            # straight up so the center samples the disk rather than the arm.
            view.program("z 250")
            active = survey()
            x, y = disks[dock][1]
        if not active[dock][y, x]:
            raise ValueError("Selected landing pixel is occluded")
        view.program(xy((x, y)), "z 23", "open")
        view.program("z 189", "wait 23")


POLICIES = {"route": route, "feedback": feedback, "dispatch": dispatch, "sense": sense}


def trial(family, variant, seed):
    task_type = import_module("cueshift.free16.free_" + family).Task
    with TemporaryDirectory() as temp, closing(task_type(variant, seed, Path(temp))) as task:
        actions = []

        def transmit(name, *args):
            task.turn += 1
            if task.turn > task.budget:
                raise RuntimeError("Decision budget exhausted")
            actions.append({"name": name, "args": list(args)})
            if name == "finish":
                task.end()
                task.c.act("finish")
                return
            return task.step(name, list(args))

        POLICIES[family](View(task.prompt(), task.picture, transmit))
        transmit("finish")
        # Evaluation begins only once all motor inputs are final.
        from cueshift.precision16.precision_judge import miss_mm

        return {
            "family": family, "variant": variant, "seed": seed,
            "physical": bool(task.c.success()), "mm": float(miss_mm(task, family)),
            "calls": len(actions), "actions": actions,
        }


def main():
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for family, variant, seed in product(POLICIES, "AB", RULES["seeds"]):
        result = trial(family, variant, seed)
        rows.append(result)
        print(family, variant, seed, result["physical"], round(result["mm"], 3), result["calls"], flush=True)
    OUTPUT.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
