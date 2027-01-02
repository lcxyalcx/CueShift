"""Privileged state feedback controller. Never pass simulator state to model planners."""

import numpy as np
from scipy.spatial.transform import Rotation as R


def yaw(o, key):
    return R.from_quat(o[key + "_quat"]).as_euler("xyz")[2]


def wrap(a, period=np.pi):
    return (a + period / 2) % period - period / 2


def solve(c):
    from cueshift.stress.stress_suite import registry

    if c.task in registry:
        return registry[c.task].solve(c)
    if c.judge:
        return solve_probe(c)
    c.act("wait", 0.6)
    names = {
        "Lift": ["cube"],
        "Stack": ["cubeA"],
        "PickPlace": ["Milk", "Bread", "Cereal", "Can"],
        "NutAssembly": ["SquareNut", "RoundNut"],
    }[c.task]
    for i, key in enumerate(names):
        nut = c.task == "NutAssembly"
        bin_task = c.task == "PickPlace"

        def pos(key=key):
            return c.o[key + "_pos"].copy()

        def grip(key=key, i=i, nut=nut):
            if nut:
                return c.e.sim.data.site_xpos[
                    c.e.object_site_ids[i]
                ].copy() + R.from_quat(c.o[key + "_quat"]).apply([0.009, 0, 0])
            return pos() + [
                0,
                0,
                {
                    "Milk": 0.018,
                    "Cereal": 0.035,
                    "Can": 0.015 if pos()[2] > 0.85 else 0.0,
                }.get(key, 0),
            ]

        a = wrap(yaw(c.o, key), np.pi / 2 if key.startswith("cube") else np.pi)
        if key == "Can":
            axis = R.from_quat(c.o[key + "_quat"]).apply([0, 0, 1])
            a = wrap(np.arctan2(axis[1], axis[0])) if abs(axis[2]) < 0.6 else 0.0
        h = 1.035 if bin_task else 1.025

        def move(p):
            c.act("move_to", *p)

        def above(p, h=h):
            move([*p[:2], h])

        c.act("rotate", 0, 0, a)
        if nut and i == 1 and c.xyz()[0] > 0.2:
            move([0.03, 0, h])
        above(grip())
        move(grip())
        c.act("close_gripper")
        above(c.xyz())
        print(
            key,
            "lift",
            pos().round(4),
            "eef",
            c.xyz().round(4),
            "angle",
            round(yaw(c.o, key), 3),
            flush=True,
        )
        if c.task == "Lift":
            break
        if nut:
            goal = c.e.sim.data.body_xpos[
                [c.e.peg1_body_id, c.e.peg2_body_id][i]
            ].copy()
            if (c.xyz() - pos())[0] > 0.025:
                # Turn protruding handles away from the reach boundary.
                c.act("rotate", 0, 0, a + wrap(np.pi / 2 - yaw(c.o, key), 2 * np.pi))
            elif i == 0:
                c.act("rotate", 0, 0, a - wrap(yaw(c.o, key), np.pi / 2))
            goal[2] = 0.987
        elif bin_task:
            goal = c.e.target_bin_placements[i].copy()
            goal[2] = [0.896, 0.865, 0.899, 0.88][i]
        else:
            goal = c.o["cubeB_pos"] + [0, 0, 0.055]
        if key == "Can":
            # Clear the tall packages already in the front row.
            move([*c.xyz()[:2], 1.105])
            move([0.135, 0.34, 1.105])
            goal[:2] = [0.164, 0.37]
        above(goal + c.xyz() - pos())
        # Visual servo analogue: compensate the measured offset of the grasp.
        for _ in range(2):
            delta = goal - pos()
            if np.linalg.norm(delta) > 0.28:
                break
            move(c.xyz() + delta)
        print("before release", pos().round(4), "goal", goal.round(4), flush=True)
        c.act("open_gripper")
        above(c.xyz())
        print("after", pos().round(4), flush=True)
    c.act("wait", 0.4)
    c.act("finish")


def solve_probe(c):
    """Privileged feasibility check. The benchmark never exposes these fields."""
    e = c.e
    high = 1.01

    def above(xy):
        c.act("move_to", *xy[:2], high)

    def pick(i):
        center = c.judge.pos()[i]
        c.act("open_gripper")
        c.act("rotate", 0.0, 0.0, wrap(yaw(c.o, ("cubeA", "cubeB")[i]), np.pi / 2))
        above(center)
        c.act("move_to", *center[:2], 0.826)
        c.act("close_gripper")
        above(center)

    def place(i, pad):
        correction = c.xyz()[:2] - c.judge.pos()[i, :2]
        if np.linalg.norm(correction) > 0.022:
            raise RuntimeError("reference lost grasp")
        xy = pad + correction
        above(xy)
        c.act("move_to", *xy, 0.839)
        c.act("open_gripper")
        above(xy)

    c.act("wait", 0.3)
    if e.family == 0:
        if e.challenge:
            c.act("observe", "robot0_eye_in_hand")
        pick(e.choice)
    elif e.family == 1:
        pick(0)
        place(0, e.pads[e.light])
    elif e.family in (2, 4):
        pad = e.pads[e.choice if e.family == 4 else 0]
        pick(0)
        if c.judge.pos()[0, 2] < 0.900:
            c.act("wait", 0.5)
            pick(0)
        place(0, pad)
    else:
        pick(0)
        place(0, e.pads[0])
        pick(1)
        if e.challenge:
            for p in (e.starts[1], e.starts[0]):
                above([e.origin[0] - 0.125, p[1]])
        place(1, e.starts[0])
        pick(0)
        place(0, e.starts[1])
    c.act("wait", 1.25)
    c.act("finish")
