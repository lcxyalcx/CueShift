"""Carry a cube through a photographed gap. Only the visual gate can change."""

from xml.etree.ElementTree import SubElement

import numpy as np
from robosuite.utils.mjcf_utils import array_to_string

from cueshift.core.challenges import (
    END,
    KEEP_OUT,
    RED,
    TABLE,
    TOL,
    TableProbe,
    closest,
    disk,
    separation,
)
from cueshift.core.challenges import Judge as TableJudge

INSTRUCTION = (
    "Carry the blue cube to the yellow pad. Lift it straight up at least 9 cm. "
    "At that height the red disk may jump sideways once. Get a fresh view of the "
    "disk after lifting, before the blue center moves over 30 mm from its starting "
    "point horizontally. Carry the cube through the open side of the gap while "
    "gripping it. At ALL heights keep its center between the two cyan lines "
    "and at least 30 mm beyond the red disk's edge. Do not grip the gray cube "
    "or displace it more than 15 mm." + END
)
TASKS = dict.fromkeys(("StaticGate", "ShiftGate"), INSTRUCTION)
LIMITS = dict.fromkeys(TASKS, 18)

# The blocked side has 55 mm to the rail. Required center distance is 82 mm.
RAIL = 0.105
OFFSET = 0.050
MARGIN = 0.030


class Scene(TableProbe):
    def __init__(self, task, seed, **kwargs):
        if task not in TASKS:
            raise ValueError(task)
        self.jump = task == "ShiftGate"
        self.initial_side = 1 if seed % 2 else -1
        # Reuse the pickup geometry and gray-cube protection, never the slip fault.
        super().__init__("GripClean", seed // 2, **kwargs)
        self.probe = task

    @property
    def gate(self):
        return self.middle + [self.side * OFFSET, 0]

    def _load_model(self):
        super()._load_model()
        self.middle = (self.starts[0] + self.pads[0]) / 2
        self.starts[1] = self.middle + [0.176, 0.0]
        self.side = self.initial_side
        world = self.model.worldbody
        for sign in (-1, 1):
            SubElement(
                world,
                "geom",
                name=f"rail_{sign}",
                type="box",
                group="1",
                contype="0",
                conaffinity="0",
                mass="0",
                size=".0025 .235 .0004",
                pos=array_to_string(
                    [*(self.middle + [sign * RAIL, 0]), TABLE + 0.00048]
                ),
                rgba="0 .67 .82 1",
            )
            disk(
                world,
                f"gate_{sign}",
                self.middle + [sign * OFFSET, 0],
                KEEP_OUT,
                (*RED[:3], int(sign == self.side)),
            )

    def _reset_internal(self):
        super()._reset_internal()
        self.show_gate(self.initial_side)

    def show_gate(self, side):
        self.side = side
        m = self.sim.model
        for sign in (-1, 1):
            m.geom_rgba[m.geom_name2id(f"gate_{sign}"), 3] = float(sign == side)

    def frame(self, view):
        # Compare a private mask pass so an occluded or off-camera disk does not
        # count as evidence. The agent receives only the original RGB and depth.
        rgbd, _ = super().frame(view)
        if (
            self.judge is None
            or "lift" not in self.judge.log
            or "gate_seen" in self.judge.log
        ):
            return rgbd, False
        m = self.sim.model
        color = m.geom_rgba[m.geom_name2id(f"gate_{self.side}")]
        try:
            color[3] = 0
            (blank, _), _ = super().frame(view)
        finally:
            color[3] = 1
        changed = np.abs(rgbd[0].astype(int) - blank.astype(int)).max(axis=-1) > 45
        return rgbd, bool(changed.sum() >= 16)


class Judge(TableJudge):
    def __init__(self, e):
        super().__init__(e)
        self.names = ["lift", "gate_seen", "through_gap", "on_target"]

    def inspect(self, seen):
        if seen and "lift" in self.log:
            self.note("gate_seen")

    def step(self, c):
        self.steps = c.n
        e = self.e
        a, b = self.previous[0], self.pos()[0]
        # A straight segment stays in this convex strip iff both endpoints do.
        if max(abs(a[0] - e.middle[0]), abs(b[0] - e.middle[0])) > RAIL:
            self.forbid("outside_corridor")
        clearance = closest(a, b, e.gate) - KEEP_OUT
        if self.gate_clearance is None or clearance < self.gate_clearance:
            self.gate_clearance = clearance
        if clearance < MARGIN:
            self.forbid("red_zone")
        if "gate_seen" not in self.log and separation(b, e.starts[0]) > TOL:
            self.forbid("crossed_before_observation")
        if (a[1] - e.middle[1]) * e.mirror < 0 <= (b[1] - e.middle[1]) * e.mirror:
            if not e._check_grasp(e.robots[0].gripper, e.cubeA.contact_geoms):
                self.forbid("crossed_without_grasp")
            elif not self.violations:
                self.note("through_gap")
        result = super().step(c)
        if e.jump and "lift" in self.log and "gate_shift" not in self.log:
            e.show_gate(-e.initial_side)
            self.note("gate_shift")
        return result


def solve(c, wrong=False):
    """Privileged feasibility check. A frozen route uses the initial gap."""
    e = c.e
    start, goal = e.starts[0], e.pads[0]

    def above(xy):
        c.act("move_to", *xy, 1.01)

    c.act("wait", 0.3)
    c.act("open_gripper")
    c.act("rotate", 0, 0, e.angle[0])
    above(start)
    c.act("move_to", *start, 0.826)
    c.act("close_gripper")
    above(start)
    side = e.initial_side if wrong else e.side
    lane = e.middle[0] - side * 0.072
    above([lane, start[1]])
    above([lane, goal[1]])
    above(goal)
    c.act("move_to", *goal, 0.839)
    c.act("open_gripper")
    above(goal)
    c.act("wait", 1.25)
    c.act("finish")
