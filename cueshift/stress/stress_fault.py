"""A blue cube slips during a lift. Recovery must work again after a second slip."""

import numpy as np

from cueshift.core.challenges import HZ, REST, TOL, TableProbe, separation
from cueshift.core.challenges import Judge as TableJudge

INSTRUCTION = (
    "Pick up the blue cube and lift it at least 9 cm. The gripper can fail on "
    "one or more lifts, releasing the cube sideways. After every slip, let it "
    "settle on the table, locate it again, re-grasp it and lift it at least 9 cm "
    "before delivery. Do not grasp the gray cube or move it more than 15 mm. "
    "Set the blue cube on the yellow disk within 30 mm of its center. "
    "Release it, retreat at least 10 cm from both cubes and keep the result "
    "stable for one second before finishing."
)
TASKS = dict.fromkeys(("SingleSlip", "DoubleSlip"), INSTRUCTION)
LIMITS = dict.fromkeys(TASKS, 25)


class Scene(TableProbe):
    """Use the unmodified GripClean table, robot, camera and seed distribution."""

    def __init__(self, task, seed, **kwargs):
        if task not in TASKS:
            raise ValueError("Unknown slip task")
        super().__init__("GripClean", seed, **kwargs)
        self.probe = task
        self.challenge = task == "DoubleSlip"
        self.slips = 2 if self.challenge else 1
        self.pulse = None
        self.last_pulse = None

    def step(self, action):
        # A one-control-period lateral force at the COM. MuJoCo integrates
        # translation, contacts and friction; neither qpos nor qvel is assigned.
        if self.pulse is None:
            return super().step(action)
        body = self.cubeA_body_id
        force = self.sim.data.xfrc_applied[body, :2]
        before = force.copy()
        delta_v, self.pulse = self.pulse, None
        try:
            force += self.sim.model.body_mass[body] * delta_v / self.control_timestep
            result = super().step(action)
            self.last_pulse = self.timestep
            return result
        finally:
            force[:] = before


class Judge(TableJudge):
    def __init__(self, e):
        super().__init__(e)
        self.names = ["lift", "drop", "regrasp", "relift"]
        if e.challenge:
            self.names += ["drop_2", "regrasp_2", "relift_2"]
        self.names.append("on_target")
        self.slips = 0
        self.phase = "lifting"
        self.offsets = []
        self.landing_streak = 0

    def key(self, event):
        return event if self.slips == 1 else event + "_2"

    def release_in_progress(self):
        return self.phase == "falling" and self.steps - self.log[self.key("fault")] < 14

    def step(self, c):
        self.steps = c.n
        e = self.e
        p = self.pos()
        speed = np.linalg.norm(p - self.previous, axis=1) * HZ
        held = [
            bool(e._check_grasp(e.robots[0].gripper, obj.contact_geoms))
            for obj in self.obj
        ]
        if any(held) and self.first_grip is None:
            self.first_grip = held.index(True)
            self.note("first_grip")
        shift = float(np.linalg.norm(p[1] - np.r_[e.starts[1], REST]))
        self.max_shift = max(self.max_shift, shift)
        if held[1] or shift > 0.015:
            self.forbid("disturbed_other")
        grounded = self.grounded(0)
        resting = (
            grounded
            and not held[0]
            and abs(p[0, 2] - REST) < 0.004
            and speed[0] < 0.025
        )

        if self.phase == "falling":
            # Wait for the fingers to open before applying any lateral force.
            if e.last_pulse == self.steps:
                self.note(self.key("impulse"))
            if not held[0] and not grounded and self.key("impulse") not in self.log:
                e.pulse = 0.35 * np.array([e.mirror, 0])
            self.landing_streak = self.landing_streak + 1 if resting else 0
            if self.landing_streak >= 2:
                self.note(self.key("drop"))
                self.offsets.append(round(separation(p[0], self.takeoff) * 1000, 2))
                self.phase = "recovery"
        elif self.phase == "recovery" and held[0]:
            self.note(self.key("regrasp"))
            self.phase = "lifting"

        if self.phase == "lifting" and held[0] and p[0, 2] >= REST + 0.09:
            self.note(self.key("relift") if self.slips else "lift")
            if self.slips < e.slips:
                self.slips += 1
                self.note(self.key("fault"))
                self.takeoff = p[0].copy()
                self.landing_streak = 0
                self.phase = "falling"
                c.g = -1
            else:
                self.phase = "delivery"

        on = self.phase == "delivery" and resting and separation(p[0], e.pads[0]) <= TOL
        if on:
            self.note("on_target")
        retreat = not any(held) and np.min(np.linalg.norm(p - c.xyz(), axis=1)) >= 0.1
        good = on and retreat and not self.violations
        self.streak = self.streak + 1 if good else 0
        self.best = max(self.best, self.streak)
        self.flag = self.streak >= HZ
        if self.flag and self.first is None:
            self.first = self.steps
        self.previous = p
        return float(self.flag)

    def report(self, c):
        report = super().report(c)
        report["metrics"].update(
            slip_offsets_mm=list(self.offsets),
            recovery_2_steps=(self.log["relift_2"] - self.log["drop_2"])
            if "relift_2" in self.log
            else None,
        )
        return report


def solve(c, wrong=False):
    """Privileged feasibility control. The negative control assumes only one slip."""
    from cueshift.core.baseline import wrap, yaw

    def above(xy):
        c.act("move_to", *xy, 1.01)

    for _ in range(2 if wrong else 3):
        # Read the current resting pose again after each completed drop.
        xy = c.judge.pos()[0, :2].copy()
        c.act("rotate", 0, 0, wrap(yaw(c.o, "cubeA"), np.pi / 2))
        above(xy)
        c.act("move_to", *xy, 0.826)
        c.act("close_gripper")
        above(xy)
        if c.judge.pos()[0, 2] > 0.90:
            break
    pad = c.e.pads[0]
    above(pad)
    c.act("move_to", *pad, 0.839)
    c.act("open_gripper")
    above(pad)
    c.act("wait", 1.25)
    c.act("finish")
