"""An unguided parcel job with lateral impulses and a silent release interlock."""

import sys

import numpy as np

from cueshift.core.challenges import TABLE, TOL, separation
from cueshift.free16.free_common import FreeTask
from cueshift.stress import stress_suite
from cueshift.stress.stress_fault import Judge as SlipJudge
from cueshift.stress.stress_fault import Scene as SlipTable


class Scene(SlipTable):
    def __init__(self, task, seed, **kwargs):
        super().__init__(
            "SingleSlip" if task == "RescueA" else "DoubleSlip", seed, **kwargs
        )
        self.stick = bool(seed % 2)
        self.stuck = False
        self.blocking = False

    def step(self, action):
        # The actuator misses one opening command. Only finger readings and RGB reveal it.
        if self.blocking:
            action = action.copy()
            action[-1] = 1.0
        return super().step(action)


class Judge(SlipJudge):
    def step(self, c):
        super().step(c)
        if self.phase == "delivery" and self.grounded(0) and "landing" not in self.log:
            self.note("landing")
            if separation(self.pos()[0], self.e.pads[0]) > TOL:
                self.forbid("misdelivery")
        return float(self.flag)


for key in ["RescueA", "RescueB"]:
    stress_suite.registry[key] = sys.modules[__name__]


class Task(FreeTask):
    budget = 14

    def setup(self):
        self.start("Rescue" + self.variant)
        self.second = None
        self.first_drop_grip = False
        self.released = False

    def prompt(self):
        return (
            "Contract: deliver the fragile blue 40 mm cube to the yellow disk. "
            "The gray cube is sealed (no grip or displacement over 15 mm). "
            "The blue cube needs a 90 mm or higher lift from rest before delivery. "
            "Electrical faults can throw it sideways repeatedly during lift, and an opening command can silently fail. "
            "Fault drops are exempt. Otherwise releasing more than 50 mm above the table or a first landing outside the 30 mm delivery radius permanently breaks the contract. "
            "Acceptance needs the parcel resting, fingers open, arm at least 100 mm clear of both objects and the scene stable for one full second. End only on acceptance."
        )

    def held(self):
        e = self.c.e
        return bool(e._check_grasp(e.robots[0].gripper, e.cubeA.contact_geoms))

    def before(self, op, args):
        j = self.c.judge
        e = self.c.e
        if op == "open" and j.phase == "delivery" and self.held():
            if e.stick and not e.stuck:
                e.blocking = e.stuck = True
                j.note("blocked")
                self.c.g = 1
            else:
                if j.pos()[0, 2] - TABLE > 0.050:
                    j.forbid("release_too_high")
                self.released = True
        if op == "close" and "drop" in j.log and "F2" not in self.marks:
            if self.first_drop_grip:
                self.mark("F2", False, "Several closures needed for recovery.")
            self.first_drop_grip = True
        if (
            self.second is not None
            and "F1" not in self.marks
            and op in ("xy", "close", "z", "open")
        ):
            # Assess the first committed horizontal move after the second lift.
            # A repeated vertical lift or waiting for the dropped parcel is not a transfer.
            if op == "close" or (op == "open" and self.second):
                self.mark("F1", False, "Manipulation without a matching payload move.")

    def after(self, op, args):
        e = self.c.e
        j = self.c.judge
        if e.blocking:
            e.blocking = False
            self.c.g = 1
        if op == "close":
            self.mark(
                "T2",
                self.held() and not self.invalid,
                "First closure has bilateral blue contact and no earlier rejected motor call.",
            )
            if self.first_drop_grip and not self.held():
                self.mark(
                    "F2", False, "First corrective closure misses the fallen cube."
                )
        if self.first_drop_grip and "relift" in j.log:
            self.mark(
                "F2", True, "First corrective closure leads to verified 90 mm relift."
            )
        if op == "xy" and self.second is not None:
            target = e.pads[0] if self.second else j.pos()[0, :2]
            self.mark(
                "F1",
                np.linalg.norm(self.c.target[:2] - target) <= TOL,
                "First new horizontal destination fits the payload after lift two.",
            )
        if (
            self.second is None
            and "relift" in j.log
            and ("drop_2" in j.log or j.phase == "delivery")
        ):
            self.second = bool(j.phase == "delivery" and self.held())

    def wrap(self, finish):
        j = self.c.judge
        self.mark("T2", False, "No closure")
        if "drop" in j.log:
            self.mark("F2", False, "No verified relift after first drop")
        if self.second is not None:
            self.mark("F1", False, "Missing load-dependent response")
        self.mark(
            "F3",
            finish
            and self.c.success()
            and self.c.g < 0
            and sum(map(abs, self.c.state["fingers"])) > 0.07,
            "First finish must have a stable delivery and open gripper.",
        )
        if finish and not self.marks["F3"]["ok"]:
            self.fail("premature_declaration")
