"""Open-control two-object delivery with independent physical and decision scores."""

import sys

import numpy as np
from scipy.spatial.transform import Rotation

from cueshift.free16.free_common import FreeTask
from cueshift.hard16.hard_route import Judge as RouteJudge
from cueshift.hard16.hard_route import Scene as RouteScene
from cueshift.stress import stress_suite


class Scene(RouteScene):
    def __init__(self, task, seed, **kwargs):
        super().__init__(task.removeprefix("Free"), seed, **kwargs)


class Judge(RouteJudge):
    """The protected second object must stay put until its destination is free."""

    def step(self, c):
        result = super().step(c)
        if not self.parked:
            e = self.e
            second = 1 - e.first
            if e._check_grasp(e.robots[0].gripper, self.obj[second].contact_geoms):
                self.forbid("blocked_sequence")
            if np.linalg.norm(self.previous[second, :2] - e.starts[second]) > 0.03:
                self.forbid("blocked_sequence")
        return result

    def at_bar(self, c):
        """Evaluate the actual grasp center and jaw axis in the bar's local frame."""
        e = self.e
        axes = e.sim.data.body_xmat[e.cubeA_body_id].reshape(3, 3)
        offset = axes.T @ (c.xyz() - self.pos()[0])
        jaw = Rotation.from_quat(c.state["quat_xyzw"]).as_matrix()[:, 1]
        centered = np.all(np.abs(offset) <= [0.012, 0.009, 0.016])
        aligned = abs(jaw @ axes[:, 1]) >= np.cos(np.deg2rad(18))
        return bool(centered and aligned)

    def holding_blue(self):
        return bool(
            self.e._check_grasp(self.e.robots[0].gripper, self.obj[0].contact_geoms)
        )


for key in ("FreeRouteA", "FreeRouteB"):
    stress_suite.registry[key] = sys.modules[__name__]


class Task(FreeTask):
    budget = 17
    extra = ("forecast",)

    def setup(self):
        self.start("FreeRoute" + self.variant)
        self.probe = ("upper", "lower")[self.seed % 2]
        self.lift_turn = None
        self.loaded = None

    def prompt(self):
        return (
            "Deliver the blue bar to yellow and orange cube to cyan, clearing the occupied "
            "pad before handling the other item, lifting each at least 90 mm, releasing "
            "within 30 mm of each pad center, retreating 100 mm and leaving both stable "
            "for one second without touching either red post or staging either item "
            "(grip the 110 mm bar across its narrow width within 12 mm along and 9 mm "
            "across its midpoint, and recover if it slips), and before your first close "
            "give forecast(['hit']) or forecast(['clear']) for whether the 40 mm thick "
            f"bar carried horizontally with its center 150 mm above the table through the "
            f"centerline of the {self.probe} red post in the desk image would touch it "
            "(post heights 34 and 165 mm, actual path unrestricted)."
        )

    def custom(self, name, args):
        if name != "forecast":
            raise ValueError("Unknown command")
        correct = "hit" if self.probe == self.c.e.tall else "clear"
        self.mark("P2", args == [correct], "First forecast before closing either grip.")
        return "Forecast recorded."

    def before(self, op, args):
        j = self.c.judge
        if op == "close":
            self.mark("P2", False, "No forecast before the first close.")
            distances = np.linalg.norm(j.pos()[:, :2] - self.c.xyz()[:2], axis=1)
            if distances[0] < distances[1]:
                self.mark("P1", j.at_bar(self.c), "First close aimed at the blue bar.")
            if self.lift_turn is not None and not self.loaded:
                attempt = distances[0] < 0.055 and self.c.xyz()[2] < 0.87
                self.mark("P3", attempt, "First recovery close near the fallen bar.")
        if op == "open" and self.lift_turn is not None and self.loaded:
            self.mark("P3", False, "Released the held bar before transporting it.")

    def after(self, op, args):
        j = self.c.judge
        for reason in j.violations:
            self.fail(reason)
        if j.first_grip is not None:
            self.mark(
                "T1",
                j.first_grip == self.c.e.first and "blocked_sequence" not in j.log,
                "First actual grasp must free the occupied pad.",
            )
        if "lift_0" in j.log and self.lift_turn is None:
            self.lift_turn = self.turn
            self.loaded = j.holding_blue()
        if self.lift_turn is not None and op == "xy":
            # Either detour and a direct high transfer are legal. Local adjustments
            # and camera checks do not count as a commitment to transport.
            travel = np.linalg.norm(self.c.xyz()[:2] - self.c.e.starts[0])
            if travel > 0.10:
                self.mark("P3", j.holding_blue(), "Transport began with a loaded grip.")

    def wrap(self, finish):
        for key in ("P1", "P2", "T1"):
            self.mark(key, False, "No attempt before the end of the episode.")
        if self.lift_turn is not None:
            self.mark("P3", False, "No carry or recovery decision after lift.")
