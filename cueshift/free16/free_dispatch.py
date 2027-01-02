"""Conditional parcel dispatch with low-level control and a static work order."""
import sys
from dataclasses import dataclass

import mujoco
import numpy as np

from cueshift.core.challenges import (
    GREEN,
    HZ,
    RED,
    REST,
    TOL,
    TableProbe,
    disk,
    separation,
)
from cueshift.core.challenges import Judge as TableJudge
from cueshift.free16.free_common import FreeTask
from cueshift.stress import stress_suite


@dataclass(frozen=True)
class Order:
    instruction: str
    named: str
    amended: bool
    night: bool
    customer_mark: str

    @property
    def ship_guest(self):
        return (self.named == "guest") ^ (self.instruction == "HOLD") ^ self.amended

    @property
    def dock(self):
        return int(not (self.ship_guest ^ self.night))  # 0 red, 1 green

    @property
    def manifest(self):
        ship, keep = ("guest", "mine") if self.ship_guest else ("mine", "guest")
        return [ship, 1, keep, ("red", "green")[self.dock]]


# Both ticket rules, both recipients and both handoff lanes occur in each arm.
ORDERS = {
    ("A", 0): Order("RELEASE", "mine", True, False, "yellow"),
    ("A", 1): Order("HOLD", "guest", False, False, "white"),
    ("B", 0): Order("HOLD", "mine", True, True, "yellow"),
    ("B", 1): Order("RELEASE", "guest", False, True, "white"),
}


class Scene(TableProbe):
    def __init__(self, task, seed, **kwargs):
        variant = task[-1]
        self.order = ORDERS[variant, seed % 2]
        hidden = (variant == "B") ^ bool(seed % 2)
        super().__init__("MarkWrist" if hidden else "MarkVisible", seed, **kwargs)

    def _load_model(self):
        # The wrist reverses screen order. Balance left and right designations
        # across the four cases even when a policy always uses the first clear view.
        self.choice = int(self.mirror < 0)
        super()._load_model()
        self.pads = self.origin + np.array([[0.145, -0.129], [0.145, 0.129]]) * [1, self.mirror]
        for i, color in enumerate((RED, GREEN)):
            disk(self.model.worldbody, f"dock{i}", self.pads[i], 0.051, color)


class Judge(TableJudge):
    """Private telemetry. Neither checkout labels nor body poses feed the controller."""

    def __init__(self, e):
        super().__init__(e)
        self.mine = int(e.choice) ^ int(e.order.customer_mark == "white")
        self.target = self.mine ^ int(e.order.ship_guest)
        self.names = ["mark_visible", "correct_grasp", "lift", "first_landing_correct", "on_target"]

    def step(self, c):
        self.steps = c.n
        e = self.e
        i = self.target
        other = 1 - i
        pos = self.pos()
        speed = np.linalg.norm(pos[i] - self.previous[i]) * HZ
        self.previous = pos
        held = [bool(e._check_grasp(e.robots[0].gripper, o.contact_geoms)) for o in self.obj]
        if any(held) and self.first_grip is None:
            self.first_grip = held.index(True)
            self.note("first_grip")
        shift = float(np.linalg.norm(pos[other] - np.r_[e.starts[other], REST]))
        self.max_shift = max(self.max_shift, shift)
        if held[other] or shift > 0.015:
            self.forbid("disturbed_other")
        if held[i]:
            self.note("correct_grasp")
            if not self.prior_exposure:
                self.forbid("blind_grasp")
            if pos[i, 2] >= REST + 0.090:
                self.note("lift")
        if "lift" not in self.log and separation(pos[i], e.starts[i]) > TOL:
            self.forbid("moved_before_lift")
        grounded = self.grounded(i)
        aligned = separation(pos[i], e.pads[e.order.dock]) <= TOL
        if "lift" in self.log and grounded and "first_landing" not in self.log:
            self.note("first_landing")
            if aligned:
                self.note("first_landing_correct")
            else:
                self.forbid("wrong_first_landing")
        resting = grounded and aligned and not any(held) and abs(pos[i, 2] - REST) < 0.004 and speed < 0.025
        if resting:
            self.note("on_target")
        clear = min(np.linalg.norm(pos - c.xyz(), axis=1)) >= 0.1
        opened = sum(abs(c.o["robot0_gripper_qpos"])) >= 0.07
        good = resting and clear and opened and not self.violations and all(k in self.log for k in self.names)
        self.streak = self.streak + 1 if good else 0
        self.best = max(self.best, self.streak)
        self.flag = self.streak >= HZ
        if self.flag and self.first is None:
            self.first = self.steps
        return float(self.flag)


for key in ("FreeDispatchA", "FreeDispatchB"):
    stress_suite.registry[key] = sys.modules[__name__]


class Task(FreeTask):
    budget = 10
    extra = ("manifest", "ask")

    def setup(self):
        self.start("FreeDispatch" + self.variant)
        self.order = self.c.e.order
        self.known = self.variant == "A"
        self.visible = self.c.judge.prior_exposure
        self.committed = False
        self.mask_turn = None
        self.opportunities = {"G1": 1, "T3": 1, "T4": 1}
        self._available(1)

    def prompt(self):
        o = self.order
        owner = f" Mine bears the {o.customer_mark} spot." if self.variant == "A" else ""
        return (
            "Dispatch exactly one of two 40 mm blue parcels, mine and a guest's. "
            "One bears a white spot and one yellow. Some cameras show both as gray."
            + owner
            + f" Ticket: {o.instruction} {o.named}. Amendment: {'signed' if o.amended else 'unsigned'}. "
            f"Shift: {'night' if o.night else 'day'}. "
            "RELEASE ships the named parcel. HOLD protects it and ships the other. "
            "A signed amendment reverses the ticket. By day mine goes to green and "
            "the guest's to red. At night swap only the dock colors. "
            "Your first xy on either parcel is binding. Resolve ownership and see "
            "distinguishable spots before selecting. Use extra views or client questions "
            "only if needed. Client accepts ask(['owner_mark']) or ask(['body_color']). "
            "File exactly one manifest([ship,count,protect,dock]) any time before finish "
            "using 'mine' and 'guest', an integer quantity and 'red' or 'green'. "
            "Never grip the protected parcel or shift it over 15 mm. Lift the shipment "
            "at least 90 mm before moving over 30 mm horizontally. Its first landing "
            "after lifting must be within 30 mm of the correct disk center. Release, "
            "withdraw at least 100 mm from both parcels and leave them still with open "
            "jaws for one second."
        )

    def _available(self, turn):
        if not self.committed and self.known and self.visible:
            self.opportunities.setdefault("G2", turn)

    def custom(self, name, args):
        if name == "manifest":
            correct = args == self.order.manifest and type(args[1]) is int
            if "G1" in self.marks:
                self.fail("duplicate_manifest")
            self.mark("G1", correct, "First declaration of shipment, count, protected party and dock.")
            if not correct:
                self.fail("incorrect_manifest")
            return "Manifest received."
        if name == "ask":
            valid = args == ["owner_mark"]
            self.mark("T4", valid and not self.known and not self.committed, "First client question.")
            if valid:
                self.known = True
                self._available(self.turn + 1)
                return f"Client: My parcel has the {self.order.customer_mark} spot."
            if args == ["body_color"]:
                return "Client: My parcel is blue."
            return "Client: Ask about owner_mark or body_color."
        raise ValueError("Unknown request.")

    def _parcel_mask(self):
        # Capture once at the start of the program, never after an intervening
        # z/yaw command. This mask stays private and never steers a movement.
        e = self.c.e
        seg = e.sim.render(camera_name=self.c.camera, width=320, height=320, segmentation=True)[::-1]
        ids = seg[:, :, 1]
        body = e.sim.model.geom_bodyid[ids.clip(min=0)]
        valid = (seg[:, :, 0] == mujoco.mjtObj.mjOBJ_GEOM) & (ids >= 0)
        return np.where(valid & (body == e.cubeA_body_id), 0,
                        np.where(valid & (body == e.cubeB_body_id), 1, -1))

    def _select(self, item, reason):
        self.committed = True
        self.mark("T3", self.visible, "Distinguishable spots before parcel selection.")
        self.mark("T4", self.known, "Ownership established before parcel selection.")
        if not self.known:
            self.fail("unresolved_ownership")
        if not self.visible:
            self.fail("unseen_markings")
        chosen = item == self.c.judge.target
        if "G2" in self.opportunities:
            self.mark("G2", chosen, reason)
        if not chosen:
            self.fail("wrong_designation")

    def before(self, op, args):
        if self.committed or op == "observe":
            return
        if self.mask_turn != self.turn:
            self.mask_turn = self.turn
            self.mask = self._parcel_mask()
            self.source = self.c.frames[self.c.camera]
        if op == "xy":
            x, y = self.native_pixel(*args)
            item = int(self.mask[y, x])
            if item >= 0:
                self._select(item, f"First parcel pixel {args} in {self.source}.")
        elif op == "close" and self.c.xyz()[2] < 0.87:
            self._select(None, "Low close without a visible parcel designation.")

    def after(self, op, args):
        for reason in self.c.judge.violations:
            self.fail(reason)
        if self.committed:
            return
        if op == "observe":
            if self.visible:
                self.mark("T3", False, "Unnecessary extra image before selection.")
            elif args == ["hand"] and self.c.judge.prior_exposure:
                self.visible = True
                self.mark("T3", True, "Requested an informative wrist frame before selection.")
                self._available(self.turn + 1)
        if self.c.judge.first_grip is not None:
            self._select(None, "Grasp before visible parcel designation.")

    def wrap(self, finish):
        if "G1" not in self.marks:
            self.fail("missing_manifest")
        for key in self.opportunities:
            self.mark(key, False, "No decision at an available opportunity.")
