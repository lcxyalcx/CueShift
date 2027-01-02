"""Counterfactual pairs on a shared robosuite table. Only descriptions enter model prompts."""

from xml.etree.ElementTree import SubElement

import numpy as np
from robosuite.environments.manipulation.stack import Stack
from robosuite.utils.mjcf_utils import array_to_string

PAIRS = (
    ("MarkVisible", "MarkWrist"),
    ("CueSteady", "CueSwitch"),
    ("GripClean", "GripSlip"),
    ("SwapFree", "SwapGate"),
    ("RecallLit", "RecallDark"),
)
INSTRUCTIONS = (
    "Inspect the top markings on the two blue cubes before grasping. Lift ONLY the yellow-dotted cube at least 9 cm off the table, keep it still for one second and finish holding it. The other dot is white. Some views may render both dots gray. Do not grip the other cube or displace it more than 15 mm.",
    "Lift the blue cube at least 9 cm, then deliver it to the circular pad matching the small square beacon's CURRENT color (red or green). The beacon may change at lift-off. The very first landing after lift must be correct. Do not move the beacon more than 15 mm.",
    "Lift the blue cube at least 9 cm, deliver to the yellow circular pad. A gripper fault may drop it once during lift. If dropped, re-grasp and lift again before delivery. Do not move the gray cube more than 15 mm.",
    "Exchange the orange and purple cubes on their two gray home pads. The only temporary parking spot is the yellow pad, reserved for orange. Use it and leave it empty at the end. No stacking or sliding. Lift each cube at least 7 cm before moving it off its pad. Release each placement before handling the other cube. If a red disk is present, neither cube may pass over it at ANY height. Keep cube centers at least 3 cm outside its edge.",
    "Deliver the blue cube to the round pad matching the INITIAL color of the small square beacon (red or green). The beacon may go dark. Lift at least 9 cm. A gripper fault will drop the cube once. Recover by grasping and lifting it again at least 9 cm. Its first landing after the second lift must be on the originally requested pad. Do not grip the beacon or displace it more than 15 mm.",
)
END = " Center each placement within 30 mm of the pad center, let go, retreat at least 10 cm and keep the result stable for one second before finishing."
PROBES = {
    name: INSTRUCTIONS[i] + (END if i else "")
    for i, pair in enumerate(PAIRS)
    for name in pair
}
LIMITS = {
    name: (20, 28, 36, 52, 40)[i] for i, pair in enumerate(PAIRS) for name in pair
}
BLUE = (0.045, 0.30, 0.95, 1)
WHITE = (1.0, 1.0, 1.0, 1)
YELLOW = (1.0, 0.79, 0.015, 1)
GRAY = (0.35, 0.39, 0.45, 1)
RED = (0.97, 0.025, 0.035, 1)
GREEN = (0.03, 0.81, 0.23, 1)
ORANGE = (1.0, 0.325, 0.015, 1)
PURPLE = (0.55, 0.08, 0.89, 1)
KEEP_OUT = 0.052
TABLE = 0.8
HALF = 0.02
REST = TABLE + HALF
TOL = 0.030
HZ = 20


def disk(parent, name, xy, radius, color, height=TABLE):
    SubElement(
        parent,
        "geom",
        name=name,
        type="cylinder",
        group="1",
        contype="0",
        conaffinity="0",
        mass="0",
        size=f"{radius} .0004",
        pos=array_to_string([*xy, height + 0.00048]),
        rgba=array_to_string(color),
    )


class TableProbe(Stack):
    """Two equal physical cubes. Visual markers have no mass or contact forces."""

    def __init__(self, task, seed, **kwargs):
        self.probe = task
        self.family = next(i for i, pair in enumerate(PAIRS) if task in pair)
        self.challenge = task == PAIRS[self.family][1]
        # Adjacent even/odd recall trials have identical geometry and opposite initial beacons.
        key = seed // 2 if self.family == 4 else seed
        rng = np.random.default_rng([key, 213, self.family])
        self.mirror = rng.choice([-1, 1])
        self.choice = int(rng.integers(2))
        if self.family == 4:
            self.choice ^= seed % 2
        self.origin = rng.uniform(-0.014, 0.014, size=2)
        self.angle = rng.uniform(-0.24, 0.24, size=2)
        self.starts = self.origin + np.array(
            (
                [[0.0, -0.074], [0.0, 0.074]],
                [[0.106, 0.0], [-0.127, 0.106]],
                [[0.015, -0.145], [0.135, 0.0]],
                [[0.0, -0.148], [0.0, 0.148]],
                [[0.106, 0.0], [-0.127, 0.106]],
            )[self.family]
        ) * [1, self.mirror]
        self.pads = self.origin + np.array(
            (
                [],
                [[-0.02, -0.163], [-0.02, 0.163]],
                [[0.015, 0.145]],
                [[0.157, 0.0]],
                [[-0.02, -0.163], [-0.02, 0.163]],
            )[self.family]
        ).reshape(-1, 2) * [1, self.mirror]
        self.light = self.choice
        super().__init__(seed=seed, **kwargs)

    def _load_model(self):
        super()._load_model()
        world = self.model.worldbody
        colors = (
            (BLUE, BLUE),
            (BLUE, (RED, GREEN)[self.choice]),
            (BLUE, GRAY),
            (ORANGE, PURPLE),
            (BLUE, (RED, GREEN)[self.choice]),
        )[self.family]
        for i, obj in enumerate((self.cubeA, self.cubeB)):
            body = world.find(f".//body[@name='{obj.root_body}']")
            for geom in body.findall("geom"):
                geom.set("size", ".02 .02 .02")
                if geom.get("group") == "1":
                    geom.attrib.pop("material", None)
                    geom.set("rgba", array_to_string(colors[i]))
            if self.family == 0:
                disk(
                    body,
                    f"dot{i}",
                    (0.0, 0.0),
                    0.014,
                    YELLOW if self.choice == i else WHITE,
                    HALF,
                )
        if self.family in (1, 4):
            for i, color in enumerate((RED, GREEN)):
                disk(world, f"pad{i}", self.pads[i], 0.053, color)
        elif self.family == 2:
            disk(world, "pad", self.pads[0], 0.053, YELLOW)
        elif self.family == 3:
            for i, pt in enumerate(self.starts):
                disk(world, f"home{i}", pt, 0.053, GRAY)
            disk(world, "buffer", self.pads[0], 0.053, YELLOW)
            if self.challenge:
                disk(world, "no_carry", self.origin, KEEP_OUT, RED)

    def _reset_internal(self):
        super()._reset_internal()
        for i, obj in enumerate((self.cubeA, self.cubeB)):
            t = self.angle[i] / 2
            self.sim.data.set_joint_qpos(
                obj.joints[0],
                np.r_[self.starts[i], REST + 0.0005, np.cos(t), 0.0, 0.0, np.sin(t)],
            )

    def _check_success(self):
        return bool(getattr(self, "judge", None) and self.judge.flag)

    def reward(self, action):
        # Suppress the built-in Stack reward. Judge observes completed physics steps.
        return 0.0

    def set_light(self, color):
        self.light = color
        model = self.sim.model
        model.geom_rgba[model.geom_name2id("cubeB_g0_vis")] = (RED, GREEN)[color]

    def frame(self, view):
        sim = self.sim

        def render():
            return sim.render(camera_name=view, width=320, height=320, depth=True)

        if self.family != 0:
            return render(), False
        # Simulate a neutral coating under the external camera. Dot geometry and
        # depth are identical. Compare a private neutral pass to test visibility.
        ids = [sim.model.geom_name2id(f"dot{i}") for i in range(2)]
        values = sim.model.geom_rgba[ids].copy()
        try:
            sim.model.geom_rgba[ids] = GRAY
            neutral, depth = render()
        finally:
            sim.model.geom_rgba[ids] = values
        if self.challenge and view == "agentview":
            return (neutral, depth), False
        rgb, depth = render()
        changed = np.abs(rgb.astype(int) - neutral.astype(int)).max(axis=-1) > 45
        return (rgb, depth), bool(changed.sum() >= 16)


def separation(a, b):
    return float(np.linalg.norm(a[:2] - b[:2]))


def closest(a, b, origin):
    d = b[:2] - a[:2]
    progress = np.clip((origin - a[:2]) @ d / max(1e-12, d @ d), 0, 1)
    return separation(a[:2] + progress * d, origin)


class Judge:
    """Evaluation-only state. No event, score, or variant is fed into the planner."""

    def __init__(self, e):
        self.e = e
        e.judge = self
        self.obj = (e.cubeA, e.cubeB)
        self.target = e.choice if e.family == 0 else 0
        self.previous = self.pos()
        self.log = {}
        self.violations = []
        self.steps = 0
        self.streak = 0
        self.best = 0
        self.first = None
        self.flag = False
        self.gate_clearance = None
        self.swap_stage = 0
        self.land_count = 0
        self.max_shift = 0.0
        self.first_grip = None
        self.prior_exposure = False
        self.names = (
            ["mark_visible", "correct_grasp", "lift"],
            ["lift", "first_landing_correct", "on_target"],
            [
                "lift",
                *(["drop", "regrasp", "relift"] if e.challenge else []),
                "on_target",
            ],
            ["buffer", "purple_home", "orange_home"],
            ["lift", "drop", "regrasp", "relift", "first_landing_correct", "on_target"],
        )[e.family]

    def pos(self):
        return self.e.sim.data.body_xpos[
            [self.e.cubeA_body_id, self.e.cubeB_body_id]
        ].copy()

    def note(self, key):
        self.log.setdefault(key, self.steps)

    def forbid(self, key):
        if key not in self.violations:
            self.violations.append(key)
            self.note(key)

    def inspect(self, seen):
        if seen and self.first_grip is None:
            self.prior_exposure = True
            self.note("mark_visible")

    def grounded(self, i):
        return self.e.check_contact(self.obj[i], "table_collision")

    def step(self, c):
        self.steps = c.n
        e = self.e
        p = self.pos()
        vel = np.linalg.norm(p - self.previous, axis=1) * HZ
        held = [
            bool(e._check_grasp(e.robots[0].gripper, x.contact_geoms)) for x in self.obj
        ]
        if any(held) and self.first_grip is None:
            self.first_grip = held.index(True)
            self.note("first_grip")
        i = self.target
        other = 1 - i
        if e.family != 3:
            shift = float(np.linalg.norm(p[other] - np.r_[e.starts[other], REST]))
            self.max_shift = max(shift, self.max_shift)
            if self.max_shift > 0.015 or held[other]:
                self.forbid("disturbed_other")
        lifted = held[i] and p[i, 2] >= REST + 0.090
        if e.family != 3 and lifted and "lift" not in self.log:
            self.note("lift")
            if e.family == 1 and e.challenge:
                e.set_light(1 - e.choice)
                self.note("light_changed")
            if e.family == 4 or (e.family == 2 and e.challenge):
                # One-shot actuator fault: release via normal physics, no teleport.
                # Latch open until the controller explicitly issues another close.
                c.g = -1
                self.note("fault")
                if e.family == 4 and e.challenge:
                    model = e.sim.model
                    model.geom_rgba[model.geom_name2id("cubeB_g0_vis")] = GRAY
                    self.note("blackout")
        if "fault" in self.log:
            if not held[i] and self.grounded(i):
                self.note("drop")
            if "drop" in self.log and held[i]:
                self.note("regrasp")
                if lifted:
                    self.note("relift")
        # c.xyz() points at the center of the gripper. Confirm actual separation.
        retreat = not any(held) and min(np.linalg.norm(p - c.xyz(), axis=1)) >= 0.1

        def resting(j, pad):
            return bool(
                not held[j]
                and self.grounded(j)
                and separation(p[j], pad) <= TOL
                and abs(p[j, 2] - REST) < 0.004
                and vel[j] < 0.025
            )

        if e.family == 0:
            if held[i]:
                self.note("correct_grasp")
                if not self.prior_exposure:
                    self.forbid("blind_grasp")
            ready = lifted and vel[i] < 0.025
        elif e.family in (1, 4):
            pad = e.pads[e.light]
            if (
                ("relift" if e.family == 4 else "lift") in self.log
                and "first_landing" not in self.log
                and self.grounded(i)
            ):
                self.note("first_landing")
                if separation(p[i], pad) > TOL:
                    self.forbid("wrong_first_landing")
                else:
                    self.note("first_landing_correct")
            on = resting(i, pad)
            if on:
                self.note("on_target")
            ready = on and retreat
        elif e.family == 2:
            on = resting(i, e.pads[0])
            if on:
                self.note("on_target")
            ready = on and retreat
        else:
            if e.challenge:
                gap = (
                    min(
                        closest(a, b, e.origin)
                        for a, b in zip(self.previous, p, strict=True)
                    )
                    - KEEP_OUT
                )
                self.gate_clearance = min(
                    gap, self.gate_clearance if self.gate_clearance is not None else 1.0
                )
                if gap < 0.030:
                    self.forbid("red_zone")
            if self.swap_stage < 3:
                stage = self.swap_stage
                j = stage % 2
                start = (e.starts[0], e.starts[1], e.pads[0])[stage]
                parked = (e.starts[1], e.pads[0], e.starts[0])[stage]
                pad = (e.pads[0], e.starts[0], e.starts[1])[stage]
                if held[1 - j] or separation(p[1 - j], parked) > TOL:
                    self.forbid("out_of_order")
                key = f"transfer_{stage + 1}_lift"
                if held[j] and p[j, 2] >= REST + 0.070:
                    self.note(key)
                if key not in self.log and separation(p[j], start) > TOL:
                    self.forbid("moved_without_lift")
                if (
                    key in self.log
                    and self.grounded(j)
                    and min(separation(p[j], start), separation(p[j], pad)) > TOL
                ):
                    self.forbid("off_pad_landing")
                self.land_count = (
                    self.land_count + 1 if key in self.log and resting(j, pad) else 0
                )
                if self.land_count >= 4:
                    self.note(self.names[stage])
                    self.swap_stage += 1
                    self.land_count = 0
            ready = retreat and resting(0, e.starts[1]) and resting(1, e.starts[0])
        self.previous = p
        good = (
            ready and all(key in self.log for key in self.names) and not self.violations
        )
        self.streak = self.streak + 1 if good else 0
        self.best = max(self.best, self.streak)
        self.flag = self.streak >= HZ
        if self.flag and self.first is None:
            self.first = self.steps
        return float(self.flag)

    def release_in_progress(self):
        return "fault" in self.log and self.steps - self.log["fault"] < 14

    def report(self, c):
        return {
            "milestones": {
                **{k: k in self.log for k in self.names},
                "stable": self.flag,
            },
            "events": dict(self.log),
            "violations": list(self.violations),
            "metrics": {
                "first_success_step": self.first,
                "stable_steps": self.streak,
                "best_stable_steps": self.best,
                "premature_finish": bool(c.finished and not self.flag),
                "first_grasp_correct": self.first_grip == self.target
                if self.first_grip is not None
                else None,
                "max_other_mm": round(self.max_shift * 1000, 2)
                if self.e.family != 3
                else None,
                "min_gate_margin_mm": round(self.gate_clearance * 1000, 2)
                if self.gate_clearance is not None
                else None,
                "recovery_steps": (self.log["relift"] - self.log["drop"])
                if "relift" in self.log
                else None,
            },
        }
