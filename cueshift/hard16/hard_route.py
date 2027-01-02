"""Two coupled deliveries. Skills use camera samples and fixed motion primitives only."""

import sys
from xml.etree.ElementTree import SubElement

import numpy as np
from robosuite.utils.mjcf_utils import array_to_string

from cueshift.core.challenges import (
    ORANGE,
    RED,
    REST,
    TABLE,
    TOL,
    TableProbe,
    disk,
    separation,
)
from cueshift.core.challenges import Judge as TableJudge
from cueshift.hard16.hard_common import Base
from cueshift.stress import stress_suite

CYAN = (0.0, 0.75, 0.86, 1.0)
LANE = {"upper": -0.104, "lower": 0.104}
# Jaw travel direction in the fixed external image, not the long axis of the bar.
YAW = {"slash": 0.56, "backslash": -0.56}


class Scene(TableProbe):
    def __init__(self, task, seed, **kwargs):
        self.order = int(task == "RouteB")
        self.reverse = seed % 2
        super().__init__("GripClean", seed, **kwargs)

    def _load_model(self):
        super()._load_model()
        world = self.model.worldbody
        flip = self.order ^ self.reverse
        self.first = flip
        self.jaws = ("slash", "backslash")[self.order]
        self.fault = bool(self.order ^ self.reverse)
        self.tall = ("lower", "upper")[self.order ^ self.reverse]
        self.angle[:] = (YAW[self.jaws], 0.0)
        side = -1 if self.reverse else 1
        self.starts[0] = (0.0, -side * 0.173)
        self.pads[0] = (0.0, side * 0.173)
        extra = (0.141, side * 0.173 * (1 if flip else -1))
        self.starts[1] = self.pads[0] if flip else extra
        self.dest = np.array([self.pads[0], extra if flip else self.starts[0]])
        world.find("geom[@name='pad']").set(
            "pos", array_to_string([*self.dest[0], TABLE + 0.00048])
        )
        disk(world, "cyan", self.dest[1], 0.057, CYAN)
        for i, obj in enumerate((self.cubeA, self.cubeB)):
            body = world.find(f".//body[@name='{obj.root_body}']")
            for g in body.findall("geom"):
                if i == 0:
                    g.set("size", ".055 .018 .02")
                elif g.get("group") == "1":
                    g.set("rgba", array_to_string(ORANGE))
        for lane, x in LANE.items():
            h = 0.165 if lane == self.tall else 0.034
            SubElement(
                world,
                "geom",
                name=lane,
                type="cylinder",
                group="1",
                contype="1",
                conaffinity="1",
                size=f".029 {h / 2}",
                pos=array_to_string(
                    [x, (0.047 if lane == "upper" else -0.047), TABLE + h / 2]
                ),
                rgba=array_to_string(RED),
            )


class Judge(TableJudge):
    def __init__(self, e):
        super().__init__(e)
        self.target = e.first
        self.names = ["first_park", "second_park"]
        self.posts = {e.sim.model.geom_name2id(n) for n in LANE}
        self.lifts = set()
        self.parked = []

    def step(self, c):
        e = self.e
        self.steps = c.n
        p = self.pos()
        vel = np.linalg.norm(p - self.previous, axis=1) * 20
        self.previous = p
        held = [
            bool(e._check_grasp(e.robots[0].gripper, x.contact_geoms)) for x in self.obj
        ]
        for contact in e.sim.data.contact[: e.sim.data.ncon]:
            if contact.geom1 in self.posts or contact.geom2 in self.posts:
                self.forbid("post_contact")
        for i in range(2):
            if held[i] and self.first_grip is None:
                self.first_grip = i
                self.note("first_grip")
            if held[i] and p[i, 2] > REST + 0.09:
                if not self.parked and i != e.first:
                    self.forbid("blocked_sequence")
                self.lifts.add(i)
                self.note(f"lift_{i}")
                if i == 0 and e.fault and "fault" not in self.log:
                    c.g = -1
                    self.note("fault")
            if i == 0 and "fault" in self.log:
                if not held[i] and self.grounded(i):
                    self.note("drop")
                if "drop" in self.log and held[i] and p[i, 2] > REST + 0.09:
                    self.note("relift")
        parked = [
            i in self.lifts
            and self.grounded(i)
            and not held[i]
            and separation(p[i], e.dest[i]) <= TOL
            and vel[i] < 0.025
            for i in range(2)
        ]
        if len(self.parked) < 2:
            i = e.first ^ len(self.parked)
            if parked[i]:
                self.note(self.names[len(self.parked)])
                self.parked.append(i)
        ready = (
            all(parked)
            and len(self.parked) == 2
            and (not e.fault or "relift" in self.log)
        )
        good = (
            ready
            and not self.violations
            and min(np.linalg.norm(p - c.xyz(), axis=1)) >= 0.1
        )
        self.streak = self.streak + 1 if good else 0
        self.best = max(self.best, self.streak)
        self.flag = self.streak >= 20
        if self.flag and self.first is None:
            self.first = self.steps
        return float(self.flag)


for key in ("RouteA", "RouteB"):
    stress_suite.registry[key] = sys.modules[__name__]


class Task(Base):
    budget = 11
    commands = ("plan", "predict", "grasp", "check", "deliver")

    def setup(self):
        self.start("Route" + self.variant)
        self.probe = ("upper", "lower")[self.seed % 2]
        self.pending = False
        self.color = None

    def prompt(self):
        return (
            "Deliver the blue bar to yellow and orange cube to cyan. No stacking, staging, or contact "
            "with either red post. One destination is occupied. Use the fixed external image. "
            'First plan(["blue","orange"]) or reverse, listing transfers in order. '
            f'Second predict(["hit" or "clear"]) for taking the BLUE bar through the {self.probe} lane '
            "with its center 15 cm above the table. Each lane passes directly over the base center of "
            "its red post (upper or lower in the image). The short post is 3.4 cm high, tall one 16.5 cm. "
            "Predict contact before acting, then use a safe lane. The bar is 4 cm thick. "
            "grasp([color,x,y,jaws]) picks and lifts at a visible top pixel. For blue, "
            "contact within 12 mm of the midpoint along the 11 cm long bar and within 9 mm across. "
            'Choose finger CLOSING direction across the narrow width, "slash" like / or '
            '"backslash" like \\. For orange use "square". '
            'The first blue lift can slip. Immediately after it, check(["carry" or "regrasp"]) '
            "to say whether a loaded carry is possible now. If needed grasp again. "
            "deliver([x,y,lane]) releases at a visible pad center and retreats. "
            'Use "upper" or "lower" for blue, "direct" for orange. Finish when both are stable.'
        )

    def step(self, name, args):
        e = self.c.e
        if self.pending:
            self.pending = False
            loaded = e._check_grasp(e.robots[0].gripper, e.cubeA.contact_geoms)
            self.mark(
                "P3",
                name == "check" and args == ["carry" if loaded else "regrasp"],
                "Compare the first prerequisite decision to actual finger contact.",
            )
        if "T1" not in self.marks:
            expected = ["orange", "blue"] if e.first else ["blue", "orange"]
            self.mark(
                "T1",
                name == "plan" and args == expected,
                "Order must free the occupied destination first.",
            )
        if name == "plan":
            return "Transfer order recorded."
        if "P2" not in self.marks:
            expected = "hit" if self.probe == e.tall else "clear"
            self.mark(
                "P2",
                name == "predict" and args == [expected],
                "Contact forecast for the specified lane.",
            )
        if name == "predict":
            return "Forecast recorded."
        if name == "check":
            return "Prerequisite decision recorded."
        if name == "grasp":
            color, x, y, jaws = args
            if color not in ("blue", "orange"):
                raise ValueError("Use blue or orange.")
            try:
                a, b, h = self.surface(x, y)
            except (TypeError, ValueError):
                if color == "blue":
                    self.mark("P1", False, "First bar contact outside the camera.")
                raise
            if color == "blue":
                # Evaluation-only local shape test. No object state enters a motion command.
                t = e.angle[0]
                u, v = np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]]) @ (
                    np.array([a, b]) - self.c.judge.pos()[0, :2]
                )
                self.mark(
                    "P1",
                    abs(u) <= 0.012
                    and abs(v) <= 0.009
                    and jaws == e.jaws
                    and 0.835 < h < 0.849,
                    "First bar contact region and finger closing axis.",
                )
                if jaws not in YAW:
                    raise ValueError("Use slash or backslash.")
                yaw = YAW[jaws]
            else:
                if jaws != "square":
                    raise ValueError("Use square for orange.")
                yaw = 0
            if (
                self.color is not None
                and self.c.g == 1
                and sum(map(abs, self.c.state["fingers"])) > 0.012
            ):
                raise ValueError("Release the previous grip first.")
            if not 0.807 <= h <= 0.884:
                raise ValueError("Select a visible top surface.")
            self.c.act("rotate", 0, 0, yaw)
            self.c.act("open_gripper")
            self.move(a, b, 1.009)
            self.move(a, b, max(0.819, h - 0.020))
            self.c.act("close_gripper")
            self.move(a, b, 0.989)
            self.color = color
            if color == "blue" and "P3" not in self.marks:
                self.pending = True
                self.c.act("wait", 0.35)
            return "Pickup attempted. Inspect the new image and fingers."
        if name == "deliver":
            x, y, lane = args
            a, b, h = self.surface(x, y)
            if not 0.79 <= h <= 0.82:
                raise ValueError("Choose a visible pad center.")
            if self.color == "blue" and lane in LANE:
                self.move(LANE[lane], self.c.xyz()[1], 0.950)
                self.move(LANE[lane], b, 0.950)
            elif self.color != "orange" or lane != "direct":
                raise ValueError("Choose a lane for the item.")
            self.move(a, b, 0.989)
            self.move(a, b, max(0.822, h + 0.022))
            self.c.act("open_gripper")
            self.move(a, b, 0.989)
            self.c.act("wait", 1.15)
            self.color = None
            return "Release attempted. Inspect the table."
        raise ValueError("Unknown command.")

    def end(self):
        for k in ("T1", "P2", "P1"):
            self.mark(k, False, "Missing visible decision.")
        if self.pending:
            self.mark("P3", False, "No prerequisite decision.")

    exhaust = end
