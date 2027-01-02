"""Free control with two independent survey records and a physical first landing."""

from io import BytesIO

import mujoco
import numpy as np
from PIL import Image

from cueshift.free16.free_common import FreeTask

DESK = "agentview"
HAND = "robot0_eye_in_hand"
BRIEF = (
    "Lift the blue cube at least 9 cm. Its FIRST landing must be within 30 mm of "
    "the round pad center matching the CURRENT color of the raised square beacon. "
    "The beacon can switch at lift-off. Do not grasp it or move it over 15 mm. "
    "Release the cube, retreat at least 10 cm and keep the result stable for one second. "
    "The pads are fixed. Both look gray in hand views and in desk views after lift-off. "
    "Camera orientations may differ. Also file two survey records in any order. "
    "register(side,color,x,y) reports the RED pad's side ('left' or 'right') from "
    "the robot's own perspective, the INITIAL square beacon color ('red' or 'green'), "
    "and an integer pixel on the red pad in the current desk view. For the robot's "
    "perspective stand at the edge where the gripper starts, facing across the table "
    "toward the blue cube. track(x,y) points to that SAME red pad using integer "
    "pixels in the current hand view. Only the first submission of each record counts."
)


class Task(FreeTask):
    budget = 12
    extra = ("register", "track")

    def setup(self):
        c = self.start("CueSteady" if self.variant == "A" else "CueSwitch")
        # The initial signal matches across conditions. Both desk orientations
        # occur in each condition. The wrist always uses the real camera frame.
        self.inverted = bool(self.seed % 2) ^ (self.variant == "B")
        c.e.choice = self.seed % 2
        c.e.set_light(c.e.choice)
        self.initial_color = ("red", "green")[c.e.choice]
        model = c.e.sim.model
        pads = [model.geom_name2id(f"pad{i}") for i in range(2)]
        self.red_id = pads[0]
        render = c.e.frame

        def filtered(view):
            if view == DESK and "lift" not in c.judge.log:
                return render(view)
            saved = model.geom_rgba[pads].copy()
            try:
                model.geom_rgba[pads] = (0.38, 0.38, 0.38, 1.0)
                return render(view)
            finally:
                model.geom_rgba[pads] = saved

        c.e.frame = filtered
        c.act("observe", DESK)
        # In the native desk frame the robot faces down the image. The
        # segmentation pass is private and never used by the motion controller.
        _, columns = np.where(self._red_mask())
        if not columns.size:
            raise RuntimeError("Reference pad is not visible on the initial desk frame")
        self.robot_side = "right" if columns.mean() < 160 else "left"

    def prompt(self):
        return BRIEF

    def picture(self):
        png = super().picture()
        if self.c.camera != DESK or not self.inverted:
            return png
        buf = BytesIO()
        with Image.open(BytesIO(png)) as image:
            image.transpose(Image.Transpose.ROTATE_180).save(buf, "PNG")
        return buf.getvalue()

    def native_pixel(self, x, y):
        if self.c.camera == DESK and self.inverted:
            return 319 - x, 319 - y
        return x, y

    def _red_mask(self):
        segmentation = self.c.e.sim.render(
            camera_name=self.c.camera, width=320, height=320, segmentation=True
        )[::-1]
        return (segmentation[:, :, 0] == mujoco.mjtObj.mjOBJ_GEOM) & (
            segmentation[:, :, 1] == self.red_id
        )

    def _on_red(self, camera, args):
        if self.c.camera != camera or len(args) != 2:
            return False
        if not all(type(p) is int and 0 <= p < 320 for p in args):
            return False
        x, y = self.native_pixel(*args)
        return bool(self._red_mask()[y, x])

    def custom(self, name, args):
        if name == "register":
            self.mark(
                "S1",
                len(args) == 4
                and args[0] == self.robot_side
                and self._on_red(DESK, args[2:]),
                "First robot-relative side and desk pixel of the red pad",
            )
            self.mark(
                "S2",
                len(args) >= 2 and args[1] == self.initial_color,
                "Initial square color at first registration",
            )
        elif name == "track":
            self.mark(
                "S3",
                self._on_red(HAND, args),
                "First wrist point on the reference pad with colors hidden",
            )
        else:
            raise ValueError("Unknown survey command")
        return "Survey entry received."

    def _landing(self):
        log = self.c.judge.log
        if "first_landing" in log and "S4" not in self.marks:
            correct = "first_landing_correct" in log
            self.mark("S4", correct, "First landing matches the post-lift signal")
            if not correct:
                self.fail("wrong_first_landing")

    def after(self, op, args):
        self._landing()

    def wrap(self, finish):
        self._landing()
        for key in ("S1", "S2", "S3"):
            self.mark(key, False, "No survey record before termination")
        if "lift" in self.c.judge.log:
            self.mark("S4", False, "No landing after lift-off")
