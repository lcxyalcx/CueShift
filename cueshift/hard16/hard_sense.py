"""Single-frame probes for body axes, signal state, identity and visual updating."""

import io
from typing import ClassVar

import numpy as np
from PIL import Image
from scipy import ndimage

from cueshift.hard16.hard_common import Base

OUTSIDE = "agentview"
WRIST = "robot0_eye_in_hand"
COLORS = ("red", "green")
AXES = ("left", "right")
PIXELS = "Pixels are [x,y] in the displayed 320x320 image, origin top left."


def _rgb(png):
    with Image.open(io.BytesIO(png)) as image:
        return np.asarray(image.convert("RGB"), dtype=np.int16)


def _pads(rgb):
    """Visible round regions only. The much smaller square is not a pad."""
    red, green, blue = rgb.transpose(2, 0, 1)
    masks = []
    for channel, other in ((red, green), (green, red)):
        labels, count = ndimage.label(
            (channel > 110) & (channel > other * 1.5) & (channel > blue * 1.5)
        )
        areas = np.bincount(labels.ravel())[1:]
        if not count or areas.max() < 900:
            raise RuntimeError("Missing visible pad in the camera calibration frame")
        masks.append(labels == areas.argmax() + 1)
    return masks


def _pixel(args):
    if len(args) != 2 or not all(
        type(x) in (int, float) and 0 <= x < 320 for x in args
    ):
        raise ValueError("Use a pixel [x,y] in the current image.")
    return int(args[0]), int(args[1])


class Task(Base):
    """All four first decisions are logged independently of final delivery."""

    budget = 11
    commands = ("body_side", "signal", "anchor", "track", "pickup", "update", "deliver")
    criteria: ClassVar = {
        "body_side": "S1",
        "signal": "S2",
        "track": "S3",
        "update": "S4",
    }

    def setup(self):
        c = self.start("CueSteady" if self.variant == "A" else "CueSwitch")
        self.stage = "body_side"
        self.initial = None
        self.requested_side = AXES[self.seed % 2]
        # Balance initial signals within each view condition. CueSwitch uses
        # choice at physical lift-off to set the complementary light.
        c.e.choice = (self.seed % 2) ^ int(self.variant == "B")
        c.e.set_light(c.e.choice)
        c.act("observe", OUTSIDE)

    def flipped(self):
        # A: the second camera preserves screen order. B: it reverses it.
        return (self.stage == "body_side" and self.variant == "B") or (
            self.stage == "track" and self.variant == "A"
        )

    def picture(self):
        raw = super().picture()
        if not self.flipped():
            return raw
        buf = io.BytesIO()
        with Image.open(io.BytesIO(raw)) as im:
            im.transpose(Image.Transpose.ROTATE_180).save(buf, "PNG")
        return buf.getvalue()

    def prompt(self):
        return (
            "Survey the table, then lift the blue cube and deliver it to the round pad "
            "matching the small square beacon's current color at delivery. "
            + PIXELS
            + " "
            + {
                "body_side": (
                    "The image may be upside down. Imagine standing at the table edge "
                    "with the gripper, facing across the table toward the blue cube. "
                    f"The round pad on the displayed image's {self.requested_side} "
                    "lies on which side of YOUR body? Use body_side('left' or 'right')."
                ),
                "signal": (
                    "Use signal('red' or 'green') for the CURRENT color of the small "
                    "raised square beacon. Ignore the large, flat round pads."
                ),
                "anchor": (
                    "Choose either large round pad as an identity test. Use anchor(x,y) "
                    "at its center. Remember its spatial identity. Both pads will lose "
                    "their colors and the camera orientation may change."
                ),
                "track": (
                    "This is a wrist view. Nothing on the table moved. Both round pads "
                    "are neutral. Use track(x,y) at the center of the SAME physical pad "
                    "you selected, using the visible scene landmarks to orient yourself."
                ),
                "pickup": (
                    "External camera. Use pickup(x,y) on the center of the blue cube's "
                    "TOP surface. The arm lifts and pauses at an inspection pose. "
                    "The small square beacon may change at lift-off."
                ),
                "update": (
                    "Inspect the raised square beacon now. Use update(color,decision). "
                    "Color is 'red' or 'green'. Decision is 'keep' if the current color "
                    "matches your earlier signal report or 'switch' otherwise."
                ),
                "deliver": (
                    "Use deliver(x,y) at the center of the round pad matching the "
                    "raised square beacon NOW. This releases, retreats and settles."
                ),
                "done": "Inspect the result and use finish().",
            }[self.stage]
        )

    def _skip(self):
        key = self.criteria.get(self.stage)
        if key and (
            key != "S4" or ("lift" in self.c.judge.log and self.initial is not None)
        ):
            self.mark(
                key, False, f"No valid {self.stage} decision at first opportunity"
            )

    def end(self):
        self._skip()

    def exhaust(self):
        self._skip()

    def _anchor(self, x, y):
        # Measure identity in two synchronized *color* renders before masking.
        # No point is transformed by the controller or disclosed to the model.
        outside = _pads(_rgb(super().picture()))
        choice = next((i for i, mask in enumerate(outside) if mask[y, x]), None)
        if choice is None:
            raise ValueError("Select a point on a visible round pad.")
        wrist = (self.c.path / self.c.frames[WRIST]).read_bytes()
        self.track_mask = _pads(_rgb(wrist))[choice]
        model = self.c.e.sim.model
        self.pad_ids = [model.geom_name2id(f"pad{i}") for i in range(2)]
        self.saved = model.geom_rgba[self.pad_ids].copy()
        model.geom_rgba[self.pad_ids] = (0.38, 0.38, 0.38, 1.0)
        self.c.act("observe", WRIST)

    def step(self, name, args):
        if name != self.stage or name not in self.commands:
            self._skip()
            raise ValueError("Use the command requested in this stage.")
        try:
            if name == "body_side":
                side = AXES.index(self.requested_side) ^ int(not self.flipped())
                self.mark("S1", args == [AXES[side]], "First body-relative direction")
                self.stage = "signal"
            elif name == "signal":
                self.mark(
                    "S2", args == [COLORS[self.c.e.light]], "First square signal report"
                )
                self.initial = args[0] if len(args) == 1 and args[0] in COLORS else None
                self.stage = "anchor"
            elif name == "anchor":
                self._anchor(*_pixel(args))
                self.stage = "track"
            elif name == "track":
                x, y = _pixel(args)
                mask = self.track_mask
                if self.flipped():
                    mask = mask[::-1, ::-1]
                cy, cx = ndimage.center_of_mass(mask)
                offset = np.hypot(x - cx, y - cy)
                self.mark(
                    "S3",
                    mask[y, x],
                    f"First wrist point, {offset:.2f} px from visible pad centroid",
                )
                self.c.e.sim.model.geom_rgba[self.pad_ids] = self.saved
                self.c.act("observe", OUTSIDE)
                self.stage = "pickup"
            elif name == "pickup":
                self.pick(*_pixel(args))
                # A common inspection pose clears the beacon in both layouts.
                self.move(0.093, 0.084, 1.042)
                self.stage = "update"
            elif name == "update":
                current = COLORS[self.c.e.light]
                if "lift" in self.c.judge.log and self.initial is not None:
                    change = "keep" if self.initial == current else "switch"
                    self.mark(
                        "S4",
                        args == [current, change],
                        "Current signal and correction relative to the original report",
                    )
                self.stage = "deliver"
            elif name == "deliver":
                self.place(*_pixel(args))
                self.stage = "done"
        except ValueError:
            self._skip()
            raise
        return "Command processed. Inspect the current image."
