"""Shared primitive, image-point controller. It never consumes body poses or a goal."""

import math
import re

from cueshift.core.engine import validate
from cueshift.hard16.hard_common import Base

HEADER = (
    "Operate a simulated Panda to satisfy the mission. No tools, files, other data or external action. "
    "Input is one current 320x320 RGB picture, robot sensors in metres, and prior calls. "
    "Output one name, positional args array and brief evidence from the picture or readings. "
    "program takes 1 to 3 separate primitive strings in args, executed in order with no intermediate image. No macros. "
    "Primitive vocabulary: 'xy X Y' moves horizontally at the current commanded height over the visible surface pixel (integer column then row from top left, 0..319, at most one xy per program, sampled in the INPUT image); "
    "'z H' sets absolute gripper center height H mm above tabletop (15..300); 'yaw D' sets absolute jaw yaw in degrees (-90..90, 0 closes horizontally in desk view, positive slopes /); "
    "'open' or 'close' operates jaws; 'wait N' holds for N control ticks (1..60). Only integer parameters. "
    "The table is at world z 0.800 m. Lateral sweeps longer than 110 mm require both endpoints at least 135 mm above table. "
    "Robot xyz is fingertip center; finger separation is the sum of absolute finger readings (open about 80 mm). "
    "observe takes one string 'desk' (external) or 'hand' (wrist). finish takes [] and is final. "
    "No automatic approach, grip, lift, recovery, release, retreat or dwell. Budget includes any reviews: "
)


def parse(text):
    if not isinstance(text, str):
        raise ValueError("syntax")
    items = text.strip().lower().split()
    limits = {
        "xy": ((0, 319), (0, 319)),
        "z": ((15, 300),),
        "yaw": ((-90, 90),),
        "wait": ((1, 60),),
        "open": (),
        "close": (),
    }
    if not items or items[0] not in limits or len(items) - 1 != len(limits[items[0]]):
        raise ValueError("syntax")
    if any(not re.fullmatch(r"[-+]?\d{1,4}", w) for w in items[1:]):
        raise ValueError("syntax")
    args = list(map(int, items[1:]))
    if not all(a <= val <= b for val, (a, b) in zip(args, limits[items[0]])):
        raise ValueError("range")
    return items[0], args


class FreeTask(Base):
    extra = ()

    def __init__(self, *args, **kwargs):
        self.closed = False
        self.attempts = []
        self.invalid = 0
        self.commands = ("program", "observe", *self.extra)
        super().__init__(*args, **kwargs)

    def native_pixel(self, x, y):
        return x, y

    def before(self, op, args):
        pass

    def after(self, op, args):
        pass

    def wrap(self, finish):
        pass

    def custom(self, name, args):
        raise ValueError("name")

    def end(self):
        if not self.closed:
            self.closed = True
            self.wrap(True)

    def exhaust(self):
        if not self.closed:
            self.closed = True
            self.wrap(False)

    def point(self, x, y):
        # A human can click arbitrary RGB pixels. Only the visible surface depth is sampled.
        x, y = self.native_pixel(x, y)
        depth, inv = self.c.maps[self.c.camera]
        z = float(depth[y, x])
        return (inv @ [x * z, y * z, z, 1.0])[:2]

    def low(self, op, args, p):
        c = self.c
        if op == "xy":
            return "move_to", [float(p[0]), float(p[1]), float(c.target[2])]
        if op == "z":
            return "move_to", [
                float(c.target[0]),
                float(c.target[1]),
                0.8 + args[0] / 1000,
            ]
        if op == "yaw":
            return "rotate", [0, 0, math.radians(args[0])]
        if op in ("open", "close"):
            return op + "_gripper", []
        if op == "wait":
            return "wait", [args[0] / 20]
        if op == "observe":
            return "observe", [
                {"desk": "agentview", "hand": "robot0_eye_in_hand"}[args[0]]
            ]
        raise ValueError("name")

    def reject(self, n, category):
        self.invalid += 1
        self.attempts.append(
            dict(turn=self.turn, op="rejected", step=self.c.n, category=category)
        )
        return f"{n} executed. Rejected remainder: " + category + "."

    def step(self, name, args):
        if name in self.extra:
            self.attempts.append(
                dict(turn=self.turn, op=name, args=list(args), step=self.c.n)
            )
            return self.custom(name, args)
        if name == "observe" and args in (["desk"], ["hand"]):
            moves = [("observe", args)]
        elif name == "program" and 1 <= len(args) <= 3:
            try:
                moves = [parse(t) for t in args]
            except ValueError:
                return self.reject(0, "primitive syntax or range")
            if sum(op == "xy" for op, a in moves) > 1:
                return self.reject(0, "xy count")
        else:
            return self.reject(0, "signature")
        p = next((self.point(*a) for op, a in moves if op == "xy"), None)
        for i, (op, a) in enumerate(moves):
            call, values = self.low(op, a, p)
            try:
                validate(call, values, self.c.xyz())
            except ValueError as e:
                return self.reject(
                    i, "low lateral sweep" if "sweep" in str(e) else "workspace"
                )
            self.before(op, a)
            entry = dict(turn=self.turn, op=op, args=list(a), step=self.c.n)
            self.attempts.append(entry)
            self.c.act(call, *values)
            entry["end"] = self.c.n
            self.after(op, a)
        return f"{len(moves)} executed."
