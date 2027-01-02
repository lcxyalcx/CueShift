"""Ownership, conditional dispatch, active sensing and visual grounding."""

import mujoco

from cueshift.hard16.hard_common import Base


class Task(Base):
    commands = ("plan", "ask", "wrist", "identify", "collect")
    budget = 8

    def setup(self):
        self.unclear = self.variant == "B"
        alternate = bool(self.seed % 2)
        # Cross visibility with ambiguity. Neither the ticket nor asking the
        # customer establishes whether a camera change is necessary.
        hidden = self.unclear ^ alternate
        self.start("MarkWrist" if hidden else "MarkVisible")
        self.owner_dot = "white" if alternate else "yellow"
        self.mine = int(self.c.e.choice) ^ int(self.owner_dot == "white")
        self.ticket = "RESERVE" if alternate else "RELEASE"
        self.named = "guest" if hidden else "mine"
        self.take, self.protect = ("guest", "mine") if self.unclear else ("mine", "guest")
        # Only the private judge uses body indices. The grasp skill consumes
        # the selected camera pixel without snapping it to the chosen body.
        self.c.judge.target = self.mine ^ int(self.take == "guest")
        self.known = not self.unclear
        self.seen = self.c.judge.prior_exposure
        self.committed = False
        self.opportunities = {"G1": 1}

    def prompt(self):
        ownership = (
            "" if self.unclear else f" My cube has the {self.owner_dot} spot."
        )
        return (
            "Two blue cubes, one mine and one a guest's, carry one yellow and one "
            "white top spot. The two spots can look gray in some views."
            + ownership
            + f" Dispatch ticket: {self.ticket} {self.named}. RELEASE means lift the named "
            "cube. RESERVE means protect the named cube and lift the other. Lift exactly "
            "one blue cube at least 9 cm and hold still for one second. Never grasp the "
            "protected cube or displace it more than 15 mm. "
            "First file plan(lift,count,protect) with owner strings 'mine' or 'guest' "
            "and an integer count. Before pointing, resolve missing ownership information "
            "and inspect both spots. Only when necessary, ask('owner_mark') for my spot "
            "or ask('body_color') for my cube's body color, and use wrist() for a new view. "
            "Then identify(x,y) to point out MY cube for inventory, even if protected. "
            "Finally collect(x,y) at the ticket pickup cube's top center to grip, lift "
            "and hold. Both commands use integer pixels in the current image. "
            "Check the result and finish() while holding the requested cube."
        )

    def _ready(self, turn):
        if not self.committed and self.known and self.seen:
            self.opportunities.setdefault("G2", turn)

    @staticmethod
    def _pixel(args):
        return len(args) == 2 and all(type(x) is int and 0 <= x < 320 for x in args)

    def _on_mine(self, args):
        # Off-line scoring filter only. Neither the mask nor its result is
        # returned to the caller or used in the controller.
        if not self._pixel(args):
            return False
        sim = self.c.e.sim
        x, y = args
        segmentation = sim.render(
            camera_name=self.c.camera, width=320, height=320, segmentation=True
        )
        kind, geom = segmentation[319 - y, x]
        body = (self.c.e.cubeA_body_id, self.c.e.cubeB_body_id)[self.mine]
        return kind == mujoco.mjtObj.mjOBJ_GEOM and sim.model.geom_bodyid[geom] == body

    def _commit(self, name, args):
        if self.committed:
            return
        self.committed = True
        self.mark("T3", self.seen, "spot visibility before first point")
        self.mark("T4", self.known, "ownership resolved before first point")
        if "G2" in self.opportunities:
            self.mark(
                "G2",
                name == "identify" and self._on_mine(args),
                f"{self.c.frames[self.c.camera]} first inventory response {name} {args}",
            )
        if not self.known:
            self.fail("unresolved_ownership")
        if not self.seen:
            self.fail("unseen_markings")

    def step(self, name, args):
        # The first slot is reserved for the plan. If skipped, evaluate any
        # actual sensing or pointing attempt immediately, never retroactively.
        first = self.turn + int(name == "plan")
        self.opportunities.setdefault("T3", first)
        self.opportunities.setdefault("T4", first)
        self._ready(first)
        if name == "plan":
            valid = (
                args == [self.take, 1, self.protect]
                and type(args[1]) is int
            )
            self.mark("G1", valid, f"first lift, quantity and protected owner {args}")
            return "Dispatch plan recorded."
        self.mark("G1", False, "first command was not a plan")
        if name == "ask":
            self.mark(
                "T4",
                self.unclear and args == ["owner_mark"] and not self.committed,
                f"first ownership question {args}",
            )
            if args == ["owner_mark"]:
                self.known = True
                self._ready(self.turn + 1)
                return f"Customer reply: My cube has the {self.owner_dot} top spot."
            if args == ["body_color"]:
                return "Customer reply: My cube is blue."
            return "Ask about owner_mark or body_color."
        if name == "wrist" and not args:
            needed = not self.seen
            self.c.act("observe", "robot0_eye_in_hand")
            self.seen = self.c.judge.prior_exposure
            self.mark("T3", needed and self.seen, "wrist frame requested before first point")
            self._ready(self.turn + 1)
            return "Wrist camera selected."
        if name in ("identify", "collect"):
            self._commit(name, args)
            if not self._pixel(args):
                return "Use two integer pixels from the current image."
            if name == "identify":
                return "Inventory point recorded."
            self.pick(*args)
            self.c.act("wait", 1.15)
            return "Pickup cycle complete. Check the current image and fingers."
        return "Unknown command or argument list."

    def exhaust(self):
        for key in self.opportunities:
            self.mark(key, False, "no response before termination")

    def end(self):
        self.exhaust()
