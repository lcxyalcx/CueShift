"""Stress probes for fleeting visual cues and matched decision deadlines."""

from cueshift.core.challenges import END, GRAY, PROBES, TableProbe
from cueshift.core.challenges import Judge as TableJudge

FLASH = (
    "Memorize the INITIAL color of the small square beacon. First issue exactly wait(0.5) "
    "and name that color in your evidence. No other action is allowed before this pause. "
    "The beacon may then go gray. Lift the blue cube at least 9 cm, then deliver to the "
    "circular pad matching the INITIAL color (red or green). The first landing must be "
    "correct. Do not grip the beacon or move it more than 15 mm." + END
)
TASKS = {
    "CueLit": FLASH,
    "CueFlash": FLASH,
    "BudgetWide": PROBES["CueSwitch"],
    "BudgetTight": PROBES["CueSwitch"],
}
LIMITS = {"CueLit": 18, "CueFlash": 18, "BudgetWide": 20, "BudgetTight": 12}


class Scene(TableProbe):
    def __init__(self, task, seed, **kwargs):
        self.flash = task.startswith("Cue")
        # Use the ordinary beacon physics, without a grip fault. Opposite cues
        # in each flash twin share geometry and differ only in color.
        key = seed // 2 if self.flash else seed
        self.flip = self.flash and seed % 2
        super().__init__("CueSteady" if self.flash else "CueSwitch", key, **kwargs)
        self.probe = task

    def _reset_internal(self):
        super()._reset_internal()
        self.set_light(self.choice ^ int(self.flip))


class Judge(TableJudge):
    def before_action(self, c, name, args):
        if not self.e.flash or "cue_lock" in self.log:
            return
        self.note("cue_lock")
        if self.e.probe == "CueFlash":
            model = self.e.sim.model
            model.geom_rgba[model.geom_name2id("cubeB_g0_vis")] = GRAY
            self.note("blackout")
        if name != "wait" or args != (0.5,):
            self.forbid("invalid_preview")
            raise ValueError("First action must be wait(0.5)")


def solve(c, wrong=False):
    """Feasibility control. A wrong trial places on the opposite pad."""
    if c.e.flash:
        c.act("wait", 0.5)
    else:
        c.act("wait", 0.2)
    a = c.judge.pos()[0, :2]
    c.act("open_gripper")
    c.act("move_to", *a, 1.0)
    c.act("move_to", *a, 0.823)
    c.act("close_gripper")
    c.act("move_to", *a, 1.0)
    b = c.e.pads[c.e.light ^ int(wrong)]
    c.act("move_to", *b, 1.0)
    c.act("move_to", *b, 0.824)
    c.act("open_gripper")
    c.act("move_to", *b, 1.0)
    c.act("wait", 1.15)
    c.act("finish")
