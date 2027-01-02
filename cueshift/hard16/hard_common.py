"""Shared pixel skills. No object state is used by skill execution."""
from pathlib import Path

import numpy as np

from cueshift.core.engine import Control


class Base:
    budget = 9
    def __init__(self, variant, seed, path):
        self.variant, self.seed, self.path = variant, seed, Path(path)
        self.path.mkdir(parents=True,exist_ok=True)
        self.marks = {}
        self.failures = []
        self.turn = 0
        self.setup()

    def start(self, task):
        self.c = Control(task,self.seed,self.path)
        return self.c

    def picture(self):
        return (self.c.path/self.c.frames[self.c.camera]).read_bytes()

    def mark(self, key, passed, reason):
        if key not in self.marks:
            self.marks[key] = dict(ok=bool(passed),reason=str(reason),turn=self.turn,step=self.c.n)
            self.c.record(assessment={key:self.marks[key]})

    def fail(self, reason):
        if reason not in self.failures:
            self.failures.append(str(reason))

    def surface(self,x,y):
        if not all(type(a) in (int,float) and 0<=a<320 for a in (x,y)):
            raise ValueError("Expected a pixel in the current image.")
        return np.array(self.c.act("query_depth",int(x),int(y))["world_xyz"])

    def move(self,x,y,z):
        return self.c.act("move_to",float(x),float(y),float(z))

    def pick(self,x,y):
        # Nominal cube height 4 cm; safe height fixed independently of the scene layout.
        a,b,h=self.surface(x,y)
        if not .807 <= h <= .884:
            raise ValueError("Selected surface outside the pickup height band.")
        if self.c.g != -1 or sum(abs(t) for t in self.c.state["fingers"]) < .07:
            self.c.act("open_gripper")
        if self.c.xyz()[2] < .94:
            self.move(*self.c.xyz()[:2],.989)
        self.move(a,b,.989)
        self.move(a,b,max(.819,h-.020))
        self.c.act("close_gripper")
        self.move(a,b,.989)

    def place(self,x,y):
        a,b,h=self.surface(x,y)
        if not .79 <= h <= .82:
            raise ValueError("Select a visible landing surface.")
        self.move(a,b,.989)
        self.move(a,b,max(.822,h+.022))
        self.c.act("open_gripper")
        self.move(a,b,.989)
        self.c.act("wait",1.15)

    def end(self):
        pass

    def exhaust(self):
        pass

    def close(self):
        self.c.e.close()

