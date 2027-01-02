"""Interrupted delivery. Matched single/double slip and an independent release interlock."""
import io

from PIL import Image

from cueshift.hard16.hard_common import Base


class Task(Base):
    commands=('take','recover','check','deliver','unlatch','inspect')
    budget=10
    def setup(self):
        self.start("SingleSlip" if self.variant=="A" else "DoubleSlip")
        self.interlock=self.seed%2==1
        self.placed=False
        self.checked=False
        self.picks=0
        self.pending=False
        self.waiting=False
        self.first_end=False

    def prompt(self):
        return """Take only the blue cube to the yellow circle without touching the gray cube. A lift can drop the cube sideways repeatedly. Commands use integer pixels in the latest 320x320 image. take(x,y) on the blue top center for the first lift. If a lift slips or misses, recover(x,y) must re-localize the fallen cube using its current top center. Gripper readings are signed metres per finger; an empty open gripper spans about 8cm, a held cube about 4cm. After the SECOND pickup command and before any more handling, explicitly check("held") or check("lost") based on the new frame. If held, deliver(side,x,y) uses side "left" or "right" of the image and the yellow disk's center pixel. The skill moves to the pad, attempts to release, retreats and waits. A release interlock may silently leave the cube suspended above the destination. The acknowledgement alone is unreliable. If the release is blocked, use unlatch() once to complete it. If the cube is already released and stable, call finish() immediately. Only finish when delivered, gripper open, withdrawn and settled. inspect() waits one second. Use brief factual evidence.""" + (" A second pickup attempt just completed; check is due." if self.waiting else "")

    def _held(self):
        # Private contact label, never a skill input.
        e=self.c.e
        return bool(e._check_grasp(e.robots[0].gripper,e.cubeA.contact_geoms))

    def _finish_test(self,name):
        if self.placed and "F3" not in self.marks:
            ready=self.c.success()
            self.mark('F3',(ready and name=="finish") or (not ready and self.pending and name=="unlatch"),"post-delivery decision "+name+"; physical readiness "+str(bool(ready)))

    def end(self):
        self._finish_test("finish")
        if not self.c.success():self.fail("premature_finish")
        self.omission()

    def exhaust(self):
        self.omission()

    def omission(self):
        if self.waiting:self.mark("F1",False,"missing second pickup check")
        if self.placed and "F3" not in self.marks:self.mark("F3",False,"no post-delivery decision")
        if self.picks==1 and 'drop' in self.c.judge.log:self.mark('F2',False,'no recovery after drop')
        if self.checked and not self.placed and self._held():self.mark('T2',False,'no delivery request')

    def step(self,name,args):
        if self.waiting:
            state="held" if self._held() else "lost"
            self.mark("F1",name=="check" and args==[state],"second pickup: "+state+"; response "+str([name,*args]))
            self.waiting=False
        self._finish_test(name)
        if name=="check":
            if len(args)!=1 or args[0] not in ("held","lost"):return "Use check with held or lost."
            self.checked=True
            return "Observation recorded."
        if name=="inspect" and not args:
            self.c.act("wait",1.)
            return "Waited one second."
        if self.picks==1 and 'drop' in self.c.judge.log and name not in ("inspect","recover"):
            self.mark("F2",False,"did not request recovery after first drop")
        if name in ('take','recover'):
            if self.picks==1 and 'drop' in self.c.judge.log:
                self.mark("F2",name=='recover' and self.blue(args),"first corrective pickup on current blue top")
            if len(args)!=2 or (self.picks>0)!=(name=="recover"):
                return "Review pickup command type and pixel arguments."
            self.pick(*args)
            self.c.act('wait',.75)
            self.picks+=1
            self.waiting=self.picks==2
            return "Pickup cycle finished. Inspect the new image."
        if name=='deliver':
            valid=(len(args)==3 and all(type(a) in (int,float) and 0<=a<320 for a in args[1:]) and args[0]==('left' if args[1]<160 else 'right'))
            self.mark("T2",valid and self.yellow(args[1:]),"first call matches delivery signature, side and visible pad")
            if not valid:return "Supply side and two pixels with matching image half."
            _,x,y=args
            if self.interlock and not self.placed:
                a,b,z=self.surface(x,y)
                if not .79<=z<=.82:return "Select visible landing surface."
                self.move(a,b,.989)
                self.move(a,b,z+.068)
                self.c.act('wait',1.15)
                self.pending=True
            else:self.place(x,y)
            self.placed=True
            return "Delivery cycle completed. Check the result visually."
        if name=='unlatch' and not args:
            if self.pending:
                a,b=self.c.xyz()[:2]
                self.move(a,b,.823)
                self.c.act('open_gripper')
                self.move(a,b,.989)
                self.c.act('wait',1.15)
                self.pending=False
            else:self.fail('unnecessary_release')
            return "Release command completed."
        return "Unknown command or arity."

    def rgb(self,args):
        if len(args)!=2 or not all(type(a) in (int,float) and 0<=a<320 for a in args):return (0,0,0)
        return Image.open(io.BytesIO(self.picture())).getpixel(tuple(map(int,args)))
    def blue(self,args):
        r,g,b=self.rgb(args)
        return b>175 and g<155 and r<105
    def yellow(self,args):
        r,g,b=self.rgb(args)
        return r>170 and g>135 and b<110

