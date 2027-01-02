"""Direct Codex CLI and genuine LiveBrain transport with a shared high-level skill adapter.
Run one episode per Python process. Replays never call the model."""
import os

from cueshift.paths import ROOT as REPO_ROOT
from cueshift.paths import source_file

for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMBA_NUM_THREADS"):os.environ[name]='1'
import hashlib
import importlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from cueshift.agents import codex_vision as cv
from cueshift.agents import sky_robot as sky
from cueshift.core.engine import FIELDS

BASE=REPO_ROOT
ROOT=BASE/'runs'/'gpt-hard16'
MODEL='gpt-6.3-astra'
GROUPS={'goal':['G1','G2','T3','T4'],'sense':['S1','S2','S3','S4'],'route':['P1','P2','P3','T1'],'feedback':['F1','F2','F3','T2']}
def sha(x):return hashlib.sha256(x).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf8'))
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
def prefix(t):
    return ("Control the simulated Panda via one skill call per turn. Use only the supplied RGB, robot state, action history and feedback. No tools, files or external data. Pixel origin is top left, x right, y down, range 0 to 319. Robot xyz is the gripper center. A clicked pixel samples its visible depth, never an object pose. Return name, positional args (numbers or strings, [] when empty), evidence (brief visible facts). End with finish() only when complete. The budget is "+str(t.budget)+" model requests including any reviews.\n"+t.prompt().strip()+"\n")
class Adapter:
    def __init__(self,t,mode,dest,source=None):
        self.t=t;self.path=dest;self.task='Trial';self.mode=mode
        self.source=source;self.finished=False;self.calls=0;self.requests=[];self.proposals=[];self.reviews=0
        self.refresh()
    def refresh(self):
        self.state=self.t.c.state.copy()
        self.camera=self.t.c.camera
        frame=f'feed-{self.calls:02d}.png'
        (self.path/frame).write_bytes(self.t.picture())
        self.frames={self.camera:frame}
    def record(self,**fields):
        # The transport records are separate from the offline simulator log.
        if 'brain_review' in fields:self.reviews+=1
        if 'request_text' in fields:return
        with (self.path/'transport.jsonl').open('a',encoding='utf8') as f:
            print(json.dumps(dict(call=self.calls,**fields),ensure_ascii=False),file=f)
    def act(self,name,*args):
        if name=='finish':
            self.finished=True
            self.t.c.act('finish')
            return {}
        try:msg=self.t.step(name,list(args))
        except (ValueError,TypeError,IndexError,KeyError) as exc:
            self.record(skill_error=type(exc).__name__,detail=str(exc)[:260])
            msg='Invalid skill or arguments. Check the action signature and select visible pixels.'
        if not isinstance(msg,str):raise RuntimeError('Non-string feedback')
        self.refresh()
        return {'message':msg}
    def __call__(self,raw,png):
        t=self.t
        packet=json.loads(raw[raw.index('{"turn":'):])
        assert set(packet)=={'turn','robot','history'} and set(packet['robot'])==set(cv.ROBOT)
        assert len(packet['history'])==self.calls==packet['turn']
        assert packet['robot']==t.c.state and png==t.picture()
        for h in packet['history']:
            assert set(h)<={'name','args','evidence','feedback','review'}
            assert set(h.get('feedback',{}))<={'message'}
        text=prefix(t)+(sky.GUIDE if self.mode=='openskydive' else '')+json.dumps(packet,allow_nan=False)
        assert not re.search(r'"(?:objects|ground_truth|seed|success|reward|diag|object_pos|target_xyz|marks|variant|judge|score)"\s*:|body_xpos|sim\.data|target_bin_placements',text,re.I)
        self.calls+=1;t.turn=self.calls
        row=dict(turn=self.calls,step=t.c.n,prompt=text,image=self.frames[self.camera],digest=sha(png),model=cv.MODEL)
        k=self.calls
        old=self.source/f'call-{k:02d}.json' if self.source else None
        request=self.path/f'call-{k:02d}.json'
        if old is not None:
            prior=read(old)
            assert all(row[a]==prior[a] for a in row),('replay divergence',k,[a for a in row if row[a]!=prior[a]])
            row=prior
        else:
            start=time.monotonic()
            for i in range(4):
                try:
                    if hasattr(self, "predict"):
                        result,usage=self.predict(text,png)
                        self.actual=usage.get("actual_model")
                    else:
                        result,usage=cv.infer(text,png)
                    break
                except (RuntimeError,subprocess.TimeoutExpired) as exc:
                    if hasattr(self, "predict"):raise  # An experiment never retries a billable decision.
                    self.record(inference_error=str(exc)[-400:])
                    if i==3 or not any(a in str(exc).lower() for a in ('timeout','timed out','connection','stream disconnected','502','503','server error','rate limit','too many requests','missing cli answer')):raise
                    time.sleep(6*(i+1))
            row.update(output=result,usage=usage,elapsed=round(time.monotonic()-start,3))
        dump(request,row);self.requests.append(row)
        act=row['output']
        if act['name']=='finish':
            if not self.proposals:t.end()
            self.proposals.append(dict(turn=k,physical=bool(t.c.success()),step=t.c.n))
        return act,row['usage']
def run(fam,variant,seed,mode,source=None,base=ROOT):
    dest=base/f'{fam}-{variant}-{seed}-{mode}'
    dest.mkdir(parents=True,exist_ok=False)
    mod=importlib.import_module('cueshift.hard16.hard_'+fam)
    t=mod.Task(variant,seed,dest)
    try:
        assert not any(s=='finish' for s in t.commands)
        allowed=list(t.commands)+['finish']
        cv.SCHEMA['properties']['name']['enum']=allowed
        cv.MODEL=sky.MODEL=MODEL
        FIELDS.update({k:[] for k in t.commands})
        cv.SENSOR=sky.SENSOR=('message',)
        cv.protocol=sky.protocol=lambda task:(t.budget,'One simulated robot task. Follow the current skill instructions.\n')
        a=Adapter(t,mode,dest,source)
        a.actual=a.requested=MODEL
        result='finished'
        try:
            if mode=='agent2act':cv.plan_cli(a,a)
            elif mode=='openskydive':sky.plan_sky(a,a)
            else:raise ValueError(mode)
        except (TimeoutError,sky.BudgetReached) as exc:
            result=str(exc)
            t.exhaust()
        assert set(t.marks)<=set(GROUPS[fam])
        physical=bool(t.c.success())
        diag=t.c.judge.report(t.c)
        rec=dict(family=fam,variant=variant,seed=seed,mode=mode,model=MODEL,sky_commit=sky.COMMIT if mode=='openskydive' else None,
            backend='codex-cli',budget=t.budget,calls=a.calls,steps=t.c.n,finished=a.finished,reason=result,
            physical=physical,success=physical and not t.failures,strict=physical and not t.failures and a.finished,
            marks=t.marks,missing=sorted(set(GROUPS[fam])-set(t.marks)),failures=t.failures,reviews=a.reviews,finish=a.proposals,
            first_image=a.requests[0]['digest'],events=diag.get('events',{}),violations=diag.get('violations',[]),
            trace_hash=sha(np.asarray(t.c.trace,dtype='<f8').tobytes()),
            files={p:sha(source_file(p).read_bytes()) for p in ['hard_'+fam+'.py','hard_common.py','hard_runner.py','codex_vision.py','engine.py','sky_robot.py']})
        if source:
            expected=read(source/'result.json')
            assert rec==expected,('audit disagreement',[k for k in rec if rec[k]!=expected[k]])
        dump(dest/'result.json',rec)
        print(fam,variant,seed,mode,result,physical,a.calls,flush=True)
    finally:t.close()
if __name__=='__main__':
    fam,var,seed,mode=sys.argv[1:5]
    if '--replay' in sys.argv:
        import tempfile
        with tempfile.TemporaryDirectory() as dr:
            run(fam,var,int(seed),mode,ROOT/f'{fam}-{var}-{seed}-{mode}',Path(dr))
        print('REPLAY OK',flush=True)
    else:run(fam,var,int(seed),mode)

