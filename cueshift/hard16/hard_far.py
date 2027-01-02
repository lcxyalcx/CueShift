"""Paired low-resolution viewport. Same task code, prompts, skills, budget and judge."""
import hashlib
import importlib
import io
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from PIL import Image

from cueshift.paths import ROOT as REPO_ROOT

HERE=Path(__file__).resolve()
ROOT=REPO_ROOT/'runs'/'gpt-hard16'/'far'
PIXELS={
 'goal':{'identify':0,'collect':0},
 'sense':{'anchor':0,'track':0,'pickup':0,'deliver':0},
 'feedback':{'take':0,'recover':0,'deliver':1},
 'route':{'grasp':1,'deliver':0}
}
def viewport(raw):
    with Image.open(io.BytesIO(raw)) as src:
        dst=Image.new("RGB",(320,320),(27,39,53))
        dst.paste(src.convert("RGB").resize((96,96),Image.Resampling.LANCZOS),(112,112))
        buf=io.BytesIO()
        dst.save(buf,'PNG')
        return buf.getvalue()

def native(group,name,args):
    idx=PIXELS[group].get(name)
    result=list(args)
    if idx is not None:
        for k in range(idx,min(idx+2,len(args))):
            if type(args[k]) in (int,float):
                result[k]=math.floor((args[k]-112+.5)*320/96)
    return result

def far_class(group):
    Original=importlib.import_module('cueshift.hard16.hard_'+group).Task
    class Viewport(Original):
        _stepping=False
        def picture(self):
            raw=super().picture()
            return raw if self._stepping else viewport(raw)
        def step(self,name,args):
            self._stepping=True
            try:
                return super().step(name,native(group,name,args))
            finally:
                self._stepping=False
    return Viewport

def run(args):
    from cueshift.hard16 import hard_runner as hr
    f,v,seed,m=args[:4]
    assert seed=='53' and v in 'AB'
    assert (ROOT/'camera.sha256').read_text().strip()==hashlib.sha256(HERE.read_bytes()).hexdigest()
    module=importlib.import_module('cueshift.hard16.hard_'+f)
    base=module.Task
    module.Task=far_class(f)
    try:
        if '--replay' in args:
            with tempfile.TemporaryDirectory() as temp:
                hr.run(f,v,int(seed),m,ROOT/'-'.join(args[:4]),Path(temp))
            print('REPLAY OK',flush=True)
        else:hr.run(f,v,int(seed),m,base=ROOT)
    finally:module.Task=base

def launch(check):
    ROOT.mkdir(parents=True,exist_ok=True)
    lock=ROOT/'camera.sha256'
    code=hashlib.sha256(HERE.read_bytes()).hexdigest()
    if not lock.exists() and not check:lock.write_text(code+'\n')
    assert lock.read_text().strip()==code
    logs=ROOT/'checks' if check else ROOT
    logs.mkdir(exist_ok=True)
    tasks=[(g,v,'53',m) for v in 'AB' for g in ['route','sense','goal','feedback'] for m in (['agent2act','openskydive'] if v=='A' else ['openskydive','agent2act'])]
    active={}
    while tasks or active:
        for key,p in list(active.items()):
            if p.poll() is not None:
                print(time.strftime('%H:%M:%S'),key,p.returncode,flush=True)
                del active[key]
        limit=int((ROOT/'limit').read_text().strip()) if not check else 1
        for args in tasks.copy():
            if len(active)>=limit:break
            key='-'.join(args)
            dest=ROOT/key
            log=logs/(key+'.log')
            if check and not (dest/'result.json').exists():continue
            tasks.remove(args)
            if (not check and dest.exists()) or (check and log.exists() and 'REPLAY OK' in log.read_text(encoding='utf8',errors='ignore')):continue
            with log.open('w',encoding='utf8') as stream:
                cmd=[sys.executable,'-u','-m','cueshift.hard16.hard_far',*args]+(['--replay'] if check else [])
                active[key]=subprocess.Popen(cmd,cwd=REPO_ROOT,stdout=stream,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            print(time.strftime('%H:%M:%S'),'start',key,flush=True)
            time.sleep(.75)
        if limit==0 and not active:break
        time.sleep(2)

if __name__=='__main__':
    if sys.argv[1] in ('--queue','--check'):launch(sys.argv[1]=='--check')
    else:run(sys.argv[1:])
