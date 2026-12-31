import json
import sys
from pathlib import Path


def build(root):
    rows = json.loads((root / "summary.json").read_text())
    for row in rows:
        d = f"{row['task']}-{row['seed']}"
        events = [
            json.loads(x)
            for x in (root / d / "events.jsonl").read_text(encoding="utf8").splitlines()
        ]
        frames = []
        action = ["reset"]
        for event in events:
            if "issued" in event:
                action = event["issued"]
            if "frames" in event:
                frames.append(
                    [
                        event["step"],
                        action,
                        event["reward"],
                        event["success"],
                        *[d + "/" + v for v in event["frames"].values()],
                    ]
                )
        row["frames"] = frames
    html = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width, initial-scale=1">
<title>Panda 评测回放</title>
<style>
body{background:#101921;color:#ecf3ff;font:16px system-ui;margin:4vh auto;padding:0 4vw;max-width:1000px}
b,small{color:#72e3c6;letter-spacing:2px}button{background:#233548;color:white;border:0;padding:10px;margin:4px;border-radius:6px;cursor:pointer}
.active{background:#106853}img{width:100%;border-radius:12px}section{display:grid;grid-template-columns:1fr 1fr;gap:16px}input{width:100%;accent-color:#72e3c6}p{line-height:1.7}code{color:#9cc6ff}
</style><small>CUESHIFT / PANDA / OSC_POSE</small><h1>Replay · 操作任务回放</h1><nav></nav>
<p id=stats></p><section><div>External · 外部视角<img id=left></div><div>Wrist · 腕部视角<img id=right></div></section>
<input type=range id=bar min=0><button id=play>Play · 从头播放</button><button onclick="show(+bar.value-1)">Previous · 上一步</button>
<button onclick="show(+bar.value+1)">Next · 下一步</button><p id=info></p>
<script>
const data=DATA,buttons=[],bar=document.querySelector('#bar');let item,timer;
function show(i){i=Math.min(Math.max(i,0),item.frames.length-1);bar.value=i;
let [step,a,r,s,l,v]=item.frames[i];document.querySelector('#left').src=l;document.querySelector('#right').src=v;
document.querySelector('#info').textContent='Action '+i+' / '+bar.max+'   ·   '+a[0]+'('+a.slice(1).map(x=>typeof x==='number'?x.toFixed(4):x).join(', ')+')   ·   Step '+step+'   ·   Reward '+r+'   ·   '+(s?'Success':'Goal unmet');
if(i==bar.max)clearInterval(timer)}
function choose(i){clearInterval(timer);item=data[i];bar.max=item.frames.length-1;
buttons.forEach((b,j)=>b.className=i===j?'active':'');
document.querySelector('#stats').textContent=item.planner+'   /   seed '+item.seed+'   /   '+item.steps+' steps   /   '+(item.success?'Pass':'Fail')+'   '+item.reason;
show(+bar.max)}
data.forEach((r,i)=>{let b=document.createElement('button');b.textContent=(r.success?'✓ ':'× ')+r.task+' · '+r.seed;b.onclick=()=>choose(i);buttons.push(b);document.querySelector('nav').append(b)});
bar.oninput=()=>{clearInterval(timer);show(+bar.value)};
document.querySelector('#play').onclick=()=>{clearInterval(timer);show(0);timer=setInterval(()=>show(+bar.value+1),550)};choose(0)
</script>"""
    (root / "replay.html").write_text(
        html.replace("DATA", json.dumps(rows).replace("<", r"\u003c")), encoding="utf8"
    )


if __name__ == "__main__":
    build(Path(sys.argv[1]))
