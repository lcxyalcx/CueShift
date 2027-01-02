"""One isolated Codex inference per action. Only this caller can see the simulator."""

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from cueshift.agents.planners import PROMPT
from cueshift.core.challenges import LIMITS as BASE_LIMITS
from cueshift.core.engine import FIELDS, TASKS
from cueshift.stress.stress_suite import LIMITS as STRESS_LIMITS

LIMITS = {**BASE_LIMITS, **STRESS_LIMITS}
MODEL = os.environ.get("CUESHIFT_CODEX_MODEL") or "gpt-6.3-astra"
FLAGS = [
    "exec",
    "--ignore-user-config",
    "--no-read-memories",
    "--no-subagents",
    "--disable",
    "shell_tool",
    "--disable",
    "unified_exec",
    "--disable",
    "apps",
    "--disable",
    "plugins",
    "--disable",
    "in_app_browser",
    "--web-search",
    "disabled",
    "--sandbox",
    "read-only",
    "--ephemeral",
    "--skip-git-repo-check",
    "--effort",
    "low",
]
SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": "string", "enum": list(FIELDS)},
        "args": {
            "type": "array",
            "items": {"anyOf": [{"type": "number"}, {"type": "string"}]},
        },
        "evidence": {"type": "string"},
    },
    "required": ["name", "args", "evidence"],
    "additionalProperties": False,
}
ROBOT = ("camera", "xyz", "quat_xyzw", "joints", "fingers")
SENSOR = (
    "depth_m",
    "world_xyz",
    "steps",
    "position_error_m",
    "angle_error_rad",
    "error",
)


def infer(prompt, png):
    exe = os.getenv("CODEX_APP_RUNTIME_CLI_PATH") or shutil.which("codex")
    if not exe and os.name == "nt" and os.getenv("LOCALAPPDATA"):
        # The desktop installation may not add its versioned directory to PATH.
        folder = Path(os.environ["LOCALAPPDATA"]) / "OpenAI" / "Codex" / "bin"
        candidates = list(folder.glob("*/codex.exe"))
        if len(candidates) == 1:
            exe = str(candidates[0])
    if not exe:
        raise RuntimeError("Set CODEX_APP_RUNTIME_CLI_PATH to the Codex executable")
    with tempfile.TemporaryDirectory(prefix="panda_obs_") as d:
        Path(d, "view.png").write_bytes(png)
        Path(d, "schema.json").write_text(json.dumps(SCHEMA))
        cmd = [
            exe,
            *FLAGS,
            "--model",
            MODEL,
            "--json",
            "--output-schema",
            "schema.json",
            "-i",
            "view.png",
            "-",
        ]
        r = subprocess.run(
            cmd,
            cwd=d,
            input=prompt,
            encoding="utf-8",
            errors="replace",
            capture_output=True,
            check=False,
            timeout=120,
        )
        events = [json.loads(x) for x in r.stdout.splitlines() if x.startswith("{")]
        if r.returncode:
            err = [e.get("message") for e in events if e.get("type") == "error"]
            raise RuntimeError(str(err[-1:] or r.stderr[-450:]))
        answers = []
        usage = None
        for event in events:
            item = event.get("item", {})
            if item and item.get("type") not in ("agent_message", "reasoning"):
                raise RuntimeError("Unexpected CLI operation " + str(item.get("type")))
            if (
                event["type"] == "item.completed"
                and item.get("type") == "agent_message"
            ):
                answers.append(item["text"])
            if event["type"] == "turn.completed":
                usage = event.get("usage")
        if not answers:
            raise RuntimeError("Missing CLI answer")
        return json.loads(answers[-1]), usage


def protocol(task):
    budget = LIMITS.get(task, 64 if task == "PickPlace" else 20)
    prefix = (
        PROMPT
        + TASKS[task]
        + """
This is a vision-based robotics evaluation. Use only this image and the supplied measurements. No tools, files or external data.
Return one robot command with positional args in the order above ([] for no arguments) and a brief visible observation as evidence.
The 320x320 image is the latest frame. query_depth returns a visible surface point from RGB-D, not a center.
Robot xyz is the grasp center between fingertips. World z points up. Fingers are signed joint positions in metres.
"""
        + ("Keep the object held up when finishing. " if task == "Lift" else "")
        + (
            "The translucent replicas in the divided bin mark the destinations. Move the four solid items to their matching compartments. "
            if task == "PickPlace"
            else ""
        )
        + f"Budget {budget} decisions, including finish. Verify from sensory feedback.\n"
    )
    return budget, prefix


def plan_cli(c, predict=infer):
    budget, prefix = protocol(c.task)
    history = []
    for turn in range(budget):
        packet = {
            "turn": turn,
            "robot": {k: c.state[k] for k in ROBOT},
            "history": history,
        }
        prompt = prefix + json.dumps(packet, allow_nan=False)
        frame = c.frames[c.camera]
        png = (c.path / frame).read_bytes()
        c.record(
            request_text=prompt,
            image=frame,
            image_sha256=hashlib.sha256(png).hexdigest(),
            model_requested=getattr(predict, "requested", MODEL),
        )
        start = time.monotonic()
        out, usage = predict(prompt, png)
        c.record(
            model=getattr(predict, "actual", MODEL),
            output=out,
            usage=usage,
            elapsed_s=round(time.monotonic() - start, 3),
        )
        name, args = out["name"], out["args"]
        print(turn, name, args, flush=True)
        if name == "query_depth":
            args = [
                int(v) if isinstance(v, float) and v.is_integer() else v for v in args
            ]
        try:
            result = c.act(name, *args)
        except (ValueError, TypeError) as exc:
            result = {"error": str(exc)}
            c.record(invalid=result)
        history.append(
            {
                "name": name,
                "args": args,
                "feedback": {k: result[k] for k in SENSOR if k in result},
            }
        )
        if c.finished:
            return
    raise TimeoutError(f"{budget} decisions exhausted")
