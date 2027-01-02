"""Robot-only action adapters. No desktop commands or ground truth in planner inputs."""

import asyncio
import base64
import importlib
import json
import os
import urllib.parse
import urllib.request

from cueshift.core.challenges import LIMITS as BASE_LIMITS
from cueshift.core.engine import FIELDS, TASKS
from cueshift.stress.stress_suite import LIMITS as STRESS_LIMITS

LIMITS = {**BASE_LIMITS, **STRESS_LIMITS}
PROMPT = """Control a simulated Panda. One action per decision. RGB 320x320, pixels from top left.
observe(camera) selects agentview or robot0_eye_in_hand. query_depth(x,y) returns depth and world XYZ.
move_to(x,y,z) absolute world metres, x [-.32,.4], y [-.55,.55], z [.81,1.28]. Lift before translating.
rotate(rx,ry,rz) absolute XYZ Euler radians relative to a downward gripper, world axes.
open_gripper(), close_gripper(), wait(t) seconds [.05,3], finish() to end.
Use the next observation to check results. """
TOOLS = tuple(
    {
        "name": name,
        "description": "Panda " + name,
        "parameters": {
            "type": "object",
            "properties": {
                k: {
                    "type": "string"
                    if k == "camera"
                    else "integer"
                    if name == "query_depth"
                    else "number"
                }
                for k in keys
            },
            "required": keys,
            "additionalProperties": False,
        },
    }
    for name, keys in FIELDS.items()
)


def issue(c, name, args):
    if (
        not isinstance(name, str)
        or name not in FIELDS
        or not isinstance(args, dict)
        or set(args) != set(FIELDS[name])
    ):
        raise ValueError("Invalid robot action fields")
    return c.act(name, *(args[k] for k in FIELDS[name]))


def picture(c):
    return base64.b64encode((c.path / c.frames[c.camera]).read_bytes()).decode()


def direct(messages):
    url = os.environ["ROBOT_API_URL"]
    target = urllib.parse.urlsplit(url)
    if (
        not target.hostname
        or target.username is not None
        or target.password is not None
        or not (
            target.scheme == "https"
            or (
                target.scheme == "http"
                and target.hostname in {"localhost", "127.0.0.1", "::1"}
            )
        )
    ):
        raise ValueError("Use HTTPS or a local inference endpoint")
    data = json.dumps(
        {"model": os.environ["ROBOT_MODEL"], "messages": messages}
    ).encode()
    headers = {"Content-Type": "application/json"}
    req = urllib.request.Request(url, data, headers)
    if os.getenv("ROBOT_API_KEY"):
        req.add_unredirected_header(
            "Authorization", "Bearer " + os.environ["ROBOT_API_KEY"]
        )
    with urllib.request.urlopen(req, timeout=90) as response:
        return json.load(response)


async def loop(c, wire=None):
    prompt = PROMPT + TASKS[c.task]
    history = []
    if wire:
        await wire.open(prompt, TOOLS)
    else:
        history.append(
            {
                "role": "system",
                "content": prompt
                + ' Return only JSON like {"name":"move_to","args":{"x":0,"y":0,"z":1}}.',
            }
        )
    feedback = {}
    budget = LIMITS.get(c.task, 80)
    for turn in range(budget):
        state = json.dumps({"turn": turn, "robot": c.state, "feedback": feedback})
        image = picture(c)
        if wire:
            await wire.text(state)
            await wire.picture(image)
            reply = await wire.reply(timeout=90)
            c.record(
                model=wire.model,
                output=reply.text,
                calls=reply.calls,
                usd=reply.usd,
                ms=reply.ms,
            )
            if len(reply.calls) != 1:
                feedback = {"error": "Exactly one tool call required"}
                for call in reply.calls:
                    await wire.output(call["id"], json.dumps(feedback))
                continue
            action = reply.calls[0]
        else:
            history.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": state},
                        {
                            "type": "image_url",
                            "image_url": {"url": "data:image/png;base64," + image},
                        },
                    ],
                }
            )
            response = direct(history)
            raw = response["choices"][0]["message"]["content"]
            c.record(
                model=response.get("model"), output=raw, usage=response.get("usage")
            )
            history.append({"role": "assistant", "content": raw})
            try:
                action = json.loads(raw)
            except (ValueError, TypeError):
                action = None
        try:
            if not isinstance(action, dict):
                raise TypeError("Expected JSON object")
            feedback = issue(c, action.get("name"), action.get("args"))
        except (TypeError, ValueError) as ex:
            feedback = {"error": str(ex)}
            c.record(invalid=feedback)
        if wire:
            await wire.output(action["id"], json.dumps(feedback))
        if c.finished:
            return
    raise TimeoutError(f"{budget} decisions exhausted")


async def session(c, mode):
    if mode == "direct":
        return await loop(c)
    module, factory = os.environ["ROBOT_BRAIN_FACTORY"].split(":")
    wire = getattr(importlib.import_module(module), factory)(os.environ)
    try:
        await loop(c, wire)
    finally:
        await wire.close()


def plan(c, mode):
    asyncio.run(session(c, mode))
