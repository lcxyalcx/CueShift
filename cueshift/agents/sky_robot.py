"""Robot transport for ThinkFlowLab/openSkydive LiveBrain. No desktop driver."""

import asyncio
import base64
import hashlib
import json
import sys
import time

from cueshift.agents.codex_vision import MODEL, ROBOT, SENSOR, infer, protocol
from cueshift.core.engine import FIELDS
from setup_sky import COMMIT, SOURCE, check_source

check_source()
sys.path.insert(0, str(SOURCE / "bridge"))
from openskydive_bridge import live_brain as live
from openskydive_bridge.brain_port import Reply

if not (SOURCE / "bridge/openskydive_bridge/live_brain.py").samefile(live.__file__):
    raise RuntimeError("LiveBrain was imported from a different openSkydive checkout.")

# Adapt the desktop planning and verification instructions to one Panda action.
GUIDE = (
    "Plan from the latest picture. Compare the result of each action with the intended effect. "
    "Use your previous observations as fallible notes. Before finish, check each requirement against the latest evidence. "
    "Fix mistakes when possible. Report only what you can verify.\n"
)


class RobotBrain(live.LiveBrain):
    async def _translated(self, call, app, read, before=()):
        # The upstream envelope requires a 'code' string. It contains only JSON data.
        if call["name"] not in FIELDS or call["name"] == "finish":
            raise ValueError("Only robot commands are accepted")
        return {
            "code": json.dumps([call["name"], call["args"]["values"]], allow_nan=False)
        }


class BudgetReached(RuntimeError):
    pass


class VisionWire:
    model = MODEL
    reopen_at = 1000000
    pictures_at = 100

    def __init__(self, record, budget, prefix, predict):
        self.record, self.budget, self.prefix, self.predict = (
            record,
            budget,
            prefix,
            predict,
        )
        self.model = getattr(predict, "requested", MODEL)
        self.turn = 0
        self.history = []
        self.notes = []
        self.latest = None
        self.png = None
        self.ready = False

    async def open(self, instructions, tools):
        # Replace desktop tools, app names and OS-specific language at the transport boundary.
        if self.ready or instructions != live.BRAIN_PROMPT:
            raise RuntimeError("Unexpected Brain session change")
        self.ready = True

    async def text(self, text):
        if text != self.prefix:
            self.notes.append(text)

    async def picture(self, b64):
        self.png = base64.b64decode(b64, validate=True)

    async def output(self, call_id, text):
        if call_id != self.latest["id"]:
            raise RuntimeError("Unmatched LiveBrain tool response")
        entry = self.history[-1]
        if entry["name"] == "finish":
            entry["review"] = text
            self.record(brain_review=text, call_id=call_id)
        else:
            result = json.loads(text)
            if set(result) - set(SENSOR):
                raise RuntimeError("Unknown feedback field")
            entry["feedback"] = result

    async def reply(self, timeout):
        if self.turn >= self.budget:
            raise BudgetReached(f"{self.budget} decisions exhausted")
        if self.png != self.expected:
            raise RuntimeError("Brain camera mismatch")
        packet = {"turn": self.turn, "robot": self.robot, "history": self.history}
        if self.notes:
            packet["notes"] = self.notes
        prompt = self.prefix + GUIDE + json.dumps(packet, allow_nan=False)
        self.record(
            request_text=prompt,
            image=self.image,
            image_sha256=hashlib.sha256(self.png).hexdigest(),
            model_requested=self.model,
        )
        start = time.monotonic()
        self.turn += 1
        out, usage = self.predict(prompt, self.png)
        elapsed = round(time.monotonic() - start, 3)
        self.record(
            model=getattr(self.predict, "actual", MODEL),
            output=out,
            usage=usage,
            elapsed_s=elapsed,
        )
        print(self.turn, out["name"], out["args"], flush=True)
        if out["name"] not in FIELDS or not isinstance(out["args"], list):
            raise ValueError("Not a robot action")
        self.history.append(dict(out))
        name = out["name"]
        params = (
            {"answer": out["evidence"] or "finish"}
            if name == "finish"
            else {"values": out["args"]}
        )
        self.latest = {"name": name, "args": params, "id": f"robot_{self.turn}"}
        return Reply(
            calls=[self.latest],
            input_tokens=(usage or {}).get("input_tokens", 0),
            ms=int(elapsed * 1000),
        )

    async def close(self):
        self.png = None


def observe(c, wire):
    wire.robot = {k: c.state[k] for k in ROBOT}
    wire.image = c.frames[c.camera]
    wire.expected = (c.path / wire.image).read_bytes()
    return base64.b64encode(wire.expected).decode()


async def episode(c, predict=infer, *, finish_check=True):
    budget, prefix = protocol(c.task)
    wire = VisionWire(c.record, budget, prefix, predict)
    brain = RobotBrain(
        {live.CHECK_VARIABLE: "1" if finish_check else "0"}, lambda: wire, start=False
    )
    c.record(
        upstream_commit=COMMIT,
        backend="LiveBrain.ask",
        brain_check=finish_check,
        budget=budget,
    )
    messages = [{"role": "user", "content": prefix}]
    # The first observation precedes any tool result.
    await wire.picture(observe(c, wire))
    try:
        while wire.turn < budget:
            before = wire.turn
            reply = await brain.ask(messages, [{"name": live.COMPUTER_USE}])
            if wire.turn <= before:
                raise RuntimeError("Unexpected autonomous desktop action")
            action = wire.history[-1]
            if not reply.calls:
                if action["name"] != "finish" or action["args"]:
                    raise RuntimeError("Invalid end of session")
                c.act("finish")
                return
            (call,) = reply.calls
            if call["name"] != live.COMPUTER_USE or call["id"] != wire.latest["id"]:
                raise RuntimeError("Unexpected tool envelope")
            name, args = json.loads(call["args"]["code"])
            if [name, args] != [action["name"], action["args"]] or name not in FIELDS:
                raise RuntimeError("Mismatched command")
            if name == "query_depth":
                args = [
                    int(x) if isinstance(x, float) and x.is_integer() else x
                    for x in args
                ]
            try:
                result = c.act(name, *args)
            except (ValueError, TypeError) as ex:
                result = {"error": str(ex)}
                c.record(invalid=result)
            text = json.dumps(
                {k: result[k] for k in SENSOR if k in result}, allow_nan=False
            )
            messages.extend(
                [
                    {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "id": call["id"],
                                "type": "function",
                                "function": {
                                    "name": live.COMPUTER_USE,
                                    "arguments": json.dumps(call["args"]),
                                },
                            }
                        ],
                    },
                    {
                        "role": "tool",
                        "tool_call_id": call["id"],
                        "content": [
                            {"text": text},
                            {
                                "image_url": {
                                    "url": "data:image/png;base64," + observe(c, wire)
                                }
                            },
                        ],
                    },
                ]
            )
        raise BudgetReached(f"{budget} decisions exhausted")
    finally:
        c.record(brain_calls=brain.calls, model_calls=wire.turn, refusals=brain.refused)
        await brain.close()


def plan_sky(c, predict=infer, *, finish_check=True):
    asyncio.run(episode(c, predict, finish_check=finish_check))
