"""Audit recorded high-level model packets offline without loading the simulator.

Usage: .venv/Scripts/python.exe -B -m cueshift.hard16.hard_packets
The only output file is runs/gpt-hard16/input_audit.json. Pending trials are
checked through the latest complete call/transport pair, never counted as done.
"""

import json
import math
import re
from collections import Counter
from hashlib import sha256
from io import BytesIO
from itertools import product

from PIL import Image

from cueshift.paths import ROOT as REPO_ROOT
from cueshift.paths import source_file

BASE = REPO_ROOT
ROOT = BASE / "runs" / "gpt-hard16"
MODEL = "gpt-6.3-astra"
COMMIT = "0876fdae4dce58795ec35f30c5226d8d6147c5e7"
MODES = ("agent2act", "openskydive")
OUT, WRIST = "agentview", "robot0_eye_in_hand"
LIMIT = {"goal": 8, "feedback": 10, "route": 11, "sense": 11}
STAGES = ("body_side", "signal", "anchor", "track", "pickup", "update", "deliver", "done")
SKILLS = {
    "goal": ("plan", "ask", "wrist", "identify", "collect"),
    "feedback": ("take", "recover", "check", "deliver", "unlatch", "inspect"),
    "route": ("plan", "predict", "grasp", "check", "deliver"),
    "sense": STAGES[:-1],
}
HEADER = (
    "Control the simulated Panda via one skill call per turn. Use only the supplied RGB, "
    "robot state, action history and feedback. No tools, files or external data. "
    "Pixel origin is top left, x right, y down, range 0 to 319. Robot xyz is the gripper "
    "center. A clicked pixel samples its visible depth, never an object pose. "
    "Return name, positional args (numbers or strings, [] when empty), evidence (brief visible facts). "
    "End with finish() only when complete. The budget is {} model requests including any reviews."
)
GUIDE = (
    "Plan from the latest picture. Compare the result of each action with the intended effect. "
    "Use your previous observations as fallible notes. Before finish, check each requirement against the latest evidence. "
    "Fix mistakes when possible. Report only what you can verify.\n"
)
# Exact, independently frozen hashes of the approved public instructions,
# indexed by episode and/or the stage reconstructed from prior commands.
INSTRUCTIONS = {
    "goal": {
        "A52": "4efefe9fb658f8abef9753aea859deda3845902d145150ed4eb2ba7baa22f981",
        "A53": "258daea13c1a9c33205d1b52942658e762915f9e79beddde89e41e5e9fa64d3a",
        "B52": "0cf997dbd61abf0cfaced75b612d0ccf1141c81c2f20a86e72b0de6470db69f5",
        "B53": "49cc3d2f8240a054b4783c05a7d98d5503fb564ac1aee04e1a6b8b749a66758a",
    },
    "route": {
        "52": "c52ecf3ff385585bb68ec184c8064bcb2a7f27ccb64ffc3ab83d9eb4fb1e81e6",
        "53": "29ff8394e0346034f1c9d8fd122b260e7832fb23982e621b9563343b17cf0084",
    },
    "sense": {
        "body_side52": "e21f1b779de0e82b492a6235129ee93e53e8a44ca05150888db531c018124569",
        "body_side53": "f7e47f6eee657436b1ab878efeda365813d69ba2c13fb787b36607f91d4723ee",
        "signal": "948843c18b1f6997bc2fc793ed7e77f2c75c408ffc2d97d49cf3454f18835d10",
        "anchor": "46f37cb6bf8932e92159cb4b86a964df2e027d1eaf5226f09b88d3dcfb85e5a8",
        "track": "91fe9b5e2d75f64d0ad6d059efb81f7b4257ff903176dda6c3792e1ad4bcb25c",
        "pickup": "cfa982776397772c124476427e0826446b06bd9f9174268c0093f18fb0cec141",
        "update": "c93a7bb5777bd72651a3613d114378fb566ffeaf87b10948fdabea072e60051e",
        "deliver": "c423c436eba37f551dec907dd7bdc044dffa1e4f8f08d5a63e41ed8f8ad2a62e",
        "done": "71dd10c6090628256fa69a86667af857fd6b4d67101c57e8337cae11ea73cfb0",
    },
    "feedback": {
        "0": "fca3c44092becf8bbb4371bb6f5ada425144ec65a5db714d71383a908ca8018a",
        "1": "bb96a3d8bbb6ea4edf57108d3c3b55f19e9420f22cf3b65a39199a2752928857",
    },
}
# Static upstream review texts, with no app state, observations or scores.
REVIEWS = {
    "6b1291dbc9f7522b34c3b37e150b8f6735f6815624b3bdee305c5075a058bea6",
    "f8efcd3fb1c208d6d843a94e419af8d04a61390983529309da73c1327646b34a",
    "49d5709f939bb2ea3c1d48d6f76588f4796a369b341c53ea48bd0c662c7cc99f",
}
DIGIT_REVIEW = "72041855e60915f198e4615581a4df25094c228125650cd075713cc50d449cd1"
RESTRICTED = re.compile(
    r'\b(?:ground_truth|target_bin_placements|body_xpos|sim\.data|objects_state|'
    r'object_pos|object_xyz|target_xyz|world_xyz|object_quat|seed|variant)\b'
    r'|"(?:objects|reward|success|score|assessment|marks|diag|judge|hidden|labels|'
    r'truth|target|task|step|budget|files|trace_hash)"\s*:',
    re.I,
)
PRIMITIVE = {
    "query_depth": "Q", "observe": "V", "move_to": "M", "rotate": "R",
    "open_gripper": "O", "close_gripper": "C", "wait": "W", "finish": "F",
}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(value):
    return sha256(value if isinstance(value, bytes) else value.encode()).hexdigest()


def unique(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), "duplicate JSON keys")
    return result


def decode(text):
    return json.loads(text, object_pairs_hook=unique)


def canonical(obj):
    return json.dumps(obj, allow_nan=False)


def lines(path, done):
    if not path.exists() and not done:
        return
    with path.open("rb") as f:
        for line in f:
            if line.endswith(b"\n"):
                yield line
            else:
                require(not done, "truncated journal line")


def frames(path, done):
    """Slice only the public observation prefix or issued skill identifier.
    Never deserialize the simulator journal as a JSON object or read labels,
    diagnostics, object states, action feedback or motion coordinates.
    """
    saved = []
    action = None
    camera = OUT
    for line in lines(path / "events.jsonl", done):
        match = re.match(rb'^\{"step": (\d+), "(issued|observation)": ', line)
        if not match:
            continue
        step = int(match[1])
        if match[2] == b"issued":
            tag = re.match(rb'\["([a-z_]+)"', line[match.end():match.end()+32])
            require(tag and action is None, "unpaired primitive")
            key = tag[1].decode()
            action = PRIMITIVE[key]
            if key == "observe":
                camera = decode(line[match.end():line.index(b', "feedback"')])[1]
                require(camera in (OUT, WRIST), "unknown view")
            continue
        # The rest of this line belongs to the offline evaluator.
        obs = decode(line[:line.index(b', "success":')] + b"}")
        require(set(obs) == {"step", "observation", "frames"}, "camera event fields")
        require((action is None) == (not saved), "missing camera event")
        robot = obs["observation"]
        sizes = {"xyz": 3, "quat_xyzw": 4, "joints": 7, "fingers": 2}
        require(set(robot) == {"camera", *sizes} and robot["camera"] == camera, "robot keys or camera")
        for field, size in sizes.items():
            values = robot[field]
            require(type(values) is list and len(values) == size and all(
                type(x) in (float, int) and math.isfinite(x) for x in values
            ), "invalid robot sensor")
        names = {v: f"{len(saved):03d}-{v}.png" for v in (OUT, WRIST)}
        require(obs["frames"] == names, "camera frame names")
        prior = saved[-1][0] if saved else 0
        require(step == prior if action in (None, "Q", "V", "F") else step > prior, "capture order")
        saved.append((step, action, robot, names[camera]))
        action = None
    require(not done or action is None, "missing final observation")
    return saved


def review_ok(text, evidence):
    if digest(text) in REVIEWS:
        return True
    # The only variable part of this review must be copied from the answer.
    m = re.search(r"answer has ([0-9]{3,}(?:, [0-9]{3,}){0,2}), which", text)
    # LiveBrain also removes the separator in a three-place decimal (e.g.
    # robot height 0.989), treating it as a thousands separator.
    plain = evidence.replace("\u200e", "").replace("\u200f", "")
    plain = re.sub(r"(?<=\d)[.,'’\u00a0\u2009\u202f](?=\d{3}\b)", "", plain)
    numbers = re.findall(r"\d{3,}", plain)
    return bool(
        m and digest(text[:m.start(1)] + "{numbers}" + text[m.end(1):]) == DIGIT_REVIEW
        and all(n in numbers for n in m[1].split(", "))
    )


def image_bytes(path, filename, flip):
    raw = (path / filename).read_bytes()
    with Image.open(BytesIO(raw)) as im:
        require(im.format == "PNG" and im.mode == "RGB" and im.size == (320, 320), "image format")
        require(not im.info, "unexpected PNG metadata")
        out = BytesIO()
        im.save(out, "PNG")
        require(raw == out.getvalue(), "noncanonical source frame")
        if flip:
            out = BytesIO()
            im.transpose(Image.Transpose.ROTATE_180).save(out, "PNG")
        return out.getvalue()


class Episode:
    def __init__(self, family, variant, seed, mode):
        self.group, self.variant, self.seed, self.mode = family, variant, seed, mode
        self.sky = mode == MODES[1]
        self.key = f"{family}-{variant}-{seed}-{mode}"
        self.path = ROOT / self.key
        self.result = self.path / "result.json"
        self.done = self.result.exists() and self.result.stat().st_size > 0
        self.count = Counter()
        self.stage = 0
        self.picks = 0
        self.waiting = False
        self.feed = 0
        self.history = []
        self.seen_feeds = set()
        self.index = int(family == "sense")  # explicit initial external-camera selection
        self.first = None
        self.turn = 0
        self.fingerprint = sha256()

    def template(self):
        stage = STAGES[self.stage]
        key = {
            "goal": self.variant + str(self.seed),
            "feedback": str(int(self.waiting)),
            "route": str(self.seed),
            "sense": stage + (str(self.seed) if self.stage == 0 else ""),
        }[self.group]
        rotate = self.group == "sense" and (
            (stage == "body_side" and self.variant == "B")
            or (stage == "track" and self.variant == "A")
        )
        return INSTRUCTIONS[self.group][key], rotate

    def verify_input(self, row, response):
        require(set(row) == {
            "turn", "step", "prompt", "image", "digest", "model", "output", "usage", "elapsed"
        }, "call envelope")
        require(row["model"] == response["model"] == MODEL, "model mismatch")
        require(row["turn"] == self.turn == response["call"], "call numbering")
        require(row["output"] == response["output"] and row["usage"] == response["usage"], "transport mismatch")
        action = row["output"]
        require(set(action) == {"name", "args", "evidence"}, "unexpected model output fields")
        require(action["name"] in (*SKILLS[self.group], "finish"), "unexpected tool name")
        require(type(action["evidence"]) is str and type(action["args"]) is list
                and all(type(a) in (str, int, float) for a in action["args"]), "invalid output format")
        step, _, robot, filename = self.frames[self.index]
        require(step == row["step"], "wrong observation step")
        expected, flip = self.template()
        header, instruction, rest = row["prompt"].split("\n", 2)
        require(header == HEADER.format(LIMIT[self.group]) and digest(instruction) == expected, "instruction or budget")
        packet = {"turn": self.turn - 1, "robot": robot, "history": self.history}
        require(rest == (GUIDE if self.sky else "") + canonical(packet), "packet, history or guide mismatch")
        require(not RESTRICTED.search(row["prompt"]), "sensitive field in prompt")
        image = f"feed-{self.feed:02d}.png"
        require(row["image"] == image, "wrong feed or review frame")
        raw = image_bytes(self.path, filename, flip)
        require(raw == (self.path / image).read_bytes() and digest(raw) == row["digest"], "image/source mismatch")
        self.seen_feeds.add(image)
        if self.first is None:
            require(step == 0 and robot["camera"] == OUT, "initial camera")
            self.first = {
                "image": row["digest"], "robot": digest(canonical(robot)),
                "instruction": expected, "model": row["model"], "budget": LIMIT[self.group],
            }
        self.fingerprint.update(digest(row["prompt"]).encode() + row["digest"].encode())
        self.count["verified_requests"] += 1
        self.count["history_entries"] += len(self.history)
        self.count["matched_images"] += 1
        self.count["matched_robot_states"] += 1
        self.count["rotated_images"] += int(flip)
        self.count["wrist_images"] += int(robot["camera"] == WRIST)
        self.count["review_frame_reuse"] += int(self.feed != self.turn - 1)

    def feedback(self, name, args, invalid):
        """Reconstruct the user-visible reply and legal primitive sequence."""
        group = self.group
        if group == "feedback":
            self.waiting = False
        if invalid:
            return "Invalid skill or arguments. Check the action signature and select visible pixels.", None
        if group == "sense":
            require(STAGES[self.stage] == name, "unexpected sense transition")
            self.stage += 1
            return "Command processed. Inspect the current image.", {
                "anchor": "V", "track": "V", "pickup": "QO?M?MMCMM", "deliver": "QMMOMW",
            }.get(name, "")
        if group == "goal":
            if name == "ask":
                if args == ["owner_mark"]:
                    color = ("yellow", "white")[self.seed % 2]
                    return f"Customer reply: My cube has the {color} top spot.", ""
                if args == ["body_color"]:
                    return "Customer reply: My cube is blue.", ""
                return "Ask about owner_mark or body_color.", ""
            if name == "plan":
                return "Dispatch plan recorded.", ""
            if name == "wrist":
                return ("Wrist camera selected.", "V") if not args else ("Unknown command or argument list.", "")
            if len(args) != 2 or any(type(z) is not int or not 0 <= z < 320 for z in args):
                return "Use two integer pixels from the current image.", ""
            if name == "identify":
                return "Inventory point recorded.", ""
            return "Pickup cycle complete. Check the current image and fingers.", "QO?M?MMCMW"
        if group == "route":
            return {
                "plan": ("Transfer order recorded.", ""),
                "predict": ("Forecast recorded.", ""),
                "check": ("Prerequisite decision recorded.", ""),
                "grasp": ("Pickup attempted. Inspect the new image and fingers.", "QROMMCMW?"),
                "deliver": ("Release attempted. Inspect the table.", "Q(MM)?MMOMW"),
            }[name]
        if name == "check":
            if args not in (["held"], ["lost"]):
                return "Use check with held or lost.", ""
            return "Observation recorded.", ""
        if name in ("take", "recover"):
            if len(args) != 2 or (self.picks > 0) != (name == "recover"):
                return "Review pickup command type and pixel arguments.", ""
            self.picks += 1
            self.waiting = self.picks == 2
            return "Pickup cycle finished. Inspect the new image.", "QO?M?MMCMW"
        if name == "deliver":
            if not (len(args) == 3 and all(type(a) in (int, float) and 0 <= a < 320 for a in args[1:])
                    and args[0] == ("left" if args[1] < 160 else "right")):
                return "Supply side and two pixels with matching image half.", ""
            return "Delivery cycle completed. Check the result visually.", "QMM(OM)?W"
        if name == "unlatch" and not args:
            return "Release command completed.", "(MOMW)?"
        if name == "inspect" and not args:
            return "Waited one second.", "W"
        return "Unknown command or arity.", ""

    def advance(self, action, next_step, error, review):
        name, args = action["name"], action["args"]
        entry = dict(action) if self.sky else {"name": name, "args": args}
        if review:
            require(name == "finish" and self.sky and not error, "unexpected review")
            require(review["call_id"] == f"robot_{self.turn}", "review id")
            require(review_ok(review["brain_review"], action["evidence"]), "unapproved review")
            entry["review"] = review["brain_review"]
            self.count["reviews"] += 1
            pattern = ""
        elif name == "finish":
            require(not args and self.done and self.turn == self.result_row["calls"], "finish before remaining calls")
            pattern = "F"
        else:
            message, pattern = self.feedback(name, args, error)
            self.feed = self.turn
            entry["feedback"] = {"message": message}
            self.count["feedbacks"] += 1
            self.count["skill_errors"] += int(error)
        self.history.append(entry)
        # Observe and query_depth are zero-step events. Consume them only as
        # part of the matching action. Never match an arbitrary historical PNG.
        start = self.index
        if pattern in ("V", "F"):
            self.index += 1
        elif error and next_step == self.frames[start][0] and start + 1 < len(self.frames):
            if self.frames[start + 1][1] == "Q" and name in ("grasp", "deliver", "take", "recover", "pickup", "collect"):
                self.index += 1
        while self.frames[self.index][0] < next_step:
            self.index += 1
        sequence = "".join(x[1] for x in self.frames[start + 1:self.index + 1])
        require(self.frames[self.index][0] == next_step, "observation boundary")
        if pattern is not None:
            require(re.fullmatch(pattern, sequence), "primitive sequence")
        else:
            require(not set(sequence).intersection("VF"), "invalid camera or finish on error")
        if pattern == "V":
            expected = OUT if name == "track" else WRIST
            require(self.frames[self.index][2]["camera"] == expected, "wrong camera transition")

    def audit(self):
        if not self.path.is_dir():
            return
        if self.done:
            try:
                self.result_row = decode(self.result.read_bytes())
            except json.JSONDecodeError:
                # A result is written in place. Check again once the writer
                # has finished, without treating a live file as a failure.
                import time
                time.sleep(0.1)
                self.result_row = decode(self.result.read_bytes())
        requests = []
        for i, p in enumerate(sorted(self.path.glob("call-*.json")), 1):
            require(p.name == f"call-{i:02d}.json" and i <= LIMIT[self.group], "call gap or over budget")
            try:
                requests.append(decode(p.read_bytes()))
            except json.JSONDecodeError:
                if self.done:
                    raise
                break
        responses, reviews, errors = {}, {}, set()
        start = end = None
        for line in lines(self.path / "transport.jsonl", self.done):
            item = decode(line)
            call = item["call"]
            if "output" in item:
                require(call == len(responses) + 1, "transport ordering")
                responses[call] = item
            elif "brain_review" in item:
                require(call in responses and call not in reviews, "unpaired review")
                reviews[call] = item
            elif "skill_error" in item:
                require(call in responses and call not in errors, "unpaired error")
                errors.add(call)
            elif "upstream_commit" in item:
                require(start is None and self.sky, "duplicate or unexpected LiveBrain")
                start = item
            elif "brain_calls" in item:
                require(end is None and self.sky, "duplicate brain end")
                end = item
            elif "inference_error" in item:
                self.count["inference_errors"] += 1
            else:
                raise ValueError("unexpected transport operation")
        if self.done:
            r = self.result_row
            require(len(requests) == len(responses) == r["calls"] > 0, "incomplete transport")
            expected = (self.group, self.variant, self.seed, self.mode, LIMIT[self.group], MODEL,
                        COMMIT if self.sky else None, "codex-cli")
            require(tuple(r[k] for k in ("family", "variant", "seed", "mode", "budget", "model",
                                         "sky_commit", "backend")) == expected, "result metadata")
            require(r["reviews"] == len(reviews), "review count")
            require(r["finished"] or len(requests) == LIMIT[self.group]
                    or r["reason"] == "4000 control steps", "unexplained early stop")
            if self.sky:
                require(end and end["model_calls"] == len(responses) and end["refusals"] == 0, "brain summary")
            names = (f"hard_{self.group}.py", "hard_common.py", "hard_runner.py",
                     "codex_vision.py", "sky_robot.py", "engine.py")
            require(r["files"] == {n: digest(source_file(n).read_bytes()) for n in names}, "source hash drift")
        total = min(len(requests), len(responses))
        if not total:
            return
        if self.sky:
            require(start == dict(call=0, upstream_commit=COMMIT, backend="LiveBrain.ask",
                                  brain_check=True, budget=LIMIT[self.group]), "LiveBrain header")
        self.frames = frames(self.path, self.done)
        if self.group == "sense":
            require(self.frames[1][1] == "V", "missing sense calibration")
        for turn, row in enumerate(requests[:total], 1):
            self.turn = turn
            self.verify_input(row, responses[turn])
            if turn < total or self.done:
                next_step = requests[turn]["step"] if turn < total else r["steps"]
                self.advance(row["output"], next_step, turn in errors, reviews.get(turn))
        if self.done:
            require(self.index == len(self.frames) - 1, "unconsumed events")
            require((self.frames[-1][1] == "F") == r["finished"], "finish mismatch")
            require(r["first_image"] == self.first["image"], "initial digest")
            extra = f"feed-{self.feed:02d}.png"
            if extra not in self.seen_feeds:
                raw = image_bytes(self.path, self.frames[self.index][3], self.template()[1])
                require((self.path / extra).read_bytes() == raw, "unused final camera feed")
                self.seen_feeds.add(extra)
            require({p.name for p in self.path.glob("feed-*.png")} == self.seen_feeds, "unexpected feed")

    def report(self):
        return {
            "episode": self.key, "complete": self.done, **self.count,
            "first": self.first, "packets_sha256": self.fingerprint.hexdigest(),
        }


def audit():
    episodes, pairs, errors, pending = [], [], [], []
    totals = Counter()
    for group, variant, seed in product(LIMIT, "AB", (52, 53)):
        pair = []
        for mode in MODES:
            ep = Episode(group, variant, seed, mode)
            try:
                ep.audit()
            except Exception as exc:
                # No raw payloads or privileged information in the report.
                errors.append({"episode": ep.key, "turn": ep.turn,
                               "reason": str(exc) if type(exc) is ValueError else type(exc).__name__})
                continue
            if not ep.done:
                pending.append(ep.key)
            pair.append(ep)
            totals.update(ep.count)
            episodes.append(ep.report())
        if len(pair) == 2 and all(ep.first for ep in pair):
            if pair[0].first != pair[1].first:
                errors.append({"episode": pair[0].key, "reason": "paired initial state or protocol mismatch"})
            else:
                pairs.append({"episode": f"{group}-{variant}-{seed}", "complete": all(e.done for e in pair)})
    return {
        "ok": not errors, "complete": not errors and not pending,
        "expected_runs": 32, "complete_runs": sum(e["complete"] for e in episodes),
        "matched_pairs": len(pairs), "complete_pairs": sum(p["complete"] for p in pairs),
        "totals": dict(totals), "errors": errors, "pending": pending,
        "pairs": pairs, "episodes": episodes,
    }


if __name__ == "__main__":
    result = audit()
    (ROOT / "input_audit.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print(json.dumps({k: v for k, v in result.items() if k not in {"episodes", "pairs", "pending"}}))
    raise SystemExit(0 if result["ok"] else 1)
