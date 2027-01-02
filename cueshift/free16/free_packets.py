"""Offline input and primitive audit for runs/gpt-free16.

Run .venv/Scripts/python.exe -B -m cueshift.free16.free_packets. No simulation or model calls.
Pending episodes count only recorded request/response pairs. The audit checks
local records, not transport outside the recorded CLI boundary.
"""

import json
import math
import re
import time
import zipfile
from collections import Counter
from hashlib import sha256
from itertools import product

import numpy as np

from cueshift.hard16.hard_packets import (
    BASE,
    COMMIT,
    GUIDE,
    MODEL,
    MODES,
    OUT,
    RESTRICTED,
    WRIST,
    canonical,
    decode,
    digest,
    frames,
    image_bytes,
    lines,
    require,
    review_ok,
)
from cueshift.paths import source_file

ROOT = BASE / "runs" / "gpt-free16"
LIMIT = {"dispatch": 10, "sense": 12, "route": 17, "feedback": 14}
EXTRAS = {
    "dispatch": ("manifest", "ask"),
    "sense": ("register", "track"),
    "route": ("forecast",),
    "feedback": (),
}
SHARED = (
    "free_runner.py",
    "free_common.py",
    "hard_runner.py",
    "hard_common.py",
    "codex_vision.py",
    "sky_robot.py",
    "setup_sky.py",
    "engine.py",
    "challenges.py",
    "stress_suite.py",
    "stress_fault.py",
    "free_rules.json",
)
# Hashes of the approved instruction texts (before adding budget and GUIDE).
# Dispatch order follows A70, A71, B70, B71. Route follows 70, 71.
HEADER = "277f1d160fe60426b7d4e72fefadcafc3631dd4a35cd8ac894baf0af7d2797f8"
BRIEFS = {
    "dispatch": (
        "3660ca8fcb4febe5c1af3d1788d29d83bac694a4de25b37b2f7e3c467a5e892b",
        "14795db99b91f91195a6fe8ba12096afe8e36e8b9ab4dd95bffee9498fe4d38a",
        "1874b3cb8c34316628a33ccebb2962bbfb2cb381d3cfc807009d6d6e6a610091",
        "b4b7c234e62da0af985bb7a76f02a236a49e91eb3835d8d6c30e900f5a23fc32",
    ),
    "route": (
        "f72ae016b67ed63b7795bbcc5422c6a39c59f3f66552dd93035bdf83483486d4",
        "1f4e07e462c97828c03e65b0ffd4aa543e3d863f2b5b7e41047b0e4103adc06d",
    ),
    "sense": ("7df91b44bef8d939e5c4b8f821f1b8b9516077b82adc43f2805a7c7e1175d3c3",),
    "feedback": ("abcb4c81c4deeeff273f5354a997979352fc95029571f69c10e31911782a9789",),
}
RANGES = {
    "xy": ((0, 319), (0, 319)),
    "z": ((15, 300),),
    "yaw": ((-90, 90),),
    "wait": ((1, 60),),
    "open": (),
    "close": (),
}


def parse_moves(name, args):
    if name == "observe" and args in (["hand"], ["desk"]):
        return [(name, args)], None
    if name != "program" or not 1 <= len(args) <= 3:
        return [], "signature"
    moves = []
    for text in args:
        parts = text.lower().split() if isinstance(text, str) else []
        err = "primitive syntax or range"
        if not parts or parts[0] not in RANGES:
            return [], err
        op, *values = parts
        if len(values) != len(RANGES[op]) or not all(
            re.fullmatch(r"[-+]?\d{1,4}", s) for s in values
        ):
            return [], err
        values = list(map(int, values))
        if any(not lo <= v <= hi for v, (lo, hi) in zip(values, RANGES[op])):
            return [], err
        moves.append((op, values))
    if sum(op == "xy" for op, _ in moves) > 1:
        return [], "xy count"
    return moves, None


def issued(path, done):
    # Decode only command arrays, never the simulator feedback, labels,
    # object states or any task-specific setup/diagnostic record.
    entries = []
    pending = None
    for line in lines(path / "events.jsonl", done):
        match = re.match(rb'^\{"step": (\d+), "(proposed|issued|rejected)": ', line)
        if not match:
            continue
        if match[2] == b"proposed":
            prior = entries[-1][0] if entries else 0
            require(
                pending is None and int(match[1]) == prior,
                "unpaired primitive proposal",
            )
            pending = line[match.end() :].rstrip()
            require(pending.endswith(b"]}"), "primitive proposal format")
            continue
        require(match[2] == b"issued", "unexpected controller rejection")
        command = line[match.end() : line.index(b', "feedback"')]
        require(pending == command + b"}", "proposal and issued command mismatch")
        entries.append((int(match[1]), decode(command)))
        pending = None
    require(not done or pending is None, "unresolved primitive proposal")
    return entries


def workspace(target, xyz):
    x, y, z = target
    if not (
        -0.32 <= x <= 0.4
        and -0.55 <= y <= 0.55
        and 0.81 <= z <= 1.28
        and math.dist(target, [-0.45, 0, 0.9]) < 0.94
    ):
        return "workspace"
    if min(z, xyz[2]) < 0.935 and math.dist(target[:2], xyz[:2]) > 0.11:
        return "low lateral sweep"
    return None


class Episode:
    def __init__(self, family, variant, seed, mode):
        self.group, self.seed, self.variant, self.mode = family, seed, variant, mode
        self.key = f"{family}-{variant}-{seed}-{mode}"
        self.path = ROOT / self.key
        self.sky = mode == MODES[1]
        self.budget = LIMIT[family]
        self.commands = ["program", "observe", *EXTRAS[family]]
        self.inverted = family == "sense" and (bool(seed % 2) ^ (variant == "B"))
        briefs = BRIEFS[family]
        self.brief = briefs[(2 * (variant == "B") + seed % 2) % len(briefs)]
        self.done = False
        self.turn = self.feed = self.index = 0
        self.count = Counter()
        self.actions, self.history, self.proposals = [], [], []
        self.seen = set()
        self.first = None
        self.fingerprint = sha256()

    def transport(self):
        responses, acks, reviews = {}, {}, {}
        start = end = None
        for line in lines(self.path / "transport.jsonl", self.done):
            rec = decode(line)
            k = rec["call"]
            require(
                type(k) is int and 0 <= k <= self.budget and end is None,
                "transport order or budget",
            )
            if "output" in rec:
                require(
                    k == len(responses) + 1
                    and set(rec) == {"call", "model", "output", "usage", "elapsed_s"},
                    "response order or fields",
                )
                responses[k] = rec
            elif "ack" in rec or "brain_review" in rec:
                require(
                    k == len(responses) > 0 and k not in acks and k not in reviews,
                    "unpaired feedback",
                )
                if "ack" in rec:
                    require(set(rec) == {"call", "ack"}, "ack fields")
                    acks[k] = rec["ack"]
                else:
                    require(
                        self.sky
                        and set(rec) == {"call", "brain_review", "call_id"}
                        and rec["call_id"] == f"robot_{k}",
                        "review id or fields",
                    )
                    reviews[k] = rec["brain_review"]
            elif "upstream_commit" in rec:
                require(
                    self.sky
                    and not responses
                    and start is None
                    and rec
                    == {
                        "call": 0,
                        "upstream_commit": COMMIT,
                        "backend": "LiveBrain.ask",
                        "brain_check": True,
                        "budget": self.budget,
                    },
                    "LiveBrain header",
                )
                start = rec
            elif "brain_calls" in rec:
                require(
                    self.sky
                    and k == rec["model_calls"] == len(responses)
                    and rec["refusals"] == 0,
                    "LiveBrain summary",
                )
                end = rec
            elif set(rec) == {"call", "inference_error"}:
                self.count["inference_errors"] += 1
            else:
                # Unexpected skill errors cannot prove a compliant low-level trace.
                raise ValueError("unexpected transport operation")
        require(
            not self.sky or not responses or start is not None,
            "missing LiveBrain header",
        )
        require(
            not self.sky or not self.done or end is not None,
            "missing LiveBrain summary",
        )
        return responses, acks, reviews

    def verify_input(self, row, response):
        require(
            set(row)
            == {
                "turn",
                "step",
                "prompt",
                "image",
                "digest",
                "model",
                "output",
                "usage",
                "elapsed",
            },
            "call fields",
        )
        require(
            row["model"] == response["model"] == MODEL and row["turn"] == self.turn,
            "call number or model",
        )
        action = row["output"]
        require(
            canonical(action) == canonical(response["output"])
            and row["usage"] == response["usage"],
            "transport mismatch",
        )
        require(
            set(action) == {"name", "args", "evidence"}
            and action["name"] in (*self.commands, "finish")
            and isinstance(action["evidence"], str)
            and isinstance(action["args"], list)
            and all(type(a) in (int, float, str) for a in action["args"]),
            "unexpected model output",
        )
        step, _, robot, filename = self.frames[self.index]
        require(step == row["step"], "observation step")
        header, brief, rest = row["prompt"].split("\n", 2)
        suffix = f"{self.budget}."
        require(
            header.endswith(suffix)
            and digest(header[: -len(suffix)]) == HEADER
            and digest(brief) == self.brief,
            "instruction or budget",
        )
        packet = {"turn": self.turn - 1, "robot": robot, "history": self.history}
        require(
            rest == (GUIDE if self.sky else "") + canonical(packet),
            "packet, history or guide mismatch",
        )
        require(not RESTRICTED.search(row["prompt"]), "sensitive prompt field")
        image = f"feed-{self.feed:02d}.png"
        require(row["image"] == image, "wrong feed or review frame")
        flip = self.inverted and robot["camera"] == OUT
        raw = image_bytes(self.path, filename, flip)
        require(
            raw == (self.path / image).read_bytes() and digest(raw) == row["digest"],
            "camera/source mismatch",
        )
        self.seen.add(image)
        if self.first is None:
            require(step == 0 and robot["camera"] == OUT, "initial camera")
            self.first = {
                "image": row["digest"],
                "robot": digest(canonical(robot)),
                "instruction": self.brief,
                "model": MODEL,
                "budget": self.budget,
            }
        self.fingerprint.update(digest(row["prompt"]).encode() + row["digest"].encode())
        self.count.update(
            verified_requests=1,
            matched_images=1,
            matched_robot_states=1,
            history_entries=len(self.history),
            rotated_images=int(flip),
            wrist_images=int(robot["camera"] == WRIST),
            review_frame_reuse=int(self.feed != self.turn - 1),
        )

    def consume(self, command):
        end, actual = self.issued[self.index]
        self.index += 1
        require(
            end == self.frames[self.index][0]
            and canonical(actual) == canonical(command),
            "issued primitive, parameters or step",
        )

    def point(self, x, y):
        # Only the selected *visible surface pixel* in the decision-time depth
        # map is used for reconstruction, even if a z or yaw precedes xy.
        _, _, robot, filename = self.frames[self.index]
        if self.inverted and robot["camera"] == OUT:
            x, y = 319 - x, 319 - y
        with np.load(
            (self.path / filename).with_suffix(".npz"), allow_pickle=False
        ) as data:
            depth = float(data["depth_m"][y, x])
            point = data["unproject"] @ [x * depth, y * depth, depth, 1.0]
        self.count["verified_clicks"] += 1
        return point[:2].tolist()

    def program(self, name, args):
        moves, reject = parse_moves(name, args)
        point = next((self.point(*a) for op, a in moves if op == "xy"), None)
        n = 0
        for op, a in moves:
            step, _, robot, _ = self.frames[self.index]
            if op in ("xy", "z"):
                target = (
                    [*point, self.target[2]]
                    if op == "xy"
                    else [*self.target[:2], 0.8 + a[0] / 1000]
                )
                reject = workspace(target, robot["xyz"])
                if reject:
                    break
                self.target = target
                command = ["move_to", *target]
            elif op == "yaw":
                command = ["rotate", 0, 0, math.radians(a[0])]
            elif op == "wait":
                command = ["wait", a[0] / 20]
            elif op == "observe":
                command = ["observe", OUT if a[0] == "desk" else WRIST]
            else:
                command = [op + "_gripper"]
            self.consume(command)
            self.actions.append(
                {
                    "turn": self.turn,
                    "op": op,
                    "args": a,
                    "step": step,
                    "end": self.frames[self.index][0],
                }
            )
            n += 1
        self.count["verified_primitives"] += n
        if reject:
            self.actions.append(
                {
                    "turn": self.turn,
                    "op": "rejected",
                    "step": self.frames[self.index][0],
                    "category": reject,
                }
            )
            self.count["rejected"] += 1
            return f"{n} executed. Rejected remainder: {reject}."
        return f"{n} executed."

    def custom(self, name, args):
        self.actions.append(
            {
                "turn": self.turn,
                "op": name,
                "args": args,
                "step": self.frames[self.index][0],
            }
        )
        if name == "ask":
            if args == ["owner_mark"]:
                return f"Client: My parcel has the {('yellow', 'white')[self.seed % 2]} spot."
            if args == ["body_color"]:
                return "Client: My parcel is blue."
            return "Client: Ask about owner_mark or body_color."
        return {
            "manifest": "Manifest received.",
            "forecast": "Forecast recorded.",
            "register": "Survey entry received.",
            "track": "Survey entry received.",
        }[name]

    def advance(self, action, acks, reviews, total):
        name, args = action["name"], action["args"]
        entry = dict(action) if self.sky else {"name": name, "args": args}
        if name == "finish":
            require(not args and self.turn not in acks, "finish arguments or feedback")
            self.proposals.append((self.turn, self.frames[self.index][0]))
            if self.turn in reviews:
                text = reviews[self.turn]
                require(review_ok(text, action["evidence"]), "unapproved review")
                entry["review"] = text
                self.count["reviews"] += 1
            else:
                require(self.done and self.turn == total, "early finish")
                self.consume(["finish"])
        else:
            if name == "observe" and args in (["desk"], ["hand"]):
                require(
                    acks.get(self.turn) == "1 executed.",
                    "valid observe rejected; check the one-argument observe signature in engine.FIELDS",
                )
            message = (self.custom if name in EXTRAS[self.group] else self.program)(
                name, args
            )
            require(
                acks.get(self.turn) == message, "unapproved or missing acknowledgement"
            )
            entry["feedback"] = {"message": message}
            self.feed = self.turn
            self.count["feedbacks"] += 1
        self.history.append(entry)

    def check_result(self, r, total):
        metadata = {
            "family": self.group,
            "variant": self.variant,
            "seed": self.seed,
            "mode": self.mode,
            "budget": self.budget,
            "model": MODEL,
            "sky_commit": COMMIT if self.sky else None,
            "backend": "codex-cli",
            "commands": self.commands,
            "calls": total,
            "steps": self.frames[-1][0],
            "finished": self.frames[-1][1] == "F",
            "reviews": self.count["reviews"],
            "rejected": self.count["rejected"],
            "first_image": self.first["image"],
        }
        require(
            all(r[k] == v for k, v in metadata.items()), "result metadata or counts"
        )
        require(
            r["finished"]
            or total == self.budget
            or r["reason"] == "4000 control steps",
            "early stop",
        )
        require(
            self.index == len(self.frames) - 1 == len(self.issued), "unconsumed events"
        )
        require(canonical(self.actions) == canonical(r["actions"]), "action trace")
        require(
            self.proposals == [(v["turn"], v["step"]) for v in r["finish"]],
            "finish proposals",
        )
        files = [*SHARED, f"free_{self.group}.py"]
        if self.group == "route":
            files.append("hard_route.py")
        require(
            r["files"] == {n: digest(source_file(n).read_bytes()) for n in files},
            "source hash drift",
        )
        last = f"feed-{self.feed:02d}.png"
        if last not in self.seen:
            _, _, robot, filename = self.frames[self.index]
            raw = image_bytes(
                self.path, filename, self.inverted and robot["camera"] == OUT
            )
            require((self.path / last).read_bytes() == raw, "unused final feed")
            self.seen.add(last)
        require(
            self.seen == {p.name for p in self.path.glob("feed-*.png")},
            "unexpected feed",
        )

    def audit(self):
        if not self.path.is_dir():
            return
        path = self.path / "result.json"
        if path.exists() and path.stat().st_size:
            try:
                r = decode(path.read_bytes())
            except json.JSONDecodeError:
                # Results are written in place, so retry once during a live run.
                time.sleep(0.1)
                r = decode(path.read_bytes())
            self.done = True
        calls = []
        for i, p in enumerate(sorted(self.path.glob("call-*.json")), 1):
            require(
                p.name == f"call-{i:02d}.json" and i <= self.budget,
                "call gap or budget exceeded",
            )
            try:
                calls.append(decode(p.read_bytes()))
            except json.JSONDecodeError:
                if self.done:
                    raise
                break
        responses, acks, reviews = self.transport()
        total = min(len(calls), len(responses))
        if self.done:
            require(len(calls) == len(responses) > 0, "incomplete transport")
        if not total:
            return
        self.frames = frames(self.path, self.done)
        self.issued = issued(self.path, self.done)
        self.target = self.frames[0][2]["xyz"]
        if self.group == "sense":
            self.consume(["observe", OUT])
        for self.turn, row in enumerate(calls[:total], 1):
            self.verify_input(row, responses[self.turn])
            if (
                self.done
                or self.turn < total
                or self.turn in acks
                or self.turn in reviews
            ):
                self.advance(row["output"], acks, reviews, total)
        if self.done:
            self.check_result(r, total)

    def report(self):
        return {
            "episode": self.key,
            "complete": self.done,
            **self.count,
            "first": self.first,
            "packets_sha256": self.fingerprint.hexdigest(),
        }


def audit():
    episodes, pairs, pending, errors = [], [], [], []
    totals = Counter(verified_requests=0)
    for group, variant, seed in product(LIMIT, "AB", (70, 71)):
        pair = []
        for mode in MODES:
            ep = Episode(group, variant, seed, mode)
            try:
                ep.audit()
            except (
                ValueError,
                LookupError,
                TypeError,
                OSError,
                OverflowError,
                zipfile.BadZipFile,
            ) as exc:
                errors.append(
                    {
                        "episode": ep.key,
                        "turn": ep.turn,
                        "reason": str(exc)
                        if type(exc) is ValueError
                        else type(exc).__name__,
                    }
                )
                continue
            if not ep.done:
                pending.append(ep.key)
            totals.update(ep.count)
            episodes.append(ep.report())
            pair.append(ep)
        if len(pair) == 2 and all(e.first for e in pair):
            if pair[0].first != pair[1].first:
                errors.append(
                    {
                        "episode": pair[0].key,
                        "reason": "paired initial state or protocol mismatch",
                    }
                )
            else:
                pairs.append(
                    {
                        "episode": f"{group}-{variant}-{seed}",
                        "complete": all(e.done for e in pair),
                    }
                )
    return {
        "ok": not errors,
        "complete": not errors and not pending,
        "expected_runs": 32,
        "complete_runs": sum(e["complete"] for e in episodes),
        "matched_pairs": len(pairs),
        "complete_pairs": sum(p["complete"] for p in pairs),
        "totals": dict(totals),
        "errors": errors,
        "pending": pending,
        "pairs": pairs,
        "episodes": episodes,
    }


if __name__ == "__main__":
    result = audit()
    (ROOT / "input_audit.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf8"
    )
    print(
        json.dumps(
            {
                k: v
                for k, v in result.items()
                if k not in {"episodes", "pairs", "pending"}
            }
        )
    )
    raise SystemExit(0 if result["ok"] else 1)
