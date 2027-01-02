"""Input-only audit of the 16 far-view trials, without simulator or model calls."""

import argparse
import json
import math
import re
from collections import Counter
from io import BytesIO
from itertools import product
from unittest.mock import patch

from PIL import Image

from cueshift.hard16 import hard_packets as normal
from cueshift.hard16.hard_packets import digest, require
from cueshift.paths import source_file

ROOT = normal.ROOT / "far"
SOURCE_IMAGE = normal.image_bytes
# Index of the x argument, followed by y. Non-pixel arguments must be intact.
PIXELS = {
    "goal": {"identify": 0, "collect": 0},
    "feedback": {"take": 0, "recover": 0, "deliver": 1},
    "sense": {"anchor": 0, "track": 0, "pickup": 0, "deliver": 0},
    "route": {"grasp": 1, "deliver": 0},
}
POINT_ONLY = {"anchor", "track", "identify"}


def image_bytes(path, filename, flip):
    # Check the native camera and orientation first, then reconstruct every
    # byte of the canvas (including the unobserved border and PNG metadata).
    native = SOURCE_IMAGE(path, filename, flip)
    canvas = Image.new("RGB", (320, 320), (27, 39, 53))
    with Image.open(BytesIO(native)) as image:
        canvas.paste(image.resize((96, 96), Image.Resampling.LANCZOS), (112, 112))
    out = BytesIO()
    canvas.save(out, "PNG")
    return out.getvalue()


def restore(group, name, args):
    """Map a copy for local checks. Never replace model-facing history."""
    result = list(args)
    pos = PIXELS[group].get(name)
    if pos is None:
        return result
    for i in range(pos, min(pos + 2, len(result))):
        v = result[i]
        if type(v) in (int, float):
            result[i] = math.floor((v - 112 + 0.5) * 320 / 96)
            require((112 <= v <= 207) == (0 <= result[i] < 320),
                    "fractional border click rounded inside viewport")
    return result


def issued_pixels(path, done):
    # Only public depth *requests*. The rest of each event (including the
    # depth, unprojected point and any simulator fields) is never parsed.
    result = {}
    index = 0
    for line in normal.lines(path / "events.jsonl", done):
        prefix = re.match(rb'^\{"step": \d+, "issued": ', line)
        if not prefix:
            continue
        index += 1
        if line.startswith(b'["query_depth",', prefix.end()):
            request = normal.decode(line[prefix.end():line.index(b', "feedback":')])
            require(len(request) == 3 and all(type(t) is int and 0 <= t < 320 for t in request[1:]),
                    "malformed depth request")
            result[index] = request[1:]
    return result


class FarEpisode(normal.Episode):
    def feedback(self, name, args, invalid):
        return super().feedback(name, restore(self.group, name, args), invalid)

    def advance(self, action, next_step, error, review):
        name, args = action["name"], action["args"]
        pos = PIXELS[self.group].get(name)
        coords = [] if pos is None else restore(self.group, name, args)[pos:pos + 2]
        valid = len(coords) == 2 and all(type(x) is int and 0 <= x < 320 for x in coords)
        if pos is not None:
            self.count["pixel_commands"] += 1
            self.count["invalid_pixels"] += int(not valid)
            self.count["point_only_commands"] += int(name in POINT_ONLY)
        if not hasattr(self, "queries"):
            self.queries = issued_pixels(self.path, self.done)
        before = self.index
        zero_step = next_step == self.frames[before][0]
        # A rejected click can share a step with the following command. Do
        # not attribute a later depth query to the rejection.
        if error and zero_step and self.queries.get(before + 1) != coords:
            message, _ = self.feedback(name, args, True)
            entry = dict(action) if self.sky else {"name": name, "args": args}
            self.history.append({**entry, "feedback": {"message": message}})
            self.feed = self.turn
            self.count["feedbacks"] += 1
            self.count["skill_errors"] += 1
        else:
            super().advance(action, next_step, error, review)
        used = [i for i in range(before + 1, self.index + 1) if self.frames[i][1] == "Q"]
        if used:
            require(valid and name not in POINT_ONLY and used == [before + 1],
                    "unexpected depth query")
            require(self.queries[used[0]] == coords, "wrong inverse pixel map")
            self.count["matched_depth_pixels"] += 1
        if pos is not None and not valid:
            require(error or self.group in ("goal", "feedback"), "invalid click accepted")
            require(self.index == before, "out-of-frame click changed simulator")
        require(self.history[-1]["args"] == args, "mapped pixels reused in history")


def camera_hash():
    manifest = (ROOT / "camera.sha256").read_text(encoding="utf-8-sig").strip()
    expected = manifest.split()[0].lower()
    actual = digest((source_file("hard_far.py")).read_bytes())
    require(expected == actual, "camera source digest mismatch")
    return actual


def audit():
    episodes, pairs, errors, pending = [], [], [], []
    counts = Counter()
    source = None
    try:
        source = camera_hash()
    except (OSError, ValueError, IndexError):
        errors.append({"episode": "camera", "reason": "missing or mismatched camera.sha256"})
    with patch.object(normal, "ROOT", ROOT), patch.object(normal, "image_bytes", image_bytes):
        for group, version in product(normal.LIMIT, "AB"):
            pair = []
            for mode in normal.MODES:
                ep = FarEpisode(group, version, 53, mode)
                try:
                    ep.audit()
                except Exception as exc:
                    errors.append({
                        "episode": ep.key, "turn": ep.turn,
                        "reason": str(exc) if type(exc) is ValueError else type(exc).__name__,
                    })
                    continue
                if not ep.done:
                    pending.append(ep.key)
                episodes.append(ep.report())
                counts.update(ep.count)
                pair.append(ep)
            if len(pair) == 2 and all(ep.first for ep in pair):
                key = f"{group}-{version}-53"
                if pair[0].first == pair[1].first:
                    pairs.append({"episode": key, "complete": all(ep.done for ep in pair)})
                else:
                    errors.append({"episode": key, "reason": "initial state, image or protocol differs"})
    return {
        "ok": not errors, "complete": not errors and not pending,
        "expected_runs": 16, "camera_sha256": source,
        "complete_runs": sum(e["complete"] for e in episodes),
        "matched_pairs": len(pairs), "complete_pairs": sum(p["complete"] for p in pairs),
        "totals": dict(counts), "errors": errors, "pending": pending,
        "pairs": pairs, "episodes": episodes,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stdout", action="store_true", help="Do not write input_audit.json")
    options = parser.parse_args()
    result = audit()
    if not options.stdout:
        (ROOT / "input_audit.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print(json.dumps({k: v for k, v in result.items() if k not in {"episodes", "pairs", "pending"}}))
    raise SystemExit(0 if result["ok"] else 1)
