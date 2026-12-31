"""Create an offline, self-contained viewer from one CLI PickPlace episode."""

import base64
import json
import sys
from pathlib import Path


def collect(path):
    log = [
        json.loads(line)
        for line in (path / "events.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    parts_file = path / "stability.json"
    parts = (
        json.loads(parts_file.read_text())["placements"] if parts_file.exists() else []
    )
    images = {}
    actions = []
    pending = None
    current = None
    for row in log:
        if "frames" in row:
            current = (row["frames"], row["step"], row["reward"])
            if pending is not None:
                pending["after"], pending["step"], pending["reward"] = current
                pending = None
        if "request_text" in row:
            view = row["image"]
        if "output" in row:
            pending = {
                "before": current[0],
                "after": current[0],
                "step": current[1],
                "reward": current[2],
                "view": view,
                "model": row["model"],
                "seconds": row["elapsed_s"],
                **row["output"],
            }
            actions.append(pending)
        if "issued" in row:
            pending["feedback"] = row["feedback"]
        if "invalid" in row:
            pending["feedback"] = row["invalid"]
            pending = None
    for act in actions:
        if parts:
            act["parts"] = [values for step, values in parts if step <= act["step"]][-1]
        for file in [*act["before"].values(), *act["after"].values()]:
            if file not in images:
                images[file] = base64.b64encode((path / file).read_bytes()).decode(
                    "ascii"
                )
    return {"actions": actions, "images": images, "seed": path.name.split("-")[-1]}


def build(path):
    data = collect(path)
    html = Path(__file__).with_name("pickplace_view.html").read_text(encoding="utf-8")
    target = path / "review.html"
    target.write_text(
        html.replace("__EPISODE__", json.dumps(data).replace("<", r"\u003c")),
        encoding="utf-8",
    )
    print(target, len(data["actions"]), "decisions")


if __name__ == "__main__":
    build(Path(sys.argv[1]))
