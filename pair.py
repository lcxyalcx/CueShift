"""Run matched direct and LiveBrain trials through a single vision backend."""

import argparse
import base64
import json
import os
import time
from pathlib import Path

from cueshift.agents.codex_vision import SCHEMA, infer
from cueshift.agents.model_gateway import PROVIDERS, make_predictor
from cueshift.agents.planners import direct
from cueshift.core.challenges import PROBES
from cueshift.core.engine import TASKS
from cueshift.reports.compare_modes import write_comparison
from cueshift.stress.stress_suite import TASKS as STRESS
from run import batch


class ChatVision:
    """Stateless multimodal Chat Completions. Never send the episode log."""

    def __init__(self):
        self.requested = os.getenv("ROBOT_MODEL")
        if not os.getenv("ROBOT_API_URL") or not self.requested:
            raise ValueError("Set ROBOT_API_URL and ROBOT_MODEL")
        self.actual = None

    def __call__(self, prompt, png):
        response = direct(
            [
                {
                    "role": "system",
                    "content": "Reply only with one JSON object matching this schema. "
                    + json.dumps(SCHEMA),
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": "data:image/png;base64,"
                                + base64.b64encode(png).decode()
                            },
                        },
                    ],
                },
            ]
        )
        self.actual = response.get("model")
        if not self.actual:
            raise ValueError("Gateway did not report a model name")
        out = json.loads(response["choices"][0]["message"]["content"])
        if (
            not isinstance(out, dict)
            or set(out) != {"name", "args", "evidence"}
            or not isinstance(out["args"], list)
            or out["name"] not in SCHEMA["properties"]["name"]["enum"]
            or not isinstance(out["evidence"], str)
            or any(type(v) not in (int, float, str) for v in out["args"])
        ):
            raise ValueError("Invalid multimodal model action")
        u = response.get("usage") or {}
        return out, {
            "input_tokens": u.get("prompt_tokens"),
            "output_tokens": u.get("completion_tokens"),
            "cached_input_tokens": (u.get("prompt_tokens_details") or {}).get(
                "cached_tokens"
            ),
        }


def paired(folder, tasks, seeds, backend, predict):
    # Import both planners before any model call so a missing checkout fails early.
    from cueshift.agents.sky_robot import check_source

    check_source()
    root_a, root_b = folder / "agent2act", folder / "openskydive"
    for root, mode in ((root_a, "agent2act"), (root_b, "openskydive")):
        rows = batch(root, tasks, seeds, mode, predict, backend)
        if any(
            not r["finished"] and r["steps"] == 0 and r["actions"] == 0 for r in rows
        ):
            raise RuntimeError(
                "Planner did not start. See " + str(root / "summary.json")
            )
    write_comparison([root_a, root_b], folder)
    if any(task in PROBES or task in STRESS for task in tasks):
        from cueshift.reports.contrast_report import build

        build(folder)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--tasks", choices=TASKS, nargs="+")
    group.add_argument(
        "--contrast", action="store_true", help="all five diagnostic pairs"
    )
    group.add_argument("--stress", action="store_true", help="four stress pairs")
    p.add_argument("--seeds", type=int, nargs="+", default=[17])
    p.add_argument("--backend", choices=[*PROVIDERS, "chat"], default="codex-cli")
    p.add_argument("--model", help="vision model ID for a provider API")
    p.add_argument(
        "--base-url",
        help="custom API root including version (uses ROBOT_API_KEY only)",
    )
    p.add_argument(
        "--out",
        type=Path,
        help="new directory for this batch (default: runs/<timestamp>-<mode>)",
    )
    a = p.parse_args(argv)
    if a.out is not None and a.out.exists():
        p.error(
            "Output directory already exists. Choose a new path to preserve previous trials."
        )
    if any(not 0 <= s < 2**32 for s in a.seeds):
        p.error("Seeds must be unsigned 32-bit integers")
    if a.stress:
        a.tasks = list(STRESS)
    a.tasks = a.tasks or (list(PROBES) if a.contrast else ["Lift"])
    if len(set(a.tasks)) != len(a.tasks) or len(set(a.seeds)) != len(a.seeds):
        p.error("Duplicate tasks or seeds")
    folder = a.out or Path("runs") / (time.strftime("%Y%m%d-%H%M%S") + "-pair")
    if a.backend in {"codex-cli", "chat"}:
        if a.model is not None or a.base_url is not None:
            p.error(
                f"{a.backend} uses environment variables. Omit --model and --base-url."
            )
        predict = infer if a.backend == "codex-cli" else ChatVision()
    else:
        if not a.model or not a.model.strip():
            p.error(f"--backend {a.backend} requires --model")
        try:
            predict = make_predictor(
                a.backend,
                a.model,
                base_url=a.base_url,
                allowed_actions=SCHEMA["properties"]["name"]["enum"],
            )
        except ValueError as exc:
            p.error(str(exc))
    paired(folder, a.tasks, a.seeds, a.backend, predict)
    print(folder.resolve())


if __name__ == "__main__":
    main()
