"""Render the paired README animation from two locally recorded reference rollouts."""

import argparse
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from cueshift.core.engine import Control

SIZE = 400
INK = "#122731"


@lru_cache
def font(size):
    for family in ("DejaVuSans-Bold.ttf", "arialbd.ttf"):
        try:
            return ImageFont.truetype(family, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def rollout(root, task, seed):
    trace = np.loadtxt(
        root / f"{task}-{seed}" / "controls.csv", delimiter=",", skiprows=1, ndmin=2
    )
    frames = []
    with tempfile.TemporaryDirectory() as tmp:
        robot = Control(task, seed, Path(tmp))
        try:

            def snapshot():
                rgb = robot.e.sim.render(
                    camera_name="agentview", width=SIZE, height=SIZE
                )
                frames.append((Image.fromarray(rgb[::-1].copy()), robot.e.light))

            snapshot()
            for n, row in enumerate(trace, 1):
                robot.o, *_ = robot.e.step(row[1:8])
                robot.n = n
                robot.judge.step(robot)
                np.testing.assert_allclose(robot.xyz(), row[8:11], atol=1e-6)
                if n % 4 == 0 or n == len(trace):
                    snapshot()
            if not robot.success():
                raise ValueError(
                    "Use successful reference rollouts for the illustration"
                )
        finally:
            robot.e.close()
    return frames


def render(root, seed, out):
    frames = []
    trials = [rollout(root, task, seed) for task in ("CueSteady", "CueSwitch")]
    length = max(map(len, trials))
    for i in range(length):
        canvas = Image.new("RGB", (2 * SIZE + 4, SIZE + 94), INK)
        draw = ImageDraw.Draw(canvas)
        for col, title in enumerate(["Steady cue", "Switched cue"]):
            x = col * (SIZE + 4)
            frame, signal = trials[col][min(i, len(trials[col]) - 1)]
            canvas.paste(frame, (x, 54))
            draw.text((x + 16, 14), title, font=font(20), fill="#ffffff")
            label, color = (("RED", "#ff807a"), ("GREEN", "#69e4a9"))[signal]
            draw.text(
                (x + SIZE - 20, 18), label, font=font(15), fill=color, anchor="ra"
            )
        draw.text(
            (16, SIZE + 65),
            "CueShift    /    Panda    /    Reference controller",
            font=font(14),
            fill="#d6e5e7",
        )
        draw.text(
            (2 * SIZE - 14, SIZE + 65),
            f"Seed {seed}",
            font=font(14),
            fill="#a3c7d5",
            anchor="ra",
        )
        draw.rectangle(
            (0, SIZE + 91, (i + 1) * (SIZE * 2 + 4) / length, SIZE + 94), fill="#5cd1c4"
        )
        frames.append(canvas.quantize(colors=128, dither=Image.Dither.NONE))
    durations = [90] * length
    durations[0] = 900
    durations[-1] = 1700
    switch = next(
        i
        for i, (left, right) in enumerate(zip(*trials, strict=False))
        if left[1] != right[1]
    )
    durations[switch] = 950
    out.parent.mkdir(exist_ok=True, parents=True)
    frames[0].save(
        out,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    print(
        out, out.stat().st_size, "bytes", len(frames), "frames, cue changes at", switch
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("--out", type=Path, default=Path("docs/images/cue-switch.gif"))
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    render(args.batch, args.seed, args.out)
