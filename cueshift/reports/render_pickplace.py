"""Post-run dual-camera render, using recorded controls only; no planner calls."""

import json
import sys
import tempfile
from functools import lru_cache
from pathlib import Path

import imageio_ffmpeg as ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from cueshift.core.engine import Control


@lru_cache
def font(size, bold=False):
    try:
        return ImageFont.truetype(
            "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size
        )
    except OSError:
        return ImageFont.load_default(size=size)


def render(path):
    data = []
    view = ""
    mode = "Reference"
    for event in map(
        json.loads, (path / "events.jsonl").read_text(encoding="utf8").splitlines()
    ):
        if "frames" in event:
            view = event["frames"][event["observation"]["camera"]]
        if "model" in event:
            mode = event["model"]
        if "issued" in event:
            name, *args = event["issued"]
            data.append(
                {
                    "action": {"name": name, "args": args},
                    "end_step": event["step"],
                    "image": view,
                }
            )
    if not data or not data[-1]["end_step"]:
        raise ValueError("Use a completed PickPlace episode with recorded movement")
    trace = np.loadtxt(path / "controls.csv", skiprows=1, delimiter=",", ndmin=2)
    seed = int(path.name.split("-")[1])
    out = path / "PickPlace.mp4"
    writer = ffmpeg.write_frames(
        str(out),
        (1024, 640),
        fps=20,
        codec="libx264",
        pix_fmt_out="yuv420p",
        quality=8,
        output_params=[
            "-preset",
            "veryfast",
            "-movflags",
            "+faststart",
            "-threads",
            "3",
        ],
    )
    with tempfile.TemporaryDirectory() as tmp:
        c = Control("PickPlace", seed, Path(tmp))
        writer.send(None)
        try:
            step = 0
            for i, d in enumerate(data, 1):
                act = d.get("action", {})
                name = act.get("name", "")
                args = act.get("args", [])
                end = d.get("end_step", len(trace))

                def draw_frame(step, act_name=name, values=args, num=i, decision=d):
                    pic = Image.new("RGB", (1024, 640), "#132228")
                    draw = ImageDraw.Draw(pic)
                    for x, cam, title in (
                        (0, "agentview", "External"),
                        (512, "robot0_eye_in_hand", "Wrist"),
                    ):
                        rgb = c.e.sim.render(camera_name=cam, width=512, height=512)
                        pic.paste(Image.fromarray(rgb[::-1]), (x, 56))
                        draw.text(
                            (x + 20, 13), title, font=font(21, True), fill="#f6f8f9"
                        )
                        if act_name == "query_depth" and decision["image"].endswith(
                            "-" + cam + ".png"
                        ):
                            cx, cy = values[0] * 1.6 + x, values[1] * 1.6 + 56
                            for radius, color in [(11, "#112d30"), (9, "#f8f603")]:
                                draw.ellipse(
                                    (
                                        cx - radius,
                                        cy - radius,
                                        cx + radius,
                                        cy + radius,
                                    ),
                                    outline=color,
                                    width=2,
                                )
                    draw.text(
                        (491, 17),
                        f"PickPlace  /  {mode[:25]}",
                        anchor="ra",
                        font=font(16),
                        fill="#a6c0c3",
                    )
                    draw.text(
                        (1003, 17),
                        f"Seed {seed}   /   2x speed",
                        anchor="ra",
                        font=font(16),
                        fill="#a6c0c3",
                    )
                    draw.line((512, 56, 512, 567), fill="#132228", width=3)
                    c.e._check_success()
                    score = int(sum(c.e.objects_in_bins))
                    draw.text(
                        (20, 585),
                        f"{num:02} / {len(data)}",
                        font=font(22, True),
                        fill="#f1f7f7",
                    )
                    text = (
                        act_name
                        + "("
                        + ", ".join(
                            f"{v:.4g}" if isinstance(v, float) else str(v)
                            for v in values
                        )
                        + ")"
                    )
                    draw.text((265, 590), text, font=font(17), fill="#bcd1d2")
                    draw.text(
                        (1002, 585),
                        f"Placed   {score} / 4",
                        anchor="ra",
                        font=font(22, True),
                        fill="#77ebce",
                    )
                    draw.rectangle(
                        (0, 635, 1024 * step / max(1, len(trace)), 639), fill="#77ebce"
                    )
                    return pic.tobytes()

                if end == step:
                    frame = draw_frame(step)
                    for _ in range(14):
                        writer.send(frame)
                else:
                    while step < end:
                        row = trace[step]
                        c.o, *_ = c.e.step(row[1:8])
                        step += 1
                        np.testing.assert_allclose(c.xyz(), row[8:11], atol=1e-6)
                        if not step % 2 or step == end:
                            frame = draw_frame(step)
                            writer.send(frame)
            assert step == len(trace)
            for _ in range(32):
                writer.send(frame)
        finally:
            writer.close()
            c.e.close()
    print(out, out.stat().st_size)


if __name__ == "__main__":
    render(Path(sys.argv[1]))
