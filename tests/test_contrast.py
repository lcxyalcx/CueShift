"""Offline paired-scene and planner boundary tests. Run with python -m tests.test_contrast."""

import io
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from cueshift.agents.codex_vision import plan_cli, protocol
from cueshift.core.engine import Control
from cueshift.core.packet_checks import ROBOT, guard

SEED = 17
PAIRS = (
    ("MarkVisible", "MarkWrist"),
    ("CueSteady", "CueSwitch"),
    ("GripClean", "GripSlip"),
    ("SwapFree", "SwapGate"),
    ("RecallLit", "RecallDark"),
)
VIEWS = ("agentview", "robot0_eye_in_hand")


def read_events(path):
    return [
        json.loads(x)
        for x in (path / "events.jsonl").read_text(encoding="utf8").splitlines()
    ]


def initial(path, task):
    path.mkdir()
    c = Control(task, SEED, path)
    try:
        obs = next(e for e in read_events(path) if "observation" in e)
        assert obs["step"] == 0 and obs["objects"]
        assert set(obs["observation"]) == ROBOT
        # Include orientations and joint velocities which are not in the public packet.
        poses = {
            k: np.asarray(v).copy()
            for k, v in c.o.items()
            if k.startswith("robot0_") or k.endswith(("_pos", "_quat"))
        }
        assert any(k.endswith("_quat") and not k.startswith("robot") for k in poses)
        assert not c.success(), task
        c.act("finish")
        assert c.finished and not c.success(), f"empty finish scored in {task}"
        assert not read_events(path)[-1]["success"]
        return obs, poses
    finally:
        c.e.close()


def check_pair(root, left, right):
    budget, prompt = protocol(left)
    assert (budget, prompt) == protocol(right), (
        f"different instructions or budget for {left}, {right}"
    )
    assert budget > 0 and prompt
    guard(prompt)
    a, b = root / left, root / right
    first, pa = initial(a, left)
    second, pb = initial(b, right)
    assert first["objects"] == second["objects"], left
    assert first["observation"] == second["observation"], left
    assert pa.keys() == pb.keys(), left
    for key in pa:
        np.testing.assert_array_equal(pa[key], pb[key], err_msg=f"{left} {key}")
    for view in VIEWS:
        name = f"000-{view}"
        fa, fb = a / (name + ".png"), b / (name + ".png")
        with Image.open(fa) as im, Image.open(fb) as jm:
            assert im.size == jm.size == (320, 320)
            pixels_equal = np.array_equal(im, jm)
        if left == "SwapFree" and view == VIEWS[1]:
            continue
        should_match = (
            left in ("CueSteady", "GripClean", "RecallLit") or view == VIEWS[1]
        )
        assert pixels_equal == should_match, (left, view, "RGB")
        assert (fa.read_bytes() == fb.read_bytes()) == should_match, (left, view, "PNG")
        if left in ("CueSteady", "GripClean", "RecallLit"):
            with (
                np.load(fa.with_suffix(".npz")) as x,
                np.load(fb.with_suffix(".npz")) as y,
            ):
                for field in ("depth_m", "unproject"):
                    assert np.isfinite(x[field]).all()
                    np.testing.assert_array_equal(
                        x[field], y[field], err_msg=f"{left} {view} {field}"
                    )
    print(f"PASS {left}/{right}: poses, cameras, prompt, budget, negative finish")


def image_pixel(png):
    # Point selection only sees the RGB image. No simulator or evaluation state.
    with Image.open(io.BytesIO(png)) as im:
        assert im.format == "PNG" and im.size == (320, 320)
        contrast = np.ptp(np.asarray(im.convert("RGB")), axis=2)
        y, x = np.unravel_index(contrast.argmax(), contrast.shape)
        return [int(x), int(y)]


def check_planner(path, planner, task="MarkWrist"):
    from cueshift.agents.sky_robot import GUIDE, live, plan_sky

    path.mkdir()
    sky = planner is plan_sky
    prefix = protocol(task)[1] + (GUIDE if sky else "")
    guard(prefix)
    packets = []
    choices = []
    images = []

    def fake(prompt, png):
        guard(prompt)
        assert prompt.startswith(prefix)
        packet = json.loads(prompt[len(prefix) :])
        assert set(packet) == {"turn", "robot", "history"}
        index = packet["turn"]
        assert index == len(packets) == len(packet["history"])
        assert set(packet["robot"]) == ROBOT
        assert packet["robot"]["camera"] == VIEWS[int(index >= 2)]
        assert index < 4 + int(sky)
        for decision, h in zip(choices, packet["history"], strict=True):
            fields = {"name", "args"}
            if sky:
                fields.add("evidence")
                assert h["evidence"] == decision["evidence"]
            assert h["name"] == decision["name"] and h["args"] == decision["args"]
            if h["name"] == "finish":
                assert (
                    sky and set(h) == fields | {"review"} and h["review"] == live.CHECK
                )
            else:
                assert set(h) == fields | {"feedback"}
                expected = (
                    {"world_xyz", "depth_m"} if h["name"] == "query_depth" else set()
                )
                assert set(h["feedback"]) == expected
        point = image_pixel(png)
        if index in (0, 2):
            act, args = "query_depth", point
        elif index == 1:
            act, args = "observe", [VIEWS[1]]
        else:
            act, args = "finish", []
        action = {"name": act, "args": args, "evidence": "image inspected"}
        packets.append(packet)
        images.append(png)
        choices.append(action)
        return action, {}

    fake.requested = fake.actual = "offline-contrast"
    c = Control(task, SEED, path)
    try:
        # Extra fields on local state must never escape the allowlist.
        c.state.update(seed=SEED, reward=99, objects={"canary": True}, task=task)
        with patch(
            "subprocess.run", side_effect=AssertionError("unexpected external process")
        ):
            planner(c, predict=fake)
        assert c.finished and not c.success()
    finally:
        c.e.close()
    events = read_events(path)
    observations = [e for e in events if "observation" in e]
    assert [e["issued"][0] for e in events if "issued" in e] == [
        "query_depth",
        "observe",
        "query_depth",
        "finish",
    ]
    assert len(packets) == 4 + int(sky)
    assert sum("brain_review" in e for e in events) == int(sky)
    for index, packet in enumerate(packets):
        obs = observations[min(index, 3)]
        assert packet["robot"] == obs["observation"]
        frame = path / obs["frames"][packet["robot"]["camera"]]
        assert images[index] == frame.read_bytes()
        if index in (0, 2):
            x, y = choices[index]["args"]
            fb = packets[index + 1]["history"][index]["feedback"]
            with np.load(frame.with_suffix(".npz")) as maps:
                z = float(maps["depth_m"][y, x])
                assert z == fb["depth_m"]
                point = maps["unproject"] @ [x * z, y * z, z, 1]
                np.testing.assert_allclose(
                    fb["world_xyz"], point[:3], atol=1e-7, rtol=0
                )
    print(
        f"PASS {planner.__name__}: RGB, pixel selection, measured depth, field allowlist, negative finish"
    )


def test_contrast():
    from cueshift.agents.sky_robot import plan_sky

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for left, right in PAIRS:
            check_pair(root, left, right)
        for planner in (plan_cli, plan_sky):
            check_planner(root / planner.__name__, planner)


if __name__ == "__main__":
    test_contrast()
