"""One execution boundary for the reference controller and remote planners."""

import json
import random

import numpy as np
import robosuite as suite
from PIL import Image
from robosuite.utils import camera_utils as cam
from scipy.spatial.transform import Rotation as R

from cueshift.core.challenges import PROBES, Judge, TableProbe
from cueshift.stress import stress_suite

VIEWS = ("agentview", "robot0_eye_in_hand")
FIELDS = {
    "observe": ["camera"],
    "query_depth": ["x", "y"],
    "move_to": ["x", "y", "z"],
    "rotate": ["rx", "ry", "rz"],
    "open_gripper": [],
    "close_gripper": [],
    "wait": ["t"],
    "finish": [],
}
CLASSIC = {
    "Lift": "Lift the red cube off the table.",
    "Stack": "Stack the red cube on the green cube and release.",
    "PickPlace": "Sort Milk, Bread, Cereal, Can into the matching four target bins and retreat.",
    "NutAssembly": "Fit the square and round nuts onto their matching pegs and retreat.",
}
TASKS = {**CLASSIC, **PROBES, **stress_suite.TASKS}


def validate(name, args, xyz):
    if name not in FIELDS or len(args) != len(FIELDS[name]):
        raise ValueError("invalid action or arity")
    if name == "observe":
        if args[0] not in VIEWS:
            raise ValueError("unknown camera")
        return
    if any(
        isinstance(x, bool)
        or not isinstance(x, (int, float, np.floating))
        or not np.isfinite(x)
        for x in args
    ):
        raise ValueError("expected finite numbers")
    if name == "query_depth" and not all(type(x) == int and 0 <= x < 320 for x in args):
        raise ValueError("pixel outside image")
    if name == "wait" and not 0.05 <= args[0] <= 3:
        raise ValueError("invalid duration")
    if name == "rotate" and max(map(abs, args)) > np.pi:
        raise ValueError("rotation out of range")
    if name == "move_to":
        x, y, z = args
        if not (
            -0.32 <= x <= 0.4
            and -0.55 <= y <= 0.55
            and 0.81 <= z <= 1.28
            and np.linalg.norm([x + 0.45, y, z - 0.9]) < 0.94
        ):
            raise ValueError("outside conservative workspace")
        if (
            min(z, xyz[2]) < 0.935
            and np.linalg.norm(np.array(args[:2]) - xyz[:2]) > 0.11
        ):
            raise ValueError("low lateral sweep: raise before crossing")


class Control:
    def __init__(self, task, seed, path):
        self.task, self.path = task, path
        random.seed(seed)
        np.random.seed(seed)
        module = stress_suite.registry.get(task)
        factory = (
            module.Scene if module else (TableProbe if task in PROBES else suite.make)
        )
        self.e = factory(
            task,
            robots="Panda",
            seed=seed,
            use_camera_obs=False,
            has_offscreen_renderer=True,
            hard_reset=False,
            initialization_noise=None,
            horizon=4000,
            control_freq=20,
        )
        try:
            self.o = self.e.reset()
            self.judge = (
                module.Judge(self.e)
                if module
                else (Judge(self.e) if task in PROBES else None)
            )
            assert self.e.robots[0].part_controllers["right"].name == "OSC_POSE"
            self.g = -1
            self.target = self.xyz()
            self.rot = R.from_euler("x", np.pi)
            self.n = self.k = self.r = 0
            self.finished = False
            self.camera = VIEWS[0]
            self.trace = []
            self.capture()
        except BaseException:
            self.e.close()
            raise

    def xyz(self):
        return self.o["robot0_eef_pos"].copy()

    def success(self):
        return self.judge.flag if self.judge else bool(self.e._check_success())

    def record(self, **data):
        with (self.path / "events.jsonl").open("a", encoding="utf8") as f:
            print(json.dumps(dict(step=self.n, **data), ensure_ascii=False), file=f)

    def capture(self):
        # Raw MuJoCo buffers originate at bottom left. Export both maps top left.
        self.maps = {}
        self.frames = {}
        sim = self.e.sim
        for view in VIEWS:
            if self.judge:
                (rgb, depth), seen = self.e.frame(view)
                if self.camera == view:
                    self.judge.inspect(seen)
            else:
                rgb, depth = sim.render(
                    camera_name=view, width=320, height=320, depth=True
                )
            metric = cam.get_real_depth_map(sim, depth[::-1])
            inv = np.linalg.inv(cam.get_camera_transform_matrix(sim, view, 320, 320))
            self.maps[view] = (metric, inv)
            stem = f"{self.k:03}-{view}"
            Image.fromarray(rgb[::-1]).save(self.path / (stem + ".png"))
            np.savez_compressed(
                self.path / (stem + ".npz"), depth_m=metric, unproject=inv
            )
            self.frames[view] = stem + ".png"
        self.state = {
            "camera": self.camera,
            "xyz": self.xyz().tolist(),
            "quat_xyzw": self.o["robot0_eef_quat"].tolist(),
            "joints": self.o["robot0_joint_pos"].tolist(),
            "fingers": self.o["robot0_gripper_qpos"].tolist(),
        }
        # Ground truth stays in the local evaluator log.
        self.record(
            observation=self.state,
            frames=self.frames,
            success=self.success(),
            **({"diag": self.judge.report(self)} if self.judge else {}),
            reward=float(self.r),
            objects={
                k: v.tolist()
                for k, v in self.o.items()
                if k.endswith("_pos") and not k.startswith("robot")
            },
        )

    def act(self, name, *args):
        self.record(proposed=[name, *args])
        try:
            if hasattr(self.judge, "before_action"):
                self.judge.before_action(self, name, args)
            validate(name, args, self.xyz())
        except ValueError as exc:
            self.record(rejected=str(exc))
            raise
        self.k += 1
        result = {}
        if name == "observe":
            self.camera = args[0]
        elif name == "query_depth":
            x, y = args
            m, inv = self.maps[self.camera]
            z = float(m[y, x])
            result = {
                "depth_m": z,
                "world_xyz": (inv @ [x * z, y * z, z, 1])[:3].tolist(),
            }
        elif name == "finish":
            self.finished = True
        else:
            result = self.execute(name, args)
        self.record(issued=[name, *args], feedback=result)
        self.capture()
        return result

    def execute(self, name, args):
        limit = 18
        if name == "move_to":
            self.target = np.array(args)
            limit = 150
        if name == "rotate":
            self.rot = R.from_euler("xyz", args) * R.from_euler("x", np.pi)
            limit = 65
        if name == "open_gripper":
            self.g = -1
        if name == "close_gripper":
            self.g = 1
        if name == "wait":
            limit = round(args[0] * 20)
        # Complete an injected release before sending the next sensor reading.
        for j in range(limit + (14 if self.judge else 0)):
            d = self.target - self.xyz()
            w = (self.rot * R.from_quat(self.o["robot0_eef_quat"]).inv()).as_rotvec()
            u = np.r_[
                np.clip(d * 15, -0.58, 0.58), np.clip(w * 1.5, -0.23, 0.23), self.g
            ]
            self.o, self.r, done, _ = self.e.step(u)
            self.n += 1
            if self.judge:
                self.r = self.judge.step(self)
            self.trace.append(np.r_[self.k, u, self.xyz(), self.r])
            if done:
                raise TimeoutError("4000 control steps")
            if self.judge and self.judge.release_in_progress():
                continue
            if j + 1 >= limit:
                break
            if (
                name in ["rotate", "move_to"]
                and j > 8
                and np.linalg.norm(d) < 0.003
                and np.linalg.norm(w) < 0.025
            ):
                break
        return {
            "steps": j + 1,
            "position_error_m": float(np.linalg.norm(self.target - self.xyz())),
            "angle_error_rad": float(
                (self.rot * R.from_quat(self.o["robot0_eef_quat"]).inv()).magnitude()
            ),
        }
