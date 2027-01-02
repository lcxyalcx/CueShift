# CueShift benchmark protocol

[中文](BENCHMARK.zh-CN.md) · [Project overview](../README.md)

CueShift asks what changes when the **same robot in the same layout** has to find a hidden mark, update a destination, recover a dropped cube, respect a path constraint, or remember an earlier signal. Each family pairs a base task with a challenge. The instruction and decision budget stay fixed within that pair.

Start with the [offline checks](#reproduce-the-checks).

## Five task pairs

Budgets below count model requests **per episode**. Each task uses two 40 mm cubes. A grasp requires contact on both finger pads. Lift heights are relative to the cube's resting center height.

| Family · budget | Base | Challenge | What determines a pass |
|---|---|---|---|
| Active viewing · 20 | `MarkVisible` shows yellow and white top dots in the external view. | `MarkWrist` renders both dots gray externally. The wrist view can reveal the colors. | Obtain a view with a discernible mark before grasping. Hold the yellow-marked blue cube at least 90 mm up, still, for one second. |
| Goal update · 28 | `CueSteady` keeps a red or green beacon lit. | `CueSwitch` flips its color on the first 90 mm lift. | Deliver the blue cube to the **current** color. Its first table contact after the lift must be on that pad. A later correction cannot erase a wrong first landing. |
| Recovery · 36 | `GripClean` is a normal delivery to the yellow pad. | `GripSlip` forces the gripper open once on the first 90 mm lift. | After a slip, the cube must touch the table, be grasped again and rise 90 mm again before delivery. |
| Constrained exchange · 52 | `SwapFree` exchanges the orange and purple cubes. | `SwapGate` adds a circular exclusion zone at every height. | Park orange on yellow, move purple to orange's original pad, then orange to purple's. Lift at least 70 mm before leaving each pad and release at every destination. |
| Memory · 40 | `RecallLit` keeps the beacon lit through a forced release. | `RecallDark` turns it gray at the release. | Both variants force a drop at the first 90 mm lift. Recover as in GripSlip. The first landing after the second lift must match the **initial** color. |

The [judge](../cueshift/core/challenges.py) runs at 20 Hz. A delivery requires table contact, horizontal center error ≤30 mm, center height within 4 mm of rest, speed below 25 mm/s, and release. For the final placement the gripper must be at least 100 mm from both cube centers. The final conditions must hold for 20 consecutive control steps. Mark instead requires a stable grasp. Except in Swap, grasping the other cube or displacing it over 15 mm invalidates the trial.

Three details matter when interpreting failures.

- **Mark.** The selected frame is compared with a neutral rendering. At least 16 pixels must differ by more than 45 intensity levels in a channel. This checks that color information was available. It cannot establish how the model used it.
- **Grip and Recall.** The fault sends an open command. Gravity and contact determine where the cube falls. A new close command is required. `recovery_steps` counts control steps from grounded drop to re-lift.
- **Swap.** Each intermediate landing requires four consecutive resting steps. During each transfer the other cube must stay parked. For both cube centers the judge checks the horizontal segment between successive control samples. Clearance from the 52 mm radius disk's edge must be ≥30 mm. The disk is a scoring rule with no physical wall. A violation persists even if both cubes eventually reach the right pads.

## What the model can see

Both modes use a Panda arm, `OSC_POSE`, and the same [execution layer](../cueshift/core/engine.py). Each decision receives one current 320 × 320 RGB image, the selected camera, robot pose, joints, finger positions and prior commands with feedback. The model can request a pixel's measured depth and a back-projected **surface point**. It receives no object poses, target coordinates from the simulator, variant names, seed, scores, judge events or reference trajectories.

The eight commands are `observe`, `query_depth`, `move_to`, `rotate`, `open_gripper`, `close_gripper`, `wait` and `finish`. A request counts even if a command is rejected or the framework asks for another completion check. Each accepted motion can span many control steps. The controller caps episodes at 4,000 steps. `finish` ends an episode without awarding success.

**Agent2Act** is CueShift's direct decision mode. It retains actions and feedback. **OpenSkyDive** uses the [robot adapter](../cueshift/agents/sky_robot.py) for LiveBrain, retains earlier textual observations, and enables completion review. Neither planner receives a sequence of past images. This comparison measures the combined effect of the planning instructions, history policy and review loop. Direct mode may encode an earlier cue in its commands or measurement history. Recall therefore tests what the whole system can retain and use.

## Read the results

1. **Check the terminal state.** In `summary.json`, `success` is the final verdict. `diag.metrics.first_success_step` records the earliest qualifying step. A later disturbance can reverse a pass. Inspect `stable_steps`, `best_stable_steps`, `premature_finish`, `milestones`, `events` and `violations` before attributing a failure.
2. **Check exposure.** The challenge trigger in the paired report is `light_changed` for Cue, `drop` for Grip and `blackout` for Recall. A failed pre-lift remains a task failure but provides no evidence about post-trigger recovery. Mark and Swap have no separate trigger filter.
3. **Pair within each mode.** Match backend, model, family and seed. Score terminal success as 1 and failure as 0. Compute **Δ = challenge − base**. Report both pass (0), base only (−1), challenge only (+1) and both fail (0) separately. Also compare requests, issued actions and control steps. Missing, duplicated or interrupted pairs are excluded from the means. Budget exhaustion keeps the terminal verdict.
4. **Compare modes.** Compute **ΔOpenSkyDive − ΔAgent2Act** on complete four-episode sets. Report the full set and the subset where both bases passed and both applicable challenges triggered. A positive difference in that subset means only OpenSkyDive passed the challenge. A zero in the full set can hide two base failures. Keep models and backends separate.
5. **Check opposite cues.** For Recall, an even seed and the next odd seed share a layout and reverse the initial color. Report whether **both** trials pass within each variant. Always choosing one color can pass at most one. Each twin pair shares geometry, so count independent layouts separately from episodes.

`contrast.md` and `contrast.json` contain these diagnostics. A two-mode batch also writes `comparison.html` and `comparison.json` for same-task comparisons. The same-task check compares the initial PNG across modes. Base and challenge images can differ by design.

## Reproduce the checks

Run from the repository root after [setup](../README.md). The reference commands need a working renderer. They use privileged simulator state and make no model requests.

### One offline run

```sh
uv run --locked python run.py --contrast --seeds 100 101 102 103 --out runs/reference
```

This produces 40 reference episodes. Choose an unused output directory. Keep the whole directory together so the gallery can load its frames.

```sh
uv run --locked python -m tools.frozen_probe runs/reference
uv run --locked python -m tools.check_recall runs/reference
uv run --locked python gallery.py runs/reference
```

Open `lab.html`. For the first four families, [frozen_probe.py](../tools/frozen_probe.py) replays a successful base plan on its challenge without adapting. Expected failures are a blind grasp, wrong first landing, unrecovered drop and forbidden crossing. The last case can reach the correct endpoints. For Recall, [check_recall.py](../tools/check_recall.py) checks matching post-blackout observations under a shared action prefix, then crosses the twins' delivery plans. Each should fail on the first landing. The scripts create `frozen/` and `crossed/` in a fresh batch and refuse to overwrite trial directories.

### Example seed sets

The quick run uses a common seed set for convenience. To use different seeds per group, run these two batches.

```sh
uv run --locked python run.py --tasks MarkVisible MarkWrist CueSteady CueSwitch GripClean GripSlip SwapFree SwapGate --seeds 17 19 29 58 --out runs/first
uv run --locked python run.py --tasks RecallLit RecallDark --seeds 100 101 102 103 --out runs/recall
uv run --locked python -m tools.frozen_probe runs/first
uv run --locked python -m tools.check_recall runs/recall
uv run --locked python gallery.py runs/first --recall runs/recall
```

### Run a model comparison

Install the optional OpenSkyDive bridge with `uv run --locked python setup_sky.py`. This downloads the pinned source on first use. Run `uv run --locked python -m tests.test_contrast` for offline scene and input checks with simulated model replies. The following commands **use live model quota**. Choose one. The default backend is Codex CLI. Set `CUESHIFT_CODEX_MODEL` to select a model available to your account. For a configured image-capable Chat Completions endpoint add `--backend chat`.

```sh
# Example configuration, 4 episodes
uv run --locked python pair.py --tasks MarkVisible MarkWrist --seeds 17
# Two opposite cues in both variants and modes, 8 episodes
uv run --locked python pair.py --tasks RecallLit RecallDark --seeds 104 105
# Full suite, 80 episodes and at most 2,816 decision requests
uv run --locked python pair.py --contrast --seeds 104 105 106 107
```

To audit a completed pair offline, replace `runs/PAIR` with the parent directory containing `agent2act/` and `openskydive/`.

```sh
uv run --locked python audit_contrast.py runs/PAIR
```

The audit reuses the recorded replies, verifies prompts and images, and checks the controls and final verdict against a fresh simulation. It writes `verified.json`. Keep the same rendering stack for exact image comparisons. Live predictions can vary across runs.
