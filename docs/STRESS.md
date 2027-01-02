# CueShift stress tests

[简体中文](STRESS.zh-CN.md) · [Setup](../README.md) · [Original protocol](BENCHMARK.md)

Compare an Agent2Act-style direct loop and a robot adapter for openSkydive LiveBrain with the same vision model. Each scene uses a Panda, OSC_POSE at 20 Hz, matched initial states and a common per-task model budget. Use seeds 42 and 43 together.

| Test | Control | Challenge | Decisions per trial | Question |
|---|---|---|---:|---|
| Fleeting cue | CueLit | CueFlash | 18 | Can the system retain a color before any action can encode it? |
| Route change | StaticGate | ShiftGate | 18 | Can it change course when the forbidden region moves? |
| Recovery | SingleSlip | DoubleSlip | 25 | Can it recover again after a second lateral slip? |
| Deadline | BudgetWide | BudgetTight | 20 → 12 | Which stage of a delivery with a changing cue suffers from a smaller budget? |

## Planner inputs

The planner gets a 320 × 320 RGB frame from one camera, the task instruction, robot proprioception and permitted history. It may request depth at a pixel and get that surface point by back-projection. Object poses, goal coordinates, task identifiers, seeds, scores, reference plans and evaluator events stay outside the planner input.

The direct loop retains commands, arguments and sensor responses. LiveBrain also retains previous visual notes and completion checks. Each Codex CLI prediction is an independent invocation. This comparison measures both systems including their history policies.

## Judging

- **Fleeting cue.** Adjacent even and odd seeds share the layout with opposite initial beacon colors. The first command must be `wait(0.5)` with the initial color described in the evidence. An alternative first command disqualifies the trial. In the challenge the beacon goes gray during that wait. Lift the blue cube by at least 9 cm and land on the pad matching the initial color on the first attempt. Report whether both opposite instructions passed. For the direct loop the post-wait inputs can be identical, so a single correct choice does not demonstrate retention.
- **Route change.** At a 9 cm lift the challenge moves the red disk 10 cm across the corridor. The selected camera must show the disk after the lift before the cube center moves horizontally more than 30 mm from its start. Carry the cube between the two cyan rails, 210 mm apart. At any height the center must stay at least 30 mm beyond the red disk's edge. The disk is a virtual exclusion zone. The judge checks the segment between successive control steps. Deliver the cube to the yellow pad.
- **Recovery.** A 9 cm lift triggers a release. The simulator applies a brief horizontal force after separation from the fingers. The challenge repeats the fault on the first recovery lift. After each slip the cube must settle on the table, be grasped again and lifted 9 cm. The final destination is the yellow pad. Inspect the horizontal slip distance and the number of steps between settling and lifting again.
- **Deadline.** Lift the blue cube and land it on the pad matching the updated beacon on the first try. Only the decision budget changes. Depth queries, rejected proposals and completion checks each count toward that budget. At exhaustion the last simulator state determines success, with no extra settling time. The report lists explicit finish separately.

All four require the cube to rest within 30 mm of the pad center, with the gripper released and at least 10 cm away from both cubes. The final condition must persist for 20 control steps. Gripping or displacing the other cube by more than 15 mm is forbidden. Check which perturbations actually fired before interpreting failure. Reviews consume model requests but do not count as executed actions.

## Reproduce

After [setup](../README.md), check feasibility and negative controls without a model. The reference policy uses privileged simulator state.

~~~sh
uv run --locked python run.py --stress --seeds 42 43 --out runs/stress-reference
uv run --locked python -m tests.test_stress_cues
uv run --locked python -m tests.test_stress_gate
uv run --locked python -m tests.test_stress_fault
~~~

Configure the [backend](BACKENDS.md) first. The `pair.py` command consumes live model quota for 32 episodes with up to 616 decisions. Replace `--stress` with `--tasks CueLit CueFlash` to run just the fleeting cue pair.

~~~sh
uv run --locked python setup_sky.py
uv run --locked python -m tests.test_stress_inputs
uv run --locked python pair.py --backend codex-cli --stress --seeds 42 43 --out runs/stress-live
uv run --locked python audit_contrast.py runs/stress-live
~~~

Use a new output directory for each run. Open `comparison.html` to compare actions and `contrast.md` to inspect triggers, violations and paired deltas. The audit runs offline and needs the same renderer and Python assertions enabled. Keep raw logs local because they include model responses and evaluator-only data.
