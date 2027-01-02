# CueShift

[简体中文](README.zh-CN.md) · [Task definitions](docs/BENCHMARK.md) · [Contributing](CONTRIBUTING.md) · [Apache-2.0](LICENSE)

**Would a robot change its plan if the cue changed after it picked up an object?**

CueShift is a closed-loop benchmark for multimodal agents controlling a simulated Panda arm. The introductory pairs change a single cue, such as the visibility of a mark or the lifetime of a signal. Free16 combines changes in the scene and the task rules. The evaluator checks what happened along the way as well as where the objects ended up.

**[Explore the live dashboard](https://lcxyalcx.github.io/CueShift/)** · [Download for offline use](https://github.com/lcxyalcx/CueShift/raw/refs/heads/main/docs/index.html) · [Model APIs and ablations](docs/BACKENDS.md) · [Experiment guide (中文)](docs/ABLATIONS.zh-CN.md)

## Free16 model comparison

The [three-model report (中文)](docs/FREE16-RESULTS.zh-CN.md) covers 16 skills across four tasks. It compares 90 trials overall and 84 trials on 14 scenes shared across both agent modes. The labels below identify the experiments. The scores describe this sample. A full Free16 run schedules 32 trials per model.

| Experiment label | Score out of 100 | Physical success | Strict completion |
| --- | ---: | ---: | ---: |
| DeepSeek V4.1 Flash Local | 40.56 | 1/30 | 0/30 |
| GPT-6.3 Astra | 95.90 | 30/30 | 26/30 |
| Claude Opus 5.5 | 84.03 | 25/30 | 15/30 |

Run `python free_summary.py` with Python 3.11 to recompute all four tables from the [published counts](docs/free16-counts.csv). No model or simulator is required. Use `python free_counts.py --help` to compare your own local Free16 episode files.

Open [docs/index.html](docs/index.html) locally to compare models, inspect each skill and export filtered counts. Switch to **Agent modes** for the matched comparison. The page is self-contained and supports English and Chinese.

## Model APIs and controlled experiments

Use OpenAI, DeepSeek, Anthropic, Gemini, a compatible vision endpoint or Codex CLI. [Preview a Free16 experiment](docs/BACKENDS.md) with `python free_experiment.py --full --plan`. The new runner compares the original two modes and three OpenSkyDive variants that independently remove observation notes, motor feedback or the standard finish check. The public dashboard contains the original measurements. You can generate a separate local page with your own ablation results.

## Control and evaluation modules

[Run the full experiment on a new device (中文)](docs/EXPERIMENT.zh-CN.md)

[Architecture and offline tests](docs/EVIDENCE16.md) · [Hard16](docs/HARD16.zh-CN.md) · [Free16](docs/FREE16.zh-CN.md) · [Precision16](docs/PRECISION16.zh-CN.md)

The task runner isolates visual decisions from the simulation judge. Evidence16 scores recorded decisions locally. Run `uv run --locked python test_evidence16.py` to check the rubric with synthetic inputs.

## Run two trials without a model

Use Git, [uv](https://docs.astral.sh/uv/), Python 3.11 and an OpenGL session. The first run installs the locked dependencies. For a headless Ubuntu 24.04 machine, follow the Linux setup below.

~~~sh
git clone https://github.com/lcxyalcx/CueShift.git
cd CueShift
uv run --locked python run.py --tasks CueSteady CueSwitch --seeds 17 --out runs/quickstart
~~~

On **headless Ubuntu**, install Mesa and Xvfb, then use this command from the cloned directory in place of the last line above. Setting `MUJOCO_GL=glx` keeps robosuite on the virtual X display.

~~~sh
sudo apt-get update
sudo apt-get install -y xvfb xauth libgl1 libglx-mesa0 libgl1-mesa-dri libglfw3
export MUJOCO_GL=glx LIBGL_ALWAYS_SOFTWARE=1
xvfb-run -a uv run --locked python run.py --tasks CueSteady CueSwitch --seeds 17 --out runs/quickstart
~~~

Open **`runs/quickstart/replay.html`** in a browser. Inspect the beacon at pickup, then compare the landing positions. The reference controller uses simulator state to verify that each task can be solved. The run needs no API key. Omit `--out` for a fresh timestamped folder on later runs.

On Windows, `run.cmd` and `pair.cmd` pass through the same arguments and default to a user-level environment. If MuJoCo cannot load assets from a non-ASCII path, set `UV_PROJECT_ENVIRONMENT` to an ASCII-only path. The local viewers and Markdown reports include Chinese labels. Machine-readable files use English field names.

## Five paired tests

| Capability | Control | Challenge | Evidence to inspect |
|---|---|---|---|
| Active vision | MarkVisible | MarkWrist | Did the agent see a distinguishing mark before grabbing? |
| Replanning | CueSteady | CueSwitch | Did the first landing match the updated signal? |
| Recovery | GripClean | GripSlip | Did a real drop occur, followed by a fresh grasp and lift? |
| Constrained planning | SwapFree | SwapGate | Did either cube cross the forbidden region at any height? |
| Memory | RecallLit | RecallDark | Can the agent deliver correctly for both opposite initial cues after the beacon goes dark? |

Four classic robosuite environments are also available, including `Lift`, `Stack`, `PickPlace`, and `NutAssembly`. To exercise all ten diagnostic tasks with opposite-cue twins and generate the three-column gallery, run these local checks once per new output directory.

~~~sh
uv run --locked python run.py --contrast --seeds 100 101 --out runs/lab
uv run --locked python frozen_probe.py runs/lab
uv run --locked python check_recall.py runs/lab
uv run --locked python gallery.py runs/lab
~~~

Open `runs/lab/lab.html` alongside `contrast.md`. The negative controls reuse an unchanged plan or swap the destinations of two opposite-cue trials. A failure on these checks helps identify whether the evaluator detects a particular mistake. [Scoring, budgets, and calibration checks](docs/BENCHMARK.md) explain how to interpret them.

## Four stress tests

The [stress protocol](docs/STRESS.md) adds a mandatory observation pause, a moving exclusion zone, repeated lateral slips and a tighter decision budget. Run `uv run --locked python run.py --stress --seeds 42 43` for an offline feasibility check. The original five pairs remain available through `--contrast`.

## Compare two planning loops

Both use the same model backend, 320 × 320 RGB camera stream, proprioception, action validation, OSC_POSE controller and simulator score. The direct loop follows an [Agent2Act-style](https://github.com/AgibotTech/genie_sim/tree/main/source/agent2act) separation between planner and executor. The second invokes [openSkydive LiveBrain](https://github.com/ThinkFlowLab/openSkydive/tree/0876fdae4dce58795ec35f30c5226d8d6147c5e7/bridge/openskydive_bridge) with a robot-only adapter, prior observation notes and finish checks. Neither requires Genie Sim or a desktop automation session.

First fetch the pinned optional bridge and test both paths with scripted responses.

~~~sh
uv run --locked python setup_sky.py
uv run --locked python test_pair.py
~~~

For a vision-capable Chat Completions endpoint, set `ROBOT_API_URL` to the full URL and `ROBOT_MODEL` to your model ID. Supply `ROBOT_API_KEY` via the process environment if needed. The endpoint must accept PNG data URLs and return the model ID and a single JSON action. Use HTTPS or a loopback endpoint.

~~~sh
uv run --locked python pair.py --backend chat --tasks MarkVisible MarkWrist --seeds 17
~~~

For an authenticated Codex CLI, set `CUESHIFT_CODEX_MODEL` to a vision model available on your account. The optional CLI path was tested with a particular Codex build and may require compatible flags. See [backend details](docs/BACKENDS.md).

~~~sh
uv run --locked python pair.py --backend codex-cli --tasks RecallLit RecallDark --seeds 104 105
~~~

**Both commands make real model requests** and can consume quota. Each selected task and seed runs once per mode. A full `pair.py --contrast --seeds 100 101` run has 40 episodes. Use `run.py` with its default reference planner for a local simulation.

### What the model can see

Each decision receives one current image. The model can switch views, select a pixel to obtain a depth-derived surface point, move, rotate, operate the gripper, wait or finish. Object poses, target coordinates, evaluator events, rewards and success flags stay inside the evaluator. Calling `finish` does not award success.

The paired folder contains `comparison.html`, `comparison.json` and, for diagnostic tasks, `contrast.md` and `contrast.json`. Use `uv run --locked python audit_contrast.py <paired-folder>` on the same rendering setup to replay model outputs offline and check recorded inputs and controls.

### Scope

This is a simulator benchmark. Its action limits are designed for these simulated tasks.

## License and acknowledgments

CueShift is released under the [Apache License 2.0](LICENSE). It uses [MuJoCo](https://github.com/google-deepmind/mujoco) and [robosuite](https://github.com/ARISE-Initiative/robosuite). The optional openSkydive source is checked out separately. See [NOTICE](NOTICE) and [citation metadata](CITATION.cff).
