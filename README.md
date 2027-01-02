# CueShift

**[Explore the live dashboard](https://lcxyalcx.github.io/CueShift/)** · [Download for offline use](https://github.com/lcxyalcx/CueShift/raw/refs/heads/main/docs/index.html) · [Results report (中文)](docs/FREE16-RESULTS.zh-CN.md) · [Documentation](docs/README.md) · [简体中文](README.zh-CN.md)

A robot picks up a block. The signal changes color. Does the robot change where it puts the block?

CueShift tests how multimodal agents respond to changing instructions, camera views and physical setbacks while controlling a simulated Panda arm. The simulator scores individual decisions as well as the final outcome.

## Free16 results

Free16 evaluates 16 skills across four tasks. Each model had 30 comparable trials out of 32 planned, for 90 trials overall. The separate comparison of Agent2Act and OpenSkyDive covers 14 shared scenes per model and mode, or 84 trials.

| Experiment label | Score out of 100 | Physical success | Strict completion |
| --- | ---: | ---: | ---: |
| DeepSeek V4.1 Flash Local | 40.56 | 1/30 | 0/30 |
| GPT-6.3 Astra | 95.90 | 30/30 | 26/30 |
| Claude Opus 5.5 | 84.03 | 25/30 | 15/30 |

Strict completion also requires following the task rules and finishing within the decision budget. Run `python free_summary.py` with Python 3.11 to recompute the report tables from the [published counts](docs/free16-counts.csv). No model or simulator is required.

## Run a local simulation

Use Git, [uv](https://docs.astral.sh/uv/), Python 3.11 and OpenGL. This example uses a reference controller with access to simulator state. It checks that the tasks are solvable and makes no model requests.

~~~sh
git clone https://github.com/lcxyalcx/CueShift.git
cd CueShift
uv run --locked python run.py --tasks CueSteady CueSwitch --seeds 17 --out runs/quickstart
~~~

Open **`runs/quickstart/replay.html`** to compare where the block lands when the light stays the same and when it changes. Omit `--out` on later runs to create a fresh timestamped folder.

<details>
<summary>Headless Ubuntu 24.04 and Windows setup</summary>

On headless Ubuntu, replace the last command above with these steps.

~~~sh
sudo apt-get update
sudo apt-get install -y xvfb xauth libgl1 libglx-mesa0 libgl1-mesa-dri libglfw3
export MUJOCO_GL=glx LIBGL_ALWAYS_SOFTWARE=1
xvfb-run -a uv run --locked python run.py --tasks CueSteady CueSwitch --seeds 17 --out runs/quickstart
~~~

On Windows, `run.cmd` and `pair.cmd` accept the same arguments as their Python counterparts. If MuJoCo cannot load assets from a non-ASCII path, set `UV_PROJECT_ENVIRONMENT` to an ASCII-only path.

</details>

## Run your own evaluation

The direct loop draws on [Agent2Act](https://github.com/AgibotTech/genie_sim/tree/main/source/agent2act). The second loop uses [OpenSkyDive LiveBrain](https://github.com/ThinkFlowLab/openSkydive/tree/0876fdae4dce58795ec35f30c5226d8d6147c5e7/bridge/openskydive_bridge) with observation notes and finish checks. Run `python free_experiment.py --full --plan` to preview both modes and three ablations without calling a model. **`pair.py` calls a live model by default and may incur charges.**

| Goal | Guide |
| --- | --- |
| Understand the tasks and scoring | [Task pairs](docs/BENCHMARK.md) · [Stress tests](docs/STRESS.md) · [Free16 criteria (中文)](docs/FREE16.zh-CN.md) |
| Connect a model or compare agent modes | [Model APIs and setup](docs/BACKENDS.md) · [Ablations and local dashboards (中文)](docs/ABLATIONS.zh-CN.md) |
| Explore the code or contribute | [Source](cueshift/) · [Tests](tests/) · [Contributing](CONTRIBUTING.md) |

CueShift uses [MuJoCo](https://github.com/google-deepmind/mujoco) and [robosuite](https://github.com/ARISE-Initiative/robosuite). The optional OpenSkyDive bridge is downloaded separately. [Apache-2.0](LICENSE) · [Notices](NOTICE) · [Citation](CITATION.cff)
