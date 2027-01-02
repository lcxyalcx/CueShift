# CueShift

[English](README.md) · [任务与判分](docs/BENCHMARK.zh-CN.md) · [参与开发](CONTRIBUTING.md) · [Apache-2.0](LICENSE)

**机器人抓起物体后，指示灯突然变色，它还会送到原来的位置吗？**

CueShift 用 MuJoCo 和 robosuite 评测多模态模型如何控制 Panda 机械臂。入门任务每次只改变一个条件，Free16 则会同时改变场景和任务规则。评测器同时检查动作过程和最终结果。

**[在线查看交互式评测结果](https://lcxyalcx.github.io/CueShift/)** · [下载离线交互页](https://github.com/lcxyalcx/CueShift/raw/refs/heads/main/docs/index.html) · [模型接口与消融实验](docs/ABLATIONS.zh-CN.md) · [接口配置](docs/BACKENDS.md)

## Free16 三模型评测

[完整报告](docs/FREE16-RESULTS.zh-CN.md)比较了四类任务中的 16 项能力。总表包含三个模型共有的 90 次测试。Agent2Act 和 OpenSkyDive 的对比另取 14 个共同场景，共 84 次测试。下表沿用实验标签，按每个模型的 30 次可比记录计分。完整 Free16 实验为每个模型安排 32 次测试。

| 实验标签 | 五维合计（满分 100） | 完成操作 | 严格完成 |
| --- | ---: | ---: | ---: |
| DeepSeek V4.1 Flash Local | 40.56 | 1/30 | 0/30 |
| GPT-6.3 Astra | 95.90 | 30/30 | 26/30 |
| Claude Opus 5.5 | 84.03 | 25/30 | 15/30 |

用 Python 3.11 运行 `python free_summary.py` 即可根据[公开计数](docs/free16-counts.csv)复算四张成绩表，无需模型或仿真器。运行 `python free_counts.py --help` 可查看如何汇总自己的实验记录。

在浏览器打开 [docs/index.html](docs/index.html)，可以按模型、任务和维度查看每项能力的通过次数、判分标准，也可以切换到架构对比或导出筛选后的数据。页面支持中英文，无需联网。

## 模型接口与消融实验

统一接口支持 OpenAI、DeepSeek、Anthropic、Gemini、兼容的视觉模型服务和 Codex CLI。运行 `python free_experiment.py --full --plan` 可预览测试安排，不调用模型。

[消融实验](docs/ABLATIONS.zh-CN.md)以完整 OpenSkyDive 为基准，分别关闭历史画面描述、动作执行回执和常规结束复核。Agent2Act 单独作为架构对照。公开页只展示已有实测结果，新的消融实验可以生成独立的本地交互页。

## 控制架构与测试

[新设备实验指南 · 从环境搭建到 64 局正式评测](docs/EXPERIMENT.zh-CN.md)

[架构与离线测试](docs/EVIDENCE16.md) · [Hard16](docs/HARD16.zh-CN.md) · [Free16](docs/FREE16.zh-CN.md) · [Precision16](docs/PRECISION16.zh-CN.md)

任务运行器隔离模型视觉决策和仿真裁判。Evidence16 在本地复评已记录的动作。运行 `uv run --locked python test_evidence16.py` 可用合成输入检查评分规则。

## 不用密钥，先跑一组

准备 Git、[uv](https://docs.astral.sh/uv/)、Python 3.11 和可用的 OpenGL 环境。无显示器的 Ubuntu 24.04 服务器可用下方的 Linux 命令。

~~~sh
git clone https://github.com/lcxyalcx/CueShift.git
cd CueShift
uv run --locked python run.py --tasks CueSteady CueSwitch --seeds 17 --out runs/quickstart
~~~

在**无显示器的 Ubuntu** 上，克隆仓库并进入目录后，把上面最后一行换成以下命令。`MUJOCO_GL=glx` 让 robosuite 使用虚拟显示器。

~~~sh
sudo apt-get update
sudo apt-get install -y xvfb xauth libgl1 libglx-mesa0 libgl1-mesa-dri libglfw3
export MUJOCO_GL=glx LIBGL_ALWAYS_SOFTWARE=1
xvfb-run -a uv run --locked python run.py --tasks CueSteady CueSwitch --seeds 17 --out runs/quickstart
~~~

用浏览器打开 **`runs/quickstart/replay.html`**，比较抬起前后的灯色和最终落点。默认参考脚本使用仿真真值验证任务是否可解，不调用模型。再次运行时可去掉 `--out`，让程序按时间创建新目录。

Windows 也可以用 `run.cmd` 和 `pair.cmd`，它们接受相同参数，默认在用户目录创建环境。如遇中文路径下 MuJoCo 资源加载失败，可把 `UV_PROJECT_ENVIRONMENT` 指向全英文路径。

## 五组配对任务

|评测能力|基础版|挑战版|重点观察|
|---|---|---|---|
|主动感知|MarkVisible|MarkWrist|外部相机看不清顶标时，能否在抓取前主动查验|
|动态重规划|CueSteady|CueSwitch|指示灯改变后，首次落点是否随之改变|
|异常恢复|GripClean|GripSlip|意外掉落后，是否重新抓稳并提起|
|约束规划|SwapFree|SwapGate|物体交换位置时，是否从禁运区上空穿过|
|指令记忆|RecallLit|RecallDark|掉落后灯光熄灭，能否按相反的两条初始指令分别投递|

项目还保留 Lift、Stack、PickPlace 和 NutAssembly 四项经典任务。以下命令在本地跑完十个诊断场景和相反指令，生成三栏对照演示。每次使用新的输出目录。

~~~sh
uv run --locked python run.py --contrast --seeds 100 101 --out runs/lab
uv run --locked python frozen_probe.py runs/lab
uv run --locked python check_recall.py runs/lab
uv run --locked python gallery.py runs/lab
~~~

打开 `runs/lab/lab.html` 查看基础动作、反例和调整后的策略。查看 `contrast.md` 核对分项得分。反例检验裁判能否识别特定错误，不能替代真实模型评测。详情见[任务规则与校验方法](docs/BENCHMARK.zh-CN.md)。

## 四组压力测试

[新版评测协议](docs/STRESS.zh-CN.md)增加了首轮限行与熄灯、移位禁区、连续偏移脱抓和严格请求预算。运行 `uv run --locked python run.py --stress --seeds 42 43` 可离线检查可解性。原来的五组任务仍用 `--contrast`。

## 对照两种决策模式

两组共用模型后端、320 × 320 RGB 图像、机器人状态、动作校验、OSC_POSE 和仿真判分。直接决策参考 [Agent2Act](https://github.com/AgibotTech/genie_sim/tree/main/source/agent2act) 的执行分层。另一组接入 [openSkydive LiveBrain](https://github.com/ThinkFlowLab/openSkydive/tree/0876fdae4dce58795ec35f30c5226d8d6147c5e7/bridge/openskydive_bridge)，保留模型的观察文字和结束复核，仅允许机器人动作。两组都无需安装完整 Genie Sim 或启动桌面控制。

先安装固定版本的可选桥接代码，用模拟回复测试两个入口。

~~~sh
uv run --locked python setup_sky.py
uv run --locked python test_pair.py
~~~

**下面两种方式都会真实调用模型，可能消耗额度。** 每道题、每个种子都会分别跑两种模式。

- 兼容 Chat Completions 的视觉服务需要提供完整地址 `ROBOT_API_URL` 和模型名 `ROBOT_MODEL`。服务如需密钥，通过进程环境注入 `ROBOT_API_KEY`。服务应支持 PNG data URL，并返回模型名和单条 JSON 动作。
- 已登录的 Codex CLI 可通过 `CUESHIFT_CODEX_MODEL` 指定账号可用的视觉模型。这个入口依赖兼容的 CLI 版本，单独标记为 Codex CLI。详见[后端配置](docs/BACKENDS.md)。

~~~sh
uv run --locked python pair.py --backend chat --tasks MarkVisible MarkWrist --seeds 17
uv run --locked python pair.py --backend codex-cli --tasks RecallLit RecallDark --seeds 104 105
~~~

每轮模型只接收所选视角的当前图像、机器人状态及允许的历史信息。它可以切换视角、自选像素测深、移动、旋转、开合夹爪、等待或结束。物体和目标位置真值、得分和成功标志留在评测端。模型声明结束后，仍由仿真器判分。

批次目录里的 `comparison.html` 支持并排回放。诊断任务还会生成 `contrast.md` 和 `contrast.json`。在相同渲染环境下，用 `uv run --locked python audit_contrast.py <配对批次目录>` 离线复核输入和控制记录。

## 结果边界

项目仅用于仿真。

## 许可与致谢

项目采用 [Apache-2.0](LICENSE)，使用 [MuJoCo](https://github.com/google-deepmind/mujoco) 和 [robosuite](https://github.com/ARISE-Initiative/robosuite)。可选的 openSkydive 源码独立下载。详见 [NOTICE](NOTICE) 和[引用信息](CITATION.cff)。
