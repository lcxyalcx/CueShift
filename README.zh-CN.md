# CueShift

**[在线查看交互式评测结果](https://lcxyalcx.github.io/CueShift/)** · [下载离线交互页](https://github.com/lcxyalcx/CueShift/raw/refs/heads/main/docs/index.html) · [完整评测报告](docs/FREE16-RESULTS.zh-CN.md) · [文档导航](docs/README.md) · [English](README.md)

机械臂抓起方块后，指示灯突然变色。它会把方块放到新的目标盘里吗？

在 CueShift 中，多模态模型控制一台仿真的 Panda 机械臂，处理指令修改、视角切换和物体滑落等情况。仿真器既检查每一步的判断，也检查任务最终是否完成。

## Free16 评测结果

Free16 用四类任务考查 16 项能力。每个模型原计划测试 32 次。选取三个模型都有记录的场景后，每个模型纳入 30 次测试，合计 90 次。Agent2Act 与 OpenSkyDive 的对比另选了 14 个共同场景，三个模型在两种架构下共测试 84 次。

| 实验标签 | 五维合计（满分 100） | 完成操作 | 严格完成 |
| --- | ---: | ---: | ---: |
| DeepSeek V4.1 Flash Local | 40.56 | 1/30 | 0/30 |
| GPT-6.3 Astra | 95.90 | 30/30 | 26/30 |
| Claude Opus 5.5 | 84.03 | 25/30 | 15/30 |

严格完成还要求操作过程遵守任务规则，并在规定的调用次数内结束任务。用 Python 3.11 运行 `python free_summary.py`，即可根据[公开计数](docs/free16-counts.csv)复算报告中的成绩表，无需模型或仿真器。

## 在本地运行仿真

准备 Git、[uv](https://docs.astral.sh/uv/)、Python 3.11 和 OpenGL。下面的示例使用能读取仿真状态的参考脚本，验证任务是否可解，不调用模型。

~~~sh
git clone https://github.com/lcxyalcx/CueShift.git
cd CueShift
uv run --locked python run.py --tasks CueSteady CueSwitch --seeds 17 --out runs/quickstart
~~~

用浏览器打开 **`runs/quickstart/replay.html`**，对照灯色保持不变和中途变色时方块的落点。再次运行时可省略 `--out`，程序会按时间创建新目录。

<details>
<summary>无显示器的 Ubuntu 24.04 和 Windows 环境配置</summary>

在无显示器的 Ubuntu 上，将上面的最后一条命令换成以下命令。

~~~sh
sudo apt-get update
sudo apt-get install -y xvfb xauth libgl1 libglx-mesa0 libgl1-mesa-dri libglfw3
export MUJOCO_GL=glx LIBGL_ALWAYS_SOFTWARE=1
xvfb-run -a uv run --locked python run.py --tasks CueSteady CueSwitch --seeds 17 --out runs/quickstart
~~~

在 Windows 上也可以使用 `run.cmd` 和 `pair.cmd`，参数与对应的 Python 脚本相同。如遇中文路径下 MuJoCo 资源加载失败，可把 `UV_PROJECT_ENVIRONMENT` 指向全英文路径。

</details>

## 评测自己的模型

直接决策模式参考 [Agent2Act](https://github.com/AgibotTech/genie_sim/tree/main/source/agent2act) 的实现。另一种模式接入 [OpenSkyDive LiveBrain](https://github.com/ThinkFlowLab/openSkydive/tree/0876fdae4dce58795ec35f30c5226d8d6147c5e7/bridge/openskydive_bridge)，保留先前画面的文字描述，并在结束前复核。运行 `python free_experiment.py --full --plan` 可预览两种模式和三组消融实验的安排，不会调用模型。**`pair.py` 默认调用真实模型，可能产生费用。**

| 想做什么 | 从这里开始 |
| --- | --- |
| 了解任务和评分规则 | [配对任务](docs/BENCHMARK.zh-CN.md) · [压力测试](docs/STRESS.zh-CN.md) · [Free16 判分标准](docs/FREE16.zh-CN.md) |
| 接入模型或比较两种架构 | [模型接口配置](docs/BACKENDS.md) · [消融实验与本地交互页](docs/ABLATIONS.zh-CN.md) |
| 阅读代码或参与开发 | [源码](cueshift/) · [测试](tests/) · [贡献指南](CONTRIBUTING.md) |

CueShift 使用 [MuJoCo](https://github.com/google-deepmind/mujoco) 和 [robosuite](https://github.com/ARISE-Initiative/robosuite)，可选的 OpenSkyDive 桥接代码单独下载。[Apache-2.0 许可](LICENSE) · [第三方声明](NOTICE) · [引用信息](CITATION.cff)
