# CueShift · 控制与评测架构

| 层 | 入口 | 责任 |
|---|---|---|
| 任务与观测 | [free_dispatch.py](../cueshift/free16/free_dispatch.py)、[free_sense.py](../cueshift/free16/free_sense.py)、[free_route.py](../cueshift/free16/free_route.py)、[free_feedback.py](../cueshift/free16/free_feedback.py) | 构造任务简报、RGB 相机视图与扰动 |
| 决策 | [codex_vision.py](../cueshift/agents/codex_vision.py)、[sky_robot.py](../cueshift/agents/sky_robot.py) | 直接闭环与 OpenSkyDive LiveBrain 适配器 |
| 执行 | [free_common.py](../cueshift/free16/free_common.py)、[engine.py](../cueshift/core/engine.py) | 校验原语、对点击像素测深，通过 OSC_POSE 控制 Panda |
| 评测 | [precision_runner.py](../cueshift/precision16/precision_runner.py)、[precision_judge.py](../cueshift/precision16/precision_judge.py) | 私有物理检查和终局精度判定 |
| 审计 | [precision_packets.py](../cueshift/precision16/precision_packets.py)、[precision_recheck.py](../cueshift/precision16/precision_recheck.py) | 核对输入、配对与离线回放 |
| 评分 | [evidence16.py](../cueshift/evidence16/evidence16.py)、[evidence16_rules.json](../cueshift/evidence16/evidence16_rules.json) | 依照已有判据、RGB、动作回执与本体状态计算五维分数 |

模型只能接收当前 RGB、任务简报、机器人自身状态与允许的历史反馈。物体位姿、裁判标签与落点误差留在评测端。运行目录 runs/ 默认不提交。

## 本地测试

Python 3.11 与 uv。相机和仿真测试需要 OpenGL。setup_sky.py 获取锁定的上游依赖。下列测试不请求模型。

```sh
uv sync --locked
uv run --locked python -m tests.test_evidence16
uv run --locked python -m tests.test_precision
uv run --locked python setup_sky.py
uv run --locked python -m tests.test_free_transport
```

## 离线复评

先用 [Precision16](PRECISION16.zh-CN.md) 在本机生成两档配对输入和判据。[evidence16.py](../cueshift/evidence16/evidence16.py) 读取本地决策、模型可见图片及原判据，不连接模型或运行仿真。[evidence16_plot.py](../cueshift/evidence16/evidence16_plot.py) 另需 matplotlib 和 Windows 微软雅黑字体。

```sh
uv run --locked python -m cueshift.evidence16.evidence16
uv run --isolated --no-project --python 3.11 --with matplotlib --with pillow python -m cueshift.evidence16.evidence16_plot
```

原判据失败记 0 分，通过后基础分 50 分，两条附加证据各占 25 分。S3、S4、F3 使用原二元判据。每个维度内的原子能力等权，每维 20 分。物理达标和严格完成独立统计。
