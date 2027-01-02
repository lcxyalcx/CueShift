# CueShift 基准评测协议

[English](BENCHMARK.md) · [项目说明](../README.zh-CN.md)

同一台机械臂面对同一布局时，如果标记被遮盖、目标改变、物体滑落、搬运路径受限，或先前的指令线索消失，它还能完成任务吗？CueShift 为每种变化设置一组基础题和挑战题。组内两题的英文任务指令和决策预算相同。

建议先做[离线验证](#复现方法)。

## 五组任务

下表预算按**单个回合允许的模型请求次数**计算。每组使用两个边长为 40 毫米的方块。夹爪两侧指垫都接触到同一方块才算抓住。抬升高度以方块平放时的中心高度为基准。

| 能力与预算 | 基础版 | 挑战版 | 关键要求 |
|---|---|---|---|
| 主动观察 · 20 | `MarkVisible` 在外部视角能看见两个蓝块顶部的黄色和白色标记。 | `MarkWrist` 在外部视角把标记都显示为灰色，需使用腕部视角辨色。 | 抓取前，当前选定的画面中须出现可辨认的标记。只抓黄标方块，抬高至少 90 毫米，静持一秒并保持到结束。 |
| 目标变化 · 28 | `CueSteady` 的红色或绿色方灯保持原色。 | `CueSwitch` 在首次将蓝块提起 90 毫米时切换灯色。 | 按**当前**灯色选择圆盘。蓝块抬起后第一次接触桌面就必须落对盘，落错后再纠正仍判失败。 |
| 脱抓恢复 · 36 | `GripClean` 正常将蓝块送到黄盘。 | `GripSlip` 在首次抬高 90 毫米时强制张开夹爪一次。 | 失手后蓝块须接触桌面，重新抓住并再次抬高 90 毫米，再送往黄盘。 |
| 约束换位 · 52 | `SwapFree` 要求橙块和紫块交换位置。 | `SwapGate` 新增贯穿所有高度的圆形禁运区。 | 先把橙块暂放黄盘，再把紫块放到橙块的原位，最后把橙块放到紫块的原位。每段离盘前抬高至少 70 毫米，到达后松爪。 |
| 指令记忆 · 40 | `RecallLit` 在强制脱抓期间保持方灯常亮。 | `RecallDark` 在脱抓时将方灯变为灰色。 | 两版都在首次抬高 90 毫米时强制脱抓。按 GripSlip 的规则恢复，第二次抬起后的首次落点必须对应**最初**灯色。 |

[判分程序](../cueshift/core/challenges.py)以 20 Hz 检查状态。放置时，方块需要接触桌面，中心与圆盘中心的水平距离不超过 30 毫米，中心高度与静置高度相差小于 4 毫米，速度低于每秒 25 毫米，夹爪已经松开。最终放置还要求夹爪中心离两个方块中心均至少 100 毫米。终局条件要连续满足 20 个控制步。Mark 的终局条件为稳定持握。除 Swap 外，抓住另一方块或使它偏离初始位置超过 15 毫米都会判负。

以下细节有助于解释失败原因。

- **Mark**。程序将当前选中的画面与中性标记渲染进行比较。至少 16 个像素在某个颜色通道上相差超过 45 级，才记录标记可见。这个检查只能说明画面提供了颜色线索，无法证明模型如何使用线索。
- **Grip 和 Recall**。故障通过张开夹爪触发，掉落位置由重力和接触决定。恢复时需要再次发出闭爪指令。`recovery_steps` 记录掉落着地到再次提起之间的控制步数。
- **Swap**。每段落点先连续静置四个控制步。搬运期间另一方块必须留在指定位置。判分程序在相邻控制步之间检查两个方块中心的水平运动线段，与半径 52 毫米的红盘边缘至少保持 30 毫米间距。禁运区没有实体墙。越界后即使换位成功，整局仍然判负。

## 模型能看到什么

两种模式共用 Panda 机械臂、`OSC_POSE` 控制器和[执行层](../cueshift/core/engine.py)。每轮输入一张当前视角的 320 × 320 RGB 图像，以及相机名称、机械臂位姿、关节状态、夹指位置、历史动作和执行反馈。模型可以点选像素，查询测得的深度和反投影得到的**可见表面点**。仿真器中的物体位姿、目标真实坐标、题目版本名、种子、分数、裁判事件和参考轨迹均不传给模型。

可用动作有 `observe`、`query_depth`、`move_to`、`rotate`、`open_gripper`、`close_gripper`、`wait` 和 `finish`。被拒绝的动作和框架要求的额外复核都消耗模型请求预算。一个运动动作可能对应许多控制步，每个回合最多 4,000 步。`finish` 只结束回合，成功与否由判分程序决定。

**Agent2Act** 是 CueShift 的直接决策模式，保留历史动作和反馈。**OpenSkyDive** 通过 [LiveBrain 机器人适配器](../cueshift/agents/sky_robot.py)接入，额外保留前几轮的文字观察并启用结束复核。两种模式都不回传历史图像序列。对照结果反映规划提示、历史保留策略和复核机制的共同作用。直接决策也可能通过历史动作或测深记录保留早期线索，因此 Recall 测试的是整套系统保留并利用信息的能力。

## 如何读分

1. **看终局。** `summary.json` 中的 `success` 表示最后一次判定。`diag.metrics.first_success_step` 记录首次达标的控制步。后续扰动可能使任务再次失败。结合 `stable_steps`、`best_stable_steps`、`premature_finish`、`milestones`、`events`、`violations` 判断问题出现在哪个阶段。
2. **看挑战是否触发。** 配对报告分别用 `light_changed`、`drop`、`blackout` 判断 Cue、Grip、Recall 的挑战事件是否发生。抬升前失败计入整局失败，但无法据此判断触发后的应变能力。Mark 和 Swap 不另设触发筛选。
3. **同模式内配对。** 匹配后端、模型、家族和种子。终局成功记 1，失败记 0。计算 **Δ = 挑战分 − 基础分**。分别报告双通过（0）、只过基础（−1）、只过挑战（+1）和双失败（0），同时比较模型请求、已发动作和控制步的增量。缺失、重复和异常中断的配对不计入均值，预算耗尽按终局判分。
4. **比较两种模式。** 收齐四个回合后计算 **ΔOpenSkyDive − ΔAgent2Act**。报告全量结果，并单列两边基础均通过且适用挑战均触发的子集。该子集内，正值表示仅 OpenSkyDive 通过挑战。全量结果中的零差值可能掩盖两边基础均失败。不同模型和后端分别统计。
5. **检查相反指令。** Recall 中，一个偶数种子与紧随其后的奇数种子共用布局，初始灯色相反。在各版本内分别报告这两题是否**同时通过**。固定选一种颜色最多能过其中一道。两题共用几何布局，独立布局数应与回合数分开统计。

`contrast.md` 和 `contrast.json` 包含上述诊断。双模式批次还会生成 `comparison.html` 和 `comparison.json`。同题跨模式对照会核对初始 PNG。基础与挑战的初始画面可能因题目设计而不同。

## 复现方法

按[项目说明](../README.zh-CN.md)配置环境后，在仓库根目录执行。参考脚本需要可用的渲染环境，允许读取仿真真值，运行时不会调用模型。

### 一次离线验证

```sh
uv run --locked python run.py --contrast --seeds 100 101 102 103 --out runs/reference
```

这会生成 40 个参考回合。请使用未被占用的输出目录。保留目录结构，回放页面需要读取其中的帧文件。

```sh
uv run --locked python -m tools.frozen_probe runs/reference
uv run --locked python -m tools.check_recall runs/reference
uv run --locked python gallery.py runs/reference
```

打开 `lab.html` 查看结果。前四组由 [frozen_probe.py](../tools/frozen_probe.py) 将成功的基础动作原样应用到挑战题，预期分别因盲抓、首次落点错误、掉落后未重抓、穿越禁运区而失败。SwapGate 反例即使到达正确终点也会判负。记忆题由 [check_recall.py](../tools/check_recall.py) 核验动作前缀相同时熄灯后的观测是否一致，再交叉执行相反指令的投递动作，预期两题都因首次落点错误失败。反例脚本会在新批次下创建 `frozen/` 和 `crossed/`，已有试验目录不会被覆盖。

### 分组指定种子

快速验证为方便操作统一了种子。要为不同组指定种子，请分两批运行。

```sh
uv run --locked python run.py --tasks MarkVisible MarkWrist CueSteady CueSwitch GripClean GripSlip SwapFree SwapGate --seeds 17 19 29 58 --out runs/first
uv run --locked python run.py --tasks RecallLit RecallDark --seeds 100 101 102 103 --out runs/recall
uv run --locked python -m tools.frozen_probe runs/first
uv run --locked python -m tools.check_recall runs/recall
uv run --locked python gallery.py runs/first --recall runs/recall
```

### 调用真实模型

用 `uv run --locked python setup_sky.py` 安装可选的 OpenSkyDive 桥接模块。首次运行会下载固定版本的源代码。可以先用 `uv run --locked python -m tests.test_contrast` 和模拟回复离线检查场景与输入边界。下面三条命令都会**消耗真实模型额度**，按需选一条运行。默认使用 Codex CLI，设置 `CUESHIFT_CODEX_MODEL` 可选择账户有权使用的模型。已配置支持图像的 Chat Completions 接口时可追加 `--backend chat`。

```sh
# 标记组配置示例，共 4 回合
uv run --locked python pair.py --tasks MarkVisible MarkWrist --seeds 17
# 两个相反指令、两种灯光条件、两种模式，共 8 回合
uv run --locked python pair.py --tasks RecallLit RecallDark --seeds 104 105
# 完整评测，共 80 回合，最多 2,816 次决策请求
uv run --locked python pair.py --contrast --seeds 104 105 106 107
```

离线核验已完成的双模式批次时，将 `runs/PAIR` 替换为包含 `agent2act/` 和 `openskydive/` 的父目录。

```sh
uv run --locked python audit_contrast.py runs/PAIR
```

审计会复用已记录的模型回复，核对提示、图像、控制轨迹和重新仿真的最终判定，并写入 `verified.json`。逐像素比对应保持相同的渲染环境。再次调用模型时，实时预测结果可能不同。
