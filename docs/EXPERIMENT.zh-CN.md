# 在新设备上完成 CueShift 双模式实验

给执行实验的 Codex 使用。请在独立克隆中执行到本地交付，按阶段报告进度、已完成局数和阻塞原因。先看[架构](EVIDENCE16.md)、[模型接入](BACKENDS.md)、[任务与判据](FREE16.zh-CN.md)和[精度协议](PRECISION16.zh-CN.md)。以当前提交的运行器和四份规则文件为准。

## 1. 实验边界

使用已登录的 Codex CLI 进行真实 GPT 视觉推理，标注为 Codex CLI，非 Direct API。比较 Agent2Act 直接循环与 OpenSkyDive LiveBrain 机器人适配器。两者共用 Panda、OSC_POSE、场景、相机、动作、预算、模型及推理强度。仅保留各自的历史组织、观察描述与复核机制。禁止人工纠错、高层代做和逐步动作提示。

| 批次 | 种子 | 目录（位于 runs 下） | GPT 局数 |
|---|---|---|---:|
| Free16 校准 | 70、71 | gpt-free16 | 32 |
| Precision16，4 mm | 72、73 | gpt-precision16 | 32 |
| Precision16，3 mm | 74、75 | gpt-precision3 | 32 |

每批为 dispatch、sense、route、feedback 四组 × A/B × 两个种子 × 两种模式。共 96 局真实闭环，每局多次调用，消耗模型额度。正式统计只用后两批，32 对共 64 局。参考控制器、离线回放和校准不进入正式比较。固定容差与判据，不根据完成率调参。

**信息隔离**　被测模型仅接收当前 RGB、任务简报、机器人自身状态、允许的动作历史和反馈。像素测深及反投影留在执行器。物体与目标真实坐标、姿态、分割、奖励、标签、落点误差、参考轨迹及其他回合答案均不得进入模型输入。保留 [codex_vision.py](../cueshift/agents/codex_vision.py) 的临时目录、只读沙箱及工具限制，禁用文件检索、Shell、插件、联网、记忆和子代理。独立仿真裁判可读取真值。不得让负责搭建的 Codex 直接充当被测模型。

## 2. 安装与预检

在仓库根目录执行。实验模块通过 `python -m` 启动。回放历史实验时请使用采集时的提交，评分和审计会核对源码哈希。记录 Git 提交、操作系统、CPU/GPU、内存、磁盘、渲染后端、Python、uv、CLI 版本、模型、推理强度、上游提交与规则文件哈希。将清单保存在 `runs/local_results/manifest.json`，不要记录凭据。确认使用 Python 3.11，必要时用 `uv python install 3.11` 安装。

```sh
git rev-parse HEAD
git status --short
uv sync --locked --python 3.11
uv run --locked python setup_sky.py
uv run --locked python -m tests.test_evidence16
uv run --locked python -m tests.test_precision
uv run --locked python -m tests.test_free_transport
uv run --locked python -m tests.test_sky
uv run --locked python run.py --tasks CueSteady CueSwitch --seeds 17 --out runs/preflight
codex --version
codex login status
```

确认仿真能输出可读图像。无显示器的 Linux 参照 [.github/workflows/smoke.yml](../.github/workflows/smoke.yml) 配置 Xvfb 和 GLX，可在图形命令及下方批处理命令前加 `xvfb-run -a`。保持生成与回放的渲染环境一致。其他平台先验证依赖、CLI 与渲染兼容性。必要时用 `CODEX_APP_RUNTIME_CLI_PATH` 指向实际可执行文件。

当前 [hard_runner.py](../cueshift/hard16/hard_runner.py) 和评分检查固定 `gpt-6.3-astra`，[codex_vision.py](../cueshift/agents/codex_vision.py) 使用 `low`。仅设环境变量不能可靠换模型。核验实际模型、CLI 参数和视觉权限。无权限或模型不一致时停下说明，勿静默降级、替换、模拟或放松隔离。不要读取旧设备的日志或设置 `CUESHIFT_PRIOR_VISUAL_TRIALS`。正式采集前冻结代码和依赖，保留兼容性修改的本地差异。

## 3. 从零采集与审计

首次运行确保表中三个目录均不存在。先运行同一场景的一对真实校准局，检查每轮图像、动作、反馈及下一帧，核对模型标识和输入隔离。两局计入校准，后续队列会跳过它们。续跑时不要重复执行已完成的单局。

```sh
uv run --locked python -m cueshift.free16.free_runner dispatch A 70 agent2act
uv run --locked python -m cueshift.free16.free_runner dispatch A 70 openskydive
```

将以下 Python 代码保存为仓库内本地文件 `runs/experiment.py`，在仓库根目录依次运行下方三条分批命令。脚本只编排已有入口，默认并发 2，限流或显存不足时把对应目录的 `limit` 改为 1。检查各任务日志，等待子进程结束。

```python
import itertools
import json
import os
import subprocess
import sys
from pathlib import Path

groups = ("dispatch", "sense", "route", "feedback")
modes = ("agent2act", "openskydive")
spec = {"free": ("gpt-free16", 70), "4mm": ("gpt-precision16", 72),
        "3mm": ("gpt-precision3", 74)}
stage = sys.argv[1]
folder, even = spec[stage]
root = Path("runs") / folder
prefix = "free" if stage == "free" else "precision"
flags = ["--confirm"] if stage == "3mm" else []
if os.getenv("CUESHIFT_PRIOR_VISUAL_TRIALS") or not __debug__:
    raise SystemExit("Disable prior trials and Python optimization")

def run(script, *args):
    package = script.split("_", 1)[0] + "16"
    module = f"cueshift.{package}.{script}"
    subprocess.run([sys.executable, "-u", "-m", module, *args], check=True)

root.mkdir(parents=True, exist_ok=True)
if not (root / "limit").exists():
    (root / "limit").write_text("2", encoding="ascii")
for group in groups:
    (root / (group + ".ready")).touch()
ids = {f"{g}-{v}-{s}-{m}" for g, v, s, m in
       itertools.product(groups, "AB", (even, even + 1), modes)}
partial = [i for i in ids if (root / i).exists() and
           not (root / i / "result.json").is_file()]
if partial:
    raise SystemExit(f"Inspect incomplete trials first: {partial}")
if stage != "free":
    run("precision_sweep", *flags)
    run("precision_reference", *flags)
    assert len(json.loads((root / "reference.json").read_bytes())) == 16
run(prefix + "_queue", *flags)
found = {p.parent.name for p in root.glob("*/result.json")}
assert found == ids, (ids - found, found - ids)
run(prefix + "_recheck", *flags)
for i in ids:
    assert "REPLAY OK" in (root / "checks" / (i + ".log")).read_text(encoding="utf8"), i
run(prefix + "_packets", *flags)
assert json.loads((root / "input_audit.json").read_bytes())["ok"]
run(prefix + "_score", *flags)
if stage == "free":
    dest = Path("runs/gpt-precision16/calibration")
    for group in groups:
        run("precision_calibrate", group, dest)
    run("precision_calibrate", "--index", dest)
```

```sh
uv run --locked python runs/experiment.py free
uv run --locked python runs/experiment.py 4mm
uv run --locked python runs/experiment.py 3mm
```

每条命令成功后再启动下一批。逐局检查请求包、RGB 哈希、机器人字段、动作回执、首次观测配对和回放。查看 `input_audit.json` 与 `checks/`，确认没有缓存回答或真值泄露。[precision_sweep.py](../cueshift/precision16/precision_sweep.py) 的建议值仅供诊断。3 mm 批次共用第一批生成的校准索引，所有精度脚本使用 `--confirm`。

**异常恢复**　队列按目录跳过，退出码也不能单独证明全部成功。中断后先确认无活动写入。保留所有有效失败局。仅对确认的基础设施中断，将未完成目录、同名日志和旧回放检查记录一并归档至批次外的 `runs/recovery/`，记录原因与重试次数，再重新执行对应批次。回放不一致或输入违规时先排查根因，禁止删除断言、补造结果或挑选重跑。无法恢复则明确列出缺失的配对，不发布完整评分。

## 4. 离线评分与本地交付

```sh
uv run --locked python -m cueshift.evidence16.evidence16
uv run --isolated --no-project --python 3.11 --with matplotlib --with pillow python -m cueshift.evidence16.evidence16_plot
```

先核对 `runs/evidence16/` 中的 CSV 数据行数。`outcomes.csv` 应有 64 行，`evidence.csv` 有 256 行，`atoms.csv` 有 32 行，`dimensions.csv` 有 10 行，`totals.csv` 有 2 行。主分取 `new`，每模式每项 8 次机会，每维 20 分，总分 100。保留 `old` 与其他敏感性分析列。按 [evidence16_rules.json](../cueshift/evidence16/evidence16_rules.json) 和 [evidence16.py](../cueshift/evidence16/evidence16.py) 评分，区分未触发与判据失败，另列共同触发的有效配对数。保存 `sources.json`。

绘图前检查 [evidence16_plot.py](../cueshift/evidence16/evidence16_plot.py) 的 Windows 字体路径、模型标签与固定解释文字。在本地绘图副本中使用可用中文字体，去掉预设结论或按本轮数据生成，并保持输入目录指向实际的 `runs/evidence16/`。上方第二条命令是原模板入口，使用副本时替换脚本路径。核对 PDF、PNG 的中文、图例、量程、数值及图注。

在 `runs/local_results/` 输出中文报告、CSV/JSON 明细和图表。仓库原生图为雷达图，其余图表与综合报告请依据本轮数据在本地补齐。

- 分别汇总物理达标、严格完成、全项通过，报告分子与分母。按任务组和容差分层，以同组、变体、种子及容差配对，统计双方成功、仅各方成功、双方失败。两档使用不同种子，避免把差异全部归因于容差。
- 列出目标理解、时空感知、物理推理、任务规划、执行反馈和 16 项原子能力的分数、有效样本、未触发数及差值（OpenSkyDive 减 Agent2Act）。结合可追溯的回合编号解释成功与失败。若计算置信区间，说明配对方法、样本量和相关性限制。
- 统计每局请求、动作、复核、耗时及每次成功的成本。Token、金额或耗时缺少可靠记录时标为不可得，成功数为零时不计算单位成功成本。
- 绘制五维雷达图、16 项分组柱状图与差值热力图、四组完成率图、两档容差对比图、请求与成本图、失败原因图。使用一致配色、中文标注、白底、高清 PNG 和矢量 PDF。雷达图统一 0 至 20 分。
- 报告包含环境与版本、架构差异、信息隔离审计、任务和评分方法、结果、案例、局限与建议。报告进度直到全部阶段结束，最终给出关键指标、失败清单和本地文件路径。

保留所有原始请求、图像、回执、回放、审计和脚本。交付前以 `git status --short` 与 `git check-ignore runs/local_results/manifest.json` 检查边界。所有实验产物仅留本机，不提交、不推送、不上传附件或外发日志。
