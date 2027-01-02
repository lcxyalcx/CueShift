# CueShift documentation · 文档导航

[English overview](../README.md) · [中文首页](../README.zh-CN.md) · [Interactive results / 在线评测](https://lcxyalcx.github.io/CueShift/)

## Start here · 从这里开始

| Goal / 目标 | Guide / 文档 |
| --- | --- |
| Compare the three models · 查看三模型结果 | [Free16 report / 评测报告](FREE16-RESULTS.zh-CN.md) · [Counts / 汇总数据](free16-counts.csv) · [Offline dashboard / 离线交互页](https://github.com/lcxyalcx/CueShift/raw/refs/heads/main/docs/index.html) |
| Run a local example · 运行本地仿真 | [Setup and quick start](../README.md#run-a-local-simulation) · [安装与示例](../README.zh-CN.md#在本地运行仿真) |
| Connect a vision model · 接入视觉模型 | [Model APIs and configuration](BACKENDS.md) · [多模型评测与消融实验](ABLATIONS.zh-CN.md) |
| Verify or extend the code · 测试与开发 | [Contributing](../CONTRIBUTING.md) · [GitHub Actions](../.github/workflows/) |

## Benchmarks · 评测方案

| Suite | What it measures / 评测内容 | Code / 源码 |
| --- | --- | --- |
| [Task pairs](BENCHMARK.md) · [配对任务](BENCHMARK.zh-CN.md) | Response to a single change · 只改变一个条件，观察机械臂是否调整动作 | [Core](../cueshift/core/) |
| [Stress tests](STRESS.md) · [压力测试](STRESS.zh-CN.md) | Brief signals, moving constraints and repeated failures · 短暂信号、动态限制与连续故障 | [Stress](../cueshift/stress/) |
| [Hard16](HARD16.zh-CN.md) | High-level skill selection · 选择和组合预设技能 | [Hard16](../cueshift/hard16/) |
| [Free16](FREE16.zh-CN.md) | Low-level control in four tasks · 在四类任务中自主选择位置、角度和夹爪动作 | [Free16](../cueshift/free16/) |
| [Precision16](PRECISION16.zh-CN.md) | Placement accuracy · 检查最终放置误差 | [Precision16](../cueshift/precision16/) |
| [Evidence16](EVIDENCE16.md) | Offline scoring of recorded decisions · 根据已记录的决策和执行反馈复评 | [Evidence16](../cueshift/evidence16/) |

[完整实验指南](EXPERIMENT.zh-CN.md)介绍如何用固定模型采集 Free16 校准记录、运行两批 Precision16 实验并复评。复算公开报告中的三模型成绩只需在仓库根目录运行 `python free_summary.py`。

## Project layout · 项目目录

The main commands run from the repository root. 常用命令在仓库根目录运行。

| Location / 位置 | Purpose / 用途 |
| --- | --- |
| [run.py](../run.py) · [gallery.py](../gallery.py) | Reference simulations and visual examples · 参考仿真与演示 |
| [pair.py](../pair.py) · [setup_sky.py](../setup_sky.py) · [audit_contrast.py](../audit_contrast.py) | Agent comparison, bridge setup and replay checks · 架构对比、环境配置与回放检查 |
| [free_experiment.py](../free_experiment.py) | Free16 and ablation runs · 多模型与消融实验 |
| [free_counts.py](../free_counts.py) · [free_summary.py](../free_summary.py) · [build_dashboard.py](../build_dashboard.py) | Aggregate, score and visualize results · 汇总、计分和生成交互页 |
| [cueshift/agents/](../cueshift/agents/) · [cueshift/reports/](../cueshift/reports/) | Model adapters and report templates · 模型接口与报告模板 |
| [tests/](../tests/) · [tools/](../tools/) | Regression tests and developer utilities · 回归测试与诊断工具 |

Use module names for internal commands, for example `python -m tests.test_dashboard`. To replay historical runs, use the commit that recorded them. Source files are checked against their original hashes.

内部脚本改用模块路径。例如，测试交互页时在仓库根目录运行 `python -m tests.test_dashboard`。历史回放会核对源码哈希，请使用采集时的提交版本。实验生成的文件仍保存在本地 `runs/` 目录。
