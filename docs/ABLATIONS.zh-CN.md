# Free16 多模型评测与架构消融实验

[三模型评测报告](FREE16-RESULTS.zh-CN.md) · [任务与判分](FREE16.zh-CN.md) · [模型接口](BACKENDS.md) · [下载离线交互页](https://github.com/lcxyalcx/CueShift/raw/refs/heads/main/docs/index.html)

三模型报告里，DeepSeek 在两种架构下的总分相差不到 1 分，失败恢复却从 1/4 变为 3/4。要进一步判断历史画面描述、动作回执或结束复核是否有帮助，可以让同一个模型在同一个场景中重做任务，每次只关闭一项功能。

## 1. 先看已有结果

在浏览器中打开仓库里的 [index.html](index.html)，无需启动服务。选择模型卡片可以单独查看该模型，点击维度名称可以筛选相关能力。点击 G1 至 F3 中的任意一项可以查看通过条件。导出的 CSV 包含当前筛选结果的通过数和分母。

“综合表现”使用 90 次记录。“架构对比”使用另一批 84 次配对记录。公开数据没有单独关闭某一项功能的实测结果。消融实验需要重新运行，不能从这两组分数推算。

## 2. 先用固定动作检查环境

在仓库根目录运行以下命令。仿真需要 Python 3.11、Git、uv 和 OpenGL。无显示器的 Linux 环境按 [README](../README.md) 安装依赖，并在仿真命令前加 `xvfb-run -a`。

~~~sh
uv sync --locked
uv run --locked python setup_sky.py
uv run --locked python free_experiment.py --plan --full
uv run --locked python free_experiment.py --out runs/camera-check
~~~

`--plan` 只打印场景、测试次数和决策次数上限。最后一条命令使用默认的 `scripted` 模式，在按灯色放置任务的情形 A、种子 70 上运行五种配置。脚本依次切换到夹爪相机、切回桌面相机、请求结束，不会搬运物体。可用它核对两种相机、历史信息和结束复核是否按预期工作。脚本结果不能用来评价模型。

## 3. 五种配置有什么区别

| `--variants` 可选值 | 决策方式 | 与完整 OpenSkyDive 相比的变化 |
| --- | --- | --- |
| `agent2act` | Agent2Act 式直接决策 | 使用独立的决策循环。作为整套架构的对照，多项设计同时变化 |
| `openskydive` | 完整 OpenSkyDive | 保留动作历史、先前画面的文字描述、执行回执和常规结束复核 |
| `no-notes` | 关闭历史画面描述 | 删除历史中的 `evidence`，保留动作、参数、回执及复核信息 |
| `no-feedback` | 关闭动作执行回执 | 删除 `program` 和 `observe` 返回的文字回执。保留当前画面、机器人状态及客户对问题的回答 |
| `no-review` | 关闭常规结束复核 | 将 LiveBrain 的 `OPENSKYDIVE_BRAIN_CHECK` 设为 0。上游仍可能对异常情况提出其他复核要求 |

三组消融均使用同一个 LiveBrain 版本和任务提示。仿真裁判始终可以看见执行结果。模型只能看到当前图像、机器人自身状态和该配置允许的历史。所有复核都占用原有的调用预算。移除历史描述会缩短输入，关闭复核可能节省决策次数，解读结果时应同时观察完成率和调用次数。

## 4. 接入自己的模型

选择接受 PNG 图像、能返回一条 JSON 动作的型号。把示例中的 `MODEL_ID` 换成服务端实际支持的型号。报告里的实验标签只用于标识那次实验。服务商密钥通过环境变量提供，配置见[接口说明](BACKENDS.md)。

**以下命令会发送画面和允许的历史信息，可能产生费用。** 建议先运行一组单场景实验。以下示例只比较完整 OpenSkyDive 和关闭历史描述两种配置。

~~~sh
uv run --locked python free_experiment.py --provider openai --model MODEL_ID --tasks sense --conditions A --seeds 70 --variants openskydive no-notes --out runs/notes-check
~~~

每次测试的模型调用上限随任务而变，分拣为 10 次，按灯色放置为 12 次，双件搬运为 17 次，滑落处理为 14 次。每类任务有两种情形、两个种子。运行前可在同一命令末尾添加 `--plan` 核对总量。

| 实验范围 | 参数 | 测试次数 | 决策次数上限 |
| --- | --- | ---: | ---: |
| 只比较两种架构 | `--full --variants agent2act openskydive` | 32 | 424 |
| 完整 OpenSkyDive 和三组消融 | `--full --variants openskydive no-notes no-feedback no-review` | 64 | 848 |
| 两种架构和三组消融 | `--full` | 80 | 1,060 |

每次测试启动新进程，使用独立历史，按场景轮换配置的运行顺序。程序会检查初始画面、调用预算和服务端返回的型号。服务端未返回具体版本时，仍需自行核对该模型别名对应的版本。接口异常会中止批次，保留已有记录，不会把异常算作任务失败。每次运行都需要新的输出目录。

## 5. 看懂本地结果

| 文件 | 用途 |
| --- | --- |
| `plan.json` | 核对选择的场景、配置和调用上限 |
| `summary.csv` | 每组的测试次数、物理达标次数、严格完成次数、调用总数和复核次数 |
| `trials.csv` | 所有配置的逐次判定，包括场景、首帧摘要、预算和 16 项能力 |
| `episodes.csv` | 仅保留本次运行的原始架构，供 `free_counts.py` 使用，避免把消融组混入原始成绩 |
| `effects.csv` | 每个消融组与完整 OpenSkyDive 的配对差异。只比较原始架构时不生成此文件 |

以 `no-notes` 为例，`strict_gains` 表示去掉历史画面描述后，由未严格完成变为严格完成的场景数，`strict_losses` 表示相反的变化。`calls_delta` 是该组调用总数减去完整 OpenSkyDive 的调用总数。`S3_delta` 等列是相应能力通过次数的差，未测试的任务留空。一次测试中的未触发项按零分计。每个场景只采样一次，少量变化还可能来自模型本身的随机性。

### 生成自己的交互页

下列命令用固定动作演示完整流程，覆盖四类任务，每类只取一个场景，共 20 次仿真，无需模型密钥。执行后在浏览器打开 `runs/demo/dashboard.html`。保留同目录的 `plan.json`，页面会标注脚本自检。

~~~sh
uv run --locked python free_experiment.py --tasks route dispatch sense feedback --out runs/demo
python free_counts.py --input scripted=runs/demo/episodes.csv --output runs/demo/counts.csv
python build_dashboard.py runs/demo/counts.csv --ablation runs/demo/trials.csv --output runs/demo/dashboard.html
~~~

同样的命令可用于单个真实模型。替换目录和标签即可。生成完整页面需要两种原始架构都覆盖四类任务。使用 `--ablation` 时还需至少一组消融，且所有配置的场景必须一致。仅运行单个场景或部分任务时，直接查看 `summary.csv` 和 `effects.csv`。

跨模型比较时，分别运行各模型，再用以下命令生成一份交互页。注意保持协议、渲染环境和预算相同。

~~~sh
python free_counts.py --input A=runs/A/episodes.csv --input B=runs/B/episodes.csv --output runs/compare.csv
python build_dashboard.py runs/compare.csv --output runs/compare.html
~~~

页面只内嵌汇总计数，不会请求外部服务。原始画面、提示、返回和日志应保留在本地。新实验与固定单模型的 [free_score.py](../cueshift/free16/free_score.py) 审计流程分开保存。旧记录会核对源码哈希，回放时应使用采集时的仓库版本和渲染环境，不要修改审计记录。
