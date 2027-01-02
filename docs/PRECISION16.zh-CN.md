# CueShift Precision16 · 落点精度与任务完成率

## 控制协议

使用低层原语控制 Panda。种子 72、73 对应 4 毫米终局容差，74、75 对应 3 毫米。先检查原场景物理约束，再检查每件物体中心到目标盘心的水平距离。双件按较大偏差判定。严格完成另要求在预算内结束且无额外违规。

## 本地运行

先运行 uv sync --locked 和 uv run --locked python setup_sky.py。使用本地 Free16 回合生成校准数据。下列命令需在仓库根目录执行，真实模型队列会消耗模型额度。

```powershell
foreach ($group in 'dispatch','sense','route','feedback') {
    uv run --locked python -m cueshift.precision16.precision_calibrate $group runs/gpt-precision16/calibration
}
uv run --locked python -m cueshift.precision16.precision_calibrate --index runs/gpt-precision16/calibration
uv run --locked python -m cueshift.precision16.precision_sweep
```

下面的新实验需要登录 Codex CLI 和对应的模型权限，会消耗真实模型请求额度。队列会跳过已有的回合目录。原始输入审计需保留本机完整的仿真日志。

```powershell
$run = 'runs/gpt-precision16'
New-Item -ItemType Directory -Force $run | Out-Null
Set-Content -Encoding ascii "$run/limit" 2
foreach ($group in 'dispatch','sense','route','feedback') {
    New-Item -ItemType File "$run/$group.ready" | Out-Null
}
uv run --locked python -m cueshift.precision16.precision_reference
uv run --locked python -m cueshift.precision16.precision_queue
uv run --locked python -m cueshift.precision16.precision_recheck
uv run --locked python -m cueshift.precision16.precision_packets
uv run --locked python -m cueshift.precision16.precision_score
```

复测 3 毫米档时将上述输出目录改为 `runs/gpt-precision3`，再给 reference、queue、recheck、packets、score 五条命令都加上 `--confirm`。两档共用原有校准集。
