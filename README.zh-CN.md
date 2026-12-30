# SmolVLA 操作实验室 · 早期实验与本地环境

[English overview](README.md) · [演示视频](https://mccree0919.github.io/smolvla-pick-and-place/) · [第 8–10 阶段结果和复核方法](evidence/README.md)

本页保留原单任务和第 4–6C 阶段的实验记录。下文的 `runs/` 路径指向本地运行归档。仓库只附少量早期记录，未包含完整轨迹、策略权重和本机报告。当前版本的评估与局限见英文主页。

[第六阶段的长期目标与验收条件](stage6/GOAL.md)

**第六阶段 C** · 在 240 个新采样起点、960 个配对案例上通过预定主判据。完整系统 98.96%，原比例校正 96.67%，配对差值 +2.29 个百分点，95% 区间 [0.52, 4.27]。更强的固定抓取为 98.44%，模型相对它的优势尚未得到稳定验证。

[结果与消融](stage6c/RESULTS.md) · [实验复现](stage6c/README.md) · [完整统计表](stage6c/evidence/summary.csv) · [English project brief](stage6c/PORTFOLIO.md) · 本机交互报告（`runs/stage6c/dashboard.html`） · 本机演示（`runs/stage6c/film.mp4`）

**第六阶段 B** · 五组方法、720 个配对案例。抓取与投放预测达到 98.75%，配对提升的 95% 区间下限为零，未通过稳定性判据。[结果和消融](stage6b/RESULTS.md) · [复现](stage6b/README.md) · [English project brief](stage6b/PORTFOLIO.md)

**第六阶段 A** · 400 个配对案例。原比例校正 94.50%，抓取预测 96.25%，固定动作 98.50%。主模型未达标。[结果与分析](stage6/RESULTS.md) · [投放模型的独立复测](stage6b/README.md) · 本地进度（`runs/stage6/progress.html`）

**第五阶段** · 960 回合配对仿真，抓取校正将原规则的等权成功率从 82.92% 提至 95.83%。[结果和反例](stage5/RESULTS.md) · [复现](stage5/README.md) · [完整对照](stage5/evidence/summary.csv) · [English project brief](stage5/PORTFOLIO.md)

**第四阶段** · [第四阶段结果](stage4/RESULTS.md) · [运行与复现](stage4/README.md) · [实验汇总](stage4/evidence/summary.csv) · [English project brief](stage4/PORTFOLIO.md)

## 早期黄油单任务实验

用两路 RGB 和机器人本体状态控制仿真 Franka Panda，完成 LIBERO-Object 第 6 号任务「把黄油放入篮子」。本项目在一张 RTX 5080 上微调 Hugging Face 的 [SmolVLA 基座](https://huggingface.co/lerobot/smolvla_base)，评估同一份权重在两种控制频率下的表现。

- [实验记录和结果](RESULTS.md) 汇总本地微调、独立示范诊断和仿真对照。
- 配对评估报告（`runs/final/report.html`） 可逐场查看双视角视频。左半幅是固定相机，右半幅是腕部相机。模拟时钟为 20 Hz，视频按模拟时间播放。
- [评估方案](protocol.json) 记录测试初态、随机数、截止步数、控制器和成功条件。
- [数据与来源](data/README.md) 和 [仿真环境](sim/README.md) 分别记录版本、校验与安装细节。

## 在本机重放实验

在项目根目录打开 PowerShell。训练、评估都在本地完成。脚本不上传模型。下列命令只读现有结果或生成新的演示，不重训。

```powershell
.\run.ps1 -m unittest test_report test_trajectories
.\run.ps1 audit.py runs/final
.\run.ps1 benchmark.py runs/dev1500 --output runs/recheck_latency.json
.\run.ps1 trajectories.py runs/final/replan10 --horizon 8
.\run.ps1 evaluate.py runs/local01/step-1500 --name my_demo --arm replan10 --limit 1
```

最后一条在开发初态 0 自主控制机械臂，视频在 `runs/my_demo/replan10/000.mp4`。第一次加载模型和仿真器需要时间。相同名字的评估会校验配置、跳过已记录的完整回合。要重新执行可使用新名字。

## 从空目录准备依赖

Windows x64，需要 NVIDIA GPU、支持 CUDA 13 的驱动、OpenGL、uv、curl.exe 和 Python 3.10。安装和获取资源需要联网。主进程原实测环境是 Miniforge Python 3.14.10 加项目内的 `.deps`，包含 PyTorch 2.11.0+cu130、LeRobot 0.7.1 和 Transformers 5.22.2。下列 bootstrap 按实测版本在独立的 `.policy` 中重建，尚未完整验证全新安装。仿真器单独使用 Python 3.10，解码器使用 Python 3.12。

```powershell
.\bootstrap.ps1
.\.policy\Scripts\python.exe models\fetch.py --models base vlm
uv venv --python 3.12 data\.venv
uv pip install --python data\.venv\Scripts\python.exe -r data\requirements.txt
.\data\.venv\Scripts\python.exe data\prepare.py
.\sim\setup.ps1 -PythonPath (uv python find 3.10)
.\sim\.venv\Scripts\python.exe sim\smoke.py --demo --timeout
```

仿真器正对照回放一条专家轨迹，负对照连续保持静止直至超时。两者只用于验证环境。模型目录、原始数据、实验回放与权重不进入 Git。下载脚本校验不可变版本和文件摘要。第三方任务模型 `butter` 只用作配置核查，重现实验不需下载。

## 微调与控制

```powershell
.\run.ps1 train.py --name reproduction
.\run.ps1 offline.py runs/reproduction/step-1500
.\run.ps1 evaluate.py runs/reproduction/step-1500 --name dev_repeat --arm replan10
.\run.ps1 benchmark.py runs/dev_repeat --output runs/reproduction/step-1500/latency.json
.\run.ps1 evaluate.py runs/reproduction/step-1500 --name final_repeat --split evaluation --workers 2
.\run.ps1 audit.py runs/final_repeat --output runs/final_repeat/audit.json
.\run.ps1 report.py runs/final_repeat/chunk50.jsonl runs/final_repeat/replan10.jsonl --expected 20 --output runs/final_repeat/report
.\run.ps1 demo.py runs/final_repeat runs/final_repeat/demo.mp4
.\run.ps1 portfolio.py runs/final_repeat runs/final_repeat/portfolio.html
```

- 训练用 10 条示范的 1,561 帧。冻结视觉语言模型，用 BF16 混合精度缓存双视角的视觉特征，保留可训练的状态投影、动作专家和动作投影。状态 8 维，动作 7 维，内部补至 32 维。50 步动作块不跨回合，损失屏蔽尾部填充和额外动作维度。
- 每次从均匀采样的 8 帧出发，学习从噪声到专家动作的流匹配向量场。AdamW 的峰值学习率为 1e-4，预热 100 步，余弦衰减至 1e-5，梯度范数上限 10。随机种子为 42。每 500 步保存完整权重。随机种子固定不保证跨设备逐位一致。
- 在额外 5 条示范上每 10 帧查询一次，完整覆盖 828 个动作。分别度量前 6 维控制量的平均绝对误差和第 7 维夹爪开合方向准确率。使用原数据集全局统计量做标准化，其中含验证任务数据。
- 控制器每次预测 50 步，基线全部执行。改动版只执行前 10 步，再根据新画面和真实状态生成下一段。两者用相同的 10 步流积分、相机、起点和动作处理，在相同控制时刻使用相同噪声。夹爪按符号二值化，其余命令限制在 [-1, 1]。
- 只以仿真环境的任务成功条件计分。第 280 步仍未完成计失败。20 个固定初态只用于最后的配对比较。更高查询频率会增加计算量，单次推理延迟、整回合耗时和模拟时间要分开看。

## 早期单任务实验的世界动作模型接口

每场生成一个 `.npz`。长度 T 的动作和奖励，对应 T+1 个双相机及状态观测。失败数据也保留。可用下面的接口训练从当前观测和一段动作预测未来观测的模型。

```python
from trajectories import sample_windows
for sample in sample_windows("runs/final/replan10", horizon=8, per_episode=4, seed=42):
    image = sample["current"]["camera1"]
    commands = sample["action"]
    future = sample["future"]["camera1"]
```

窗口不会跨越回合。扩展研究时先按初态划分训练和验证，两种控制器的同一初态要放入同一侧。当前评估集一旦被用于训练世界模型，就要为新实验另留测试场景。这个早期版本提供轨迹读取接口。后续多任务实验的动力学预测器见[英文主页](README.md)。
