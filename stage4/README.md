# 十任务 SmolVLA · 预测驱动的执行间隔与抓空恢复

本目录保留独立于单任务实验的训练和评测代码。目标是在一张 RTX 5080 上验证两个控制问题。机械臂能否在稳定搬运时少调用策略，并在抓取失败时及时停止搬运、退回重试？

[实验结果](RESULTS.md) · [冻结方案](protocol.json) · [仿真验证](../sim/MULTI.md) · [原版单任务实验](../RESULTS.md)

## 方法

SmolVLA 使用固定相机、腕部相机、8 维本体状态和英文指令。每次预测 50 个七维动作，控制器决定实际执行的前缀长度。动作由末端位置和姿态增量、夹爪开合组成。所有方法都有 280 步上限，每个动作在仿真时钟上占 50 毫秒。

1. **预测未来。** 将两路画面各自缩至 16 × 16 RGB，分别用训练集拟合 24 维 PCA。使用带残差预测的多层感知机，输入 48 维视觉特征、标准化本体状态、任务编号和一个带掩码的候选动作序列。一次批处理预测 5、10、20、30 步后的隐向量、末端位置、夹爪半开度及抓空概率。预测第 h 步时，动作输入严格截止于 h−1。评测器传入与指令一一对应的固定任务编号，启动时核验指令文本。
2. **选择执行间隔。** 接近物体时每 10 步重新观察。连续发出至少 6 次闭合命令，夹爪半开度在 6.5 至 35 毫米之间且下一动作继续闭合时，才尝试延长搬运。若模型预测开度变化超过 6 毫米、抓空风险超过 0.30，或预计视觉变化与下降运动同时出现，则根据最早事件选择 10 或 20 步。其余情况下，长距离移动或显著视觉变化限制在 20 步，稳定搬运最长 30 步。
3. **核对上一次预测。** 连续至少 8 步请求闭合，但实际半开度小于 6.5 毫米时，检查上一段预测开度是否比实际值大 7 毫米以上。同时也检查新候选动作下的 5 步、10 步抓空概率和短期夹爪变化。任一证据满足规则即可触发恢复。所有阈值见 [control.py](control.py)。
4. **一次有预算的恢复。** 在不晚于第 185 步时，最多尝试一次。打开手指，先抬高，再用本体反馈向本回合初始位置移动，每 3 步纠偏，最长 30 步。随后重新观察并让策略接管。重试消耗同一个 280 步预算，不重置场景，不读取仿真物体真值。

这是本项目实现的控制方法。PCA、前向动力学、阈值检测和反馈控制均为已有技术。这里训练的是动作条件潜空间前向模型，策略和动力学分开训练。本项目没有生成未来视频，也没有端到端联合训练通用 WAM。

## 数据与训练

- [数据准备](../data/multi.py) 固定了 lerobot/libero 的分片和哈希。10 个任务均有 10 条训练示范、2 条验证示范。两组分别包含 14,738 帧和 2,893 帧。全局归一化统计量来自公开数据集，包含验证任务数据。示范元数据为 10 Hz，仿真控制为 20 Hz。回放按动作行执行，没有按采集时间戳插值。文中步数均为离散动作步，50 毫秒对应仿真时钟。
- [策略训练](fit.py) 分别用种子 42 和 137 从 lerobot/smolvla_base 开始，冻结视觉语言模型。两次只共享冻结视觉特征，每个种子独立创建优化器及批次和流匹配噪声序列。可训练参数 99,880,992 个，每次训练 3,000 步，批大小 12。峰值学习率 1e-4，预热 160 步。固定 50 步预测长度，损失排除回合边界外的目标和多余动作维度。
- [动力学训练](world.py) 另用 40 条未扰动回放和 30 条受扰动回放，含成功与失败。回放由训练示范的动作在其他起点执行而来。其中起点 0、1、2、4、5 用于动力学训练，3、6 留作回放诊断。因此训练共 150 条轨迹，另有 20 条验证示范和 20 条留出回放。留出回放源自已有示范动作，不能据此声称动作来源完全独立。
- 半开度为两根手指位置差的一半。抓空训练标签是连续闭合至少 7 步、半开度小于 6 毫米的**代理标签**。它不保证识别抓错物品、滑落、遮挡等全部失败。动力学损失为视觉 MSE、两倍的缩放后状态 MSE 和 0.35 倍的二元交叉熵。对照包含保持当前画面与状态、错配动作序列。错配通过对候选动作窗口作固定循环移位实现。
- 开发版采用初态 8，后续修正动作标签的时间对齐，并把长执行间隔限制在搬运阶段。开发原型保存在 Git 提交 981a631，正式版本保存在 2394f69。正式评测使用 `world_v2`，早期的 `world` 不用于正式评测。

## 对照设计

| 控制器 | 重规划方式 | 抓空恢复 |
| --- | --- | --- |
| fixed10 | 10 步，主要对照 | 无 |
| fixed30 | 30 步 | 无 |
| heuristic | 根据夹爪命令变化选 10 或 20 步 | 直接用半开度与连续闭合次数 |
| adaptive | 世界模型选 10、20 或 30 步 | 无 |
| recovery | 固定 10 步 | 用预测和实测偏差确认 |
| full | 世界模型选 10、20 或 30 步 | 用预测和实测偏差确认 |

主对照为正常场景下 full 对 fixed10 的成功率差。次要指标为每回合策略调用次数。额外对照用于分析执行间隔和恢复各自的影响。候选方法未读取任务完成真值做中途决策。初态来自官方有限集合，不保证与示范布局完全不同。仅在仿真中测试。

正常组每任务 3 个初态，压力组每任务 1 个不同初态。压力组仅在首次闭合请求起连续 14 步强制夹爪打开，之后恢复正常。压力成绩与正常成绩单列，不直接相减估计故障效应。两种子同时改变训练抽样和策略噪声，世界模型固定。配对单位是任务、初态与种子，种子重复不增加独立场景数。区间按 10 个任务整体重采样，不把每个控制步当独立样本。

## 自主重抓的补充实验

第一批牛奶轨迹显示，策略可能正在自行重新接近物体，整体退回会打断它。[补充方案](holdout.json) 在采集新回合前固定。完整控制器要求退回时，若候选前 10 步至少 5 步要求张开、10 步预测半开度至少 17 毫米、20 步预测高度下降至少 50 毫米，先执行策略 10 步，再判断是否需要退回。延后不增加控制预算。比较 guarded 和 full，同时复测 fixed10、adaptive、heuristic。

新一批用正常初态 37、38 和延迟初态 40、47，每组 40 个配对条件、200 回合。在本轮十任务研究内与第一批分离。更早的单任务黄油评估用过 37。不能认为这些布局从未出现。该实验由第一批发现启发，结果分开报告。

## 单次操作演示

在本机仓库根目录执行以下命令。默认例子同时运行固定 10 步和仅调整间隔两种控制器。将 `--arms` 后面的名称换成表中任意组合，也可以包含新控制器 guarded。

```powershell
.\run.ps1 -m stage4.play --task 6 --init 0 --seed 42
.\run.ps1 -m stage4.play --task 7 --init 48 --seed 42 --arms fixed10 full guarded
.\run.ps1 -m stage4.play --task 2 --init 49 --seed 42 --stress --arms fixed10 full
```

物体编号 0–9 顺次为字母汤罐、奶油奶酪、沙拉酱、烧烤酱、番茄调味酱、番茄意面酱、黄油、牛奶、巧克力布丁和橙汁。初态可选 0–49。种子 42 和 137 对应两套已训练权重。输出写入 `runs/stage4/play/` 下的新目录，包括双相机视频、逐步轨迹、核验记录和 summary.json。演示不计入已公布的统计。

## 本机复核

在仓库根目录执行。第一条命令只用 Python 标准库，根据 Git 中的逐回合记录重新计算汇总和配对区间，无需 GPU 或权重。最后两条命令需要保留本机训练权重、原始数据统计量和全部轨迹。

```powershell
python -m stage4.recheck
.\run.ps1 -m unittest test_report test_trajectories stage4.test_control stage4.test_analysis stage4.test_guard stage4.test_verify stage4.test_forecast_check
.\run.ps1 -m stage4.verify --verify
.\run.ps1 -m stage4.verify --holdout --verify
```

[审计程序](audit.py) 检查预注册集合、策略与模型哈希、逐回合首帧和首条控制命令、动作范围、故障注入、查询计划、终止状态和奖励。[二次验证](verify.py) 用保存的观测、候选命令、预测和历史重算每个控制决定。正式轨迹保存每步动作、奖励、状态与各查询时刻的双相机图像。展示视频通过 [render.py](render.py) 重放实际执行命令，同时逐步核对状态和各次查询的图像。

## 在新检出目录重现

先按照[根目录说明](../README.md)执行「从空目录准备依赖」全部命令，包含模型、数据解码环境、data/prepare.py 和仿真器。新检出目录应没有先前的训练输出。实验在当前 Windows 主环境跑通，独立主环境的全新安装没有完整重测。不要覆盖已有证据。

```powershell
.\data\.venv\Scripts\python.exe data\multi.py
.\run.ps1 -m stage4.encode
.\run.ps1 -m stage4.fit --seeds "42,137" --batch 12 --steps 3000
.\sim\.venv\Scripts\python.exe sim\replay_multi.py
.\sim\.venv\Scripts\python.exe sim\replay_misses.py
.\run.ps1 -m stage4.observations --split train val replay misses
.\run.ps1 -m stage4.world
.\run.ps1 -m stage4.experiment --workers 3
.\run.ps1 -m stage4.verify
.\run.ps1 -m stage4.guard --workers 3
.\run.ps1 -m stage4.verify --holdout
.\run.ps1 -m stage4.forecast_check
.\run.ps1 -m stage4.verify --verify
.\run.ps1 -m stage4.verify --holdout --verify
```

### 导出已核验的本机实验

下面的展示脚本针对本次选出的四对特定轨迹。它会核对回合成败、干预时间和原始哈希。如果另一次训练的轨迹不同，应重新选择并标注对应案例。生成报告时请使用尚不存在的输出路径。

```powershell
.\run.ps1 -m stage4.render runs/stage4/stress --task 2 --init 49 --seed 42 --arms fixed10 full --out runs/stage4/clips
.\run.ps1 -m stage4.render runs/stage4/final --task 7 --init 48 --seed 42 --arms fixed10 full --out runs/stage4/clips
.\run.ps1 -m stage4.render runs/stage4/holdout/final --task 3 --init 38 --seed 137 --arms full guarded --out runs/stage4/clips
.\run.ps1 -m stage4.render runs/stage4/holdout/final --task 4 --init 38 --seed 137 --arms full guarded --out runs/stage4/clips
.\run.ps1 -m stage4.film --out runs/stage4/comparison.mp4
.\run.ps1 -m stage4.package --out runs/stage4/dashboard.html
node stage4/test_dashboard.cjs runs/stage4/dashboard.html
```

[预测核验](forecast_check.py) 使用自适应间隔组保存的预测与真实到达状态。只看执行前预测，不重新训练。为保证输入动作和实际动作相同，剔除不足 10 步便终止的窗口及前 10 步实际动作有变化的窗口。这种筛选仅用于预测诊断，不删除任何成功率对照回合。

主进程使用 CUDA Graph 加速训练和推理。首次捕获时比对正常执行和图执行的损失和投影层梯度，推理时在每个种子上检查三种指令的完整输出。工作进程上限会按可用内存自动降低。相同环境可重复执行评测命令，跳过已记录且哈希正确的完整回合。计时包含程序负载差异，跨硬件不承诺逐位复现。
