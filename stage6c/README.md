# 从原生场景采样新的初态

第二轮达到了绝对成功率门槛，配对差值的置信区间仍触及零，因此启动独立重复实验。先用 20 个不计分的起点检查采样与重放。这个流程不调用控制策略，也不产生任务成绩。之前两轮的官方起点和统计量均不受影响。

## 可重复性边界

使用本机 LIBERO-Object 的任务文件、物体、机器人与采样器。启动时使用默认关节初始化扰动，第一次控制前保存 110 维仿真状态。初态库文件以任务和行号定位。编号只代表新文件内的行号，与官方 50 个编号没有对应关系。不能把它们称作官方留出集或新物体评测。

每个起点的采样种子、所有被拒绝的尝试、官方起点库摘要和物理布局摘要都写入台账。布局判重不计机械臂姿态，处理等价四元数和正负零。原生复抽必须逐字节一致。所有通过采样的起点都执行两次正常的十步张爪预热，并核对双相机图像、手臂状态和完整预热后物理状态。发现初始即成功、非有限值、无效姿态或预热物体移动超过 120 毫米时，整批核验失败。不会按控制器成败替换起点。

## 工具链检查

从仓库根目录运行下列命令。新建初态库时只接受不存在的目录。已有文件从第二步开始复查。

```powershell
.\sim\.venv\Scripts\python.exe -B -m stage6c.native draw --out runs/stage6c/check-01 --per-task 2 --seed 85011
.\sim\.venv\Scripts\python.exe -B -m stage6c.native draw --out runs/stage6c/check-01 --verify
.\sim\.venv\Scripts\python.exe -B -m stage6c.native consistent --bank runs/stage6c/check-01 --out runs/stage6c/initial-check.json
.\run.ps1 -m stage6c.bank
.\run.ps1 -m unittest stage6c.test_draw
```

最终检查用正式稀疏传输接口核对初始观测，在每个场景发出四步零位移开爪命令。不会使用预热检查数据进行训练或计算成功率。

## 第三轮的选择器与训练

预先登记的启动条件是第二轮未通过主检验。两轮历史数据和结论分别保留。新的抓取预测只用第四、五阶段恢复的 280 个历史前缀。先验证抓取和提起操作与第一轮记录完全一致。再从提起后的同一仿真状态，执行预设的抬高、向篮筐横移、下放动作。额外动作只测量训练标签，正式运行时机器人按冻结控制器执行。

模型需要预测的不只是物体能否提起。即使提起成功，物体也可能在横移时滑动，或者下放时偏离篮筐。八个小网络对每个动作预测两种闭合条件下的 16 项输出，包括位置、手指开度、接触和持物状态。候选动作评分同时考虑横移后仍持物、下放时的支撑、双侧指垫接触、提起高度及横向误差。两种闭合工况按平均值 65% 与较差值 35% 合成。模型决策时看不到实际工况。

对每个网络单独计算相对固定 42 毫米预留高度的收益，再从平均增益中减去 0.35 倍网络间收益标准差。改动接近轨迹还需要超过 0.010 的代价。模型若对替代动作没有足够把握，会保留这条固定轨迹。因此要同时看每个动作的选择次数、仅抓取模型相对固定组的表现，以及完整模型与原比例控制的差异。

投放预测继续使用第二轮冻结权重和决策代价。该模块曾使用首轮部分旧轨迹，未使用第二轮或第三轮的确认结果。当前轮的固定动作组与首轮相同，不包含投放路径干预。无观测先验对候选动作使用训练样本的平均后果，机器人仍有基础的闭环反馈。

## 正式复验

[冻结协议](protocol.json) · [分叉测量](follow.py) · [训练](fit.py) · [评分与决策](dynamics.py) · [统计](statistics_c.py)

以下命令用于数据齐备的独立复现目录。保留第四、五阶段以及前两轮的模型和已核验归档。禁止覆盖已有候选或原始物理初态库。基础训练外的第二轮投放权重不会重拟合。

```powershell
.\run.ps1 -m stage6c.follow
.\sim\.venv\Scripts\python.exe -B -m stage6c.native draw --out runs/stage6c/independent --per-task 24 --seed 85012
.\sim\.venv\Scripts\python.exe -B -m stage6c.native draw --out runs/stage6c/independent --verify
.\sim\.venv\Scripts\python.exe -B -m stage6c.native consistent --bank runs/stage6c/independent --out runs/stage6c/initial.json
.\run.ps1 -m stage6c.experiment fit
.\run.ps1 -m stage6c.freeze
.\run.ps1 -m stage6c.experiment reference
.\run.ps1 -m stage6c.experiment evaluate
.\run.ps1 -m stage6c.experiment audit
python -B -S -m stage6c.recheck --export
.\run.ps1 -m stage6c.show
.\run.ps1 -m stage6c.report --out runs/stage6c/dashboard.html
node stage6c/test_dashboard.cjs runs/stage6c/dashboard.html
.\run.ps1 -m stage6c.film --out runs/stage6c/film.mp4
```

训练后先核对历史留出数据的搬运位置误差与无观测先验的差异，以及选择器是否退化为固定动作。在新起点上开始任何策略评测前锁定模型、仿真起点、程序和策略权重。

完整归档导出后，`python -B -S -m stage6c.recheck` 可在干净的 Git 工作副本中复算计分表和稳定性判据。它不会重新运行仿真器。正式评测中只有同一案例的全部动作、查询与时序都一致，才允许复用已验证的物理轨迹。
