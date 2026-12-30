# LIBERO-Object 多任务仿真

多任务接口沿用同一版本的 MuJoCo、robosuite、hf-libero 和 41 个已校验的资产。使用原安装脚本准备环境后，在项目根目录调用。

```python
from sim.multi_client import Libero, TASKS

with Libero(task=0, seed=123) as env:
    obs = env.reset(0)
    assert obs["task"] == TASKS[0]
    actions = [[0, 0, 0, 0, 0, 0, -1]] * 15
    obs, reward, done, info = env.chunk(actions, sparse=True)[0]
    assert len(info["state_history"]) == len(info["reward_history"]) == info["step"]
    obs = env.reset(1, task=6, seed=123)
```

每个子进程保留一个场景。同任务重置时清零 Panda 夹爪的积分状态，新的初态来自对应任务内置列表。切换任务会先释放旧场景。传入 `hard=True` 可对照原版的完整重置。所有模式均保留 20 Hz、10 次张爪静置和 280 步上限。

默认 `chunk` 返回逐步观测。使用 `sparse=True` 时，各步都推进物理仿真并检查成功条件。相机记录最新一次采样时的场景，仅绘制并传输最后一步双相机 RGB，即使任务提前成功也返回实际末帧。返回值是长度为一的列表。历史包含本次调用实际执行各步的动作后状态和奖励，不包含调用之前的状态。`info["step"]` 是整回合累计步数。

## 训练数据协议

以下两组均为**训练专用仿真数据**，不进入正式测试。回放由演示动作控制，不能作为策略成功率。固定种子为 123，任务编号与 `TASKS` 相同。运行示例均从项目根目录启动。

```powershell
.\sim\.venv\Scripts\python.exe .\sim\replay_multi.py
.\sim\.venv\Scripts\python.exe .\sim\replay_misses.py --tasks 0 1 --check
.\sim\.venv\Scripts\python.exe .\sim\check_multi.py --tasks 0 1
```

- `runs/stage4/replay/t{k}_{i}.npz` 将每任务训练集前四条演示按文件中的顺序原样回放到初态 0 至 3。
- `runs/stage4/misses/t{k}_{i}.npz` 为**扰动模拟**。每任务的第 5、6、7 条演示分别在初态 4、5、6 回放。以首次夹爪由开变闭为第 0 步，连续修改相对步数 −16 至 −7。三条分别修改第 0 维 +0.5、第 0 维 −0.5、第 1 维 +0.5，结果裁剪到 [−1,1]。保留所有结果，不能根据文件夹名推断成功标签。
- `--tasks` 可以分批选择任务编号，不传时覆盖全部十项。`--check` 检查重置图像、状态、逐步奖励和稀疏传输的末帧。
- 所有文件原子写入。两路相机和状态长度为 T+1，动作、奖励、终止标记长度为 T。动作是实际发送的值。若演示动作耗尽时未达成功或时间上限，末步 `done` 保持假值。切分窗口应以文件为边界，读取 `success` 判断是否触发官方成功条件。

