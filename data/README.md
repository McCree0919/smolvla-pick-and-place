# LIBERO-Object 黄油入篮演示

数据源是 [lerobot/libero 的固定版本](https://huggingface.co/datasets/lerobot/libero/tree/a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4)，任务指令为 `pick up the butter and place it in the basket`。训练集沿用 [Pipe1213 的十条轨迹](https://huggingface.co/Pipe1213/smolvla_obj_t2_n10_s2) 的选择。离线验证另取相同数据分片中其余五条同任务轨迹。

| 文件 | 原始 episode_index | 帧数 |
| --- | --- | ---: |
| train.npz | 873, 914, 927, 938, 961, 1012, 1124, 1183, 1185, 1212 | 1,561 |
| val.npz | 872, 960, 1014, 1186, 1215 | 828 |

在本目录中运行以下 PowerShell 命令。数据准备使用独立的 Python 3.12 环境，解码 AV1 视频不需要 GPU。也可在已装好依赖的环境运行 `python prepare.py`。

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
.venv\Scripts\python.exe prepare.py
```

`sources.lock.json` 固定 25 个源文件的 SHA-256。首次下载约 365 MB，后续运行会校验本地文件并复用。默认生成两个未压缩的 NumPy 数据包，连同原始文件共占约 1.3 GB。可用 `--compressed` 节省空间，或用 `--split train`、`--split val` 单独重建某个数据包。每个包的 `*.manifest.json` 记录原始版本、轨迹长度、字段形状和文件摘要。

- 两路 RGB 图像 `camera1` 和 `camera2` 分别读取原始 `observation.images.image` 和 `observation.images.image2`。以 uint8 的 NHWC 顺序保存，分辨率为 256 × 256，未旋转或缩放。
- `state` 为八维，`action` 为七维，均为原始 float32。每段轨迹按 10 Hz 的时间戳与两路视频对齐。
- `episode_index`、`frame_index`、`timestamp` 和 `task_index` 保留原数据。构建动作序列时，末尾必须在当前轨迹内截断或填充。数据集的 `task_index=27` 与仿真器的任务编号不同。
- `stats.json` 来自上游完整的 40 个任务数据集，覆盖验证片段。用它归一化后，离线验证适合作为诊断。需要严格隔离时，改用十条训练轨迹单独计算的统计值。闭环成功率必须通过模拟器独立测量。

