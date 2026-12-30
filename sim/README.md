# Windows 原生 LIBERO-Object 仿真

验证任务为 LIBERO-Object 中编号 6 的黄油入篮。该编号是套件内从零开始的编号，对应 LeRobot 数据的 task_index 27。环境使用 Panda 机械臂和 OSC_POSE 增量控制器。代码只发送仿真指令。

## 安装与测试

在项目根目录打开 PowerShell。需要 64 位 Windows、可用的 OpenGL 驱动、Python 3.10、uv 和 curl.exe。默认复用现有 mlagents 环境的 Python 与 PyTorch。也可以用 `-PythonPath` 指向别的 3.10 解释器。

```powershell
.\sim\setup.ps1
.\sim\.venv\Scripts\python.exe .\sim\smoke.py --timeout
```

安装脚本在 `sim/.venv` 中固定依赖，修改这个独立环境中的 robosuite 配置，选择 GLFW，并通过 SHA-256 核对 41 个 [LIBERO 模型和纹理](https://huggingface.co/datasets/lerobot/libero-assets/tree/0b3ea86be5fe169d0fd036ae63d1070ec09e90f6)。已有 PyTorch 时，子环境把上级解释器的 site-packages 追加到查找路径，只从中导入依赖。默认环境实测使用 Python 3.10.12 和 torch 2.7.1+cu128。未检测到已有 PyTorch 时，脚本会尝试在本地子环境安装 CPU 版 PyTorch。这条备用路径未经本机测试。

数据准备完毕后，可执行正负对照和初始场景相似度检查。

```powershell
.\sim\.venv\Scripts\python.exe .\sim\smoke.py --demo --timeout
.\sim\.venv\Scripts\python.exe .\sim\inspect_inits.py
```

- 正对照在手动挑选的相近场景 31 上直接回放训练示范 1012。实测第 141 步触发官方成功条件，奖励为 1。它只验证动作方向、时间步和任务判定，不计入策略成绩。
- 负对照在场景 1 中持续保持夹爪张开，实测第 280 步截断且任务未成功。
- 首帧检查为 50 个固定场景执行相同的初始化和静置步骤。为减少开销，仅此检查复用仿真场景。按外部相机 RGB 图像指定区域 `[80:201, :220]` 的像素平均绝对误差，将各训练和验证示范相似度最高的两个场景与开发集一同排除，按编号取前 20 个。结果见 `initial_views.txt`，脚本与已冻结的 `protocol.json` 比较。此筛选不能证明布局在预训练或微调阶段从未出现。

## 策略接口

```python
from sim.client import Libero

with Libero(task=6, seed=1000) as env:
    observation = env.reset(init=0)
    rows = env.chunk([[0, 0, 0, 0, 0, 0, -1]] * 10)
    observation, reward, done, info = rows[-1]
```

`Libero` 在私有标准输入输出管道上运行独立进程。主进程需要 NumPy。重置包括重新加载场景、恢复套件的固定状态和 10 次张爪静置。策略滚动使用 20 Hz 控制频率，每个动作仅执行一次。LeRobot 视频元数据标注的 10 FPS 用于读取帧。

- `image` 和 `image2` 分别为外部和腕部 RGB 相机，数据类型 uint8，形状 256 × 256 × 3，均旋转 180°。
- `state` 为 float32 的末端位置三维、轴角三维、夹爪关节位置二维。`task` 为英语指令。
- 动作维度为 7，依次是末端平移、旋转和夹爪控制。传入已反标准化的控制量，+1 闭合，−1 张开。客户端不再反转符号。
- `chunk` 保留每步观测、奖励和终止信息。若提前成功，返回的记录数会少于输入动作数。`done` 同时覆盖成功和超时。成绩只看 `info["is_success"]`，时限失败另标记 `info["truncated"]`。

