# CamHeartBeat：摄像头实时心率检测 Demo

CamHeartBeat 是一个在本地 Mac 上运行的实时 rPPG 心率估计 demo 集合。仓库包含多个入口：

- `base_rppg.py`：CPU 传统算法 demo，同时计算 `POS` 和 `CHROM`。
- `deep_rppg_jax.py`：基于 `open-rppg` / JAX 预训练深度模型的 demo。
- `deep_rppg_torch.py`：将 `open-rppg` 的 `FacePhys.rlap` 权重转换为 PyTorch 后运行的 demo。
- `torch_vs_jax.py`：同一摄像头、同一 BlazeFace crop 下对比 JAX/open-rppg 与 PyTorch FacePhys。
- `deep_vs_base.py`：同一路摄像头输入下对比 `POS` 和深度模型估计结果。
- `deep_vs_deep_rppg.py`：同一路摄像头输入下对比两个 `open-rppg` 深度模型。
- `deep_rppg_deepphys.py`：内置 DeepPhys（TensorFlow/Keras）的实时/离线 demo，模型定义在 `deepphys_keras.py`，权重在 `models/DeepPhys_CCNU.h5`，不依赖 `open-rppg`。

所有结果都只适合研究和演示，不是医疗读数。

## 入口选择

如果只是想快速运行，可以按目标选择入口：

| 目标 | 运行入口 | 用途 |
| --- | --- | --- |
| 传统 CPU rPPG | `base_rppg.py` | 不依赖深度模型，同时跑 `POS` / `CHROM`，适合检查摄像头、光照和基础信号质量 |
| open-rppg / JAX 深度模型 | `deep_rppg_jax.py` | 直接使用 `open-rppg` 原生模型和后处理，适合作为深度模型 baseline |
| PyTorch FacePhys | `deep_rppg_torch.py` | 使用转换后的 PyTorch `FacePhys.rlap`，默认 BlazeFace + 异步检测/推理，适合验证 PyTorch 复现 |
| DeepPhys（TF/Keras） | `deep_rppg_deepphys.py` | 内置 DeepPhys 模型 + 自带权重，窗口式推理，支持 `--video` 离线测试，适合作为 DeepPhys baseline，不依赖 `open-rppg` |
| Torch/JAX 公平对比 | `torch_vs_jax.py` | 同一摄像头、同一 BlazeFace 检测框、同一 crop 同时喂 JAX 和 Torch |
| 传统/深度对比 | `deep_vs_base.py` | 同一路输入下对比 `POS` 与 open-rppg 深度模型 |
| 深度/深度对比 | `deep_vs_deep_rppg.py` | 同一路输入下对比两个 open-rppg 深度模型 |
| 权重转换 | `convert_facephys_weights.py` | 将 open-rppg `FacePhys.rlap.weights.h5` 转为 PyTorch checkpoint |

## 功能

- 本地摄像头实时输入
- 传统 `POS` / `CHROM` rPPG 心率估计
- 可选 `open-rppg` 深度模型心率估计
- 同屏显示 BPM、质量分数、波形、频谱、FPS 和推理延迟
- 低质量结果过滤：低于阈值的新结果不会覆盖最近一次可信 BPM
- 人脸丢失后自动清空旧信号，避免继续用背景估计心率

## 原理

心脏搏动会让面部皮肤血液含量产生微小周期变化，进而造成 RGB 颜色信号轻微波动。传统 demo 的流程是：

1. 用 YuNet 或 Haar 检测人脸。
2. 在额头和两侧脸颊选取 ROI。
3. 计算 ROI 内平均 RGB，形成颜色时间序列。
4. 用 `POS` 和 `CHROM` 转换为 rPPG 脉搏波信号。两者都使用约 `1.6` 秒短窗 overlap-add，短窗步长约 `0.1` 秒。
5. 在 `45-180 BPM` 范围内做频谱分析，寻找主峰并换算为心率。
6. 根据主峰能量和噪声能量估计 confidence score。

深度 demo 和对比 demo 使用 `open-rppg` 的摄像头、人脸检测和预训练模型输出，并用 `SQI` 作为深度模型结果的质量分数。

## 代码结构和职责

| 文件 | 作用 | 主要依赖 / 输出 |
| --- | --- | --- |
| `base_rppg.py` | 传统 rPPG 主入口；负责 OpenCV 摄像头、人脸检测、ROI 采样、`POS` / `CHROM` 信号、频谱 HR、confidence、波形/频谱面板 | `requirements.txt`；输出实时 BPM、confidence、RGB/rPPG 曲线 |
| `deep_rppg_jax.py` | open-rppg 原生深度模型入口；通过 `rppg.Model(...)` 运行 JAX 模型，解析 HR/SQI/latency 并绘制面板 | `open-rppg`；输出 Deep BPM、SQI、latency |
| `deep_rppg_torch.py` | PyTorch FacePhys 实时入口；包含 BlazeFace 解码、YuNet fallback、异步检测 worker、异步 Torch 推理 worker、open-rppg 同款 HR/SQI 后处理 | `torch`、`onnxruntime`、`scipy`；输出 PyTorch BPM、SQI、latency |
| `torch_vs_jax.py` | JAX 与 Torch 公平对比入口；共享 BlazeFace 检测框和 face crop，分别更新 open-rppg JAX 与 PyTorch worker，并显示差值 | 需要 JAX/open-rppg 与 PyTorch checkpoint；输出两侧 BPM/SQI/latency/diff |
| `deep_vs_base.py` | 传统 `POS` 与 open-rppg 深度模型对比入口；复用 `base_rppg.py` 的传统信号函数，同时使用 open-rppg 模型 | 输出 POS、Deep、差值、POS waveform/spectrum |
| `deep_vs_deep_rppg.py` | 两个 open-rppg 深度模型对比入口；默认 `FacePhys.rlap` vs `PhysFormer.rlap` | 输出 baseline/candidate BPM、SQI、latency 和差值 |
| `deep_rppg_deepphys.py` | DeepPhys 实时/离线入口；负责 OpenCV 摄像头或 `--video`、YuNet/Haar 检测、36×36 抠脸预处理、滚动窗口缓冲、每秒调一次模型、`cumsum` 还原波形、scipy 版 HR/SQI 后处理和面板 | `tensorflow`、`scipy`；输出 DeepPhys BPM、SQI、推理延迟 |
| `deepphys_keras.py` | 内置的 DeepPhys 模型定义（从 PhysBench 抽取的 `DeepPhys_end_to_end` + `CAN` + `Attention_mask`）；`call()` 内部做帧间差分和逐帧标准化，输出逐帧 BVP 差分 | 被 `deep_rppg_deepphys.py` 引用；权重 `models/DeepPhys_CCNU.h5` |
| `facephys_torch.py` | PyTorch 版 FacePhys 网络定义；实现 Keras 风格 padding、TNM、SSM、SSC block、`FacePhysTorch.step()` 和权重映射规则 | 被转换脚本和 PyTorch demo 引用 |
| `convert_facephys_weights.py` | 权重转换工具；从已安装 open-rppg 中读取 `FacePhys.rlap.weights.h5`，映射到 `FacePhysTorch` 并保存 `.pt` | 默认输出 `checkpoints/facephys_torch/facephys_rlap.pt` |

## 实现注意事项

- `base_rppg.py` 是传统算法和多个对比入口的基础模块。`deep_vs_base.py` 复用其中的 `POS`、重采样、频谱估计、绘图和显示保持逻辑，所以改传统算法时要同时关注对比 demo 的结果变化。
- `deep_rppg_jax.py` 直接走 open-rppg 的 `model.video_capture(...)/model.preview`，摄像头、检测、人脸 crop、时间戳和模型 buffer 都由 open-rppg 内部维护。
- `torch_vs_jax.py` 不让 open-rppg 自己开摄像头或检测脸，而是手动把共享 crop 喂给 JAX 和 Torch。JAX 侧 `update_face(..., ts=...)` 必须使用从 0 开始的相对秒数；如果传 `time.perf_counter()` 这类绝对时间，open-rppg 的 signal 可能一直停在 `0.0s`。
- `deep_rppg_torch.py` 和 `torch_vs_jax.py` 的 PyTorch 路径都使用后台推理 worker。worker 独占 `FacePhysTorch` recurrent state，主线程只提交 crop，队列满时会丢弃新 crop 来保持 UI/capture FPS。
- `deep_rppg_torch.py` 默认 BlazeFace 每 5 帧检测一次；`--detector yunet` 主要作为 OpenCV/YuNet fallback 和对照，不是默认快速路径。
- `facephys_torch.py` 是模型和权重映射层，不直接打开摄像头。它的 `FacePhysTorch.step()` 面向实时单帧输入，`forward()` 面向批量序列测试。
- `deep_rppg_deepphys.py` 是窗口式后端：不是逐帧推理，而是维护滚动缓冲、每 `--estimate-interval` 秒把整段 36×36 序列喂一次模型。模型 `deepphys_keras.DeepPhys_end_to_end.call()` 内部已做帧间差分和逐帧标准化，并输出逐帧 BVP **差分**，demo 侧再 `cumsum` 还原成波形，所以不要在喂入前自己做差分。HR/SQI 后处理是 scipy 重写版，刻意不引入 torch，使该后端能在纯 TensorFlow 环境独立运行。

## 安装

### Windows Web 采集平台（推荐）

把整个 `Data_collection` 文件夹拷到新电脑后，在 PowerShell 中进入该目录：

```powershell
cd C:\path\to\Data_collection
.\install_windows.ps1
.\start_platform_windows.ps1
```

也可以直接双击：

```text
install.bat
start.bat
```

`start.bat` 会自动打开浏览器到 `http://127.0.0.1:5000`，不需要 PyCharm。目录中也保留了中文名脚本
`首次安装依赖.bat` 和 `启动采集平台.bat`，功能相同；新电脑上建议优先使用英文文件名。

脚本会自动创建 `.venv` 虚拟环境，并安装 `requirements-platform.txt` 中的 Web 采集平台依赖：

- Flask Web 服务
- OpenCV 摄像头采集与视频/PNG 保存
- NumPy / SciPy 信号处理
- hidapi（康泰 CMS50E USB 血氧仪）
- bleak（Polar OH1 / BLE 心率带）
- imageio-ffmpeg（未压缩 AVI 导出）

如果新电脑只做摄像头/rPPG 基础测试，不需要 CMS50E 和 BLE 心率带，可运行：

```powershell
.\install_windows.ps1 -NoHardware
```

此模式使用 `requirements-platform-basic.txt`，仍然可以启动 Web 采集平台，只是不安装 USB/BLE 参考设备依赖。

启动后打开：

```text
http://127.0.0.1:5000
```

### 传统 POS/CHROM 环境

传统 demo 不需要深度学习依赖：

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` 当前锁定：

- `opencv-python==4.6.0.66`
- `numpy>=1.20`

YuNet 默认使用 `models/face_detection_yunet_2022mar.onnx`，用于兼容当前锁定的 OpenCV 4.6 环境。

### 深度模型 / 对比环境

`deep_rppg_jax.py`、`deep_rppg_torch.py`、`deep_rppg_deepphys.py`、`torch_vs_jax.py`、`deep_vs_base.py`、`deep_vs_deep_rppg.py` 和 `convert_facephys_weights.py` 使用独立依赖：

```bash
python3 -m venv .venv-deep
source .venv-deep/bin/activate
pip install -r requirements-deep.txt
```

`requirements-deep.txt` 包含：

- `open-rppg`
- `setuptools<81`
- `opencv-python`
- `numpy`
- `torch`
- `tensorflow`
- `h5py`
- `onnxruntime`
- `scipy`

`setuptools<81` 是为了兼容 `open-rppg` 当前仍会导入的旧模块 `pkg_resources`。

`tensorflow` 仅 DeepPhys demo（`deep_rppg_deepphys.py`）需要，它与 `open-rppg`/JAX/Torch 路径互不影响。DeepPhys 在 CPU 上即可运行；启动时 TensorFlow 打印的 cuDNN/cuFFT/GPU 相关日志是无害提示。如果只跑 DeepPhys，可单独建一个装有 `tensorflow`、`opencv-python`、`numpy`、`scipy`、`h5py` 的环境。

Apple Silicon Mac 上请确认 Python 是 ARM64 原生环境，不要在 Rosetta/x86 Python 里安装 JAX：

```bash
python -c "import platform; print(platform.machine())"
```

输出应为 `arm64`。如果输出 `x86_64`，建议使用 ARM64 版 Miniforge/Miniconda 后重新创建环境：

```bash
conda create -n rppg-arm python=3.10
conda activate rppg-arm
python -m pip install --upgrade pip
python -m pip install -r requirements-deep.txt
python -c "import platform; print(platform.machine())"
```

## 运行

### 传统 POS/CHROM Demo

```bash
python base_rppg.py
```

常用命令：

```bash
python base_rppg.py --method chrom
python base_rppg.py --window 15
python base_rppg.py --camera 0
python base_rppg.py --detector haar
python base_rppg.py --detector yunet --face-confidence 0.90
```

面板会同时显示 POS 和 CHROM 的 BPM 与 confidence。按 `p` / `c` 可以切换下方波形和频谱显示算法。

### 深度模型 Demo

```bash
python deep_rppg_jax.py
```

常用命令：

```bash
python deep_rppg_jax.py --camera 0 --model FacePhys.rlap --hr-window 10
python deep_rppg_jax.py --model EfficientPhys.rlap
python deep_rppg_jax.py --warmup 8 --min-sqi 0.20
```

面板会显示摄像头画面、人脸框、`Deep BPM`、`SQI`、模型名、FPS 和推理延迟。前几秒显示 `--` 是正常预热。

### PyTorch FacePhys Demo

```bash
python deep_rppg_torch.py
```

首次运行时，如果 `checkpoints/facephys_torch/facephys_rlap.pt` 不存在，demo 会从已安装的 `open-rppg` 包读取 `FacePhys.rlap.weights.h5` 并自动转换为 PyTorch checkpoint。也可以手动转换：

```bash
python convert_facephys_weights.py
```

PyTorch 版本的 FacePhys 输入为 `(B, T, C, H, W)`，实时 `step()` 路径使用单帧 `(B, 1, 3, 36, 36)`。

PyTorch demo 默认使用 `models/blaze_face.onnx` 做 BlazeFace 检测，并采用异步检测/推理流水线：主循环尽量保持摄像头预览 FPS，人脸检测默认每 5 帧运行一次，模型推理由后台线程顺序维护 recurrent state。

PyTorch demo 的 HR / SQI 后处理与 `open-rppg` 对齐：raw BVP 使用自相关 SQI，BPM 使用 bandpass + normalization + Welch 频谱估计。实时 `step()` 使用固定 `dt=1/30`，裁脸默认直接使用检测框矩形区域。

常用命令：

```bash
python deep_rppg_torch.py --detect-per-n 5
python deep_rppg_torch.py --min-sqi 0.20
python deep_rppg_torch.py --detector yunet --face-confidence 0.90
python deep_rppg_torch.py --device cpu
```

### DeepPhys Demo

DeepPhys 是内置后端，模型和权重都在仓库内，运行前不需要 `open-rppg`，只需要安装了 `tensorflow` 的环境。

**实时摄像头（默认、主用途）**：

```bash
python deep_rppg_deepphys.py              # 默认打开摄像头 0 实时运行
python deep_rppg_deepphys.py --camera 0 --hr-window 10
```

运行后弹出实时面板：摄像头画面、人脸框、实时 `BPM`、`SQI`、推理延迟。前几秒显示 `--` 是正常预热，攒够约 4 秒信号后开始出数，之后每秒刷新一次。按 `q` 退出、`r` 重置。

DeepPhys 与流式的 FacePhys 不同，是**窗口式**实时：demo 维护一个最近若干秒的 36×36 抠脸滚动缓冲，每约 1 秒把整段序列喂给模型，得到逐帧 BVP **差分**信号后用 `cumsum` 还原成波形，再走带通滤波 + Welch 频谱估计 HR、自相关 SQI。所以它是"实时采集、每秒刷新一次"的准实时，而不是逐帧出结果。模型 `call()` 内部已做帧间差分和逐帧标准化，喂入的是原始归一化帧，不要自己先差分。

刷新一次 BPM 的间隔由 `--estimate-interval`（默认 `1.0` 秒）控制。调小可以让 BPM 反应更快，更接近"逐帧"的实时感，但每秒会跑更多次模型、更吃 CPU；调大则更省算力、读数更平滑。注意这是窗口式模型的特性，`--estimate-interval` 只改"多久刷新一次"，不会变成真正的逐帧推理：

```bash
python deep_rppg_deepphys.py --estimate-interval 0.3       # 更快刷新，更跟手，更吃 CPU
python deep_rppg_deepphys.py --estimate-interval 2.0       # 更省算力，读数更稳
```

常用实时命令：

```bash
python deep_rppg_deepphys.py --min-sqi 0.50 --warmup 8     # 只显示高质量结果
python deep_rppg_deepphys.py --yunet-model models/face_detection_yunet_2023mar.onnx
python deep_rppg_deepphys.py --input-range 255            # BPM 异常时换归一化口径排查
```

**离线视频（仅用于无摄像头时验证模型，非主用途）**：在没有摄像头的机器（如服务器）上确认链路和数值是否正常，可用 `--video` 喂一段录好的视频，配 `--headless` 不开窗口、只在终端打印：

```bash
python deep_rppg_deepphys.py --video /home/zhizhi22/data/input_face.avi --headless
```

`--headless` 终端每秒输出一行：`sig`=已攒信号秒数，`BPM`=过滤后心率，`SQI`=质量分(0~1)，`raw`=未过滤心率，`infer`=单次推理耗时，`fps`=循环帧率。

> 注：默认 YuNet 模型 `face_detection_yunet_2022mar.onnx` 在较新的 OpenCV（如 4.11）上可能加载失败并自动回退到 Haar。如遇此情况，用 `--yunet-model models/face_detection_yunet_2023mar.onnx` 指定较新的检测器。

### Torch vs JAX 对比 Demo

```bash
python torch_vs_jax.py
```

这个 demo 使用单路 OpenCV 摄像头和共享 `models/blaze_face.onnx` 检测框，把同一个 face crop 同时送入 `open-rppg` 的 JAX FacePhys 和 PyTorch FacePhys。面板会显示两侧 BPM、SQI、raw BPM/SQI、latency、signal seconds，以及两边差值。按 `r` 会同时重置两侧状态。

常用命令：

```bash
python torch_vs_jax.py --detect-per-n 5 --min-sqi 0.20
python torch_vs_jax.py --device cpu
```

### POS / 深度模型对比 Demo

```bash
python deep_vs_base.py
```

常用命令：

```bash
python deep_vs_base.py --model FacePhys.rlap --window 12 --hr-window 10
python deep_vs_base.py --min-confidence 0.05 --min-sqi 0.20
python deep_vs_base.py --warmup 8 --hold 5
```

对比 demo 使用同一路 `open-rppg` 摄像头预览，同时计算传统 `POS` 和深度模型心率。面板会显示：

- POS BPM 和 confidence
- Deep Learning BPM 和 SQI
- 两者绝对差值
- Deep latency
- POS waveform 和 spectrum

如果 POS 有 `raw BPM` 但主显示仍是 `--`，通常是 confidence 低于 `--min-confidence`。当前对比 demo 默认阈值是 `0.05`。

### 深度模型对比 Demo

deep-vs-deep 对比 demo 只使用 `open-rppg` 已内置支持并随包携带权重的模型。默认使用 `FacePhys.rlap` 作为 baseline，`PhysFormer.rlap` 作为候选模型。`PhysFormer.rlap` 是 Transformer 系列深度 rPPG 模型，适合和默认稳健模型做效果对比。

```bash
python deep_vs_deep_rppg.py
```

常用命令：

```bash
python deep_vs_deep_rppg.py --candidate-model PhysFormer.rlap --baseline-model FacePhys.rlap
python deep_vs_deep_rppg.py --hr-window 10 --warmup 6 --min-sqi 0.20
```

面板会显示：

- FacePhys BPM、SQI、raw BPM、raw SQI、latency
- PhysFormer BPM、SQI、raw BPM、raw SQI、latency
- 两者绝对差值
- 摄像头 FPS、HR window 和 warmup

## open-rppg 模型推荐

当前只集成 `open-rppg` 模型，不接入外部框架或额外权重下载。

| 模型 | 建议用途 | 说明 |
| --- | --- | --- |
| `FacePhys.rlap` | 默认 baseline | 当前默认深度模型，实时 demo 已验证 |
| `PhysFormer.rlap` | 推荐候选 | Transformer 系列深度 rPPG 模型，当前 deep-vs-deep 默认候选 |
| `PhysNet.rlap` | 经典基线 | 经典 3D CNN rPPG 基线，适合和 FacePhys/PhysFormer 做补充对比 |
| `EfficientPhys.rlap` | 快速实验 | 较轻量，适合 Mac 上快速试跑 |
| `TSCAN.pure` | 快速实验 | 加载快，输入尺寸小 |
| `PhysFormer.*` | 重模型实验 | 更重，默认使用 `.rlap` 作为 deep-vs-deep 候选 |
| `PhysMamba.*` | 重模型实验 | 输入尺寸更大，启动和推理成本更高 |
| `RhythmMamba.*` | 重模型实验 | 输入尺寸更大，启动和推理成本更高 |

## 参数

### `base_rppg.py`

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--camera` | `0` | OpenCV 摄像头索引 |
| `--method` | `pos` | 下方波形和频谱显示算法，可选 `pos` / `chrom` |
| `--window` | `12.0` | 传统算法滑动窗口长度，单位秒 |
| `--width` | `640` | 请求摄像头采集宽度 |
| `--height` | `480` | 请求摄像头采集高度 |
| `--fps` | `30` | 请求摄像头帧率 |
| `--detector` | `yunet` | 人脸检测器，可选 `yunet` / `haar` |
| `--yunet-model` | 内置模型 | YuNet ONNX 模型路径 |
| `--face-confidence` | `0.90` | YuNet 最小人脸检测置信度 |

### `deep_rppg_jax.py`

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--camera` | `0` | 摄像头索引 |
| `--model` | `FacePhys.rlap` | `open-rppg` 模型名 |
| `--hr-window` | `10.0` | 深度模型 HR 估计窗口，单位秒 |
| `--width` | `640` | 预览宽度 |
| `--height` | `480` | 预览高度 |
| `--min-sqi` | `0.20` | 更新显示 BPM 的最小 SQI |
| `--hold` | `5.0` | 保留最近可信 BPM 的秒数 |
| `--warmup` | `6.0` | 开始 HR 估计前收集信号秒数 |
| `--verbose-rppg` | 关闭 | 显示 `open-rppg` warning 日志 |

### `deep_rppg_torch.py`

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--camera` | `0` | OpenCV 摄像头索引 |
| `--checkpoint` | `checkpoints/facephys_torch/facephys_rlap.pt` | PyTorch FacePhys checkpoint |
| `--width` | `640` | 请求摄像头采集宽度 |
| `--height` | `480` | 请求摄像头采集高度 |
| `--fps` | `30` | 请求摄像头帧率 |
| `--hr-window` | `10.0` | HR 估计窗口，单位秒 |
| `--warmup` | `6.0` | 开始 BPM 显示前收集信号秒数 |
| `--min-sqi` | `0.20` | 更新显示 BPM 的最小 SQI；也兼容 `--min-confidence` |
| `--hold` | `5.0` | 保留最近可信 BPM 的秒数 |
| `--detector` | `blaze` | 人脸检测器，可选 `blaze` / `yunet` |
| `--detect-per-n` | `5` | 每 N 帧提交一次人脸检测 |
| `--device` | `auto` | Torch 设备，可选 `auto` / `cpu` / `mps` |
| `--blaze-model` | `models/blaze_face.onnx` | BlazeFace ONNX 模型路径 |
| `--yunet-model` | 内置模型 | YuNet ONNX 模型路径 |
| `--face-confidence` | `0.50` | 人脸检测最小置信度 |
| `--no-auto-convert` | 关闭 | checkpoint 缺失时不自动转换 open-rppg 权重 |

### `deep_rppg_deepphys.py`

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--camera` | `0` | OpenCV 摄像头索引（与 `--video` 互斥；都不给时默认摄像头 0） |
| `--video` | 无 | 离线视频路径，用于无摄像头测试 |
| `--weights` | `models/DeepPhys_CCNU.h5` | DeepPhys `.h5` 权重文件 |
| `--input-range` | `01` | 喂给模型的像素范围，`01` 除以 255，`255` 保留原值；BPM 异常时可切换排查 |
| `--width` | `640` | 请求摄像头采集宽度 |
| `--height` | `480` | 请求摄像头采集高度 |
| `--fps` | `30` | 请求摄像头帧率 |
| `--hr-window` | `10.0` | HR 估计 / 滚动缓冲窗口，单位秒 |
| `--estimate-interval` | `1.0` | 两次模型推理（BPM 刷新）的间隔秒数；调小更跟手但更吃 CPU |
| `--warmup` | `4.0` | 开始 BPM 显示前收集信号秒数 |
| `--min-sqi` | `0.20` | 更新显示 BPM 的最小 SQI；也兼容 `--min-confidence` |
| `--hold` | `5.0` | 保留最近可信 BPM 的秒数 |
| `--detector` | `yunet` | 人脸检测器，可选 `yunet` / `haar` |
| `--yunet-model` | `models/face_detection_yunet_2022mar.onnx` | YuNet ONNX 模型路径 |
| `--face-confidence` | `0.80` | YuNet 最小检测置信度 |
| `--face-scale` | `1.0` | 抠脸前对检测框的放大系数 |
| `--headless` | 关闭 | 不开 GUI，仅在终端打印 BPM/SQI，适合无显示器机器 |

### `torch_vs_jax.py`

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--camera` | `0` | OpenCV 摄像头索引 |
| `--width` | `640` | 请求摄像头采集 / 显示宽度 |
| `--height` | `480` | 请求摄像头采集 / 显示高度 |
| `--fps` | `30` | 请求摄像头帧率 |
| `--hr-window` | `10.0` | 两侧 HR 估计窗口，单位秒 |
| `--warmup` | `6.0` | 开始 BPM 显示前收集信号秒数 |
| `--min-sqi` | `0.20` | 更新显示 BPM 的最小 SQI |
| `--hold` | `5.0` | 保留最近可信 BPM 的秒数 |
| `--checkpoint` | `checkpoints/facephys_torch/facephys_rlap.pt` | PyTorch FacePhys checkpoint |
| `--device` | `auto` | Torch 设备，可选 `auto` / `cpu` / `mps` |
| `--blaze-model` | `models/blaze_face.onnx` | 共享 BlazeFace ONNX 模型路径 |
| `--face-confidence` | `0.50` | BlazeFace 最小检测置信度 |
| `--detect-per-n` | `5` | 每 N 帧提交一次共享人脸检测 |
| `--verbose-rppg` | 关闭 | 显示 open-rppg / HR / detector warning |
| `--no-auto-convert` | 关闭 | checkpoint 缺失时不自动转换 open-rppg 权重 |

### `deep_vs_base.py`

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--camera` | `0` | 摄像头索引 |
| `--model` | `FacePhys.rlap` | `open-rppg` 模型名 |
| `--window` | `12.0` | POS 滑动窗口长度，单位秒 |
| `--hr-window` | `10.0` | 深度模型 HR 估计窗口，单位秒 |
| `--width` | `640` | 预览宽度 |
| `--height` | `480` | 预览高度 |
| `--min-confidence` | `0.05` | 更新 POS BPM 的最小 confidence |
| `--min-sqi` | `0.20` | 更新深度模型 BPM 的最小 SQI |
| `--hold` | `5.0` | 保留最近可信 BPM 的秒数 |
| `--warmup` | `6.0` | 开始深度 HR 估计前收集信号秒数 |
| `--verbose-rppg` | 关闭 | 显示 `open-rppg` warning 日志 |

### `deep_vs_deep_rppg.py`

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--camera` | `0` | 摄像头索引 |
| `--baseline-model` | `FacePhys.rlap` | baseline `open-rppg` 模型名 |
| `--candidate-model` | `PhysFormer.rlap` | candidate `open-rppg` 模型名 |
| `--hr-window` | `10.0` | HR 估计窗口，单位秒 |
| `--width` | `640` | 预览宽度 |
| `--height` | `480` | 预览高度 |
| `--min-sqi` | `0.20` | 更新 BPM 的最小 SQI |
| `--hold` | `5.0` | 保留最近可信 BPM 的秒数 |
| `--warmup` | `6.0` | 开始 HR 估计前收集信号秒数 |
| `--verbose-rppg` | 关闭 | 显示 `open-rppg` warning 日志和 HR 异常 |

### `convert_facephys_weights.py`

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--input` | 已安装 open-rppg 的 `FacePhys.rlap.weights.h5` | 输入 Keras / open-rppg 权重路径 |
| `--output` | `checkpoints/facephys_torch/facephys_rlap.pt` | 输出 PyTorch checkpoint 路径 |
| `--no-strict` | 关闭 | 遇到 shape mismatch 时跳过不匹配权重，而不是直接失败 |

## 快捷键

### 传统 Demo

| 按键 | 功能 |
| --- | --- |
| `q` | 退出 |
| `p` | 下方波形 / 频谱切换到 POS |
| `c` | 下方波形 / 频谱切换到 CHROM |
| `r` | 重置信号缓存 |
| `+` / `-` | 增大 / 减小窗口长度 |

### 深度 / 对比 Demo

| 按键 | 功能 |
| --- | --- |
| `q` | 退出 |
| `r` | 重置深度模型 / 对比缓存 |

## 使用建议

- 保持光照明亮且稳定。
- 尽量避免强背光和大幅转头。
- 前 `10-15` 秒保持脸部稳定，等待信号窗口积累。
- 眼镜反光、低光照、摄像头自动曝光变化都会降低 confidence / SQI。
- macOS 首次运行时，需要允许 Terminal 或 Python 访问摄像头。
- macOS 上的 `AVFFrameReceiver`、`AVFAudioReceiver` 或 Continuity Camera warning 通常不影响 demo 运行。
- 如果 `torch_vs_jax.py` 中 JAX 一直显示 `signal 0.0s`，优先检查 JAX 侧手动 `update_face()` 是否传入相对时间戳，并用 `--verbose-rppg` 查看 open-rppg warning。
- 如果 Torch 有 raw BPM 但显示 BPM 不更新，通常是 SQI 低于 `--min-sqi`；可先观察 raw BPM/SQI，再决定是否调低阈值或改善光照。
- 如果 `base_rppg.py` 的 POS/CHROM confidence 很低，先增大 `--window`、保持脸部静止，并避免摄像头自动曝光频繁变化。

## 血压 / 血氧（视频估计）

Web 平台右侧新增"血压 / 血氧（视频估计）"卡片，摄像头开启后自动运行，不需要额外安装依赖（纯 NumPy 推理，不依赖 torch）。

| 项 | 内容 |
| --- | --- |
| 代码 | `webapp/vitals.py`（估计器、校准、日志）；`server.py` 引擎循环每帧调用；`tools/eval_vitals.py` 汇总误差 |
| 模型 | `models/vitals/BP_raw.npz`（SBP/DBP）、`models/vitals/SpO2_relative.npz`（SpO₂）；单阶段人脸时空图小型 CNN，在 Vital Videos（VV-small）77 人上训练 |
| 输入 | Haar 最大人脸框放大 1.5 倍 → 128×128 → 4×4 分块 RGB 均值 → 30 Hz、160 帧（5.3 s）一窗；每秒出一窗 |
| 血压输出 | 最近 30 s 窗口平均，**个体校准**后显示：袖带值 + (当前模型值 − 校准时模型值) |
| 血氧输出 | 最近 10 s 窗口平均 |

**测试流程（对应指标：BP MAE ≤ 15 mmHg（个体校准后）、SpO₂ MAE ≤ 4%）**

1. 填"受试者"，开启摄像头，连接 CMS50E 血氧仪（作为血氧参考）。
2. 受试者静坐约 30 秒，用袖带测一次血压，填入后点 **用作校准**（窗口不足时先记下袖带值，攒够 5 窗后自动完成校准）。
3. 之后每次袖带复测，填入新读数并点 **记为参考值（评估）**：袖带值、血氧仪读数和当时的视频估计会追加到 `data/vitals_reference_log.csv`。
4. 录制时，每窗估计和同刻血氧仪读数另存为会话目录下的 `vitals_estimates.csv`。
5. 测完运行 `python tools/eval_vitals.py`（可加 `--subject 名字`），输出 SBP/DBP/SpO₂ 的 MAE 及是否达标。校准那一次袖带读数不计入评估。

**需要知道的局限**：两个模型在 VV-small 的 20 人保留集上与"训练集中位数常数"没有显著差别（BP 平均 MAE 14.59 vs 14.53 mmHg；SpO₂ 1.10 vs 1.18 个百分点），也就是说模型本身基本没有学到血压和血氧。所以，校准后的血压读数主要由校准值决定；血氧读数基本稳定在 97–98%，对静息健康受试者能达标，但无法发现真实的低氧。另外，训练数据来自手机/网络摄像头，车机摄像头存在域差异。以上读数只用于研究演示，不是医疗读数。

## 项目结构

```text
.
├── VERSION
├── README.md
├── base_rppg.py
├── deep_rppg_jax.py
├── deep_rppg_torch.py
├── deep_rppg_deepphys.py
├── deepphys_keras.py
├── torch_vs_jax.py
├── facephys_torch.py
├── convert_facephys_weights.py
├── deep_vs_base.py
├── deep_vs_deep_rppg.py
├── requirements.txt
├── requirements-deep.txt
└── models/
    ├── blaze_face.onnx
    ├── face_detection_yunet_2022mar.onnx
    ├── face_detection_yunet_2023mar.onnx
    └── DeepPhys_CCNU.h5
```

其中 `blaze_face.onnx` 是 PyTorch FacePhys demo 的默认人脸检测模型；`2022mar` 是传统 demo 的默认 YuNet 模型，主要用于兼容 OpenCV 4.6。`2023mar` 保留在目录中，但当前默认不使用。`DeepPhys_CCNU.h5` 是内置 DeepPhys demo 的预训练权重（来自 PhysBench，CCNU 数据集），由 `deepphys_keras.py` 加载。

## 版本

当前版本见 [VERSION](VERSION)。

## 注意

这是研究和演示用途的程序，不是医疗设备。心率估计结果可能受光照、运动、肤色、摄像头质量、压缩、自动曝光和模型适配影响，不能用于医疗诊断或健康决策。
