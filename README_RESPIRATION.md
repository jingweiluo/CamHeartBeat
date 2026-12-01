# 呼吸频率两路线模块

本目录基于 CamHeartBeat 的 **Data_collection 分支**，基准提交
`6410381a0ed5517bf0ecbea0bf0048e3b3c19d6c`。呼吸模块独立位于仓库根目录，
运行命令前先进入本目录 `RR`。采集平台仍位于 `Data_collection/` 和
`Data_collection_dfcamera/`，本次没有接入实时页面或改动原有采集代码。

## 两条路线

| 路线 | 输入与模型 | 当前离线推理入口 |
| --- | --- | --- |
| 路线一 | 视频 → 冻结RhythmFormer → 标量rPPG → RRWaveNet → 呼吸频率 | `infer-video --route rppg`；已有rPPG可用 `infer-rppg` |
| 路线二 | 视频 → 冻结RhythmFormer的64通道视觉特征 → 短/长TCN → 呼吸频率 | `infer-video --route visual` |

`infer-video --route both` 从同一次640帧、步长320帧前端推理提取两种表示。
路线二的后端不接收标量rPPG。两条路线共享32秒推理窗口，默认步长5秒。
训练和评估仍包含旧MTTS-CAN波形方案，作为历史实验保留；当前离线部署入口使用RRWaveNet和视觉TCN。

当前PhysDrive开发验证中，两路线MAE约为2.030和2.004次/分，常数基线约为1.962次/分，
尚无优于常数或有效追踪呼吸动态的证据。结果仅供实验检查，不能据此宣称达到医疗指标。
CSV中的 `valid` 仅表示输入可用及预测位于配置范围，不是准确度或置信度证明。

## 环境

建议Python 3.10–3.12，先安装互相匹配的PyTorch和torchvision，再执行：

```powershell
python -m pip install -r requirements-respiration-dev.txt
python -m respiration --help
```

本模块使用带GUI的 `opencv-python`，可与两个Web采集平台的OpenCV版本要求兼容。
仓库根目录旧版 `requirements.txt` 锁定OpenCV 4.6，属于旧心率Demo；请不要与本依赖文件混合解析，
需要运行旧Demo时使用其原环境。运行现有采集平台并不要求安装呼吸模块的PyTorch依赖。

本地验证可复用BCECOG。工作区额外依赖目录不是本仓库的一部分，首次安装应按上面命令准备独立环境。

## 权重

本地检查副本包含以下文件，均被 `.gitignore` 排除，不会作为新增源码上传：

```text
PreTrainedModels/UBFC_cross_RhythmFormer.pth
checkpoints/respiration/rppg_bidmc_fold1.pt
checkpoints/respiration/visual_short_fold1.pt
```

前端来自 [RhythmFormer作者仓库](https://github.com/zizheng-guo/RhythmFormer)，SHA256为
`82221b2f574d94c94b2ddd9f80e725242b9e2ce1aa875a06c7afea964f94b656`。
后端为本项目2026-11-29六组对照的**第1折示例检查点**，不是全数据重训或按测试集择优后的最终模型。
具体哈希及架构见 [CHECKPOINTS.json](docs/respiration/CHECKPOINTS.json)。
从GitHub重新克隆后需要另行放置权重；程序缺失权重会明确报错，不会自动下载或产生替代读数。

## 离线推理

已有30Hz原始rPPG波形（单通道NPY、至少960个样本）：

```powershell
python -m respiration infer-rppg --input path/to/rppg.npy --fs 30 --device cpu --output runs/rr_signal
```

对录制视频同时运行两条路线：

```powershell
python -m respiration infer-video --video path/to/RGB.mp4 --route both --assume-uniform-time --output runs/rr_video
```

视频入口默认CPU，适配本机6GB显存笔记本；显存足够时可显式加 `--device cuda:0`。

单独推理可用 `--route rppg` 或 `--route visual`，通过 `--rppg-checkpoint`、
`--visual-checkpoint` 指定其他相同架构及预处理的检查点。长TCN检查点会使用对应2Hz特征下采样。

视频应至少32秒。默认在首帧用Haar检测最大人脸、固定扩大1.5倍并缩放至128×128；
已经裁剪对齐的人脸视频须加 `--face-crop`。默认使用视频声明帧率，必要时可通过 `--fps` 显式指定。
`--assume-uniform-time` 表示确认采用名义帧序号时间轴；当前入口不解析可变帧率硬件时间戳，
非均匀采样应先准备正确的均匀输入，不能把该选项当成已经证明同步。

结果写入新目录中的 `predictions.csv`、`predictions.json`，包含窗口位置、各路线呼吸率、
数值有效标志和预处理/权重来源。无需RESP标签即可推理，也不会使用标签筛选推理窗口。
已有输出目录不会被覆盖；请选择新的结果目录。临时128像素帧缓存会自动清理。

## 训练与验证

通用流程：

```powershell
python -m respiration audit --root path/to/datasets --output runs/audit.json
python -m respiration prepare --manifest configs/respiration/manifest.example.json --output runs/cache
python -m respiration extract --index runs/cache/index.json --checkpoint PreTrainedModels/UBFC_cross_RhythmFormer.pth --device cpu
python -m respiration train --config configs/respiration/route1_rrwavenet.json --index runs/cache/index.json --device cpu
python -m respiration evaluate --checkpoint runs/respiration/route1_rrwavenet/best.pt --index runs/cache/index.json --output runs/eval --device cpu
```

示例清单含待填写项，不能直接用于训练；应先指定真实视频、独立RESP、采样率和同步依据，
以受试者为单位划分训练/验证/测试，不随机拆分相邻窗口。
`extract`为历史160帧前端入口；正式640帧实验请使用下表的实验脚本，勿混用不同预处理缓存。

| 功能 | 脚本/说明 |
| --- | --- |
| BIDMC接触PPG预训练 | `scripts/pretrain_bidmc.py` |
| 视觉特征TCN训练 | `scripts/run_visual_rr.py --help` |
| PhysDrive完整五折对照 | `scripts/run_physdrive_cross_subject.py`；[协议](docs/respiration/PHYSDRIVE_CROSS_SUBJECT.md) |
| 合成功能检查及六组对照 | `scripts/run_physdrive_controls.py`；[协议](docs/respiration/PHYSDRIVE_CONTROLS.md) |
| 参考标签诊断 | `scripts/audit_physdrive_rr.py` |
| CEPAV准备与三人对照 | `scripts/prepare_cepav.py`、`scripts/run_cepav_pilot.py`；[说明](docs/respiration/CEPAV_PILOT.md) |

完整PhysDrive两张GPU脚本沿用了历史实验的默认服务器路径；实际执行前使用 `--help` 检查并覆盖
`--data-root`、`--output`、`--init`、`--previous` 等路径。默认路径不代表代码会连接服务器；
所有脚本均在当前机器读写指定目录，本仓库没有SSH账号、密码或自动上传功能。
跨平台训练缓存应使用新目录，当前全量实验的符号链接缓存步骤主要面向Linux服务器。

## 检查与来源

```powershell
python -m pytest tests/ -q
```

`tests/`覆盖受试者隔离、参考标签、训练/保存/重载、前端适配、两路线共享窗口和离线推理。
实际前端测试可通过环境变量 `RUN_RHYTHMFORMER_SMOKE=1`、`RUN_CONTEXT640_SMOKE=1` 启用。

2026-12-01本地整合检查：149项测试通过（含真实前端测试），真实权重的rPPG与视频双路线
离线推理均已跑通。输入为生成的合成样本，只验证程序流程；详见 [检查记录](docs/respiration/LOCAL_VERIFICATION.md)。

迁移来源及哈希见 [IMPORT_MANIFEST.json](docs/respiration/IMPORT_MANIFEST.json)。
RhythmFormer最小模型依赖位于 `neural_methods/`，许可保存在
[licenses/RhythmFormer-MIT.txt](licenses/RhythmFormer-MIT.txt)；
RRWaveNet重实现的来源和完整声明见 [THIRD_PARTY_NOTICES.txt](respiration/THIRD_PARTY_NOTICES.txt)。
原采集平台代码和模型文件保持原样。修改只保留在本地，尚未提交或推送GitHub。
