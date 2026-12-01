# 呼吸率功能

## 实时视频呼吸率

克隆 `dev` 后双击根目录 `start_windows.bat`，打开摄像头并启用推理。页面在心率下方显示“呼吸率（视频估计）”，BCG 设备呼吸率仍单独显示。无需安装额外的深度学习依赖。

该指标使用 `Respiratory-Rate` 分支提交 `f06d9ed8c470d408396ceb2482002eaa8f95060a` 的 AM 脉搏调制基线：人脸 ROI 平均 RGB → 按摄像头单调时间戳重采样至 30 Hz → POS 脉搏波 → AM 包络与频谱估计。连续采集至少 32 秒，每 5 秒更新；人脸检测失败、相邻帧间隔超过 0.15 秒、关闭推理、重置或关闭摄像头会清除读数。最近约 2 秒或整个窗口的平均有效帧率低于 10 fps 时不输出读数。处理范围是 6–36 次/分。

原分支的该基线离线输入为 RhythmFormer rPPG，本页面使用 POS rPPG；两者表现不一定相同。该方法仅供研究，数值是否在范围内不代表准确，也不能用于医疗判断。摄像头测试产生的单次读数不能作为准确度评估。

## 原分支离线神经网络

`respiration/`、`neural_methods/`、`configs/respiration/` 和 `scripts/` 保留原分支的训练、评估与离线推理代码。它们是可选研究功能，不参与默认实时页面。首次运行根目录启动器后，可在仓库根目录安装额外依赖：

```powershell
.\Data_collection\.venv\Scripts\python.exe -m pip install -r requirements-respiration.txt
.\Data_collection\.venv\Scripts\python.exe -m respiration --help
```

原分支有两条路线：RhythmFormer rPPG → RRWaveNet，以及 RhythmFormer 64 通道视觉特征 → TCN。两者均使用 30 Hz、32 秒窗口及 5 秒步长；`valid` 只表示输入和数值范围有效，不是准确度证明。原分支报告的开发集结果尚未证明优于常数基线。

运行这两条路线需要下列文件；前端和两份后端示例权重均包含在本代码版本中。获取项目时请确认包含本提交，并用 SHA256 核对文件：

| 路径 | 作用 | SHA256 |
| --- | --- | --- |
| `PreTrainedModels/UBFC_cross_RhythmFormer.pth` | 原分支前端权重，已包含在仓库中 | `82221b2f574d94c94b2ddd9f80e725242b9e2ce1aa875a06c7afea964f94b656` |
| `checkpoints/respiration/rppg_bidmc_fold1.pt` | RRWaveNet 示例权重 | `a8cb51b8728637fd942a7d3fcc388105804e373b3542431cc5dbb95799bc89cd` |
| `checkpoints/respiration/visual_short_fold1.pt` | 视觉 TCN 示例权重 | `484d98c4a4f7b583e6af4ac3cd0d4a9bababa9ef16e709fc9b9f7368e403c12d` |

两份后端是原实验的第 1 折示例检查点，不是已完成验证的最终模型；其元数据标注为开发集复现，独立标注尚待确认。这两份文件未保存训练前端的 SHA256、分块长度及步长。视频推理要求根据原实验溯源显式填写这些参数；两个路线的前端设置不一致时，应分别运行。以下示例中的 640/320 和 SHA256 仅适用于已核实使用该配置的权重，不能仅凭示例认定训练配置已经核实：

```powershell
.\Data_collection\.venv\Scripts\python.exe -m respiration infer-rppg --input path\to\rppg.npy --fs 30 --device cpu --output runs\rr_signal
.\Data_collection\.venv\Scripts\python.exe -m respiration infer-video --video path\to\video.mp4 --route both --assume-uniform-time --frontend-chunk 640 --frontend-stride 320 --frontend-sha256 82221b2f574d94c94b2ddd9f80e725242b9e2ce1aa875a06c7afea964f94b656 --output runs\rr_video
```

视频需要至少 32 秒；`--assume-uniform-time` 表示使用视频名义帧率，并不证明采集时间同步。输出目录必须不存在。第三方来源和许可文件见 `respiration/THIRD_PARTY_NOTICES.txt` 及 `licenses/`。
