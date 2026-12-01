# 呼吸率功能

## 实时视频呼吸率

运行根目录 `start_windows.bat`，打开摄像头并启用推理。页面的“呼吸率（视频估计）”使用 RhythmFormer 前端和视觉 TCN 后端，BCG 呼吸率仍单独显示。一键启动会安装 PyTorch、torchvision、timm 和 einops，首次安装需要联网并下载较大的依赖。

视觉路线对引擎处理的每个新帧单独做人脸检测，检测图像按比例缩小至最长边不超过 320 像素，再将检测框映射回原图；未检测到人脸的帧不送入视觉模型。检测器仍可能误检或漏检：误检可能把背景当作人脸送入模型，漏检会增加缺失。POS + AM 基线仍使用原来的限频人脸检测。

首次检测后固定人脸裁剪框，按中心放大 1.5 倍并裁剪为 128×128 RGB；以摄像头单调时间戳将 32 秒有效帧按最近邻取样到 30 Hz，形成 `[960,128,128,3]`。RhythmFormer 使用全窗口标准化、640 帧分块及 320 帧步长生成 `[960,64]` 视觉特征；短 TCN 使用训练集保存的均值和尺度归一化，再输出呼吸率。640/320 是原分支离线入口使用的设置，后端权重本身未保存训练前端的完整溯源。

采集至少 32 秒后在后台运行一次 CPU 推理，同一时间只运行一个窗口，上一窗口结束后最快每 5 秒尝试新窗口。实际更新速度由设备性能决定，页面显示数据延迟；本机一次 CPU 测试约 44–81 秒，不能保证 5 秒更新。

短暂失脸时只保留之前的人脸帧和读数，页面标明“暂时未检测到人脸”和结果距其采样窗口末尾的延迟。摄像头超过 0.5 秒没有新帧时页面标明画面未更新。单次失脸或无新帧不超过 2 秒且裁剪框仍有效时保留窗口，恢复后可按正常推理间隔更新；超过 2 秒、人脸移出固定裁剪框、受试者变更、关闭推理、重置或关闭摄像头会清除读数，并使后台旧结果失效。人脸裁剪画面在约 2 秒的有效采样期间像素完全相同也会清除读数，直到画面变化后重新采集。

为避免频繁短中断填充出虚假信号，每个 32 秒窗口统计所有人脸检测中断，以及超过 0.15 秒的摄像头帧间隔；人脸缺失从丢失前最后一个有效帧开始计算，失脸期间实时累计，恢复后按整个间隔保守计算。没有新帧时也实时累计超过 0.15 秒的间隔；停帧与失脸重叠只计一次。累计中断超过 2 秒（约占窗口 6.25%）时清除读数、暂停推理，直到窗口内累计中断降至 2 秒或以下；仍在后台运行的旧窗口结果也会作废。相机源帧率按最近约 2 秒计算：若有超过 0.25 秒的孤立间断，计算时暂排除其中最长的一段；剩余时间至少 1 秒且帧率低于 10 fps 时清空窗口。短缺口通过最近邻重复邻近有效人脸帧，可能影响预测准确性，以上阈值尚未经过真实摄像头或受试者验证。

系统不会自动识别身份，更换人员时请更改受试者名或手动重置信号；若人员在短暂失脸后出现在相同位置，系统无法保证识别出人员变化。人脸不动和光照稳定有助于采样。

该模型仅供研究，数值在 6–36 次/分范围内不代表准确，也不能用于医疗判断。原分支报告的开发集表现尚未证明优于常数基线。项目保留 POS + AM 基线代码和原 `respiration` API 状态，网页展示的是 `respiration_visual` 的视觉 TCN 结果。

## 原分支离线神经网络

`respiration/`、`neural_methods/`、`configs/respiration/` 和 `scripts/` 保留原分支的训练、评估与离线推理代码。实时页面使用其中的 RhythmFormer 和短视觉 TCN。离线研究若需要 h5py、matplotlib 等额外依赖，可在首次启动后于仓库根目录安装：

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
