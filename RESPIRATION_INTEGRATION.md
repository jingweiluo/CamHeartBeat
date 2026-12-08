# 呼吸率功能

## 实时视频呼吸率

运行根目录 `start_windows.bat`，打开摄像头并启用推理。页面的“呼吸率（视频估计）”并列显示 RhythmFormer + RRWaveNet、RhythmFormer + 视觉 TCN、POS + AM 三条路线；BCG 呼吸率仍单独显示。一键启动会安装 PyTorch、torchvision、timm、einops 和 NeuroKit2，首次安装需要联网并下载较大的依赖。

摄像头采集线程在内存中保留最近 64 帧，独立测量线程按采集顺序对这些帧逐帧进行人脸检测，并将同一帧和原始采集时间戳提供给三条呼吸路线及 RhythmFormer 心率。预览及原有指标在另一线程处理；如果测量线程落后超过缓存容量或摄像头本身丢帧，仍会发生采样缺口。未开启录制时帧不会保存到硬盘。检测图像按比例缩小至最长边不超过 320 像素，再将检测框映射回原图；未检测到人脸的帧不送入呼吸模型。POS + AM 使用检测框中额头与双颊的平均 RGB。检测器仍可能误检或漏检：误检可能把背景当作人脸送入模型，漏检会增加缺失。

两条神经网络路线将人脸区域按中心放大 1.5 倍，裁剪为 128×128 RGB。保留无中断片段内的相机时间戳，将短中断前后的有效帧在采样时间轴上接续，按最近邻取样到 30 Hz，形成 `[960,128,128,3]`。一次共享的 RhythmFormer 特征提取产生 `[960]` rPPG 和 `[960,64]` 视觉特征。特征提取使用全窗口标准化、640 帧分块及 320 帧步长。RRWaveNet 对 32 秒 rPPG 做标准化后直接输出呼吸率，长视觉 TCN 使用训练集视觉统计量归一化并下采样到 2 Hz 后回归呼吸率。POS + AM 将 RGB 插值到 30 Hz 后计算 POS 脉搏信号，再从其振幅调制估计呼吸率。

两条神经路线累计至少 32 秒有效采样后在后台运行 CPU 推理。同一时间只运行一个窗口，两次提交至少间隔 5 秒。实际更新速度取决于设备性能。三条摄像头呼吸率路线各自显示一个数值。

连续无有效人脸数据不超过 5 秒时保留呼吸读数和已有采样，期间暂停更新。超过 5 秒后清除读数、窗口及待发布的旧结果，重新采集后再输出。短中断恢复时，如新旧人脸框仍有足够重叠，可以更新裁剪框并接续采样。明显人脸位置变化、受试者变更、关闭推理、重置或关闭摄像头会开启新窗口。裁剪画面或面部均值 RGB 在约 2 秒有效采样期间完全相同时，也会清除对应读数。呼吸读数超时与相机帧间隔超时分别在 `Data_collection/webapp/respiration.py` 中设置。

窗口质量检查统计人脸检测中断、超过 0.15 秒的摄像头帧间隔，以及额外缺失超过动态门限的较短相机间隔。失脸与停帧重叠时只计一次。累计中断超过 5 秒或出现周期性缺失时暂停新推理，并使在途结果失效。周期性判定要求三段显著中断的两段相邻间隔均为 1.5–10 秒，且间隔之差小于两间隔之和的 10%。相机源帧率检查使用约 2 秒和 6 秒历史。排除一次孤立长间隔后，剩余观察时间至少 1 秒且帧率低于 10 fps 时清空窗口。

系统不会自动识别身份，更换人员时请更改受试者名或手动重置信号；若人员在短暂失脸后出现在相同位置，系统无法保证识别出人员变化。人脸不动和光照稳定有助于采样。

三条路线仅供研究。6–36 次/分是输出范围检查。两条神经路线的开发集结果尚未证明优于常数基线。`GET /api/status` 的 `respiration`、`respiration_rppg`、`respiration_visual` 分别对应 POS + AM、RRWaveNet、长视觉 TCN，`rhythmformer` 是独立的心率及 PRV/HRV 状态。详见 [RhythmFormer 集成说明](./RHYTHMFORMER_INTEGRATION.md)。

## 默认权重

实时页面和离线命令使用同一套默认权重。两个后端使用 PhysDrive 备用峰值法（`author_fallback`）标签训练，均为第 4 折权重。RRWaveNet 使用 Smooth L1 加受试者内 Pearson 损失，长视觉 TCN 使用标准化呼吸率的均方误差。后端文件记录了训练时的 RhythmFormer 权重 SHA256、640 帧分块和 320 帧步长。两份权重用于开发验证。

| 路径 | 用途 | SHA256 |
| --- | --- | --- |
| `PreTrainedModels/UBFC_cross_RhythmFormer.pth` | 冻结的 RhythmFormer 前端 | `82221b2f574d94c94b2ddd9f80e725242b9e2ce1aa875a06c7afea964f94b656` |
| `checkpoints/respiration/rrwavenet_pearson_author_fallback_fold4_v1.pt` | rPPG 路线的 RRWaveNet + Pearson | `f938331223e5241dd99573fb80070549450c24346243dc8b9f9cf853e2ad9c7b` |
| `checkpoints/respiration/visual_long_author_fallback_fold4_v1.pt` | 视觉特征路线的长 TCN | `28abe0f8b1863da759de15fbdc60c329289fbd6ec05fe2b5b1ebb499a364adb0` |

## 离线神经网络推理

`respiration/`、`neural_methods/`、`configs/respiration/` 和 `scripts/` 包含训练、评估与离线推理代码。离线研究需要 h5py、matplotlib 等额外依赖时，可在首次启动后于仓库根目录安装。

```powershell
.\Data_collection\.venv\Scripts\python.exe -m pip install -r requirements-respiration.txt
.\Data_collection\.venv\Scripts\python.exe -m respiration --help
```

默认使用 30 Hz、32 秒窗口和 5 秒步长。`valid` 表示输入和数值通过检查。默认视频推理从后端权重读取并校验前端 SHA256 和分块参数，命令可省略 `--frontend-chunk`、`--frontend-stride` 和 `--frontend-sha256`。

```powershell
.\Data_collection\.venv\Scripts\python.exe -m respiration infer-rppg --input path\to\rppg.npy --fs 30 --device cpu --output runs\rr_signal
.\Data_collection\.venv\Scripts\python.exe -m respiration infer-video --video path\to\video.mp4 --route both --assume-uniform-time --output runs\rr_video
```

兼容的自备旧权重可显式传入。`infer-rppg` 使用 `--checkpoint`，`infer-video` 使用 `--rppg-checkpoint` 或 `--visual-checkpoint`。视频推理需按原训练记录补齐权重缺少的前端信息。分块参数由 `--frontend-chunk` 和 `--frontend-stride` 一起指定，前端哈希由 `--frontend-sha256` 指定。前端配置不同的两条路线应分别运行。

视频至少需要 32 秒。`--assume-uniform-time` 表示按视频名义帧率建立时间轴。请为输出指定新目录。第三方来源和许可见 [来源说明](./respiration/THIRD_PARTY_NOTICES.txt) 和 [许可证](./licenses/)。
