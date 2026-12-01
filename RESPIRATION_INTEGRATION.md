# 呼吸率功能

## 实时视频呼吸率

运行根目录 `start_windows.bat`，打开摄像头并启用推理。页面的“呼吸率（视频估计）”并列显示 RhythmFormer + RRWaveNet、RhythmFormer + 视觉 TCN、POS + AM 三条路线；BCG 呼吸率仍单独显示。一键启动会安装 PyTorch、torchvision、timm、einops 和 NeuroKit2，首次安装需要联网并下载较大的依赖。

摄像头采集线程在内存中保留最近 64 帧，独立测量线程按采集顺序对这些帧逐帧进行人脸检测，并将同一帧和原始采集时间戳提供给三条呼吸路线及 RhythmFormer 心率。预览及原有指标在另一线程处理；如果测量线程落后超过缓存容量或摄像头本身丢帧，仍会发生采样缺口。未开启录制时帧不会保存到硬盘。检测图像按比例缩小至最长边不超过 320 像素，再将检测框映射回原图；未检测到人脸的帧不送入呼吸模型。POS + AM 使用检测框中额头与双颊的平均 RGB。检测器仍可能误检或漏检：误检可能把背景当作人脸送入模型，漏检会增加缺失。

两条神经网络路线首次检测后固定人脸裁剪框，按中心放大 1.5 倍并裁剪为 128×128 RGB；以摄像头单调时间戳将 32 秒有效帧按最近邻取样到 30 Hz，形成 `[960,128,128,3]`。一次共享的 RhythmFormer 特征提取产生 `[960]` rPPG 和 `[960,64]` 视觉特征，分别送入 RRWaveNet 和视觉 TCN；特征提取使用全窗口标准化、640 帧分块及 320 帧步长。视觉 TCN 使用训练集保存的均值和尺度归一化，RRWaveNet 对 rPPG 窗口做标准化。640/320 是原分支离线入口使用的设置，后端权重本身未保存训练前端的完整溯源。POS + AM 将 RGB 插值到 30 Hz 后计算 POS 脉搏信号，再从其振幅调制估计呼吸率。

采集至少 32 秒后在后台运行一次 CPU 推理，同一时间只运行一个窗口，上一窗口结束后最快每 5 秒尝试新窗口。实际更新速度由设备性能决定，页面显示数据延迟；本机一次 CPU 测试约 44–81 秒，不能保证 5 秒更新。

短暂失脸时只保留之前的人脸帧和读数，页面标明“暂时未检测到人脸”和结果距其采样窗口末尾的延迟。摄像头超过 0.5 秒没有新帧时页面标明画面未更新。默认单次失脸或无新帧不超过 8 秒且裁剪框仍有效时保留窗口；超过 8 秒、人脸移出固定裁剪框、受试者变更、关闭推理、重置或关闭摄像头会清除读数，并使后台旧结果失效。保留窗口不等于缺口内产生新测量：当下面的质量门限不满足时暂停新推理，仅显示有年龄标识的上次估计。神经路线的人脸裁剪画面或 POS + AM 的面部均值 RGB 在约 2 秒有效采样期间完全相同时也会清除对应读数，直到画面变化后重新采集。阈值定义在 `webapp/respiration.py` 的两个估计器中，当前不能从页面调整。

为避免频繁短中断填充出虚假信号，每个 32 秒窗口统计人脸检测中断、超过 0.15 秒的摄像头帧间隔，以及额外缺失大于动态门限的较短相机间隔；人脸缺失从丢失前最后一个有效帧开始计算，失脸期间实时累计，恢复后按整个间隔保守计算。没有新帧时也实时累计超过 0.15 秒的间隔；停帧与失脸重叠只计一次。累计中断超过 5 秒或出现规律性缺失时暂停推理，已有读数只作为带延迟的旧值保留，直到缺失离开窗口或恢复可用；仍在后台运行的旧窗口结果也会作废。规律性判定在缺失中寻找三段：每段扣除正常帧间隔后的额外缺失超过 `max(0.075 秒, 1.1 × 正常帧间隔)`，两段相邻开始时间间隔均为 1.5–10 秒，且间隔之差小于两间隔之和的 10%。相机源帧率检查使用约 2 秒和 6 秒历史：若最长帧间隔大于 0.15 秒且超过正常帧间隔 1.5 倍，暂时排除一次；较短的单次丢帧按正常帧间隔计时。剩余观察时间至少 1 秒且帧率低于 10 fps 时清空窗口。

神经路线用最近邻重复邻近有效帧填补短缺口，POS + AM 用时间插值。上述规则只能排除部分缺失模式，不能证明读数有效：合成测试中有时间抖动的多次短缺口仍可能产生伪呼吸频率。检测误判、缺口填补及以上阈值对真实受试者的影响尚未验证。

系统不会自动识别身份，更换人员时请更改受试者名或手动重置信号；若人员在短暂失脸后出现在相同位置，系统无法保证识别出人员变化。人脸不动和光照稳定有助于采样。

三条路线仅供研究，数值在 6–36 次/分范围内不代表准确，也不能用于医疗判断。原分支报告的开发集表现尚未证明优于常数基线。`GET /api/status` 的 `respiration`、`respiration_rppg`、`respiration_visual` 分别对应 POS + AM、RRWaveNet、视觉 TCN；`rhythmformer` 是独立的心率及 PRV/HRV 状态，详见 `RHYTHMFORMER_INTEGRATION.md`。

## 原分支离线神经网络

`respiration/`、`neural_methods/`、`configs/respiration/` 和 `scripts/` 保留原分支的训练、评估与离线推理代码。实时页面使用其中的 RhythmFormer、RRWaveNet 和短视觉 TCN。离线研究若需要 h5py、matplotlib 等额外依赖，可在首次启动后于仓库根目录安装：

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
