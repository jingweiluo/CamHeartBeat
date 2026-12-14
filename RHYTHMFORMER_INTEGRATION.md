# RhythmFormer 心率与心率变异性

启动根目录 `start_windows.bat`，在界面开启摄像头并启用推理。“RhythmFormer 心率与心率变异性”卡片显示心率和一个心率变异性数值，采用 RMSSD，单位为毫秒。这里的 RMSSD 从视频 rPPG 估计脉搏间期变异性（PRV），只是 HRV 的替代估计，不是 ECG 测得的 NN 间期。后台仍计算 SDNN 并通过 API 提供，但不在页面单独显示。界面数值仅供研究，不能用于医疗判断；本实现尚未验证真实视频 HRV 的准确性。

用户提供的 `01_RhythmFormer(1).zip` 含模型、权重、离线参考 `infer.py` 和 `hrv.py`。其中的模型源码与本仓库 `neural_methods/model/` 的可执行代码一致，权重也与 `PreTrainedModels/UBFC_cross_RhythmFormer.pth` 字节相同：SHA256 为 `82221b2f574d94c94b2ddd9f80e725242b9e2ce1aa875a06c7afea964f94b656`。离线参考使用的 HRV 计算原样保存在 `Data_collection/webapp/hrv.py`；RhythmFormer 的上游许可证见 `licenses/RhythmFormer.txt` 和 `respiration/THIRD_PARTY_NOTICES.txt`。

## 实时计算流程

1. `webapp/camera.py` 在内存中保留最近 64 个摄像头原始帧和采集时间戳；`webapp/server.py` 的测量线程按采集顺序逐帧使用最长边不超过 320 像素的 YuNet/Haar 检测，独立于预览和原有指标计算。录制回调仍直接接收采集帧，未开启录制时不保存视频。处理落后超过缓存容量或摄像头本身丢帧时仍会出现缺口。`webapp/rhythmformer.py` 固定首个检测框并按中心扩大 1.5 倍，裁为 128×128 RGB。检测框超出固定裁剪区、受试者变更、推理重置或摄像头关闭时清空窗口；使用单调时钟采集时间戳重采样，检测器仍可能误检和漏检。
2. **流式心率与平滑**：心率与 HRV 共用流式 160 帧（约 5.33 秒，`uint8 [160,128,128,3]`）RhythmFormer 前向推理（YuNet 默认置信度门限由 0.85 调优至 0.68，减少暗光环境下无故失脸中断）。默认按 80 帧步长（约 2.67 秒，50% 重叠；慢速 CPU 自适应放宽至最多 140 帧步长）增量运行并将每段零均值单位方差的 rPPG 经 Hann 窗重叠融合到最长 60 秒的滚动波形中。心率在最近最长 16 秒连续波形上做平滑先验去趋势、0.75–2.5 Hz 带通、谐波与稳定先验保护的 Welch 功率谱主峰估计，再经中位数参考 + 异常值连续确认 + 限速 EMA 平滑输出（同时 POS/CHROM 也启用轻量防跳动平滑），抑制偶发高/低跳变同时跟踪真实心率变化；`raw_heart_rate` 保留原始单窗读数。
3. **20 秒冷启动与滚动扩窗 HRV**：因 rPPG 波形已在采集阶段流式增量计算完成，连续人脸累计达到 **20 秒**（600 样本）后即可在几十毫秒内首次计算并输出 RMSSD/SDNN，彻底消除旧版“采满 60 秒后再离线重跑 42 次前向约 232 秒”的等待；随后每约 5 秒随滚动窗口从 20 秒平滑扩展到 60 秒持续刷新，并对近期有效读数做 3 点中位数平滑。
4. `calculate_hrv` 使用 NeuroKit2 0.2.12 的 Elgendi PPG 清理和峰检测，并在提供跟踪心率时加入零相位抗二次谐波带通。波形从 30 Hz 插值到 300 Hz 是为了检测算法的时间参数，**不会增加原始视频的时间信息**。首尾各去掉 1 秒；Kubios 标记疑似异常心搏（异常时自动回退 MAD 过滤），保留 300–2000 ms 间期，拒绝间期不能跨越拼接。20 秒短窗按窗长自适应要求至少 9 个有效间期、5 对相邻间期，在线模式允许最高 35% 拒绝比例（60 秒默认调用保持 20/10/20%）；质量门限只是工程规则，不代表准确或有效性。
5. 摄像头帧间隔或连续失脸超过 0.40 秒、有效帧率持续低于约 10 fps（允许 2% 计时抖动）或新检测框在原裁剪区内覆盖率低于 80% 时，新的心率和 HRV 连续输入窗口须重新采集；短于 0.40 秒的偶发丢帧/眨眼漏检按最近邻重采样，不把未检测到人脸的图像送入模型。人脸在原裁剪区内覆盖率保持 ≥ 80% 时裁剪框保持静止不打断采集；覆盖率在 50%–80% 之间时重新居中裁剪并保留当前已显示心率与已完成 HRV 读数；覆盖率不足 50%、画面冻结约 2 秒、切换受试者、重置、停止摄像头或关闭推理会开启新会话并作废在途结果。心率可在单次不超过 5 秒的失脸期间保留已有值。系统不识别身份，换人必须手动切换受试者或重置信号。

实时呼吸率独立采集和推理。两条神经路线使用 160 帧测试窗口，POS + AM 使用 32 秒窗口。见 [呼吸率功能](./RESPIRATION_INTEGRATION.md)。

在线推理默认使用 CPU，除非显式指定 GPU（可通过 `run_platform.py --device gpu` / `--device auto`、`start_windows.bat -Device gpu` 或环境变量 `CAMHEARTBEAT_DEVICE=gpu` 启用 CUDA 加速）；CPU 模式下按核心数使用最多 6 个线程并行加速（避免锁死单线程）。因流式复用单次前向，20 秒冷启动后即可在约 1–3 秒内出首次 HRV 数值，无需等待数分钟。页面会显示采集进度（`hrv_seconds / hrv_window_seconds`）、当前窗长（`hrv_duration_s`）、处理、信号不足与结果延迟。

当前血压、视频血氧模型接收面部 RGB 时空图，不接收 rPPG；这两项仍按其原有已训练输入计算，详见 `Data_collection/VITALS_INTEGRATION.md`。

## 依赖和检查

Windows 完整与无硬件依赖列表都包含 `neurokit2==0.2.12`；启动器在依赖文件更新或导入失败时触发安装。首次安装需要网络。检查服务：

```powershell
Invoke-RestMethod http://127.0.0.1:5000/api/status | Select-Object -ExpandProperty rhythmformer
```

返回的 `heart_rate`、`sdnn_ms`、`rmssd_ms` 没有有效结果时为 `null`。`hrv_status` 为 `collecting`、`processing`、`ok`、`insufficient_data`、`unusable_signal`、`low_quality` 或 `error`；`hrv_seconds`、`hrv_age_seconds` 分别表示连续数据长度和上次输入窗口距今时间，`hrv_busy` 标明当前受试者的有效 HRV 任务是否在后台执行。`hrv_breaks` 按 `face_missing`、`frame_gap`、`face_moved` 统计服务运行期间导致 HRV 连续窗口失效的事件，用于排查反复积累；无设备或不同端口时应根据实际启动日志检查。

在已安装 pytest 的环境运行 `python -m pytest -q tests/test_rhythmformer_live.py tests/test_rhythmformer_hrv.py`，覆盖心率频谱、HRV 重叠融合、输入时序、过期结果作废及合成脉搏间期；模拟测试不能代替真人参考设备对照。
