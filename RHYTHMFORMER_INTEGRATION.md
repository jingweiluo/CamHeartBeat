# RhythmFormer 心率与心率变异性

启动根目录 `start_windows.bat`，在界面开启摄像头并启用推理。“RhythmFormer 心率与心率变异性”卡片显示心率和一个心率变异性数值，采用 RMSSD，单位为毫秒。这里的 RMSSD 从视频 rPPG 估计脉搏间期变异性（PRV），只是 HRV 的替代估计，不是 ECG 测得的 NN 间期。后台仍计算 SDNN 并通过 API 提供，但不在页面单独显示。界面数值仅供研究，不能用于医疗判断；本实现尚未验证真实视频 HRV 的准确性。

用户提供的 `01_RhythmFormer(1).zip` 含模型、权重、离线参考 `infer.py` 和 `hrv.py`。其中的模型源码与本仓库 `neural_methods/model/` 的可执行代码一致，权重也与 `PreTrainedModels/UBFC_cross_RhythmFormer.pth` 字节相同：SHA256 为 `82221b2f574d94c94b2ddd9f80e725242b9e2ce1aa875a06c7afea964f94b656`。`Data_collection/webapp/hrv.py` 在离线参考基础上增加了短窗处理和心率引导滤波。RhythmFormer 的上游许可证见 `licenses/RhythmFormer.txt` 和 `respiration/THIRD_PARTY_NOTICES.txt`。

## 实时计算流程

1. `webapp/camera.py` 在内存中保留最近 64 个摄像头原始帧和采集时间戳；`webapp/server.py` 的测量线程按采集顺序逐帧使用最长边不超过 320 像素的 YuNet/Haar 检测，独立于预览和原有指标计算。录制回调仍直接接收采集帧，未开启录制时不保存视频。处理落后超过缓存容量或摄像头本身丢帧时仍会出现缺口。`webapp/rhythmformer.py` 固定首个检测框并按中心扩大 1.5 倍，裁为 128×128 RGB。按采集时间戳最近邻重采样至 30 Hz。漏检帧不进入模型。
2. **流式 rPPG**。每次取 160 帧（约 5.33 秒），将 `uint8 [160,128,128,3]` 按整窗像素及通道的均值和标准差归一化为 `float32 [1,160,3,128,128]`。冻结的 RhythmFormer 每个窗口只运行一次，输出 `[160]` 波形和最后一层投影前的 `[160,64]` 特征。波形逐段标准化后用 Hann 权重重叠相加，再除以累计权重。通常每增加 80 帧计算一次，首次达到 HRV 门限时可提前触发。上一轮完成后优先取最新窗口。若新到 149–160 帧，则前进 148 帧以保留少量重叠。若超过 160 帧，则跳到最新窗口，重新积累 HRV，不拼接缺口两端的波形。
3. **心率**。取最近最多 8 秒的融合波形，去趋势后做 0.75–2.5 Hz 带通和 Welch 频谱分析。主峰达到 95 BPM 时，检查半频附近是否存在足够强的基频峰。读数偏离已确认的心率超过 15 BPM 时，优先检查原心率附近的强峰。保留平滑前的 `raw_heart_rate`。显示值取最近 3 次接受结果的中位数后做限幅指数平滑（α=0.75），大幅变化须连续 2 次一致。POS 和 CHROM 仍各自独立平滑，可读取 `raw_bpm`。
4. **滚动 HRV**。与心率共用同一条 rPPG，累计至少 600 个连续样本（20 秒）后首次尝试估算。取得有效结果后，每增加约 5 秒的波形重新计算一次，窗口逐步扩展到最近 1800 个样本（60 秒）。SDNN 和 RMSSD 各取最近最多 3 次有效结果的中位数。旧版批量接口仍支持 160 帧窗口和 40 帧步长。
5. **信号质量**。`calculate_hrv` 将波形从 30 Hz 插值到 300 Hz 以适配 NeuroKit2 0.2.12 的 Elgendi 算法，插值不增加原始时间信息。清理后按跟踪心率做零相位带通以抑制谐波，再检测脉搏峰。首尾各去掉 1 秒，保留 300–2000 ms 间期。Kubios 标注异常时排除对应及其后一段间期，短窗导致数值或索引错误时改用中位数绝对偏差（MAD）筛查。RMSSD 只使用原本相邻且均有效的间期。在线要求至少 9 个有效间期、5 对有效相邻间期，拒绝比例不超过 35%。单独调用 `calculate_hrv` 的默认要求仍为 60 秒、20 个间期、10 对、拒绝比例不超过 20%。这些门限是工程规则。
6. **连续性**。相邻有效帧间隔超过 0.40 秒、有效帧率持续低于约 10 fps 或检测框在原裁剪区内的面积占比低于 80% 时，重新积累连续波形。短时失脸最多保留心率 5 秒。覆盖率在 50% 到 80% 之间时重新居中，保留已有读数并显示延迟。覆盖率低于 50%、画面冻结约 2 秒、切换受试者、重置或关闭推理时，清空会话并作废在途结果。系统不识别身份，换人时须手动切换受试者或重置。

在线的 RRWaveNet 和视觉 TCN 分别直接接收上述原始波形和视觉特征。两条路线仅运行各自的呼吸预测头，不再各自调度主干。POS + AM 独立使用 32 秒窗口。见 [呼吸率功能](./RESPIRATION_INTEGRATION.md)。

心率和 HRV 仍在 CPU 后台计算。在线 HRV 直接使用已融合的波形，省去采满 60 秒后额外执行的 42 次模型推理。20 秒是首次计算需要的最短信号长度，实际出值时间取决于推理速度、连续性和信号质量。

当前血压、视频血氧模型接收面部 RGB 时空图，不接收 rPPG；这两项仍按其原有已训练输入计算，详见 `Data_collection/VITALS_INTEGRATION.md`。

## 依赖和检查

Windows 完整与无硬件依赖列表都包含 `neurokit2==0.2.12`；启动器在依赖文件更新或导入失败时触发安装。首次安装需要网络。检查服务：

```powershell
Invoke-RestMethod http://127.0.0.1:5000/api/status | Select-Object -ExpandProperty rhythmformer
```

接口中的 `age_seconds` 包含排队和计算时间，表示心率窗口末帧距今的秒数。频谱分析和多次平滑还会影响心率变化的响应速度。超过 10 秒时，接口返回 `status=stale`，清空本次响应中的 `heart_rate` 与 `raw_heart_rate`，等待新读数。HRV 使用独立的时间戳。

返回的 `heart_rate`、`sdnn_ms`、`rmssd_ms` 没有有效结果时为 `null`。`hrv_status` 显示采集、处理或质量状态。`hrv_seconds` 为当前连续采集时长，`hrv_window_seconds` 和 `hrv_max_seconds` 分别为首次估算门限和最大窗长。`hrv_duration_s` 表示最近一次有效估算的实际窗长，`hrv_age_seconds` 表示窗口末尾距今的时间，`hrv_busy` 表示后台处理状态。新窗口采集中或质量不足时可保留旧值，应结合状态和读数延迟查看。`hrv_breaks` 按 `face_missing`、`frame_gap`、`face_moved` 统计窗口中断事件。

在已安装 pytest 的环境运行 `python -m pytest -q tests/test_rhythmformer_live.py tests/test_rhythmformer_hrv.py`，覆盖心率频谱、HRV 重叠融合、输入时序、过期结果作废及合成脉搏间期；模拟测试不能代替真人参考设备对照。
