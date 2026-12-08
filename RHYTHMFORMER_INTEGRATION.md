# RhythmFormer 心率与心率变异性

启动根目录 `start_windows.bat`，在界面开启摄像头并启用推理。“RhythmFormer 心率与心率变异性”卡片显示心率和一个心率变异性数值，采用 RMSSD，单位为毫秒。这里的 RMSSD 从视频 rPPG 估计脉搏间期变异性（PRV），只是 HRV 的替代估计，不是 ECG 测得的 NN 间期。后台仍计算 SDNN 并通过 API 提供，但不在页面单独显示。界面数值仅供研究，不能用于医疗判断；本实现尚未验证真实视频 HRV 的准确性。

用户提供的 `01_RhythmFormer(1).zip` 含模型、权重、离线参考 `infer.py` 和 `hrv.py`。其中的模型源码与本仓库 `neural_methods/model/` 的可执行代码一致，权重也与 `PreTrainedModels/UBFC_cross_RhythmFormer.pth` 字节相同：SHA256 为 `82221b2f574d94c94b2ddd9f80e725242b9e2ce1aa875a06c7afea964f94b656`。离线参考使用的 HRV 计算原样保存在 `Data_collection/webapp/hrv.py`；RhythmFormer 的上游许可证见 `licenses/RhythmFormer.txt` 和 `respiration/THIRD_PARTY_NOTICES.txt`。

## 实时计算流程

1. `webapp/camera.py` 在内存中保留最近 64 个摄像头原始帧和采集时间戳；`webapp/server.py` 的测量线程按采集顺序逐帧使用最长边不超过 320 像素的 YuNet/Haar 检测，独立于预览和原有指标计算。录制回调仍直接接收采集帧，未开启录制时不保存视频。处理落后超过缓存容量或摄像头本身丢帧时仍会出现缺口。`webapp/rhythmformer.py` 固定首个检测框并按中心扩大 1.5 倍，裁为 128×128 RGB。检测框超出固定裁剪区、受试者变更、推理重置或摄像头关闭时清空窗口；使用单调时钟采集时间戳重采样，检测器仍可能误检和漏检。
2. 心率使用最近 160 个 30 Hz 帧（约 5.33 秒，`uint8 [160,128,128,3]`）。按整个窗口的像素和通道计算一个均值和标准差，转换为 `float32 [1,160,3,128,128]`，输入冻结的 RhythmFormer，得到 `[160]` 原始 rPPG。每窗输出标准化后，使用平滑先验去趋势、0.75–2.5 Hz 带通和 Welch 功率谱主峰，得到 BPM，与提供的参考入口一致。后台最多每 5 秒启动一个新窗口，计算耗时可能更长；读数的 `age_seconds` 从输入窗口末尾算起。
3. HRV 单独累积至少 60 秒连续人脸数据，最近邻重采样为 30 Hz、`uint8 [1800,128,128,3]`。所有像素共享一个窗口均值和标准差；将整个窗口分成 160 帧、步长 40 帧的重叠输入，共 42 次 RhythmFormer 前向。用 Hann 权重融合各窗原始 rPPG，得到连续 `[1800]` 波形，不能把逐窗标准化的输出直接拼接。
4. `calculate_hrv` 使用 NeuroKit2 0.2.12 的 Elgendi PPG 清理和峰检测。波形从 30 Hz 插值到 300 Hz 是为了检测算法的时间参数，**不会增加原始视频的时间信息**。首尾各去掉 1 秒；Kubios 标记疑似异常心搏，保留 300–2000 ms 间期，拒绝间期不能跨越拼接。至少 20 个有效间期、10 对相邻间期且拒绝比例不高于 20% 时输出 SDNN 和 RMSSD；质量门限只是工程规则，不代表准确或有效性。
5. 摄像头帧间隔超过 0.15 秒、连续失脸超过该间隔、有效帧率持续低于约 10 fps（允许 2% 计时抖动）或固定框变化时，新的心率和 HRV 连续输入窗口须重新采集；短于 0.15 秒的单帧缺口按最近邻重采样，不把未检测到人脸的图像送入模型。人脸裁剪画面完全冻结约 2 秒也会清除心率和 HRV 会话。心率可在单次不超过 5 秒的失脸期间保留已有值，页面标记数据延迟；恢复后等待约 5.33 秒连续有效人脸才提交新的心率计算，避免跨较长缺口拼接。一个 HRV 窗口已经完整采集后，后续失脸或临时无新帧不会取消该窗口的后台计算；检测框轻微越出原裁剪区时，若新检测框至少 80% 的面积仍与原裁剪区重叠，重新采集新窗口，但保留已完成采集的后台任务和旧读数；所得旧窗口结果明确标注延迟。画面仍有人脸时上述重叠比例不足 80%、画面冻结、切换受试者、重置、停止摄像头或关闭推理会作废在途结果。系统不识别身份，失脸后返回或换人时无法自动确认身份，换人必须手动切换受试者或重置信号。

实时呼吸率独立采集和推理。两条神经路线使用 160 帧测试窗口，POS + AM 使用 32 秒窗口。见 [呼吸率功能](./RESPIRATION_INTEGRATION.md)。

心率和 HRV 均在 CPU 后台执行，心率每次处理 160 帧，HRV 必须处理 42 次 160 帧前向；这台电脑用真实权重和合成输入完成一次 HRV 管线约需 232 秒，不含最初的 60 秒采集时间。不同电脑和同时运行的其他任务会影响耗时。即使视频数据已达到 60 秒，仍须等待模型计算；采集期间移动或失脸可能使连续窗口重来，完整窗口提交后可以离开镜头，但不要关闭摄像头、重置信号或切换受试者。页面会显示采集、处理、信号不足与结果延迟，不能保证固定刷新周期。

当前血压、视频血氧模型接收面部 RGB 时空图，不接收 rPPG；这两项仍按其原有已训练输入计算，详见 `Data_collection/VITALS_INTEGRATION.md`。

## 依赖和检查

Windows 完整与无硬件依赖列表都包含 `neurokit2==0.2.12`；启动器在依赖文件更新或导入失败时触发安装。首次安装需要网络。检查服务：

```powershell
Invoke-RestMethod http://127.0.0.1:5000/api/status | Select-Object -ExpandProperty rhythmformer
```

返回的 `heart_rate`、`sdnn_ms`、`rmssd_ms` 没有有效结果时为 `null`。`hrv_status` 为 `collecting`、`processing`、`ok`、`insufficient_data`、`unusable_signal`、`low_quality` 或 `error`；`hrv_seconds`、`hrv_age_seconds` 分别表示连续数据长度和上次输入窗口距今时间，`hrv_busy` 标明当前受试者的有效 HRV 任务是否在后台执行。`hrv_breaks` 按 `face_missing`、`frame_gap`、`face_moved` 统计服务运行期间导致 HRV 连续窗口失效的事件，用于排查反复积累；无设备或不同端口时应根据实际启动日志检查。

在已安装 pytest 的环境运行 `python -m pytest -q tests/test_rhythmformer_live.py tests/test_rhythmformer_hrv.py`，覆盖心率频谱、HRV 重叠融合、输入时序、过期结果作废及合成脉搏间期；模拟测试不能代替真人参考设备对照。
