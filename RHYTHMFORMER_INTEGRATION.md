# RhythmFormer 心率与心率变异性

启动根目录 `start_windows.bat`，在界面开启摄像头并启用推理。“RhythmFormer 心率与心率变异性”卡片显示心率和一个心率变异性数值，采用 RMSSD，单位为毫秒。这里的 RMSSD 从视频 rPPG 估计脉搏间期变异性（PRV），只是 HRV 的替代估计，不是 ECG 测得的 NN 间期。后台仍计算 SDNN 并通过 API 提供，但不在页面单独显示。界面数值仅供研究，不能用于医疗判断；本实现尚未验证真实视频 HRV 的准确性。

用户提供的 `01_RhythmFormer(1).zip` 含模型、权重、离线参考 `infer.py` 和 `hrv.py`。其中的模型源码与本仓库 `neural_methods/model/` 的可执行代码一致，权重也与 `PreTrainedModels/UBFC_cross_RhythmFormer.pth` 字节相同：SHA256 为 `82221b2f574d94c94b2ddd9f80e725242b9e2ce1aa875a06c7afea964f94b656`。`Data_collection/webapp/hrv.py` 在离线参考基础上增加了短窗处理和心率引导滤波。RhythmFormer 的上游许可证见 `licenses/RhythmFormer.txt` 和 `respiration/THIRD_PARTY_NOTICES.txt`。

## 实时计算流程

1. **人脸输入**。实时平台调用 `Data_collection/stable_face.py` 和 `Data_collection/retinaface_torch.py`。PyTorch 在 CPU 直接读取 9 月 30 日的 H5 权重。启动时先预加载人脸检测器，再加载心率和呼吸模型。首次检测和重新定位均验证连续 30 帧。锁定后各路线共用同一原图框。心率输入按 INTER_AREA 缩至 128×128 RGB，采集时间最近邻对齐至 30 Hz。
2. **流式 rPPG**。每次取 160 帧（约 5.33 秒），将 `uint8 [160,128,128,3]` 按整窗像素及通道的均值和标准差归一化为 `float32 [1,160,3,128,128]`。冻结的 RhythmFormer 每个窗口只运行一次，输出 `[160]` 波形和最后一层投影前的 `[160,64]` 特征。波形逐段标准化后用 Hann 权重重叠相加，再除以累计权重。通常每增加 80 帧计算一次，首次达到 HRV 门限时可提前触发。上一轮完成后优先取最新窗口。若新到 149–160 帧，则前进 148 帧以保留少量重叠。若超过 160 帧，则跳到最新窗口，重新积累 HRV，不拼接缺口两端的波形。
3. **心率**。取最近最多 8 秒的融合波形，去趋势后做 0.75–2.5 Hz 带通和 Welch 频谱分析。主峰达到 95 BPM 时，检查半频附近是否存在足够强的基频峰。读数偏离已确认的心率超过 15 BPM 时，优先检查原心率附近的强峰。保留平滑前的 `raw_heart_rate`。显示值取最近 3 次接受结果的中位数后做限幅指数平滑（α=0.75），大幅变化须连续 2 次一致。POS 和 CHROM 仍各自独立平滑，可读取 `raw_bpm`。
4. **滚动 HRV**。与心率共用同一条 rPPG，累计至少 600 个连续样本（20 秒）后首次尝试估算。取得有效结果后，每增加约 5 秒的波形重新计算一次，窗口逐步扩展到最近 1800 个样本（60 秒）。SDNN 和 RMSSD 各取最近最多 3 次有效结果的中位数。旧版批量接口仍支持 160 帧窗口和 40 帧步长。
5. **信号质量**。`calculate_hrv` 将波形从 30 Hz 插值到 300 Hz 以适配 NeuroKit2 0.2.12 的 Elgendi 算法，插值不增加原始时间信息。清理后按跟踪心率做零相位带通以抑制谐波，再检测脉搏峰。首尾各去掉 1 秒，保留 300–2000 ms 间期。Kubios 标注异常时排除对应及其后一段间期，短窗导致数值或索引错误时改用中位数绝对偏差（MAD）筛查。RMSSD 只使用原本相邻且均有效的间期。在线要求至少 9 个有效间期、5 对有效相邻间期，拒绝比例不超过 35%。单独调用 `calculate_hrv` 的默认要求仍为 60 秒、20 个间期、10 对、拒绝比例不超过 20%。这些门限是工程规则。
6. **连续性**。帧间隔超过 0.40 秒或有效帧率持续低于约 10 fps 时会重新积累。锁定后每 30 秒复查一次。处于容差内保持原框及信号窗口，确认偏移后重新积累各路输入，避免跨位置融合。复查间隔内离开或换人无法即时识别。切换受试者、重置信号、开关推理或重开摄像头会重新选框。

在线的 RRWaveNet 和视觉 TCN 分别直接接收上述原始波形和视觉特征。两条路线仅运行各自的呼吸预测头，不再各自调度主干。POS + AM 独立使用 32 秒窗口。见 [呼吸率功能](./RESPIRATION_INTEGRATION.md)。

心率和 HRV 仍在 CPU 后台计算。在线 HRV 直接使用已融合的波形，省去采满 60 秒后额外执行的 42 次模型推理。20 秒是首次计算需要的最短信号长度，实际出值时间取决于推理速度、连续性和信号质量。

当前血压、视频血氧模型接收面部 RGB 时空图，不接收 rPPG；这两项仍按其原有已训练输入计算，详见 `Data_collection/VITALS_INTEGRATION.md`。

## 人脸检测时序

- 保留 `Data_collection/models/.deepface/weights/retinaface.h5`。检验原文件 SHA-256 后读取卷积和归一化参数，支路沿用 ResNet-50 与 SSH。对长边 ≤ 800 的原图以 320 为长边上限，更大的图以 480 为上限，只缩小检测图。模型接收 BGR float32 [1,3,H,W]，顺序与旧实验 RGB 经检测库内部通道翻转后的实际输入一致。步幅 32/16/8 的分类和回归头分别输出 4、8 通道。置信度阈值 0.90，NMS 阈值 0.40。
- 框映射回未镜像原图。多脸优先选中心距归一化左下角最近者，平局按面积、置信度降序。框中心不变，宽高乘 1.5，裁至边界。面积超过原图 60% 的框舍弃。实际推理只裁一次原图。前端镜像仅用于预览。
- 首帧 RetinaFace 获取候选，用 320×240 灰度图将候选区域缩至 60×60。以中心 40×40 模板对连续源帧做归一化相关匹配。相关度至少 0.65，横纵漂移各不超过 2 像素，中心平均亮度变化不超过 18 级，否则重新开始。连续 30 帧通过后在末帧再次用 RetinaFace 检查。前后框的各轴中心位移不能超过对应宽高的 15%，宽高变化不能超过 20%。取 IoU ≥ 0.30 的一致框坐标中位数。30 FPS 的 30 帧约占 1 秒，另计模型加载及推理。异步线程一次最多检测一帧。
- 锁定后按单调时钟每 30 秒复查。位置稳定直接复用原框。超出容差则重新进行 30 帧确认。连续两次未检出有效脸才清掉旧框，找不到人脸时每 0.5 秒重试。此逻辑只按位置选人，不能确认身份。手动重置可立即重新定位。
- 历史离线研究入口 `video_box` 仍按源帧序号 0、30、…、270 执行 9 月 30 日的 TensorFlow 基线。新版独立车机包则使用 PyTorch 30 帧确认、按视频时间每 30 秒复查，分段回放。

## 依赖和检查

Git 仓库不包含 118,667,368 字节的 `retinaface.h5`。首次加载时若缺少此文件，`stable_face._check_weights()` 用 `torch.hub.download_url_to_file` 获取 [原始权重](https://github.com/serengil/deepface_models/releases/download/v1.0/retinaface.h5)，校验完整 SHA-256 `ecb2393a89da3dd3d6796ad86660e298f62a0c8ae7578d92eb6af14e0bb93adf` 后写入上述路径。已有文件会直接校验，内容不符时停止加载。离线部署可提前复制车机包中同名文件。安装依赖后，在仓库根目录运行 `python -c "from Data_collection.stable_face import StableFaceDetector; StableFaceDetector.warmup().result()"` 可用空白帧检查检测模型加载，无需摄像头。

Windows 完整与无硬件依赖列表都包含 `neurokit2==0.2.12`；Windows 启动器在主依赖文件更新或必需模块缺失时触发安装，完整导入检查在安装阶段进行。首次安装需要网络。检查服务：

```powershell
Invoke-RestMethod http://127.0.0.1:5000/api/status | Select-Object -ExpandProperty rhythmformer
```

接口中的 `age_seconds` 包含排队和计算时间，表示心率窗口末帧距今的秒数。频谱分析和多次平滑还会影响心率变化的响应速度。超过 10 秒时，接口返回 `status=stale`，清空本次响应中的 `heart_rate` 与 `raw_heart_rate`，等待新读数。HRV 使用独立的时间戳。

返回的 `heart_rate`、`sdnn_ms`、`rmssd_ms` 没有有效结果时为 `null`。`hrv_status` 显示采集、处理或质量状态。`hrv_seconds` 为当前连续采集时长，`hrv_window_seconds` 和 `hrv_max_seconds` 分别为首次估算门限和最大窗长。`hrv_duration_s` 表示最近一次有效估算的实际窗长，`hrv_age_seconds` 表示窗口末尾距今的时间，`hrv_busy` 表示后台处理状态。新窗口采集中或质量不足时可保留旧值，应结合状态和读数延迟查看。`hrv_breaks` 按 `face_missing`、`frame_gap`、`face_moved` 统计窗口中断事件。

在已安装 pytest 的环境运行 `python -m pytest -q tests/test_stable_face.py tests/test_rhythmformer_live.py tests/test_rhythmformer_hrv.py`，覆盖心率频谱、HRV 重叠融合、输入时序、过期结果作废及合成脉搏间期；模拟测试不能代替真人参考设备对照。
