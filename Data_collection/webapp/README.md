# CamHeartBeat Web 平台

在现有 rPPG demo（`base_rppg.py` / 深度模型）之上加的一个浏览器小平台，一站式完成：

1. **调用摄像头** —— 选设备、设分辨率/帧率、实时预览（带人脸框 + ROI 叠加）
2. **采集数据** —— 一键录制，保存为 **rPPG-Toolbox 兼容格式**（UBFC-rPPG 风格）
3. **在线推理** —— 实时把帧喂给 rPPG 算法（POS/CHROM），同屏出 BPM、波形、频谱

平台从 `Data_collection/stable_face.py` 获取稳定框。复用 `base_rppg` 的皮肤区域采样和 POS、CHROM 心率估计。两个平台共用仓库内的检测模块及权重目录，运行时请保留完整的 `Data_collection` 目录。

## 快速开始

```bash
# 在 run_platform.py 所在目录安装依赖，推荐 Python 3.10
pip install -r webapp/requirements-webapp.txt

# 启动
python run_platform.py                 # http://127.0.0.1:5000
python run_platform.py --port 8000
python run_platform.py --host 0.0.0.0  # 局域网内其他机器可访问
```

浏览器打开后，**扫描 → 开启摄像头** → 等待 PyTorch RetinaFace 与连续 30 帧稳定性确认 → 看到人脸框和 ROI → 保持静止、光照稳定 10-15 秒
→ POS/CHROM BPM 出数 → 填受试者信息 **开始/停止录制**。

## 实时输入与复现

运行 `python run_platform.py` 默认为本机 `127.0.0.1:5000`。用 `--host` 指定监听地址，`--port` 指定端口，`--debug` 默认关闭，显式指定才开启调试。可在本机启动后检查 `/api/status`，再开启摄像头，确认出现人脸框并保持 30 秒。小幅移动应保留原框，明显移位在下次复查时重新确认。重置信号会马上重选。无需先录制。

首次加载时，如本地缺少权重，平台会下载 [RetinaFace 原始权重](https://github.com/serengil/deepface_models/releases/download/v1.0/retinaface.h5) 并校验 SHA-256。离线部署时，将车机包里的 `models/.deepface/weights/retinaface.h5` 复制到仓库根目录下的 `Data_collection/models/.deepface/weights/retinaface.h5`。校验失败会报错，需替换错误文件或移走后重启以重新下载。已有正确权重时无需联网。

本平台运行推理，无训练、标签划分及训练缓存。数据来自摄像头和可选的同步传感器。PyTorch 输入为 BGR float32 [1,3,H,W]，检测图长边最多 320（原图长边超过 800 时为 480）。框映射回原图后再裁剪，额头与双颊的三通道均值用于 POS 和 CHROM。模型、窗口、预处理、输出说明见 [心率与检测](../../RHYTHMFORMER_INTEGRATION.md)、[呼吸](../../RESPIRATION_INTEGRATION.md) 和 [血压与血氧](../../Data_collection/VITALS_INTEGRATION.md)。五项完整在线推理用 `Data_collection`，`Data_collection_dfcamera` 是另一条摄像头采集入口。若一直无框，先检查光照、遮挡和人脸占画面比例，再检查是否保留了隐藏权重目录。

## 目录

```
webapp/
  server.py       Flask 服务：单引擎线程统一驱动 采集/推理/录制/预览
  camera.py       摄像头采集线程（单 VideoCapture，共享最新帧）
  pipeline.py     在线 rPPG 推理，复用 base_rppg（可插拔，便于接深度模型）
  recorder.py     会话录制，输出 rPPG-Toolbox 兼容格式
  templates/index.html   前端页面
  static/app.js / style.css
run_platform.py   入口
data/recordings/  默认采集数据输出目录
```

## 采集数据格式（UBFC-rPPG 风格）

```
data/recordings/<subject_id>/<environment_id>/
  frames/000000.png ...   可选：无损 PNG 帧（rPPG 首选，避免压缩伤及弱信号）
  vid.avi                 可选：未压缩 8-bit RGB AVI（rawvideo/DIB，30fps）
  timestamps.csv          idx, camera_frame_id, wall_time, mono_time, rel_time, dt, source_frame_gap
  ground_truth.txt        UBFC 三行：BVP / HR / 时间戳（科学计数法 %.7e，空格分隔）
  bvp_estimate.csv        在线 POS 估计的 BVP/HR（质控）
  ppg_raw.csv             CMS50E 原始 PPG 样本，使用设备数据到达时间戳
  ppg_30hz.csv            CMS50E PPG 按自身时间戳重采样到 30Hz，含 valid 标记
  oximeter.csv            CMS50E 逐视频帧快照，仅用于兼容旧流程/快速查看
  metadata.json           采集参数、受试者、环境、保存模态、真值来源、写盘错误
  README.txt              本会话格式说明
```

首次录制某个受试者的某个环境时目录名直接使用 `受试者/环境/`，例如
`subject1/白天正常/`；如果同一受试者同一环境已存在，为避免覆盖旧数据，会自动给环境目录追加时间戳后缀。

前端可分别勾选 `AVI视频` 与 `无损PNG帧`。两者都取消时，仍会保存 `timestamps.csv`、
`ground_truth.txt`、`metadata.json` 以及已连接生理设备的 PPG/心率文件，用于不需要摄像头视频的实验。

### 关于真值（重要）

连接 CMS50E 时，`ground_truth.txt` 优先使用 `ppg_raw.csv` 按 PPG 自身时间戳重采样得到的
30Hz BVP，`metadata.json` 的 `ground_truth_source` 会标为 `cms50e_contact_ppg_30hz`
或组合来源。第2行 HR 优先由该 PPG 波形滑窗频谱估计；`oximeter.csv` 是视频帧对齐快照，
不作为主 PPG 真值。

未连接接触式设备时，`ground_truth.txt` 才会回退为 **rPPG(POS) 自身估计的占位真值**，
`ground_truth_source` 标为 `rppg_estimate_placeholder`。录制时若尚未建立稳定框，
rgb 序列为空，`ground_truth_source` 记为 `none`。

## REST 接口

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET  | `/` | 前端页面 |
| GET  | `/video_feed` | MJPEG 实时预览流 |
| GET  | `/api/cameras` | 扫描可用摄像头索引 |
| POST | `/api/camera/start` | `{index,width,height,fps}` 开摄像头 |
| POST | `/api/camera/stop` | 关摄像头（若在录制会自动收尾） |
| POST | `/api/infer` | `{enabled,method}` 开关推理 / 切 POS·CHROM |
| POST | `/api/reset` | 清空信号缓存 |
| POST | `/api/record/start` | `{subject,notes,environment,save_video,save_frames}` 开始录制 |
| POST | `/api/record/stop` | 停止并落盘，返回 metadata |
| GET  | `/api/status` | 当前 BPM / fps / 录制状态（前端轮询） |
| GET  | `/api/waveform?method=pos` | 最近波形 + 频谱 |
| GET  | `/api/oximeters` | 扫描 CMS50E 血氧仪 |
| POST | `/api/oximeter/start` | 连接 CMS50E |
| POST | `/api/oximeter/stop` | 断开 CMS50E |
| GET  | `/api/oximeter/waveform` | 最近 CMS50E PPG 波形 |
| GET  | `/api/ble/scan` | 扫描 BLE 心率设备 |
| POST | `/api/ble/start` | 连接 Polar OH1/标准 BLE 心率带 |
| POST | `/api/ble/stop` | 断开 BLE 心率带 |
| GET  | `/api/recordings` | 已采集会话列表 |

## 设计要点

- **单摄像头线程**：一个 `VideoCapture` 独占物理设备，后台线程持续抓帧，避免重复打开争用。
- **录制直连采集**：开始录制后，摄像头线程把每个源帧直接投递给录制器；推理 / 预览循环变慢时，
  只会影响实时显示和在线 rPPG，不再直接拖慢视频保存帧率。
- **只处理新帧**：引擎循环快于采集帧率，用 mono 时间戳判重，避免同一帧被重复喂入
  （否则 rPPG 样本方差为零）。
- **录制不阻塞采集**：录制走独立线程 + 队列，队列满则丢帧保采集 FPS（`dropped` 计数可见）。
- **Windows 路径兼容**：写帧用 `cv2.imencode`+`numpy.tofile`（`cv2.imwrite` 无法处理非 ASCII 路径），
  视频先写 ASCII 临时文件再移回。
- **检测器**使用共用的 RetinaFace 稳定框。多脸时在原始画面中优先选左下方驾驶位，预览镜像不参与计算。锁定后每 30 秒复查，小幅移动保持原框。明显移位时重新验证 30 帧并重选框，换人时请重置。详见仓库根目录 `RHYTHMFORMER_INTEGRATION.md`。

## 接入深度模型（后续）

`pipeline.py` 的 `RppgProcessor` 目前用 POS/CHROM（纯 CPU、无需训练）。
接 DeepPhys / FacePhys 时，可在其中新增一个估计器：把窗口内的人脸 crop 喂给
`deep_rppg_deepphys.py` / `facephys_torch.py` 的模型，输出 BVP/HR 后走同样的展示/录制链路。
接口已按"可插拔估计器"预留。

## 注意

研究与演示用途，非医疗设备。心率结果受光照、运动、肤色、摄像头质量与自动曝光影响。
