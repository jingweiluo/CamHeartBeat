# 车机摄像头与多模态数据同步改进方案

## 一、当前问题诊断

### 1.1 当前架构概览

平台 (`v0.1.5`) 的数据采集链路如下：

```
┌──────────────┐     ┌──────────────┐     ┌──────────────┐
│  车机摄像头   │────▶│  dtTest.exe  │────▶│  窗口抓帧     │
│  (度信SDK)   │     │  (预览+录制) │     │  (car_window) │
└──────────────┘     └──────────────┘     └──────┬───────┘
                                                 │
                                   wall_time/mono_time
                                                 │
                         ┌────────────────────────▼────────────────┐
                         │           Engine 引擎线程               │
                         │  (rPPG推理 + 预览编码 + 录制调度)      │
                         └──────────────┬──────────────┬──────────┘
                                        │              │
                           ┌────────────▼────┐  ┌──────▼──────────┐
                           │  CMS50E 血氧仪   │  │  Polar OH1      │
                           │  (USB HID)      │  │  (BLE心率带)    │
                           │  独立mono_time   │  │  独立mono_time   │
                           └─────────────────┘  └────────────────┘
```

### 1.2 根本原因分析

| 问题 | 详细描述 | 影响 |
|------|---------|------|
| **屏幕级抓帧非传感器级** | `car_window` 使用 `PrintWindow`/`BitBlt` 抓取 `dtTest.exe` 预览窗口，时间戳是**屏幕抓取时刻**，不是摄像头传感器曝光时刻 | 帧时间戳与生理数据存在不可控延迟偏差 |
| **dtTest 录制与窗口抓帧分离** | dtTest.exe 独立录制 MP4，帧率/时间轴与窗口抓帧不同步；`dt_recorder.py` 仅通过文件名 `YYYYMMDD-HHMMSS.mp4` 解析秒级起点 | 视频与窗口帧之间无逐帧对应关系 |
| **无硬件时间基准** | 摄像头、CMS50E、OH1 各自使用独立的 `time.perf_counter()` 单调时钟，无 PTP/IEEE 1588 或硬件触发对齐 | 设备间时钟漂移导致长序列同步误差累积 |
| **32位 SDK 无法调用** | `dtccm2.dll` 是 32 位 x86，框架运行在 64 位 Python 上，无法直接加载 | 无法获取传感器原始时间戳 |
| **触发同步缺失** | 录制开始时无统一的硬件/软件触发信号，各设备各自开始采集 | 无法精确确定各模态数据的相对起始偏移 |

### 1.3 当前 `metadata.json` 中的同步证据

以 `hzt/s3` 会话为例：
- `camera.measured_fps: 32.11`（窗口抓帧实测 FPS，非标称 30fps）
- `ppg.raw_sample_fps: 59.364`（CMS50E 原始 PPG 采样率）
- `timing.mean_frame_dt_seconds: 0.033868`（帧间隔有抖动）
- `ground_truth_note` 明确说明：*"PPG 真值优先使用 ppg_raw.csv 按 PPG 自身时间戳重采样到 30Hz，不再由视频帧率触发；与视频对齐时请按 timestamps.csv 时间戳插值"*

这说明当前方案本质上是**事后插值对齐**，而非**实时同步采集**。

---

## 二、改进方案（按实施难度和效果排序）

### 方案 A：屏幕同步标记法（最低成本，即刻可用）

**原理**：在录制开始时，同时触发屏幕闪烁/音频提示，各设备记录该标记时刻，建立时间偏移校准。

**实施步骤**：

1. **前端增加"同步标记"按钮**：
   ```python
   # server.py 中新增 API
   @app.route("/api/sync/marker", methods=["POST"])
   def api_sync_marker():
       """发送同步标记：屏幕闪烁 + 音频提示"""
       wall = time.time()
       mono = time.perf_counter()
       # 1. 在预览图上画全屏闪烁框
       # 2. 播放提示音（python 的 winsound 或 pygame）
       # 3. 记录标记时间
       marker = {"wall_time": wall, "mono_time": mono}
       # 同时通知录制器记录此标记
       if engine.recorder:
           engine.recorder.add_sync_marker(marker)
       return jsonify({"ok": True, "marker": marker})
   ```

2. **录制器记录标记**：
   ```python
   # recorder.py 新增
   def add_sync_marker(self, marker):
       """记录同步标记时刻"""
       self._sync_markers.append(marker)
   
   def _write_metadata(self, ...):
       # 在 metadata.json 中增加 sync_markers
       meta["sync_markers"] = self._sync_markers
   ```

3. **后期处理对齐**：
   ```python
   # 对齐算法：找到 dtTest MP4 中与标记时刻最接近的帧
   # CMS50E PPG 中与标记时刻最接近的采样点
   # 计算各模态间的时钟偏移量
   ```

**优点**：成本低、无需硬件改造、同步精度可达 ±50ms
**缺点**：需要人工触发、仍有软件延迟

---

### 方案 B：dtTest 录制视频作为主视频源（推荐）

**原理**：放弃窗口抓帧作为视频源，直接使用 dtTest.exe 录制的 MP4 作为主视频，将窗口抓帧仅用作实时预览。将 dtTest MP4 的帧时间戳与生理数据对齐。

**当前已有部分实现**（`dt_recorder.py`），需要加强：

1. **精确提取 dtTest MP4 的帧时间戳**：
   ```python
   # dt_recorder.py 增强
   def extract_frame_timestamps(mp4_path):
       """使用 ffmpeg 提取每一帧的真实时间戳"""
       import subprocess
       cmd = ["ffprobe", "-v", "quiet", "-select_streams", "v:0",
              "-show_entries", "frame=pkt_pts_time,pkt_duration_time",
              "-of", "csv", mp4_path]
       # 返回每帧的 PTS 时间戳
   ```

2. **建立 dtTest 视频帧与 CMS50E PPG 的映射关系**：
   ```python
   # 在 metadata.json 中记录：
   # dt_video.start_wall (文件名解析) → 与 CMS50E PPG 的偏移
   # 使用 ppg_30hz.csv 的第一个有效样本时间点作为锚点
   ```

3. **录制模式改为 `dt_test_only`**：
   - 前端选择"仅 dtTest 录制"
   - 不启动窗口抓帧
   - dtTest 录制 MP4 → 转码为 vid.avi
   - CMS50E/OH1 独立采集
   - 后期通过 `start_wall` + `ppg_raw.csv` 时间轴做精确对齐

4. **关键改进：记录 dtTest 触发时刻与 CMS50E 第一个样本的偏移**：
   ```python
   # server.py 中 start_record 改进
   def start_record(self, ...):
       # 1. 先记录触发时刻
       trigger_mono = time.perf_counter()
       trigger_wall = time.time()
       
       # 2. 触发 dtTest 录制
       dt_rec.start()
       
       # 3. 同时开始 CMS50E 采集（如果已连接）
       # 4. 记录 trigger_mono 到 CMS50E 第一个样本的时间差
       #    这就是 dtTest 视频与 PPG 的初始偏移
   ```

**优点**：视频质量大幅提升（H.264/H.265 而非窗口抓取的 JPEG 质量），帧率精确（dtTest base.ini 可调），精度 ±1s + 可后期插值优化
**缺点**：仍有秒级对齐误差，需要后期处理

---

### 方案 C：音频/光同步触发 + 后期精确对齐（推荐，生产级）

**原理**：在录制开始时同时发出音频"咔嗒"声和屏幕闪烁，各设备的麦克风/传感器记录该事件，通过交叉相关算法精确计算各模态间的时间偏移。

**实施步骤**：

1. **硬件准备**（低成本）：
   - 一个蓝牙音箱或耳机播放同步提示音
   - 屏幕显示全屏白色闪烁（持续 100ms）
   - 可选：一个 Arduino/ESP32 生成同步脉冲信号

2. **软件实现**：
   ```python
   # 新增 sync_trigger.py
   class SyncTrigger:
       """同步触发器：在录制开始时产生可见+可听+可选的硬件脉冲"""
       
       def __init__(self):
           self.triggers = []
       
       def fire(self):
           """触发同步脉冲"""
           ts = {"mono": time.perf_counter(), "wall": time.time()}
           
           # 1. 屏幕闪烁（在预览图上叠加白色帧）
           self._flash_screen()
           
           # 2. 播放提示音
           self._play_beep()
           
           # 3. 记录触发时刻（所有设备都应记录）
           self.triggers.append(ts)
           
           return ts
       
       def _flash_screen(self):
           """全屏白色闪烁 100ms"""
           # 在 engine._encode_preview 中叠加白色帧
           pass
       
       def _play_beep(self):
           """播放 1kHz 提示音 100ms"""
           import winsound
           winsound.Beep(1000, 100)
   ```

3. **后期对齐算法**：
   ```python
   def align_modalities(camera_video, ppg_data, ble_data, sync_marker):
       """
       使用交叉相关对齐多模态数据
       
       1. 从 CMS50E PPG 波形中提取同步脉冲的响应特征
       2. 从摄像头视频中提取屏幕闪烁的帧
       3. 计算各模态相对于同步标记的时间偏移
       4. 应用偏移，使所有模态对齐到同一时间轴
       """
       pass
   ```

**同步精度**：音频方案可达 ±5ms，光学方案可达 ±1帧（≈33ms），硬件脉冲可达 ±1ms

---

### 方案 D：双路采集 + 硬件时间戳（最优方案，需硬件改造）

**原理**：绕过 dtTest.exe，直接从车机摄像头获取原始视频流，并使用硬件时间戳。

**子方案 D1：获取 64 位度信 SDK**
- 联系度信厂商获取 64 位 `dtccm2.dll` 和头文件
- 实现 `DothinkeyCamera` 的完整 SDK 调用
- SDK 通常提供 `GetTimeStamp()` 函数返回硬件曝光时间
- **这是最理想的方案**，但依赖厂商配合

**子方案 D2：使用 UVC 采集卡**
- 购买一个 USB 视频采集卡（如 Elgato Cam Link 4K，≈300元）
- 将车机摄像头的视频输出通过采集卡接入电脑
- 采集卡呈现为标准 UVC 设备，OpenCV 可直接访问
- 获取 `CAP_PROP_POS_MSEC` 等硬件时间戳
- **优点**：即插即用，无需厂商配合
- **缺点**：需要额外硬件，可能引入编码延迟

**子方案 D3：树莓派/Jetson 作为前置采集节点**
- 在车机旁部署树莓派/Jetson Nano
- 通过 GPIO 生成同步脉冲信号
- 树莓派直接访问车机摄像头（可能是标准设备）
- 通过网线/WiFi 将视频流 + 同步信号 + 生理数据发送到主控
- **优点**：灵活性最高，可实现真正硬件同步
- **缺点**：需要额外硬件和开发工作

---

### 方案 E：软件时钟校正（补充方案）

**原理**：无论采用哪种方案，都需要在软件层面做时钟校正。

**实施**：

1. **统一时钟源**：
   ```python
   # 所有设备使用同一个 Clock 类
   class UnifiedClock:
       """提供统一的单调时钟基准"""
       _epoch = None
       
       @classmethod
       def epoch(cls):
           """返回会话开始时的统一时间基准"""
           if cls._epoch is None:
               cls._epoch = time.perf_counter()
           return cls._epoch
       
       @classmethod
       def now(cls):
           """返回相对于会话起点的秒数"""
           return time.perf_counter() - cls._epoch()
   ```

2. **时钟漂移校正**：
   ```python
   # recorder.py 中记录每帧的实际采集间隔
   # 如果实际间隔与理论间隔偏差超过阈值，标记为时钟漂移
   # 后期通过线性回归校正
   ```

3. **重采样对齐**（已有实现，需增强）：
   ```python
   # 当前 timestamps.csv 已有 mono_time
   # 增强：在 metadata.json 中记录 clock_drift_info
   # 后期处理时使用 scipy.interpolate 做精确重采样
   ```

---

## 三、推荐实施路径

### 第一阶段（立即实施，1-2 天）— ✅ 大部分已完成

| 改进项 | 文件 | 状态 | 说明 |
|--------|------|------|------|
| 增加同步标记 API | `server.py` | ✅ 完成 | `/api/sync/enable` 和 `/api/sync/marker` 端点已实现 |
| 录制开始自动触发 | `server.py` | ✅ 完成 | `_trigger_sync_on_start()` 在 start_record 中自动触发 |
| 记录 dtTest 视频起点 | `dt_recorder.py` | ✅ 完成 | `get_video_anchor_info()` 使用 ffprobe 提取精确时间信息 |
| 增强 `timestamps.csv` | `recorder.py` | ✅ 完成 | `_write_metadata()` 包含 `sync_method`, `sync_markers`, `clock_drift_info` |
| 后期对齐脚本 | `tools/align.py` | ✅ 完成 | `align_session()`, `compute_clock_offset()`, `list_sessions()` 已实现 |
| dtTest MP4 帧时间戳提取 | `dt_recorder.py` | ✅ 完成 | `extract_frame_timestamps()` 使用 ffprobe 提取 PTS |
| `metadata.json` 增强 | `recorder.py` | ✅ 完成 | 增加 `sync_method`, `sync_markers`, `dt_video_anchor`, `clock_drift_info` |
| 前端同步标记 UI | `templates/index.html` | ✅ 完成 | 增加 fireSync 按钮和 syncStatus 指示灯 |
| 前端同步 API 调用 | `static/app.js` | ✅ 完成 | `fireSyncMarker()`, `toggleSync()` 已实现 |

**待完善**：
- `_write_readme()` 中的同步信息部分已添加，但需验证 f-string 格式化正确性
- `_trigger_sync_on_start()` 的具体触发逻辑需与前端闪烁/音频联动

---

## 四、当前代码的具体修改建议

### 4.1 `server.py` 修改点

```python
# 1. Engine 类新增 sync 相关属性和方法
class Engine:
    def __init__(self):
        # ... 现有代码 ...
        self._sync_markers = []      # 同步标记列表
        self._sync_enabled = False   # 是否启用同步标记
    
    def fire_sync_marker(self):
        """触发同步标记"""
        marker = {
            "mono_time": time.perf_counter(),
            "wall_time": time.time(),
            "timestamp": datetime.now().isoformat(),
        }
        self._sync_markers.append(marker)
        # 触发屏幕闪烁（在 _encode_preview 中实现）
        # 触发音频提示
        return marker
    
    def start_record(self, subject, notes, environment, save_frames, 
                     save_video=True, car_video="window", video_fps=None):
        # 在录制开始时自动触发同步标记
        if self._sync_enabled:
            marker = self.fire_sync_marker()
            # ... 现有代码 ...
```

### 4.2 `recorder.py` 修改点

```python
# SessionRecorder 新增
def __init__(self, ...):
    # ... 现有代码 ...
    self._sync_markers = []
    self._sync_method = "manual"  # none | audio | flash | hardware

def add_sync_marker(self, marker):
    """记录同步标记"""
    self._sync_markers.append(marker)

def _write_metadata(self, camera_info, extra, gt_source, ...):
    # ... 现有代码 ...
    meta["sync_method"] = self._sync_method
    meta["sync_markers"] = self._sync_markers
    # 增加时钟漂移信息
    if self._frame_intervals:
        dt_arr = np.asarray(self._frame_intervals[1:], dtype=np.float64)
        meta["clock_drift"] = {
            "mean_dt": round(float(np.mean(dt_arr)), 6),
            "std_dt": round(float(np.std(dt_arr)), 6),
            "expected_dt": round(1.0 / self.video_fps, 6),
        }
```

### 4.3 `dt_recorder.py` 修改点

```python
# DtTestRecorder.stop() 增强
def stop(self, wait_timeout=None):
    info = self._find_recorded_video(wait_timeout)
    # ... 现有代码 ...
    
    # 新增：精确记录 dtTest 视频的实际帧范围
    if path:
        probe = probe_video(path)
        info["frame_count"] = probe["frame_count"]
        info["fps"] = probe["fps"]
        info["duration"] = probe["duration"]
        # 从文件名解析的 start_wall 可能有误差
        # 记录文件名解析时间 vs 实际录制开始时间的偏差
        info["filename_start_wall"] = self.start_wall
        info["mp4_start_wall_parsed"] = _parse_mp4_start(os.path.basename(path))
        info["start_wall_uncertainty_seconds"] = (
            info["mp4_start_wall_parsed"] - info["filename_start_wall"]
        )
    return info
```

### 4.4 新增 `tools/align.py`

```python
"""多模态数据对齐工具"""
import numpy as np
from scipy.signal import correlate
from scipy.interpolate import interp1d

def find_time_offset(signal_a, time_a, signal_b, time_b, max_offset=1.0):
    """
    通过交叉相关找到两个信号之间的时间偏移
    
    Parameters
    ----------
    signal_a, signal_b : np.ndarray
        两个信号
    time_a, time_b : np.ndarray
        对应的时间轴
    max_offset : float
        最大预期偏移（秒）
    
    Returns
    -------
    offset : float  # signal_b 相对于 signal_a 的偏移（秒）
    """
    # 统一重采样到相同时间轴
    t_min = max(time_a[0], time_b[0])
    t_max = min(time_a[-1], time_b[-1])
    t_new = np.arange(t_min, t_max, 1/30.0)  # 30Hz
    
    a_interp = interp1d(time_a, signal_a, kind='linear', 
                        bounds_error=False, fill_value=0)(t_new)
    b_interp = interp1d(time_b, signal_b, kind='linear',
                        bounds_error=False, fill_value=0)(t_new)
    
    # 归一化
    a_norm = (a_interp - np.mean(a_interp)) / (np.std(a_interp) + 1e-8)
    b_norm = (b_interp - np.mean(b_interp)) / (np.std(b_interp) + 1e-8)
    
    # 交叉相关
    corr = correlate(a_norm, b_norm, mode='full')
    lags = np.arange(-len(a_norm)+1, len(a_norm)) / 30.0  # 帧数 → 秒
    
    # 找到最大相关位置
    peak_lag = lags[np.argmax(corr)]
    
    if abs(peak_lag) > max_offset:
        peak_lag = 0.0  # 超出范围，视为无偏移
    
    return peak_lag

def align_session(session_dir):
    """对齐一个会话的所有模态数据"""
    import json, csv
    
    # 读取 metadata
    with open(os.path.join(session_dir, "metadata.json")) as f:
        meta = json.load(f)
    
    # 读取 timestamps.csv
    timestamps = np.genfromtxt(os.path.join(session_dir, "timestamps.csv"),
                                delimiter=",", names=True)
    
    # 读取 ppg_30hz.csv
    ppg_data = np.genfromtxt(os.path.join(session_dir, "ppg_30hz.csv"),
                              delimiter=",", names=True)
    
    # 读取 oximeter.csv
    oxi_data = np.genfromtxt(os.path.join(session_dir, "oximeter.csv"),
                              delimiter=",", names=True)
    
    # 计算各模态间的偏移
    # ... 使用 find_time_offset ...
    
    return offsets
```

---

## 五、同步精度对比

| 方案 | 同步精度 | 成本 | 实现难度 | 适用场景 |
|------|---------|------|---------|---------|
| 当前方案（纯软件） | ±500ms ~ ±2s | 0 | 0 | 研究演示 |
| A: 同步标记法 | ±50ms | 0 | 低 | 快速改进 |
| B: dtTest 为主视频 | ±1s + 插值优化 | 0 | 中 | 当前架构最佳实践 |
| C: 音频/光触发 | ±5ms | ≈50元 | 中 | 生产级采集 |
| D1: 64位 SDK | ±1ms | 0（需厂商配合） | 高 | 最优但依赖外部 |
| D2: UVC 采集卡 | ±1帧(33ms) | ≈300元 | 低 | 推荐硬件方案 |
| D3: 前置采集节点 | ±1ms | ≈500元 | 高 | 大规模部署 |

---

## 六、总结

当前平台的核心问题是**车机摄像头无法作为标准设备接入**，导致视频帧的时间戳是"屏幕抓取时刻"而非"传感器曝光时刻"。与 CMS50E/Polar OH1 等有独立时间戳的设备之间存在不可控的时钟偏差。

**最推荐的改进路径**：
1. **立即**：实施方案 A（同步标记法）+ 实施方案 B（dtTest 录制作为主视频源），可在 1-2 天内显著提升同步精度
2. **短期**：实施方案 C（音频/光触发），增加约 50 元成本，同步精度提升至 ±5ms
3. **长期**：争取获取 64 位度信 SDK 或使用 UVC 采集卡，从根本上解决设备接入问题
