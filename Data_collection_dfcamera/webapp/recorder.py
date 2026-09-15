r"""会话录制：保存为 rPPG-Toolbox 兼容格式（UBFC-rPPG 风格）。

每个会话目录结构：
  data/recordings/<subject_id>/<environment_id>/
    frames/000001.png ...   无损 PNG 帧（rPPG 首选，避免压缩伤及弱信号）
    vid.avi                 未压缩 8-bit RGB（rawvideo/bgr24，30fps，与 UBFC 一致），可选保存
    timestamps.csv          idx, camera_frame_id, wall_time, mono_time, rel_time, dt, source_frame_gap
    ground_truth.txt        UBFC 三行：BVP / HR / 时间戳（科学计数法，空格分隔）
    bvp_estimate.csv        在线 POS BVP + 逐帧 HR（质控 / 占位真值来源）
    ppg_raw.csv             CMS50E 原始 PPG 样本（独立时间轴）
    ppg_30hz.csv            CMS50E PPG 按自身时间戳重采样到 30Hz，含 valid 标记
    metadata.json           全部采集参数 + 受试者 + 环境 + 真值来源说明
    README.txt              本会话格式说明 + rPPG-Toolbox 载入提示

注意：连接 CMS50E 时，ground_truth.txt 优先使用原始 PPG 重采样到 30Hz；
未连接接触式设备时才回退为 rPPG 自身估计的占位值。
"""
import csv
import json
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
import uuid
from datetime import datetime

import cv2
import numpy as np

_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PARENT not in sys.path:
    sys.path.insert(0, _PARENT)

import base_rppg as br  # noqa: E402

DEFAULT_ROOT = os.path.join(_PARENT, "data", "recordings")
FINALIZE_JOIN_TIMEOUT_S = 60.0


def _safe_name(value, default="subject"):
    safe = "".join(c for c in (value or "") if c.isalnum() or c in ("-", "_"))
    return safe or default


def _iso_time(ts):
    """epoch 秒 → 本地可读时间字符串（毫秒），None 返回空串。"""
    if ts is None:
        return ""
    try:
        return datetime.fromtimestamp(float(ts)).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
    except (ValueError, OSError, OverflowError):
        return ""


def _unique_session_dir(root, subject_id, environment_id):
    preferred = os.path.join(root, subject_id, environment_id)
    if not os.path.exists(preferred):
        return f"{subject_id}_{environment_id}", preferred
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    session_id = f"{subject_id}_{environment_id}_{ts}"
    return session_id, os.path.join(root, subject_id, f"{environment_id}_{ts}")


def _find_ffmpeg():
    """定位 ffmpeg 可执行文件：优先 imageio_ffmpeg 自带，其次 PATH。找不到返回 None。"""
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        pass
    return shutil.which("ffmpeg")


class _RawAviWriter:
    """通过 ffmpeg 管道写未压缩 8-bit RGB（rawvideo/bgr24）AVI。

    OpenCV 的 FFMPEG 后端不支持 rawvideo BGR24 写入（DIB tag 被拒），
    所以直接把 BGR 帧字节喂给 ffmpeg 子进程。
    """

    def __init__(self, path, width, height, fps):
        exe = _find_ffmpeg()
        if not exe:
            raise RuntimeError("未找到 ffmpeg（pip install imageio-ffmpeg）")
        cmd = [
            exe, "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{width}x{height}", "-r", f"{fps:g}", "-i", "-",
            "-vcodec", "rawvideo", "-pix_fmt", "bgr24", path,
        ]
        creationflags = 0x08000000 if sys.platform.startswith("win") else 0  # CREATE_NO_WINDOW
        self._proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL, creationflags=creationflags)

    def isOpened(self):
        return self._proc.poll() is None

    def write(self, frame_bgr):
        try:
            self._proc.stdin.write(np.ascontiguousarray(frame_bgr).tobytes())
        except (OSError, ValueError):
            pass

    def release(self):
        try:
            self._proc.stdin.close()
        except (OSError, ValueError):
            pass
        try:
            self._proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self._proc.kill()
            self._proc.wait()


class SessionRecorder:
    """后台线程写盘，尽量不阻塞采集循环。"""

    def __init__(self, root=None, subject="subject", notes="", environment="",
                 save_frames=True, save_video=True, video_fps=30.0):
        self.root = root or DEFAULT_ROOT
        self.subject = subject or "subject"
        self.notes = notes or ""
        self.environment = environment or ""
        self.save_frames = bool(save_frames)
        self.save_video = bool(save_video)
        self.video_fps = float(video_fps)

        self.subject_id = _safe_name(self.subject)
        self.environment_id = _safe_name(self.environment, default="default")
        self.session_id, self.session_dir = _unique_session_dir(
            self.root, self.subject_id, self.environment_id)
        self.frames_dir = os.path.join(self.session_dir, "frames")

        self._queue = queue.Queue(maxsize=512)
        self._thread = None
        self._running = False
        self._png_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="png-write")
        self._writer = None            # 视频写入器（按 save_video 写 vid.avi）
        self._video_codec = None       # 实际编码：rawvideo/bgr24（未压缩）或 MJPG（回退）
        self._avi_tmp = None           # VideoWriter 的 ASCII 临时路径（避免中文路径）
        self._ts_file = None
        self._ts_writer = None
        self._frame_size = None
        self._write_error = None       # imencode/imwrite 失败时记录
        self._write_errors = []

        self._idx = 0
        self._dropped = 0
        self._record_start_mono = None
        self._record_end_mono = None
        self._start_wall = None
        self._start_mono = None
        self._last_written_mono = None
        self._last_camera_frame_id = None
        # 累积每帧 (rel_time, mean_rgb)，finalize 时算 BVP 占位真值
        self._rel_times = []
        self._wall_times = []
        self._frame_intervals = []
        self._source_frame_gaps = []
        self._camera_frame_ids = []
        self._rgb_series = []
        # 每帧对齐的血氧仪读数（dict 或 None），有则作为接触式真值来源
        self._oxi_series = []
        # 每帧对齐的 Polar OH1 心率读数（dict 或 None）
        self._ble_series = []
        # 同步标记：录制开始时触发的可见/可听标记时刻
        self._sync_markers = []
        # 同步方法：none | manual | audio | flash | dtTest
        self._sync_method = "none"
        # dtTest 视频精确时间锚点信息
        self._dt_video_anchor = None
        # 时钟漂移信息
        self._clock_drift_info = {}

    def start(self):
        os.makedirs(self.session_dir, exist_ok=True)
        if self.save_frames:
            os.makedirs(self.frames_dir, exist_ok=True)
        self._ts_file = open(os.path.join(self.session_dir, "timestamps.csv"), "w", newline="")
        self._ts_writer = csv.writer(self._ts_file)
        self._ts_writer.writerow([
            "idx", "camera_frame_id", "wall_time", "wall_time_iso", "mono_time",
            "rel_time", "dt", "source_frame_gap",
        ])
        self._record_start_mono = time.perf_counter()
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="recorder", daemon=True)
        self._thread.start()

    def add(self, frame_bgr, wall_ts, mono_ts, mean_rgb=None, oximeter=None, ble_hr=None,
            camera_frame_id=None):
        """采集线程调用；队列满则丢帧并计数（保证不阻塞采集）。

        oximeter / ble_hr：该帧时刻的血氧仪 / OH1 心率读数快照（dict）或 None，与帧对齐。
        """
        if not self._running:
            return
        if self._start_mono is None:
            self._start_mono = mono_ts
            self._start_wall = wall_ts
        try:
            self._queue.put_nowait((
                frame_bgr, wall_ts, mono_ts, mean_rgb, oximeter, ble_hr, camera_frame_id,
            ))
        except queue.Full:
            self._dropped += 1

    def _loop(self):
        while self._running or not self._queue.empty():
            try:
                frame, wall_ts, mono_ts, mean_rgb, oximeter, ble_hr, camera_frame_id = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue
            self._write_one(frame, wall_ts, mono_ts, mean_rgb, oximeter, ble_hr, camera_frame_id)

    def _write_one(self, frame, wall_ts, mono_ts, mean_rgb, oximeter=None, ble_hr=None,
                   camera_frame_id=None):
        if frame is not None and self._frame_size is None:
            h, w = frame.shape[:2]
            self._frame_size = (w, h)
            if self.save_video:
                # ffmpeg/VideoWriter 在 Windows 上对非 ASCII 路径不可靠，先写 ASCII 临时文件，finalize 时移回
                self._avi_tmp = os.path.join(tempfile.gettempdir(), f"camhb_{uuid.uuid4().hex}.avi")
                try:
                    self._writer = _RawAviWriter(self._avi_tmp, w, h, self.video_fps)
                    self._video_codec = "rawvideo/bgr24"
                except Exception as exc:
                    # 无 ffmpeg 时回退 cv2 MJPG（有压缩，rPPG 建议以 PNG 帧为准）
                    self._writer = cv2.VideoWriter(
                        self._avi_tmp, cv2.VideoWriter_fourcc(*"MJPG"), self.video_fps, (w, h))
                    if self._writer.isOpened():
                        self._video_codec = "MJPG"
                        self._record_write_error(f"未压缩写入不可用({exc})，vid.avi 回退为 MJPG")
                    else:
                        self._writer.release()
                        self._writer = None
                        self._avi_tmp = None
                        self._record_write_error(f"vid.avi 写入器打开失败({exc})，未生成 vid.avi")

        rel = 0.0 if self._start_mono is None else (mono_ts - self._start_mono)
        if frame is not None and self.save_frames:
            fname = os.path.join(self.frames_dir, f"{self._idx:06d}.png")
            # 提交到线程池并行写 PNG，避免阻塞录制主循环
            frame_copy = frame.copy()
            self._png_pool.submit(self._write_png, fname, frame_copy)
        if frame is not None and self._writer is not None:
            # AVI 写入也提交线程池，避免管道写阻塞
            self._png_pool.submit(self._write_avi_frame, frame)

        dt = 0.0 if self._last_written_mono is None else mono_ts - self._last_written_mono
        if camera_frame_id is None or self._last_camera_frame_id is None:
            source_frame_gap = 1
        else:
            source_frame_gap = max(1, int(camera_frame_id) - int(self._last_camera_frame_id))
        self._ts_writer.writerow([
            self._idx,
            "" if camera_frame_id is None else int(camera_frame_id),
            f"{wall_ts:.6f}",
            _iso_time(wall_ts),
            f"{mono_ts:.6f}",
            f"{rel:.6f}",
            f"{dt:.6f}",
            source_frame_gap,
        ])
        self._rel_times.append(rel)
        self._wall_times.append(wall_ts)
        self._frame_intervals.append(dt)
        self._source_frame_gaps.append(source_frame_gap)
        self._camera_frame_ids.append(camera_frame_id)
        self._rgb_series.append(mean_rgb if mean_rgb is not None else (np.nan, np.nan, np.nan))
        self._oxi_series.append(oximeter)
        self._ble_series.append(ble_hr)
        self._last_written_mono = mono_ts
        self._last_camera_frame_id = camera_frame_id
        self._idx += 1

    @staticmethod
    def _write_png(fname, frame):
        """线程池任务：编码并写入单帧 PNG。"""
        ok, buf = cv2.imencode(".png", frame)
        if ok:
            try:
                buf.tofile(fname)
            except OSError:
                pass  # 写入失败不影响录制

    def _write_avi_frame(self, frame):
        """线程池任务：写入 AVI 帧。"""
        if self._writer is not None:
            self._writer.write(frame)

    def capture_window(self):
        """返回本次录制的单调时钟窗口，供外部设备导出独立时间轴。"""
        start = self._start_mono if self._start_mono is not None else self._record_start_mono
        end = self._record_end_mono if self._record_end_mono is not None else time.perf_counter()
        return start, end

    def add_sync_marker(self, marker):
        """记录同步标记时刻。
        
        marker: dict with "mono_time" (perf_counter) and "wall_time" (time.time)
        """
        self._sync_markers.append({
            "mono_time": marker.get("mono_time"),
            "wall_time": marker.get("wall_time"),
            "timestamp": marker.get("timestamp"),
        })

    def set_sync_method(self, method):
        """设置同步方法：none | manual | audio | flash | dtTest"""
        self._sync_method = method

    def set_dt_video_anchor(self, anchor_info):
        """设置 dtTest 视频精确时间锚点信息。
        
        anchor_info: dict from get_video_anchor_info() 或 dtTestRecorder.stop() 的 anchor_info
        """
        self._dt_video_anchor = anchor_info

    def set_clock_drift_info(self, info):
        """设置时钟漂移信息。"""
        self._clock_drift_info = info

    def _record_write_error(self, message):
        self._write_error = message
        self._write_errors.append(message)

    def stop_and_finalize(self, camera_info=None, extra=None, oximeter_samples=None):
        self._record_end_mono = time.perf_counter()
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=FINALIZE_JOIN_TIMEOUT_S)
            if self._thread.is_alive():
                self._record_write_error(
                    f"录制写盘线程收尾超过 {FINALIZE_JOIN_TIMEOUT_S:g}s，已继续等待直到写盘完成"
                )
                self._thread.join()
            self._thread = None
        # 等待 PNG 写入线程池完成
        self._png_pool.shutdown(wait=True)
        if self._writer is not None:
            self._writer.release()
            self._writer = None
        # 把 ASCII 临时 AVI 移回会话目录
        if self._avi_tmp is not None and os.path.exists(self._avi_tmp):
            try:
                os.makedirs(self.session_dir, exist_ok=True)
                shutil.move(self._avi_tmp, os.path.join(self.session_dir, "vid.avi"))
            except OSError as exc:
                self._record_write_error(f"移动视频失败: {exc}")
            self._avi_tmp = None
        elif self._avi_tmp is not None:
            self._record_write_error(f"临时视频文件不存在，未生成 vid.avi: {self._avi_tmp}")
            self._avi_tmp = None
        if self._ts_file is not None:
            self._ts_file.close()
            self._ts_file = None

        ppg_summary = self._write_ppg_samples(oximeter_samples)
        gt_source = self._write_ground_truth(oximeter_samples)
        oxi_summary = self._write_oximeter()
        ble_summary = self._write_ble()
        meta = self._write_metadata(camera_info, extra, gt_source, oxi_summary, ble_summary, ppg_summary)
        self._write_readme(gt_source)
        return meta

    # ---- 真值 / 元数据 ----
    @staticmethod
    def _fill_nan(arr):
        """按索引线性插值填补 NaN；无有效点返回 None。"""
        arr = np.asarray(arr, dtype=np.float64)
        idx = np.arange(len(arr))
        good = np.isfinite(arr)
        if not good.any():
            return None
        return np.interp(idx, idx[good], arr[good])

    def _oximeter_arrays(self):
        """把每帧血氧读数拆成 (spo2, pr, pleth) 三个逐帧数组，缺失填 NaN。"""
        n = len(self._oxi_series)
        spo2 = np.full(n, np.nan)
        pr = np.full(n, np.nan)
        pleth = np.full(n, np.nan)
        for i, o in enumerate(self._oxi_series):
            if not o:
                continue
            fresh = o.get("finger") and not o.get("stale")
            if o.get("spo2") is not None:
                spo2[i] = o["spo2"]
            if o.get("pr") is not None:
                pr[i] = o["pr"]
            if fresh and o.get("pleth") is not None:
                pleth[i] = o["pleth"]
        return spo2, pr, pleth

    def _ble_hr_array(self):
        """把每帧 OH1 心率拆成逐帧数组，缺失/过期填 NaN。"""
        n = len(self._ble_series)
        hr = np.full(n, np.nan)
        for i, b in enumerate(self._ble_series):
            if b and b.get("hr") is not None and not b.get("stale"):
                hr[i] = b["hr"]
        return hr

    def _ppg_30hz_arrays(self, samples):
        """从血氧仪原始 PPG 样本生成独立 30Hz 时间轴和有效性标记。"""
        if not samples:
            return None, None, None, None
        start = self._start_mono if self._start_mono is not None else samples[0]["mono_time"]
        rows = []
        for s in samples:
            rel = float(s["mono_time"] - start)
            if rel < -0.001:
                continue
            rows.append((max(0.0, rel), float(s["pleth"]), bool(s.get("finger", False))))
        if len(rows) < 2:
            return None, None, None, None
        times = np.asarray([r[0] for r in rows], dtype=np.float64)
        pleth = np.asarray([r[1] for r in rows], dtype=np.float64)
        finger = np.asarray([r[2] for r in rows], dtype=bool)
        valid = np.isfinite(times) & np.isfinite(pleth) & finger
        if valid.sum() < 2 or times[valid][-1] <= times[valid][0]:
            return None, None, None, None
        grid = np.arange(times[valid][0], times[valid][-1] + 0.5 / br.TARGET_FS, 1.0 / br.TARGET_FS)
        valid_times = times[valid]
        valid_grid = np.ones(len(grid), dtype=bool)
        intervals = np.diff(valid_times)
        median_dt = float(np.median(intervals)) if len(intervals) else 1.0 / br.TARGET_FS
        gap_limit = max(0.25, 3.0 * median_dt)
        for left, right in zip(valid_times[:-1], valid_times[1:]):
            if right - left > gap_limit:
                valid_grid[(grid > left) & (grid < right)] = False
        ppg = np.interp(grid, valid_times, pleth[valid])
        metrics = {
            "valid_30hz_coverage": round(float(valid_grid.mean()), 3) if len(valid_grid) else 0.0,
            "max_raw_gap_seconds": round(float(intervals.max()), 3) if len(intervals) else 0.0,
            "gap_limit_seconds": round(float(gap_limit), 3),
        }
        return grid, ppg, valid_grid, metrics

    def _rppg_bvp_hr(self):
        """从整段 ROI-RGB 序列算 POS BVP 与整段 HR；数据不足返回 (None, None)。"""
        rgbs = np.asarray(self._rgb_series, dtype=np.float64)
        rels = np.asarray(self._rel_times, dtype=np.float64)
        n = len(rels)
        if n < br.MIN_ESTIMATE_SAMPLES or not np.isfinite(rgbs).all(axis=1).any():
            return None, None
        valid = np.isfinite(rgbs).all(axis=1)
        if valid.sum() < br.MIN_ESTIMATE_SAMPLES:
            return None, None
        vt = rels[valid]
        vrgb = rgbs[valid]
        samples, fs = br.uniform_resample(vt, vrgb, target_fs=br.TARGET_FS)
        bvp_uniform = br.pos_signal(samples, fs)
        bvp_filt = br.bandpass_fft(bvp_uniform, fs)
        # 把均匀网格 BVP 插回到每帧时间轴（UBFC 逐帧对齐）
        grid = np.linspace(vt[0], vt[-1], len(bvp_filt))
        bvp_per_frame = np.interp(rels, grid, bvp_filt, left=0.0, right=0.0)
        _, _, _, bpm, _ = br.estimate_hr_from_samples(samples, fs, "pos")
        return bvp_per_frame, bpm

    @staticmethod
    def _hr_from_bvp(bvp, fs, window_seconds=10.0, min_seconds=6.0):
        """从 BVP 波形用滑窗频谱估计逐时刻 HR。"""
        bvp = np.asarray(bvp, dtype=np.float64)
        n = len(bvp)
        min_n = max(8, int(min_seconds * fs))
        win_n = max(min_n, int(window_seconds * fs))
        if n < min_n or not np.isfinite(bvp).all():
            return None
        hr = np.full(n, np.nan, dtype=np.float64)
        for i in range(n):
            left = max(0, i - win_n // 2)
            right = min(n, left + win_n)
            left = max(0, right - win_n)
            seg = bvp[left:right]
            if len(seg) < min_n:
                continue
            seg = seg - np.mean(seg)
            if np.std(seg) < 1e-8:
                continue
            filt = br.bandpass_fft(seg, fs, br.HR_MIN_HZ, br.HR_MAX_HZ)
            spec = np.abs(np.fft.rfft(filt))
            freqs = np.fft.rfftfreq(len(filt), d=1.0 / fs)
            band = (freqs >= br.HR_MIN_HZ) & (freqs <= br.HR_MAX_HZ)
            if not np.any(band):
                continue
            hr[i] = freqs[band][int(np.argmax(spec[band]))] * 60.0
        good = np.isfinite(hr)
        if not good.any():
            return None
        idx = np.arange(n)
        return np.interp(idx, idx[good], hr[good])

    def _write_ground_truth(self, oximeter_samples=None):
        """写 UBFC 风格 ground_truth.txt（三行 BVP/HR/时间戳）+ bvp_estimate.csv。

        真值优先级——HR：CMS50E 脉率 > OH1 心率 > rPPG 估计；
        BVP：CMS50E 原始 PPG 30Hz > rPPG 估计；逐视频帧快照仅作无原始样本时的兼容回退。
        全无接触式设备时退回 rPPG 占位。
        """
        n = len(self._rel_times)
        if n == 0:
            return "none"
        rels = np.asarray(self._rel_times, dtype=np.float64)

        bvp_rppg, hr_rppg = self._rppg_bvp_hr()
        # rPPG 估计始终写入 bvp_estimate.csv 作为质控参考
        if bvp_rppg is not None:
            hr_col = hr_rppg if hr_rppg is not None else 0.0
            with open(os.path.join(self.session_dir, "bvp_estimate.csv"), "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["idx", "rel_time", "wall_time", "wall_time_iso",
                            "bvp_estimate", "hr_estimate"])
                for i in range(n):
                    wt = self._wall_times[i] if i < len(self._wall_times) else None
                    w.writerow([i, f"{rels[i]:.6f}",
                                "" if wt is None else f"{wt:.6f}", _iso_time(wt),
                                f"{bvp_rppg[i]:.6f}", f"{hr_col:.4f}"])

        spo2, pr, pleth = self._oximeter_arrays()
        ohr = self._ble_hr_array()
        has_raw_ppg = bool(oximeter_samples)
        min_valid = max(5, int(0.3 * n))
        pr_ok = np.isfinite(pr).sum() >= min_valid
        pleth_ok = np.isfinite(pleth).sum() >= min_valid
        ohr_ok = np.isfinite(ohr).sum() >= min_valid

        ppg_rels, ppg_bvp, ppg_valid, ppg_metrics = self._ppg_30hz_arrays(oximeter_samples)
        if ppg_bvp is not None and ppg_metrics["valid_30hz_coverage"] >= 0.99:
            hr_from_ppg = self._hr_from_bvp(ppg_bvp, br.TARGET_FS)
            if hr_from_ppg is not None:
                hr_line = hr_from_ppg
                hr_src = "cms50e_ppg_hr"
            elif pr_ok:
                pr_line = self._fill_nan(pr)
                hr_line = np.interp(ppg_rels, rels, pr_line, left=pr_line[0], right=pr_line[-1])
                hr_src = "cms50e_pr"
            elif ohr_ok:
                ohr_line = self._fill_nan(ohr)
                hr_line = np.interp(ppg_rels, rels, ohr_line, left=ohr_line[0], right=ohr_line[-1])
                hr_src = "polar_oh1_hr"
            elif hr_rppg is not None:
                hr_line = np.full(len(ppg_rels), hr_rppg, dtype=np.float64)
                hr_src = "rppg_hr"
            else:
                hr_line = np.zeros(len(ppg_rels), dtype=np.float64)
                hr_src = "none"
            source = "cms50e_contact_ppg_30hz" if hr_src in ("cms50e_ppg_hr", "cms50e_pr") else f"{hr_src}+cms50e_ppg_30hz"
            gt_path = os.path.join(self.session_dir, "ground_truth.txt")
            with open(gt_path, "w") as f:
                f.write(" ".join(f"{v:.7e}" for v in ppg_bvp) + "\n")
                f.write(" ".join(f"{v:.7e}" for v in hr_line) + "\n")
                f.write(" ".join(f"{v:.7e}" for v in ppg_rels) + "\n")
            return source

        # HR 真值来源（按优先级）
        if pr_ok:
            hr_line, hr_src = self._fill_nan(pr), "cms50e_pr"
        elif ohr_ok:
            hr_line, hr_src = self._fill_nan(ohr), "polar_oh1_hr"
        elif hr_rppg is not None:
            hr_line, hr_src = np.full(n, hr_rppg, dtype=np.float64), "rppg_hr"
        else:
            hr_line, hr_src = None, None

        # BVP 真值来源（按优先级）
        if pleth_ok and not has_raw_ppg:
            bvp_line, bvp_src = self._fill_nan(pleth), "cms50e_ppg"
        elif bvp_rppg is not None:
            bvp_line, bvp_src = bvp_rppg, "rppg_bvp"
        else:
            bvp_line, bvp_src = None, None

        if hr_line is None and bvp_line is None:
            return "none"
        if hr_line is None:
            hr_line, hr_src = np.zeros(n), "none"
        if bvp_line is None:
            bvp_line, bvp_src = np.zeros(n), "none"

        # 组合来源标签（两者都来自 CMS50E → 接触式真值；纯 rPPG → 占位）
        if hr_src == "cms50e_pr" and bvp_src == "cms50e_ppg":
            source = "cms50e_contact_ppg"
        elif hr_src == "rppg_hr" and bvp_src == "rppg_bvp":
            source = "rppg_estimate_placeholder"
        else:
            source = f"{hr_src}+{bvp_src}"

        gt_path = os.path.join(self.session_dir, "ground_truth.txt")
        with open(gt_path, "w") as f:
            f.write(" ".join(f"{v:.7e}" for v in bvp_line) + "\n")
            f.write(" ".join(f"{v:.7e}" for v in hr_line) + "\n")
            f.write(" ".join(f"{v:.7e}" for v in rels) + "\n")
        return source

    def _write_oximeter(self):
        """写逐帧 oximeter.csv，并返回整段血氧统计摘要（无数据返回 None）。"""
        n = len(self._oxi_series)
        spo2, pr, pleth = self._oximeter_arrays()
        if not np.isfinite(spo2).any() and not np.isfinite(pr).any():
            return None
        rels = self._rel_times
        with open(os.path.join(self.session_dir, "oximeter.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["idx", "rel_time", "wall_time", "wall_time_iso",
                        "spo2", "pr", "pleth", "finger"])
            for i in range(n):
                o = self._oxi_series[i]
                fin = 1 if (o and o.get("finger")) else 0
                wt = self._wall_times[i] if i < len(self._wall_times) else None
                w.writerow([
                    i, f"{rels[i]:.6f}",
                    "" if wt is None else f"{wt:.6f}",
                    _iso_time(wt),
                    "" if not np.isfinite(spo2[i]) else int(spo2[i]),
                    "" if not np.isfinite(pr[i]) else int(pr[i]),
                    "" if not np.isfinite(pleth[i]) else int(pleth[i]),
                    fin,
                ])
        has_pr = bool(np.isfinite(pr).any())
        has_spo2 = bool(np.isfinite(spo2).any())
        return {
            "device": "Contec CMS50E",
            "valid_frames": int(np.isfinite(spo2).sum()),
            "coverage": round(float(np.isfinite(spo2).mean()), 3) if n else 0.0,
            "spo2_mean": round(float(np.nanmean(spo2)), 1) if has_spo2 else None,
            "spo2_min": int(np.nanmin(spo2)) if has_spo2 else None,
            "pr_mean": round(float(np.nanmean(pr)), 1) if has_pr else None,
            "pr_min": int(np.nanmin(pr)) if has_pr else None,
            "pr_max": int(np.nanmax(pr)) if has_pr else None,
        }

    def _write_ppg_samples(self, samples):
        """写血氧仪原始 PPG 时间轴，并生成 30Hz 均匀重采样版本。"""
        if not samples:
            return None
        start = self._start_mono if self._start_mono is not None else samples[0]["mono_time"]
        rows = []
        for local_idx, s in enumerate(samples):
            rel = float(s["mono_time"] - start)
            if rel < -0.001:
                continue
            rows.append({
                "sample_idx": local_idx,
                "wall_time": float(s["wall_time"]),
                "mono_time": float(s["mono_time"]),
                "rel_time": max(0.0, rel),
                "pleth": float(s["pleth"]),
                "finger": bool(s.get("finger", False)),
            })
        if not rows:
            return None

        raw_path = os.path.join(self.session_dir, "ppg_raw.csv")
        with open(raw_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["sample_idx", "wall_time", "wall_time_iso", "mono_time",
                        "rel_time", "pleth", "finger"])
            for r in rows:
                w.writerow([
                    r["sample_idx"],
                    f"{r['wall_time']:.6f}",
                    _iso_time(r["wall_time"]),
                    f"{r['mono_time']:.6f}",
                    f"{r['rel_time']:.6f}",
                    f"{r['pleth']:.6f}",
                    1 if r["finger"] else 0,
                ])

        times = np.asarray([r["rel_time"] for r in rows], dtype=np.float64)
        pleth = np.asarray([r["pleth"] for r in rows], dtype=np.float64)
        finger = np.asarray([r["finger"] for r in rows], dtype=bool)
        valid = np.isfinite(times) & np.isfinite(pleth) & finger
        duration = float(times[-1] - times[0]) if len(times) > 1 else 0.0
        resampled_count = 0
        grid, ppg_30hz, valid_grid, ppg_metrics = self._ppg_30hz_arrays(samples)
        if grid is not None and ppg_30hz is not None:
            out_path = os.path.join(self.session_dir, "ppg_30hz.csv")
            base_wall = self._start_wall if self._start_wall is not None else 0.0
            with open(out_path, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["idx", "rel_time", "wall_time", "wall_time_iso",
                            "pleth_30hz", "valid"])
                for i, (t, v, ok) in enumerate(zip(grid, ppg_30hz, valid_grid)):
                    wt = base_wall + float(t)
                    w.writerow([i, f"{t:.6f}", f"{wt:.6f}", _iso_time(wt),
                                f"{v:.6f}", 1 if ok else 0])
            resampled_count = len(grid)

        sample_fps = (len(rows) - 1) / duration if duration > 0 else 0.0
        return {
            "device": "Contec CMS50E",
            "raw_file": "ppg_raw.csv",
            "resampled_30hz_file": "ppg_30hz.csv" if resampled_count else None,
            "raw_samples": len(rows),
            "valid_raw_samples": int(valid.sum()),
            "raw_sample_fps": round(float(sample_fps), 3),
            "resampled_30hz_samples": int(resampled_count),
            **(ppg_metrics or {}),
            "note": "PPG 原始样本按血氧仪自身到达时间保存；30Hz 文件由 PPG 时间轴插值生成，不再由视频帧触发。",
        }

    def _write_ble(self):
        """写逐帧 polar_oh1.csv，并返回 OH1 心率统计摘要（无数据返回 None）。"""
        n = len(self._ble_series)
        hr = self._ble_hr_array()
        if not np.isfinite(hr).any():
            return None
        rels = self._rel_times
        with open(os.path.join(self.session_dir, "polar_oh1.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["idx", "rel_time", "wall_time", "wall_time_iso", "hr", "rr_ms"])
            for i in range(n):
                b = self._ble_series[i]
                rr = ""
                if b and b.get("rr"):
                    rr = ";".join(str(x) for x in b["rr"])
                wt = self._wall_times[i] if i < len(self._wall_times) else None
                w.writerow([i, f"{rels[i]:.6f}",
                            "" if wt is None else f"{wt:.6f}",
                            _iso_time(wt),
                            "" if not np.isfinite(hr[i]) else int(hr[i]), rr])
        return {
            "device": "Polar OH1",
            "valid_frames": int(np.isfinite(hr).sum()),
            "coverage": round(float(np.isfinite(hr).mean()), 3) if n else 0.0,
            "hr_mean": round(float(np.nanmean(hr)), 1),
            "hr_min": int(np.nanmin(hr)),
            "hr_max": int(np.nanmax(hr)),
        }

    def _write_metadata(self, camera_info, extra, gt_source, oxi_summary=None, ble_summary=None,
                        ppg_summary=None):
        duration = self._rel_times[-1] if self._rel_times else 0.0
        eff_fps = ((self._idx - 1) / duration) if duration > 0 and self._idx > 1 else 0.0
        intervals = np.asarray(self._frame_intervals[1:], dtype=np.float64)
        expected_dt = 1.0 / self.video_fps if self.video_fps > 0 else 0.0
        long_gap_count = 0
        max_frame_dt = 0.0
        mean_frame_dt = 0.0
        if len(intervals):
            finite = intervals[np.isfinite(intervals) & (intervals > 0)]
            if len(finite):
                max_frame_dt = float(finite.max())
                mean_frame_dt = float(finite.mean())
                if expected_dt > 0:
                    long_gap_count = int((finite > expected_dt * 1.5).sum())
        source_gaps = [int(g) for g in self._source_frame_gaps[1:] if g is not None]
        source_missed = sum(max(0, g - 1) for g in source_gaps)
        if "cms50e_ppg_30hz" in gt_source or gt_source == "cms50e_contact_ppg_30hz":
            gt_note = (
                "ground_truth.txt 使用 CMS50E 原始 PPG 按自身时间戳重采样到 30Hz，"
                "不再由视频帧率触发；与视频对齐时请按 timestamps.csv 时间戳插值。"
            )
        elif "cms50e" in gt_source or "polar_oh1" in gt_source:
            gt_note = (
                f"ground_truth.txt 使用接触式设备读数（来源 {gt_source}）作为真值，"
                "与摄像头帧同步对齐，可直接用于 rPPG 精度评估。"
            )
        else:
            gt_note = (
                "当前 ground_truth.txt 为 rPPG(POS) 自身估计的占位真值，"
                "连接 CMS50E 或 Polar OH1 后会优先使用接触式参考数据。"
            )
        meta = {
            "session_id": self.session_id,
            "subject_id": self.subject_id,
            "subject": self.subject,
            "environment_id": self.environment_id,
            "notes": self.notes,
            "environment": self.environment,
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "start_wall_time": self._start_wall,
            "start_wall_time_iso": _iso_time(self._start_wall),
            "frame_count": self._idx,
            "dropped_frames": self._dropped,
            "duration_seconds": round(duration, 3),
            "effective_fps": round(eff_fps, 3),
            # 新增：同步相关信息
            "sync_method": self._sync_method,
            "sync_markers": self._sync_markers,
            "dt_video_anchor": self._dt_video_anchor,
            "clock_drift_info": self._clock_drift_info,
            "timing": {
                "mean_frame_dt_seconds": round(mean_frame_dt, 6),
                "max_frame_dt_seconds": round(max_frame_dt, 6),
                "expected_frame_dt_seconds": round(expected_dt, 6),
                "long_frame_gaps": long_gap_count,
                "source_frame_missed": int(source_missed),
                "source_frame_gap_note": (
                    "source_frame_missed 由摄像头源帧号估算，表示引擎未写入的中间摄像头帧。"
                ),
            },
            "frame_size": self._frame_size,
            "storage": self._storage_label(),
            "video": ({
                "file": "vid.avi",
                "codec": self._video_codec,
                "container_fps": self.video_fps,
                "pixel_format": ("uncompressed 8-bit RGB (rawvideo, bgr24)"
                                  if self._video_codec == "rawvideo/bgr24" else self._video_codec),
                "note": "AVI 容器标称 30fps；实际帧时刻以 timestamps.csv 为准",
            } if self.save_video else None),
            "color_order": "BGR (cv2.imwrite); 读回后需 cv2.cvtColor BGR2RGB",
            "ground_truth_source": gt_source,
            "oximeter": oxi_summary,
            "ppg": ppg_summary,
            "polar_oh1": ble_summary,
            "write_error": self._write_error,
            "write_errors": list(self._write_errors),
            "ground_truth_note": gt_note,
            "format": "UBFC-rPPG-like",
            "ubfc_dataset2_compatibility": {
                "layout": ("data/recordings/<subject_id>/<environment_id>/vid.avi + ground_truth.txt"
                           if self.save_video else "data/recordings/<subject_id>/<environment_id>/ground_truth.txt"),
                "has_vid_avi": os.path.exists(os.path.join(self.session_dir, "vid.avi")),
                "has_ground_truth_txt": os.path.exists(os.path.join(self.session_dir, "ground_truth.txt")),
                "video_target": "640x480, 30fps, uncompressed 8-bit RGB",
                "video_target_note": ("摄像头请求参数和实际结果见 camera/frame_size/video 字段。"
                                      if self.save_video else "本次录制未保存摄像头视频。"),
                "ground_truth_rows": 3,
                "extra_files": "timestamps.csv、metadata.json、README.txt、ppg_raw.csv 等为质控扩展文件。",
            },
            "camera": camera_info or {},
        }
        if extra:
            meta.update(extra)
        with open(os.path.join(self.session_dir, "metadata.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        return meta

    def _storage_label(self):
        parts = []
        if self.save_frames:
            parts.append("png_frames")
        if self.save_video:
            parts.append("video_avi")
        parts.extend(["timestamps", "ground_truth"])
        return "+".join(parts)

    def _write_readme(self, gt_source):
        frame_line = ("- frames/000001.png ...   无损 PNG 帧（BGR 存储，读回后 cv2.cvtColor(..., BGR2RGB)）"
                      if self.save_frames else "- frames/                 本次未保存 PNG 帧序列")
        video_line = ("- vid.avi                 未压缩 8-bit RGB AVI（rawvideo/bgr24，标准 30fps；实际时刻见 timestamps.csv）"
                      if self.save_video else "- vid.avi                 本次未保存摄像头视频")
        sync_line = "- 同步方法: " + self._sync_method
        if self._dt_video_anchor:
            sync_line += "\n- dtTest 视频锚点: " + str(self._dt_video_anchor.get("fps", "?")) + "fps, "
            sync_line += "首帧PTS=" + str(self._dt_video_anchor.get("ffprobe_start_pts", "?")) + "s"
        if self._sync_markers:
            sync_line += "\n- 同步标记: " + str(len(self._sync_markers)) + " 个"
        text = ("会议 " + self.session_id + "\n"
                + "===============================================\n"
                + "本目录采用 UBFC-rPPG 风格，便于导入 rPPG-Toolbox。\n"
                + "文件：\n"
                + frame_line + "\n"
                + video_line + "\n"
                + "-timestamps.csv          每帧 idx / 摄像头源帧号 / 墙钟绝对时间(epoch) / 绝对时间(可读) / 单调时间 / 相对时间 / 帧间隙 / 源帧越过\n"
                + "-ground_truth.txt        UBFC 三行：第1行 BVP，第2行 HR，第3行时间戳（科学计数法 %.7e，空格分隔）\n"
                + "-bvp_estimate.csv        在线 POS 估计的 BVP / HR（质控用）\n"
                + "-oximeter.csv            康泰 CMS50E 逐帧 SpO2 / 脉率 / 脉播波 / 手指状态（若连接了血氧仪）\n"
                + "-ppg_raw.csv             康泰 CMS50E 原始 PPG 时间轴；不随视频帧率变化\n"
                + "-ppg_30hz.csv            从 ppg_raw.csv 按 PPG 自身时间戳提倿得到的 30Hz PPG，含 valid 标记\n"
                + "-polar_oh1.csv           Polar OH1 逐帧心率 / RR 间期（若连接了心率带）\n"
                + "-metadata.json           采集参数、受试者、环境、真值来源\n"
                + "同步信息：\n"
                + sync_line + "\n"
                + "  * 同步方法说明：\n"
                + "    - none: 无同步标记，各设备独立采集\n"
                + "    - manual: 手动触发同步标记（录制开始/结束时的屏幕闪烁+音频）\n"
                + "    - audio: 音频触发同步\n"
                + "    - flash: 屏幕闪烁同步\n"
                + "    - dtTest: 以 dtTest 录制视频为主视频源\n"
                + "真值来源：" + gt_source + "\n"
                + "  * cms50e_contact_ppg = 康泰 CMS50E 接触式读数（脉播波→BVP，脉率→HR），真实真值。\n"
                + "  * cms50e_contact_ppg_30hz = 康泰 CMS50E 原始 PPG 按自身时间戳重提取到 30Hz，第2行 HR 优先由 PPG 滑窗频谱估计。\n"
                + "  * polar_oh1_hr+rppg_bvp = OH1 心率作 HR 真值，BVP 回退 rPPG。\n"
                + "  * cms50e_pr / cms50e_pr+rppg_bvp 等 = 组合来源（HR：CMS50E脉率>OH1心率>rPPG；BVP：CMS50E脉播波>rPPG）。\n"
                + "  * rppg_estimate_placeholder = rPPG 自身估计的占位真值（未接任何接触式设备时）。\n"
                + "视频对齐说明（dtTest 模式）：\n"
                + "  * vid.avi 来自 dtTest.exe 录制的原始视频转码\n"
                + "  * dt_video_anchor 包含 ffprobe 提取的精确时间信息\n"
                + "  * 与生理数据对齐时，以 timestamps.csv 的 mono_time 为基准\n"
                + "  * 使用 tools/align.py 可自动计算视频帧与 PPG 的时钟偏移\n"
                + "rPPG-Toolbox 载入提示：\n"
                + "  * 帧率不恒定，必须以 timestamps.csv 为准做重提取，不要假设固定 30fps。\n"
                + "  * PPG 真值优先使用 ppg_raw.csv 或 ppg_30hz.csv；oximeter.csv 是视频帧对齐快照，仅用于兼容旧流程/快速查看。\n"
                + "  * 若保存了 vid.avi，可直接用 UBFCLoader 载入；若未保存视频，请用 timestamps.csv 与 ground_truth.txt/PPG 文件做非视频模态分析。\n")
        with open(os.path.join(self.session_dir, "README.txt"), "w", encoding="utf-8") as f:
            f.write(text)

    def status(self):
        source_gaps = [int(g) for g in self._source_frame_gaps[1:] if g is not None]
        source_missed = sum(max(0, g - 1) for g in source_gaps)
        return {
            "session_id": self.session_id,
            "session_dir": self.session_dir,
            "subject_id": self.subject_id,
            "environment_id": self.environment_id,
            "frames_written": self._idx,
            "dropped": self._dropped,
            "source_frame_missed": int(source_missed),
            "queue": self._queue.qsize(),
            "save_frames": self.save_frames,
            "save_video": self.save_video,
            "write_error": self._write_error,
            "write_errors": list(self._write_errors),
        }


def list_sessions(root=None):
    root = root or DEFAULT_ROOT
    if not os.path.isdir(root):
        return []
    out = []
    for current, _dirs, files in os.walk(root):
        if "metadata.json" not in files:
            continue
        meta_path = os.path.join(current, "metadata.json")
        rel = os.path.relpath(current, root)
        rel = "" if rel == "." else rel.replace(os.sep, "/")
        try:
            with open(meta_path, encoding="utf-8") as f:
                meta = json.load(f)
        except Exception:
            meta = {}
        out.append({
            "session_id": meta.get("session_id") or rel or os.path.basename(current),
            "session_path": rel,
            "subject": meta.get("subject"),
            "subject_id": meta.get("subject_id"),
            "environment": meta.get("environment"),
            "environment_id": meta.get("environment_id"),
            "frame_count": meta.get("frame_count"),
            "duration_seconds": meta.get("duration_seconds"),
            "effective_fps": meta.get("effective_fps"),
            "ground_truth_source": meta.get("ground_truth_source"),
            "created_at": meta.get("created_at"),
        })
    out.sort(key=lambda s: s.get("created_at") or "", reverse=True)
    return out

