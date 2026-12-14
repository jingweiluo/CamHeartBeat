"""摄像头采集线程。

单一 VideoCapture，后台线程持续抓帧，保存最新一帧供预览 / 推理共享。
录制可注册帧回调，直接接收摄像头线程读到的每一帧，避免被预览 / 推理耗时拖慢。
"""
from collections import deque
import re
import subprocess
import sys
import threading
import time

import cv2

_SCAN_LOCK = threading.Lock()


class CameraWorker:
    """后台抓帧线程，保存最近一帧及其时间戳。"""

    def __init__(self, index=0, width=640, height=480, fps=30, backend="auto", buffer_frames=64):
        self.index = int(index)
        self.req_width = int(width)
        self.req_height = int(height)
        self.req_fps = int(fps)
        self.backend = backend

        self._cap = None
        self._thread = None
        self._running = False
        self._cancelled = False
        self._lock = threading.Lock()
        self._latest_frame = None      # 原始 BGR 帧（未镜像）
        self._latest_wall = None       # time.time()，用于真值文件 / 元数据
        self._latest_mono = None       # perf_counter，用于 fps / 重采样
        self._recent_frames = deque(maxlen=max(1, int(buffer_frames)))
        self._dt_smooth = 0.0
        self._fps_smooth = 0.0
        self._frame_count = 0
        self._actual_width = None
        self._actual_height = None
        self._actual_fps = None
        self._error = None
        self._record_callback = None
        self._callback_lock = threading.Lock()

    # ---- 生命周期 ----
    def _open_capture(self):
        self._open_attempts = []
        if sys.platform.startswith("win") and self.backend in ("auto", "dshow"):
            # Windows 下设备索引与 DirectShow 一一对应；不要静默回退到 MSMF，
            # 否则不同后端索引表不一致，容易误开虚拟摄像头（如 NVIDIA Broadcast）并阻塞超时。
            be = [("DSHOW", cv2.CAP_DSHOW)]
        elif sys.platform.startswith("win") and self.backend == "msmf":
            be = [("MSMF", cv2.CAP_MSMF)]
        else:
            be = [("DEFAULT", None)]
        cap = None
        for name, b in be:
            args = (self.index,) if b is None else (self.index, b)
            cap = cv2.VideoCapture(*args)
            if cap.isOpened():
                self._open_attempts.append(f"{name}: opened")
                break
            self._open_attempts.append(f"{name}: not opened")
            cap.release()
            cap = None
        if cap is None and not sys.platform.startswith("win"):
            cap = cv2.VideoCapture(self.index)
            self._open_attempts.append("DEFAULT_FALLBACK: " + ("opened" if cap.isOpened() else "not opened"))
        if cap is None:
            return None
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.req_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.req_height)
        cap.set(cv2.CAP_PROP_FPS, self.req_fps)
        return cap

    def start(self):
        if self._running:
            return
        self._cancelled = False
        cap = self._open_capture()
        if self._cancelled:
            if cap is not None:
                cap.release()
            raise RuntimeError("打开摄像头已取消")
        if cap is None or not cap.isOpened():
            if cap is not None:
                cap.release()
            attempts = "; ".join(getattr(self, "_open_attempts", []))
            raise RuntimeError(f"无法打开摄像头索引 {self.index}（{attempts}，可能正被其他程序占用）")
        self._cap = cap
        ok, frame = False, None
        deadline = time.perf_counter() + 2.0
        while time.perf_counter() < deadline and not self._cancelled:
            ok, frame = self._cap.read()
            if ok and frame is not None:
                break
            time.sleep(0.05)
        if self._cancelled:
            self._cap.release()
            self._cap = None
            raise RuntimeError("打开摄像头已取消")
        if not ok or frame is None:
            attempts = "; ".join(getattr(self, "_open_attempts", []))
            self._cap.release()
            self._cap = None
            raise RuntimeError(f"摄像头索引 {self.index} 已打开但无法读取首帧（{attempts}）")
        now_mono = time.perf_counter()
        now_wall = time.time()
        get_prop = getattr(self._cap, "get", None)
        actual_w = int(get_prop(cv2.CAP_PROP_FRAME_WIDTH)) if callable(get_prop) else frame.shape[1]
        actual_h = int(get_prop(cv2.CAP_PROP_FRAME_HEIGHT)) if callable(get_prop) else frame.shape[0]
        actual_fps = get_prop(cv2.CAP_PROP_FPS) if callable(get_prop) else None
        with self._lock:
            self._recent_frames.clear()
            self._latest_frame = frame
            self._latest_wall = now_wall
            self._latest_mono = now_mono
            self._frame_count = 1
            self._actual_width = actual_w
            self._actual_height = actual_h
            self._actual_fps = actual_fps
            self._recent_frames.append((frame.copy(), now_wall, now_mono, 1))
        self._running = True
        self._error = None
        self._thread = threading.Thread(target=self._loop, name="camera-worker", daemon=True)
        self._thread.start()

    def _loop(self):
        last = time.perf_counter()
        while self._running:
            ok, frame = self._cap.read()
            if not ok:
                self._error = "读取帧失败（摄像头可能被占用或断开）"
                time.sleep(0.05)
                continue
            now_mono = time.perf_counter()
            now_wall = time.time()
            dt = max(1e-6, now_mono - last)
            last = now_mono
            self._dt_smooth = 0.9 * self._dt_smooth + 0.1 * dt if self._dt_smooth else dt
            self._fps_smooth = 1.0 / max(1e-6, self._dt_smooth)
            with self._lock:
                self._latest_frame = frame
                self._latest_wall = now_wall
                self._latest_mono = now_mono
                self._frame_count += 1
                frame_id = self._frame_count
                self._recent_frames.append((frame.copy(), now_wall, now_mono, frame_id))
            with self._callback_lock:
                callback = self._record_callback
            if callback is not None:
                try:
                    callback(frame.copy(), now_wall, now_mono, frame_id)
                except Exception as exc:  # noqa: BLE001
                    self._error = f"录制投递失败: {exc}"

    def stop(self):
        self._cancelled = True
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self.clear_record_callback()
        with self._lock:
            self._latest_frame = None
            self._actual_width = None
            self._actual_height = None
            self._actual_fps = None
            self._recent_frames.clear()

    # ---- 读取 ----
    def read(self):
        """返回 (frame_copy, wall_ts, mono_ts, frame_id)；无帧时返回空值。"""
        with self._lock:
            if self._latest_frame is None:
                return None, None, None, None
            return self._latest_frame.copy(), self._latest_wall, self._latest_mono, self._frame_count

    def read_since(self, last_id):
        """Return retained frames after last_id in capture order."""
        with self._lock:
            frames = [item for item in self._recent_frames if item[3] > last_id]
        return [(frame.copy(), wall, mono, frame_id) for frame, wall, mono, frame_id in frames]

    def latest_frame_id(self):
        with self._lock:
            return self._frame_count if self._latest_frame is not None else 0

    def latest_frame_info(self):
        with self._lock:
            return (self._frame_count, self._latest_mono) if self._latest_frame is not None else (0, None)

    def set_record_callback(self, callback):
        """注册录制回调；摄像头线程每读到一帧就调用一次。"""
        with self._callback_lock:
            self._record_callback = callback

    def clear_record_callback(self):
        self.set_record_callback(None)

    def is_running(self):
        return self._running

    def info(self):
        with self._lock:
            actual_w = self._actual_width
            actual_h = self._actual_height
            actual_fps = self._actual_fps
            frame_count = self._frame_count
        return {
            "index": self.index,
            "running": self._running,
            "req_width": self.req_width,
            "req_height": self.req_height,
            "req_fps": self.req_fps,
            "actual_width": actual_w,
            "actual_height": actual_h,
            "actual_fps": actual_fps,
            "measured_fps": round(self._fps_smooth, 2),
            "frame_count": frame_count,
            "error": self._error,
            "open_attempts": list(getattr(self, "_open_attempts", [])),
        }


def _list_dshow_devices(max_index=5):
    """在 Windows 上直接枚举 DirectShow 视频设备（无需打开摄像头，避免被虚拟摄像头阻塞）。"""
    if not sys.platform.startswith("win"):
        return []
    try:
        import imageio_ffmpeg
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:  # noqa: BLE001
        return []
    kwargs = {"capture_output": True, "text": True, "encoding": "utf-8", "errors": "replace", "timeout": 4.0}
    if hasattr(subprocess, "CREATE_NO_WINDOW"):
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
    try:
        proc = subprocess.run([ffmpeg, "-hide_banner", "-list_devices", "true", "-f", "dshow", "-i", "dummy"], **kwargs)
    except Exception:  # noqa: BLE001
        return []
    names = re.findall(r'"([^"]+)"\s+\(video\)', proc.stderr or "")
    return [{"index": i, "name": name} for i, name in enumerate(names[:max_index])]


def list_camera_devices(max_index=5):
    """返回可用摄像头列表（含索引与名称），加锁避免并发扫描抢占设备。"""
    with _SCAN_LOCK:
        dshow = _list_dshow_devices(max_index=max_index)
        if dshow:
            return dshow
        found = []
        for i in range(max_index):
            ok = False
            backends = ([cv2.CAP_DSHOW, cv2.CAP_MSMF, None]
                        if sys.platform.startswith("win") else [None])
            for b in backends:
                args = (i,) if b is None else (i, b)
                cap = cv2.VideoCapture(*args)
                if cap is not None and cap.isOpened():
                    f_ok, _ = cap.read()
                    if f_ok:
                        ok = True
                if cap is not None:
                    cap.release()
                if ok:
                    break
            if ok:
                found.append({"index": i, "name": f"摄像头 {i}"})
        return found


def list_cameras(max_index=5):
    """探测可用摄像头索引（Windows 优先快速枚举 DirectShow，失败再回退逐索引探测）。"""
    return [d["index"] for d in list_camera_devices(max_index=max_index)]
