"""摄像头采集线程。

单一 VideoCapture，后台线程持续抓帧，保存最新一帧供预览 / 推理共享。
录制可注册帧回调，直接接收摄像头线程读到的每一帧，避免被预览 / 推理耗时拖慢。
"""
import os
import sys
import threading
import time

import cv2

# 摄像头来源：uvc = 普通 USB/UVC 摄像头（OpenCV）；car_window = 车机摄像头（抓 dtTest.exe 预览窗口）；
# dothinkey = 车机摄像头（度信 SDK 原生，需 64 位 SDK，暂不可用）。
CAMERA_KIND_UVC = "uvc"
CAMERA_KIND_CAR_WINDOW = "car_window"
CAMERA_KIND_DOTHINKEY = "dothinkey"
CAMERA_KIND_FILE = "file"   # 视频文件（离线测试，无摄像头时用）
CAMERA_KINDS = (CAMERA_KIND_UVC, CAMERA_KIND_CAR_WINDOW, CAMERA_KIND_DOTHINKEY, CAMERA_KIND_FILE)


def create_camera(kind=CAMERA_KIND_UVC, index=0, width=640, height=480, fps=30, **kwargs):
    """按来源创建采集对象；返回对象统一实现 start/stop/read/info/is_running 及录制回调接口。"""
    kind = (kind or CAMERA_KIND_UVC).lower()
    path = kwargs.pop("path", None)   # 只有视频文件来源用到，不能传给其他采集类
    if kind == CAMERA_KIND_FILE:
        return VideoFileCamera(path=path, width=width, height=height, fps=fps)
    if kind == CAMERA_KIND_CAR_WINDOW:
        from webapp.car_window import CarWindowCamera
        return CarWindowCamera(index=index, width=width, height=height, fps=fps, **kwargs)
    if kind == CAMERA_KIND_DOTHINKEY:
        from webapp.dothinkey import DothinkeyCamera
        return DothinkeyCamera(index=index, width=width, height=height, fps=fps, **kwargs)
    if kind != CAMERA_KIND_UVC:
        raise ValueError(f"未知摄像头来源: {kind}（可选 {CAMERA_KINDS}）")
    return CameraWorker(index=index, width=width, height=height, fps=fps)


class CameraWorker:
    """后台抓帧线程，保存最近一帧及其时间戳。"""

    def __init__(self, index=0, width=640, height=480, fps=30, backend="auto"):
        self.index = int(index)
        self.req_width = int(width)
        self.req_height = int(height)
        self.req_fps = int(fps)
        self.backend = backend

        self._cap = None
        self._thread = None
        self._running = False
        self._lock = threading.Lock()
        self._latest_frame = None      # 原始 BGR 帧（未镜像）
        self._latest_wall = None       # time.time()，用于真值文件 / 元数据
        self._latest_mono = None       # perf_counter，用于 fps / 重采样
        self._fps_smooth = 0.0
        self._frame_count = 0
        self._error = None
        self._record_callback = None
        self._callback_lock = threading.Lock()

    # ---- 生命周期 ----
    def _open_capture(self):
        self._open_attempts = []
        if sys.platform.startswith("win") and self.backend in ("auto", "dshow"):
            # DSHOW 通常秒开；MSMF 对部分 USB 摄像头要做格式协商，可能阻塞数秒，作为回退
            be = [("DSHOW", cv2.CAP_DSHOW), ("MSMF", cv2.CAP_MSMF)]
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
        if cap is None:
            cap = cv2.VideoCapture(self.index)
            self._open_attempts.append("DEFAULT_FALLBACK: " + ("opened" if cap.isOpened() else "not opened"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.req_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.req_height)
        cap.set(cv2.CAP_PROP_FPS, self.req_fps)
        return cap

    def start(self):
        if self._running:
            return
        self._cap = self._open_capture()
        if not self._cap.isOpened():
            self._cap.release()
            self._cap = None
            attempts = "; ".join(getattr(self, "_open_attempts", []))
            raise RuntimeError(f"无法打开摄像头索引 {self.index}（{attempts}）")
        ok, frame = False, None
        deadline = time.perf_counter() + 2.0
        while time.perf_counter() < deadline:
            ok, frame = self._cap.read()
            if ok and frame is not None:
                break
            time.sleep(0.05)
        if not ok or frame is None:
            attempts = "; ".join(getattr(self, "_open_attempts", []))
            self._cap.release()
            self._cap = None
            raise RuntimeError(f"摄像头索引 {self.index} 已打开但无法读取首帧（{attempts}）")
        now_mono = time.perf_counter()
        now_wall = time.time()
        with self._lock:
            self._latest_frame = frame
            self._latest_wall = now_wall
            self._latest_mono = now_mono
            self._frame_count = 1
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
            inst = 1.0 / dt
            self._fps_smooth = 0.9 * self._fps_smooth + 0.1 * inst if self._fps_smooth else inst
            with self._lock:
                self._latest_frame = frame
                self._latest_wall = now_wall
                self._latest_mono = now_mono
                self._frame_count += 1
                frame_id = self._frame_count
            with self._callback_lock:
                callback = self._record_callback
            if callback is not None:
                try:
                    callback(frame.copy(), now_wall, now_mono, frame_id)
                except Exception as exc:  # noqa: BLE001
                    self._error = f"录制投递失败: {exc}"

    def stop(self):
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

    # ---- 读取 ----
    def read(self):
        """返回 (frame_copy, wall_ts, mono_ts, frame_id)；无帧时返回空值。"""
        with self._lock:
            if self._latest_frame is None:
                return None, None, None, None
            return self._latest_frame.copy(), self._latest_wall, self._latest_mono, self._frame_count

    def latest_meta(self):
        """只取时间戳/帧号（不拷贝帧），供引擎判重。"""
        with self._lock:
            return self._latest_wall, self._latest_mono, self._frame_count

    def set_record_callback(self, callback):
        """注册录制回调；摄像头线程每读到一帧就调用一次。"""
        with self._callback_lock:
            self._record_callback = callback

    def clear_record_callback(self):
        self.set_record_callback(None)

    def is_running(self):
        return self._running

    def info(self):
        actual_w = actual_h = actual_fps = None
        if self._cap is not None:
            actual_w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            actual_fps = self._cap.get(cv2.CAP_PROP_FPS)
        return {
            "kind": CAMERA_KIND_UVC,
            "index": self.index,
            "running": self._running,
            "req_width": self.req_width,
            "req_height": self.req_height,
            "req_fps": self.req_fps,
            "actual_width": actual_w,
            "actual_height": actual_h,
            "actual_fps": actual_fps,
            "measured_fps": round(self._fps_smooth, 2),
            "frame_count": self._frame_count,
            "error": self._error,
            "open_attempts": list(getattr(self, "_open_attempts", [])),
        }


class VideoFileCamera:
    """离线测试用：把视频文件按原帧率实时循环播放，接口与 CameraWorker 相同（没有摄像头时也能跑通整个平台）。"""

    def __init__(self, path, width=640, height=480, fps=30, loop=True):
        self.path = str(path or "").strip().strip('"')
        self.req_width = int(width)
        self.req_height = int(height)
        self.req_fps = int(fps)
        self.loop = loop
        self._cap = None
        self._thread = None
        self._running = False
        self._lock = threading.Lock()
        self._latest_frame = None
        self._latest_wall = None
        self._latest_mono = None
        self._fps_smooth = 0.0
        self._frame_count = 0
        self._src_fps = None
        self._error = None
        self._record_callback = None
        self._callback_lock = threading.Lock()

    VIDEO_EXTS = (".avi", ".mp4", ".mkv", ".mov", ".m4v", ".wmv")

    @classmethod
    def validate_path(cls, path):
        """只允许本机已存在的普通视频文件：拒绝 URL（rtsp/http 等）、UNC 网络路径、% 图片序列，防止被借来访问网络。"""
        p = str(path or "").strip().strip('"')
        if not p:
            raise RuntimeError("请填写视频文件路径")
        reject = RuntimeError("只支持本机盘符开头的视频文件路径，如 D:\\videos\\a.avi（不支持网络地址、共享路径或图片序列）")
        if "://" in p or "%" in p or "|" in p:
            raise reject

        def _local(q):
            # 纯字符串规范化（不访问文件系统），之后必须是"盘符:\..."的本地绝对路径，不能是 \\ 开头的 UNC / 设备路径
            if sys.platform.startswith("win"):
                import ntpath
                q = ntpath.normpath(q)
                drive = ntpath.splitdrive(q)[0]
                return len(drive) == 2 and drive[1] == ":" and drive[0].isalpha() and not q.startswith("\\\\")
            q = os.path.normpath(q)
            return q.startswith("/") and not q.startswith("//")

        if not _local(p):
            raise reject
        real = os.path.realpath(p)
        if not _local(real):   # 软链接 / 目录联接解析后仍须是本地路径
            raise reject
        if not os.path.isfile(real):
            raise RuntimeError(f"视频文件不存在: {p}")
        if not real.lower().endswith(cls.VIDEO_EXTS):
            raise RuntimeError(f"不支持的视频格式（可用 {', '.join(cls.VIDEO_EXTS)}）")
        return real

    def start(self):
        self.path = self.validate_path(self.path)
        # cv2.VideoCapture 在 Windows 上打不开非 ASCII 路径时给出明确提示
        self._cap = cv2.VideoCapture(self.path, cv2.CAP_FFMPEG)
        if not self._cap.isOpened():
            raise RuntimeError(f"无法打开视频文件（路径需为英文且存在）: {self.path}")
        fps = self._cap.get(cv2.CAP_PROP_FPS)
        self._src_fps = fps if 1 <= fps <= 240 else float(self.req_fps or 30)
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="video-file", daemon=True)
        self._thread.start()

    def _loop(self):
        interval = 1.0 / self._src_fps
        next_t = time.perf_counter()
        last = None
        while self._running:
            ok, frame = self._cap.read()
            if not ok:
                if not self.loop:
                    self._error = "视频已播放完"
                    break
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            if self.req_width > 0 and self.req_height > 0 and frame.shape[1::-1] != (self.req_width, self.req_height):
                frame = cv2.resize(frame, (self.req_width, self.req_height), interpolation=cv2.INTER_AREA)
            next_t += interval
            delay = next_t - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            else:
                next_t = time.perf_counter()
            now_mono = time.perf_counter()
            now_wall = time.time()
            if last is not None:
                inst = 1.0 / max(1e-6, now_mono - last)
                self._fps_smooth = 0.9 * self._fps_smooth + 0.1 * inst if self._fps_smooth else inst
            last = now_mono
            with self._lock:
                self._latest_frame = frame
                self._latest_wall = now_wall
                self._latest_mono = now_mono
                self._frame_count += 1
                frame_id = self._frame_count
            with self._callback_lock:
                callback = self._record_callback
            if callback is not None:
                try:
                    callback(frame.copy(), now_wall, now_mono, frame_id)
                except Exception as exc:  # noqa: BLE001
                    self._error = f"录制投递失败: {exc}"

    def stop(self):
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

    def read(self):
        with self._lock:
            if self._latest_frame is None:
                return None, None, None, None
            return self._latest_frame.copy(), self._latest_wall, self._latest_mono, self._frame_count

    def latest_meta(self):
        with self._lock:
            return self._latest_wall, self._latest_mono, self._frame_count

    def set_record_callback(self, callback):
        with self._callback_lock:
            self._record_callback = callback

    def clear_record_callback(self):
        self.set_record_callback(None)

    def is_running(self):
        return self._running

    def info(self):
        h = w = None
        with self._lock:
            if self._latest_frame is not None:
                h, w = self._latest_frame.shape[:2]
        return {
            "kind": CAMERA_KIND_FILE,
            "path": self.path,
            "running": self._running,
            "req_width": self.req_width,
            "req_height": self.req_height,
            "req_fps": self.req_fps,
            "actual_width": w,
            "actual_height": h,
            "actual_fps": self._src_fps,
            "measured_fps": round(self._fps_smooth, 2),
            "frame_count": self._frame_count,
            "error": self._error,
        }


def list_cameras(max_index=5):
    """探测可用摄像头索引（Windows 优先 DSHOW，失败再试 MSMF）。"""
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
            found.append(i)
    return found
