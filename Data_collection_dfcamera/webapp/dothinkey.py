"""度信(DOTHINKEY)车机摄像头接入后端。

背景
----
车机自带摄像头通过度信 USB3 测试盒 + 自有内核驱动(dtusb3.sys, VID_04B4&PID_DB30)
接入电脑，**不是标准 UVC 摄像头**，因此 OpenCV / ``cv2.VideoCapture`` 看不到它。
访问它必须通过厂家 SDK：``dtccm2.dll``。

本模块把该 SDK 封装成与 ``webapp.camera.CameraWorker`` 完全相同的接口::

    start() / stop() / read() / info() / is_running()
    set_record_callback() / clear_record_callback()

这样 ``Engine`` 下游的推理、预览、录制、时间戳对齐逻辑无需改动，车机视频即可与
CMS50E 血氧仪 / Polar OH1 等设备走同一套单调时钟同步链路。

当前状态
--------
1. **位数不匹配**：随测试软件提供的 ``dtccm2.dll`` 是 **32 位(x86)**，而本框架运行在
   64 位 Python 上，64 位进程无法加载 32 位 DLL（WinError 193）。原生接入需要二者之一：

   * 向度信索取 **64 位** ``dtccm2.dll``（最省事），或
   * 用一个 **32 位辅助进程**（bridge）加载现有 32 位 SDK 抓帧，再通过本机 socket /
     共享内存把帧交给 64 位框架。见 ``webapp/dothinkey_bridge.py``（待实现）。

2. **缺少函数原型**：``dtccm2.dll`` 的 C 函数签名（参数类型、调用约定、结构体布局）
   **未随测试软件提供**，不能安全地凭猜测调用（错误 ABI 会导致进程崩溃）。请提供厂家
   SDK 里的 ``dtccm2.h``（函数原型 / 结构体定义）与官方示例代码。

在拿到 64 位 SDK 之前，可先用 ``webapp/car_window.py`` 的「窗口采集」后端：它抓取厂家
``dtTest.exe`` 的预览窗口，已能接入现有录制/同步链路（前端来源选「车机摄像头(窗口采集)」）。

请把上述文件放到 ``Data_collection/vendor/dothinkey/`` 下，然后按头文件填写本模块的
``SDK_PROTOTYPES`` 并实现 ``_open_device`` / ``_start_stream`` / ``_grab_once`` /
``_close_device`` 中的调用（函数名已在下方列出），即可启用原生采集。

已知 ``dtccm2.dll`` 导出且与本功能相关的函数（来自 PE 导出表）::

    EnumerateDevice, OpenDevice, CloseDevice
    InitDevice, InitSensor, InitSensor2
    OpenVideo, CloseVideo
    SetGrabFrameSize, SetGrabFrameSizeEx, GetGrabImageSize, CalculateGrabSize
    GrabFrame, GrabFrameEx, GrabFrameStruct, GrabFrameIsArrived, GrabFrameDirect
    SetGrabTimeout, GetTimeStamp
    DataToRGB24, DataToRGB24Ex
"""
import ctypes
import os
import struct
import sys
import threading
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_HERE)                 # .../Data_collection
_WORKSPACE_ROOT = os.path.dirname(_PROJECT_ROOT)       # .../东风-健康座舱
_VENDOR_DIR = os.path.join(_PROJECT_ROOT, "vendor", "dothinkey")
_DLL_NAME = "dtccm2.dll"

# 与本后端抓帧流程相关的 SDK 函数；填好 SDK_PROTOTYPES 后即可绑定。
REQUIRED_FUNCTIONS = [
    "EnumerateDevice",
    "OpenDevice",
    "CloseDevice",
    "InitDevice",
    "InitSensor2",
    "OpenVideo",
    "CloseVideo",
    "SetGrabFrameSize",
    "SetGrabTimeout",
    "GrabFrame",
    "GetGrabImageSize",
    "GetTimeStamp",
    "DataToRGB24",
]

# ---------------------------------------------------------------------------
# 需要按 dtccm2.h 填写的函数原型表。
#
# 键：dtccm2.dll 导出的函数名。
# 值：(参数 ctypes 类型列表, 返回类型)。
#
# 示例（占位，务必以头文件为准）::
#
#     SDK_PROTOTYPES = {
#         "EnumerateDevice": ([], ctypes.c_int),
#         "OpenDevice":      ([ctypes.c_int], ctypes.c_void_p),
#         ...
#     }
#
# 未在此表中登记的 REQUIRED_FUNCTIONS 会被视为“缺少原型”，后端在 start() 时
# 给出明确报错，而不会去调用未知 ABI 的函数。
# ---------------------------------------------------------------------------
SDK_PROTOTYPES = {}


def _iter_candidate_dll_paths():
    env = os.environ.get("DOTHINKEY_DLL")
    if env:
        yield env
    yield os.path.join(_VENDOR_DIR, _DLL_NAME)
    yield os.path.join(_HERE, _DLL_NAME)
    yield os.path.join(_PROJECT_ROOT, _DLL_NAME)
    # 兼容直接使用厂家测试软件目录里的 DLL（测试盒自带）
    for base in (_WORKSPACE_ROOT, _PROJECT_ROOT):
        if not os.path.isdir(base):
            continue
        skip = {".git", ".venv", "__pycache__", "node_modules", "models", "data"}
        for current, dirs, files in os.walk(base):
            dirs[:] = [d for d in dirs if d not in skip]
            if _DLL_NAME in files:
                yield os.path.join(current, _DLL_NAME)


def find_dll():
    """返回可用的 dtccm2.dll 路径；找不到返回 None。"""
    seen = set()
    for path in _iter_candidate_dll_paths():
        if not path:
            continue
        norm = os.path.normcase(os.path.abspath(path))
        if norm in seen:
            continue
        seen.add(norm)
        if os.path.isfile(path):
            return os.path.abspath(path)
    return None


_PE_MACHINES = {0x014c: "x86 (32-bit)", 0x8664: "x64 (64-bit)", 0xaa64: "ARM64"}


def pe_machine(path):
    """读取 PE 文件的机器类型码；失败返回 None。"""
    try:
        with open(path, "rb") as f:
            data = f.read()
    except OSError:
        return None
    if len(data) < 0x40 or data[:2] != b"MZ":
        return None
    pe = struct.unpack_from("<I", data, 0x3C)[0]
    if pe + 6 > len(data):
        return None
    return struct.unpack_from("<H", data, pe + 4)[0]


def machine_label(code):
    return _PE_MACHINES.get(code, hex(code) if code is not None else "unknown")


class _DothinkeySDK:
    """dtccm2.dll 加载器；仅绑定已在 SDK_PROTOTYPES 中登记的函数。"""

    def __init__(self):
        self.dll_path = None
        self.machine = None
        self.loaded = False
        self.ready = False
        self.load_error = None
        self.unbound = list(REQUIRED_FUNCTIONS)
        self._dll = None
        self._funcs = {}

    def load(self):
        path = find_dll()
        if path is None:
            self.load_error = (
                f"未找到 {_DLL_NAME}。请把厂家 SDK 的 {_DLL_NAME} 放到 "
                f"{_VENDOR_DIR}，或设置环境变量 DOTHINKEY_DLL 指向它。"
            )
            return self
        self.dll_path = path
        self.machine = pe_machine(path)
        py_is_64 = sys.maxsize > 2 ** 32
        if self.machine == 0x014c and py_is_64:
            self.load_error = (
                f"{path} 是 32 位 DLL，当前 Python 是 64 位，无法直接加载。"
                "请向度信索取 64 位 dtccm2.dll，或改用 32 位桥接进程方案"
                "（见 webapp/dothinkey.py 顶部说明）。"
            )
            return self
        if self.machine == 0x8664 and not py_is_64:
            self.load_error = (
                f"{path} 是 64 位 DLL，当前 Python 是 32 位，位数不匹配。"
            )
            return self
        try:
            self._dll = ctypes.WinDLL(path)
            self.loaded = True
        except OSError as exc:  # 位数不匹配 / 依赖缺失
            self.load_error = f"加载 {path} 失败: {exc}"
            return self

        bound = []
        for name, proto in SDK_PROTOTYPES.items():
            try:
                func = getattr(self._dll, name)
            except AttributeError:
                continue
            if proto:
                argtypes, restype = proto
                func.argtypes = argtypes
                func.restype = restype
            self._funcs[name] = func
            bound.append(name)
        self.unbound = [n for n in REQUIRED_FUNCTIONS if n not in self._funcs]
        self.ready = self.loaded and not self.unbound
        return self

    def get(self, name):
        return self._funcs.get(name)

    def diagnostics(self):
        return {
            "dll_path": self.dll_path,
            "dll_machine": machine_label(self.machine),
            "loaded": self.loaded,
            "ready": self.ready,
            "load_error": self.load_error,
            "required_functions": list(REQUIRED_FUNCTIONS),
            "unbound_functions": list(self.unbound),
        }


_SDK_SINGLETON = None
_SDK_LOCK = threading.Lock()


def get_sdk():
    """返回进程内共享的 SDK 实例（惰性加载）。"""
    global _SDK_SINGLETON
    with _SDK_LOCK:
        if _SDK_SINGLETON is None:
            _SDK_SINGLETON = _DothinkeySDK().load()
        return _SDK_SINGLETON


def dothinkey_available():
    """供 API/前端判断车机后端是否可用，返回诊断信息 dict。"""
    diag = get_sdk().diagnostics()
    if not diag["loaded"]:
        diag["available"] = False
        diag["message"] = diag["load_error"]
    elif not diag["ready"]:
        diag["available"] = False
        diag["message"] = (
            "已找到 dtccm2.dll，但缺少函数原型定义。请提供厂家 SDK 头文件 "
            "dtccm2.h / 示例，以完成原生接入（见 webapp/dothinkey.py 的 SDK_PROTOTYPES）。"
        )
    else:
        diag["available"] = True
        diag["message"] = "车机(度信)摄像头后端就绪。"
    return diag


class DothinkeyCamera:
    """度信车机摄像头采集线程，接口与 webapp.camera.CameraWorker 一致。

    抓帧流程（待 SDK 原型确认后实现）：
        EnumerateDevice -> OpenDevice -> InitDevice/InitSensor2
        -> SetGrabFrameSize -> OpenVideo
        -> 循环 GrabFrame/GetGrabImageSize/DataToRGB24
        -> CloseVideo -> CloseDevice

    时间戳与 CameraWorker 保持一致：wall=time.time()，mono=time.perf_counter()，
    供录制/同步链路直接复用。
    """

    def __init__(self, index=0, width=640, height=480, fps=30,
                 sensor_ini=None, dll_path=None):
        self.index = int(index)
        self.req_width = int(width)
        self.req_height = int(height)
        self.req_fps = int(fps)
        self.sensor_ini = sensor_ini
        self.dll_path = dll_path

        self._thread = None
        self._running = False
        self._lock = threading.Lock()
        self._latest_frame = None
        self._latest_wall = None
        self._latest_mono = None
        self._fps_smooth = 0.0
        self._frame_count = 0
        self._error = None
        self._record_callback = None
        self._callback_lock = threading.Lock()
        self._handle = None
        self._grab_buffer = None

    # ---- 生命周期 ----
    def start(self):
        if self._running:
            return
        if self.dll_path:
            os.environ["DOTHINKEY_DLL"] = self.dll_path
        sdk = get_sdk()
        if not sdk.loaded:
            raise RuntimeError(sdk.load_error or f"未找到 {_DLL_NAME}")
        if not sdk.ready:
            missing = ", ".join(sdk.unbound) or "全部"
            raise RuntimeError(
                "已找到 dtccm2.dll，但以下函数缺少原型定义，无法安全调用："
                f"{missing}。请提供厂家 SDK 头文件 dtccm2.h / 示例，"
                "按 webapp/dothinkey.py 的 SDK_PROTOTYPES 填写后再启用。"
            )

        self._open_device(sdk)
        self._start_stream(sdk)
        frame = self._grab_once(sdk)
        if frame is None:
            self._close_device(sdk)
            raise RuntimeError("车机摄像头已打开但无法读取首帧。")
        now_mono = time.perf_counter()
        now_wall = time.time()
        with self._lock:
            self._latest_frame = frame
            self._latest_wall = now_wall
            self._latest_mono = now_mono
            self._frame_count = 1
        self._running = True
        self._error = None
        self._thread = threading.Thread(target=self._loop, name="dothinkey-worker", daemon=True)
        self._thread.start()

    def _loop(self):
        sdk = get_sdk()
        last = time.perf_counter()
        while self._running:
            frame = self._grab_once(sdk)
            if frame is None:
                self._error = "读取车机摄像头帧失败（设备可能被 dtTest.exe 占用或断开）"
                time.sleep(0.02)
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
        try:
            self._close_device(get_sdk())
        except Exception:  # noqa: BLE001
            pass
        self.clear_record_callback()
        with self._lock:
            self._latest_frame = None

    # ---- 读取 ----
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
        return {
            "kind": "dothinkey",
            "index": self.index,
            "running": self._running,
            "req_width": self.req_width,
            "req_height": self.req_height,
            "req_fps": self.req_fps,
            "actual_width": None,
            "actual_height": None,
            "actual_fps": None,
            "measured_fps": round(self._fps_smooth, 2),
            "frame_count": self._frame_count,
            "error": self._error,
            "dll_path": get_sdk().dll_path,
        }

    # ---- SDK 抓帧实现（需按 dtccm2.h 完成）----
    def _open_device(self, sdk):
        raise NotImplementedError(
            "度信 SDK 抓帧尚未实现：请提供 dtccm2.h/示例，"
            "在 webapp/dothinkey.py 中填写 SDK_PROTOTYPES 并实现 "
            "_open_device/_start_stream/_grab_once/_close_device。"
        )

    def _start_stream(self, sdk):
        raise NotImplementedError("度信 SDK 抓帧尚未实现（_start_stream）。")

    def _grab_once(self, sdk):
        raise NotImplementedError("度信 SDK 抓帧尚未实现（_grab_once）。")

    def _close_device(self, sdk):
        self._handle = None
        self._grab_buffer = None
