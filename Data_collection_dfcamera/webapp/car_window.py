"""车机摄像头「窗口采集」后端（抓取 dtTest.exe 预览窗口）。

角色：仅用于实时预览和在线 rPPG 推理，**不作为录制视频源**。
录制视频源为 dtTest.exe 自带录制（由 dt_recorder.py 管理）。

背景
----
车机摄像头经度信 USB3 测试盒接入，只有厂家 SDK ``dtccm2.dll`` 能直接访问，而现有
SDK 是 32 位、且缺少头文件，64 位框架无法原生调用。但厂家自带的 ``dtTest.exe``
可以正常预览车机画面，因此本后端直接抓取该预览窗口的像素，接入与
``webapp.camera.CameraWorker`` 完全相同的接口::

    start() / stop() / read() / info() / is_running()
    set_record_callback() / clear_record_callback()

实现
----
纯 ``ctypes`` 调 user32/gdi32，无需 pywin32：

1. 按进程名（默认 ``dtTest.exe``）找到预览窗口；
2. 优先取面积最大的可见子窗口（通常是预览画布），否则退回主窗口客户区；
3. 用 ``PrintWindow(PW_RENDERFULLCONTENT)`` 抓图，失败或全黑时回退 ``BitBlt``；
4. 转成 BGR ``numpy`` 帧，按目标帧率在后台线程发布。

限制
----
* 需要 ``dtTest.exe`` 正在运行且窗口未最小化（被遮挡一般无妨，Windows 10 起
  PrintWindow 可渲染合成内容）；
* 这是「屏幕级」抓帧，时间戳为抓取时刻，不是传感器曝光时刻；对 rPPG 同步足够，
  但不是逐传感器帧的精确对齐。
* 若 ``dtTest.exe`` 以管理员权限运行而本进程不是，Windows UIPI 会导致抓帧失败/全黑。
* 在「仅 dtTest 录制」模式下，不保存窗口帧序列（frames/*.png），视频源为 dtTest MP4。
"""
import ctypes
import os
import subprocess
import sys
import threading
import time
from ctypes import wintypes

import numpy as np

if not sys.platform.startswith("win"):
    raise ImportError("car_window 后端仅支持 Windows。")

_user32 = ctypes.WinDLL("user32", use_last_error=True)
_gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)
_kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

_SRCCOPY = 0x00CC0020
_DIB_RGB_COLORS = 0
_BI_RGB = 0
_PW_RENDERFULLCONTENT = 0x00000002
_SW_RESTORE = 9
_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_HALFTONE = 4
_COLORONCOLOR = 3
_GA_ROOT = 2


class _RECT(ctypes.Structure):
    _fields_ = [("left", wintypes.LONG), ("top", wintypes.LONG),
                ("right", wintypes.LONG), ("bottom", wintypes.LONG)]


class _POINT(ctypes.Structure):
    _fields_ = [("x", wintypes.LONG), ("y", wintypes.LONG)]


class _BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD),
        ("biWidth", wintypes.LONG),
        ("biHeight", wintypes.LONG),
        ("biPlanes", wintypes.WORD),
        ("biBitCount", wintypes.WORD),
        ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD),
        ("biXPelsPerMeter", wintypes.LONG),
        ("biYPelsPerMeter", wintypes.LONG),
        ("biClrUsed", wintypes.DWORD),
        ("biClrImportant", wintypes.DWORD),
    ]


class _BITMAPINFO(ctypes.Structure):
    _fields_ = [("bmiHeader", _BITMAPINFOHEADER), ("bmiColors", wintypes.DWORD * 3)]


_WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

_user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(_RECT)]
_user32.GetWindowRect.restype = wintypes.BOOL
_user32.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(_RECT)]
_user32.GetClientRect.restype = wintypes.BOOL
_user32.ClientToScreen.argtypes = [wintypes.HWND, ctypes.POINTER(_POINT)]
_user32.ClientToScreen.restype = wintypes.BOOL
_user32.GetWindowDC.argtypes = [wintypes.HWND]
_user32.GetWindowDC.restype = wintypes.HDC
_user32.GetDC.argtypes = [wintypes.HWND]
_user32.GetDC.restype = wintypes.HDC
_user32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
_user32.ReleaseDC.restype = ctypes.c_int
_user32.PrintWindow.argtypes = [wintypes.HWND, wintypes.HDC, ctypes.c_uint]
_user32.PrintWindow.restype = wintypes.BOOL
_user32.IsWindowVisible.argtypes = [wintypes.HWND]
_user32.IsWindowVisible.restype = wintypes.BOOL
_user32.IsIconic.argtypes = [wintypes.HWND]
_user32.IsIconic.restype = wintypes.BOOL
_user32.IsWindow.argtypes = [wintypes.HWND]
_user32.IsWindow.restype = wintypes.BOOL
_user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
_user32.ShowWindow.restype = wintypes.BOOL
_user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
_user32.GetWindowThreadProcessId.restype = wintypes.DWORD
_user32.EnumWindows.argtypes = [_WNDENUMPROC, wintypes.LPARAM]
_user32.EnumWindows.restype = wintypes.BOOL
_user32.EnumChildWindows.argtypes = [wintypes.HWND, _WNDENUMPROC, wintypes.LPARAM]
_user32.EnumChildWindows.restype = wintypes.BOOL
_user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
_user32.GetWindowTextLengthW.restype = ctypes.c_int
_user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
_user32.GetWindowTextW.restype = ctypes.c_int
_user32.WindowFromPoint.argtypes = [_POINT]
_user32.WindowFromPoint.restype = wintypes.HWND
_user32.GetAncestor.argtypes = [wintypes.HWND, ctypes.c_uint]
_user32.GetAncestor.restype = wintypes.HWND

_gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
_gdi32.CreateCompatibleDC.restype = wintypes.HDC
_gdi32.CreateCompatibleBitmap.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int]
_gdi32.CreateCompatibleBitmap.restype = wintypes.HBITMAP
_gdi32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
_gdi32.SelectObject.restype = wintypes.HGDIOBJ
_gdi32.BitBlt.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                          ctypes.c_int, wintypes.HDC, ctypes.c_int, ctypes.c_int,
                          wintypes.DWORD]
_gdi32.BitBlt.restype = wintypes.BOOL
_gdi32.GetDIBits.argtypes = [wintypes.HDC, wintypes.HBITMAP, ctypes.c_uint, ctypes.c_uint,
                             ctypes.c_void_p, ctypes.POINTER(_BITMAPINFO), ctypes.c_uint]
_gdi32.GetDIBits.restype = ctypes.c_int
_gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
_gdi32.DeleteObject.restype = wintypes.BOOL
_gdi32.DeleteDC.argtypes = [wintypes.HDC]
_gdi32.DeleteDC.restype = wintypes.BOOL
_gdi32.SetStretchBltMode.argtypes = [wintypes.HDC, ctypes.c_int]
_gdi32.SetStretchBltMode.restype = ctypes.c_int
_gdi32.StretchBlt.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                              ctypes.c_int, wintypes.HDC, ctypes.c_int, ctypes.c_int,
                              ctypes.c_int, ctypes.c_int, wintypes.DWORD]
_gdi32.StretchBlt.restype = wintypes.BOOL

_kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
_kernel32.OpenProcess.restype = wintypes.HANDLE
_kernel32.QueryFullProcessImageNameW.argtypes = [wintypes.HANDLE, wintypes.DWORD,
                                                 wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD)]
_kernel32.QueryFullProcessImageNameW.restype = wintypes.BOOL
_kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
_kernel32.CloseHandle.restype = wintypes.BOOL

_DEFAULT_PROCESSES = ("dtTest.exe", "dtTeste.exe")

_dpi_ready = False


def _ensure_dpi_aware():
    global _dpi_ready
    if _dpi_ready:
        return
    _dpi_ready = True
    try:
        _user32.SetProcessDPIAware()
    except Exception:  # noqa: BLE001
        pass


def _process_image_path(hwnd):
    """返回窗口所属进程的完整 exe 路径（失败返回 None）。"""
    pid = wintypes.DWORD()
    _user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    if not pid.value:
        return None
    handle = _kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid.value)
    if not handle:
        return None
    try:
        buf = ctypes.create_unicode_buffer(1024)
        size = wintypes.DWORD(len(buf))
        if _kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
            return buf.value
    finally:
        _kernel32.CloseHandle(handle)
    return None


def _process_name(hwnd):
    pid = wintypes.DWORD()
    _user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    if not pid.value:
        return None
    handle = _kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid.value)
    if not handle:
        return None
    try:
        buf = ctypes.create_unicode_buffer(1024)
        size = wintypes.DWORD(len(buf))
        if _kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
            return os.path.basename(buf.value)
    finally:
        _kernel32.CloseHandle(handle)
    return None


def _window_rect(hwnd):
    rect = _RECT()
    if not _user32.GetWindowRect(hwnd, ctypes.byref(rect)):
        return None
    return rect


def _rect_size(rect):
    return max(0, rect.right - rect.left), max(0, rect.bottom - rect.top)


def _client_origin_offset(hwnd, rect):
    """客户区左上角相对窗口左上角的偏移。"""
    pt = _POINT(0, 0)
    if not _user32.ClientToScreen(hwnd, ctypes.byref(pt)):
        return 0, 0
    return pt.x - rect.left, pt.y - rect.top


def find_windows(processes=_DEFAULT_PROCESSES):
    """返回匹配进程名的顶层窗口句柄列表（按可见、面积降序）。"""
    wanted = {p.lower() for p in processes}
    found = []

    @_WNDENUMPROC
    def _cb(hwnd, _lparam):
        if not _user32.IsWindowVisible(hwnd):
            return True
        name = _process_name(hwnd)
        if name and name.lower() in wanted:
            rect = _window_rect(hwnd)
            if rect is not None:
                w, h = _rect_size(rect)
                if w > 0 and h > 0:
                    found.append((w * h, hwnd))
        return True

    _user32.EnumWindows(_cb, 0)
    found.sort(key=lambda t: t[0], reverse=True)
    return [hwnd for _area, hwnd in found]


def find_dtTest_exe(search_root=None):
    """在工程/工作区里查找 dtTest.exe（用于自动启动）。"""
    roots = [search_root] if search_root else []
    here = os.path.dirname(os.path.abspath(__file__))
    project = os.path.dirname(here)
    roots += [project, os.path.dirname(project)]
    skip = {".git", ".venv", "__pycache__", "node_modules", "data", "models"}
    for root in roots:
        if not root or not os.path.isdir(root):
            continue
        for current, dirs, files in os.walk(root):
            dirs[:] = [d for d in dirs if d not in skip]
            for name in _DEFAULT_PROCESSES:
                if name in files:
                    return os.path.join(current, name)
    return None


def _pick_preview_child(parent):
    """在顶层窗口里找面积最大的可见子窗口，且面积需占客户区一定比例。"""
    parent_rect = _window_rect(parent)
    if parent_rect is None:
        return None, None
    pw, ph = _rect_size(parent_rect)
    best = [0, None, None]

    @_WNDENUMPROC
    def _cb(hwnd, _lparam):
        if hwnd == parent or not _user32.IsWindowVisible(hwnd):
            return True
        rect = _window_rect(hwnd)
        if rect is None:
            return True
        w, h = _rect_size(rect)
        if w <= 0 or h <= 0:
            return True
        area = w * h
        if area > best[0]:
            best[0], best[1], best[2] = area, hwnd, (w, h)
        return True

    _user32.EnumChildWindows(parent, _cb, 0)
    if best[1] is not None and pw * ph > 0 and best[0] >= 0.25 * pw * ph:
        return best[1], None
    return None, (pw, ph)


class CarWindowCamera:
    """抓取 dtTest.exe 预览窗口，接口与 webapp.camera.CameraWorker 一致。"""

    def __init__(self, index=0, width=640, height=480, fps=30,
                 process=None, title=None, crop=None, auto_launch=False,
                 focus_window=True, method="auto"):
        self.index = int(index)
        self.req_width = int(width)
        self.req_height = int(height)
        self.req_fps = max(1, int(fps))
        self.processes = (process,) if process else _DEFAULT_PROCESSES
        self.title = title
        self.crop = tuple(crop) if crop else None
        self.auto_launch = bool(auto_launch)
        self.focus_window = bool(focus_window)
        self.method = method  # auto | printwindow | bitblt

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
        self._hwnd = None
        self._crop_rect = self.crop
        self._actual_size = (None, None)
        self._native_size = (None, None)
        self._uniform_frames = 0
        self._frozen_frames = 0       # 连续相同帧计数
        self._prev_frame_hash = None  # 上一帧哈希，用于检测画面冻结
        self._frozen_threshold = 30   # 连续相同帧超过此阈值则警告
        self._launched = False
        self._gdi = None       # 复用的输出尺寸 GDI 表面
        self._gdi_full = None  # 复用的全窗口尺寸 GDI 表面（PrintWindow 中间态）
        self._method_used = None

    # ---- 窗口定位 ----
    def _resolve_window(self, timeout=6.0):
        deadline = time.time() + timeout
        first = True
        while True:
            hwnds = find_windows(self.processes)
            if hwnds:
                parent = hwnds[0]
                if self.title:
                    for h in hwnds:
                        if self._window_text(h).find(self.title) >= 0:
                            parent = h
                            break
                if _user32.IsIconic(parent) and self.focus_window:
                    _user32.ShowWindow(parent, _SW_RESTORE)
                    time.sleep(0.3)
                child, parent_size = _pick_preview_child(parent)
                if child is not None:
                    self._hwnd = child
                    self._crop_rect = self.crop
                    return
                # 退回主窗口客户区
                self._hwnd = parent
                if self.crop:
                    self._crop_rect = self.crop
                else:
                    rect = _window_rect(parent)
                    dx, dy = _client_origin_offset(parent, rect) if rect else (0, 0)
                    crect = _RECT()
                    _user32.GetClientRect(parent, ctypes.byref(crect))
                    cw, ch = _rect_size(crect)
                    self._crop_rect = (dx, dy, cw, ch)
                return
            if first and self.auto_launch and not self._launched:
                self._launch_dtTest()
                self._launched = True
                first = False
            if time.time() >= deadline:
                raise RuntimeError(
                    f"未找到 {'/'.join(self.processes)} 预览窗口。"
                    "请先手动打开厂家测试软件并让车机摄像头出画，或确认进程名。"
                )
            time.sleep(0.3)

    def _launch_dtTest(self):
        exe = find_dtTest_exe()
        if not exe:
            return
        try:
            creationflags = 0x00000008 if sys.platform.startswith("win") else 0  # DETACHED_PROCESS
            subprocess.Popen([exe], cwd=os.path.dirname(exe), creationflags=creationflags)
        except OSError:
            pass

    @staticmethod
    def _window_text(hwnd):
        length = _user32.GetWindowTextLengthW(hwnd)
        buf = ctypes.create_unicode_buffer(length + 1)
        _user32.GetWindowTextW(hwnd, buf, length + 1)
        return buf.value

    # ---- 抓帧 ----
    def _make_surface(self, w, h):
        screen_dc = _user32.GetDC(0)
        if not screen_dc:
            return None
        try:
            mem_dc = _gdi32.CreateCompatibleDC(screen_dc)
            bitmap = _gdi32.CreateCompatibleBitmap(screen_dc, w, h)
        finally:
            _user32.ReleaseDC(0, screen_dc)
        if not mem_dc or not bitmap:
            self._free_surface({"mem_dc": mem_dc, "bitmap": bitmap, "old": None})
            return None
        old = _gdi32.SelectObject(mem_dc, bitmap)
        return {
            "w": w, "h": h, "mem_dc": mem_dc, "bitmap": bitmap, "old": old,
            "buf": ctypes.create_string_buffer(w * h * 4),
        }

    @staticmethod
    def _free_surface(cache):
        if not cache:
            return
        try:
            if cache.get("old"):
                _gdi32.SelectObject(cache["mem_dc"], cache["old"])
            if cache.get("bitmap"):
                _gdi32.DeleteObject(cache["bitmap"])
            if cache.get("mem_dc"):
                _gdi32.DeleteDC(cache["mem_dc"])
        except Exception:  # noqa: BLE001
            pass

    def _ensure_surface(self, w, h):
        """复用输出尺寸的内存 DC / 位图 / 缓冲。"""
        cache = self._gdi
        if cache is not None and cache["w"] == w and cache["h"] == h:
            return cache
        self._free_surface(self._gdi)
        self._gdi = self._make_surface(w, h)
        return self._gdi

    def _ensure_full_surface(self, w, h):
        """PrintWindow 需要全尺寸中间表面，按窗口尺寸复用。"""
        cache = self._gdi_full
        if cache is not None and cache["w"] == w and cache["h"] == h:
            return cache
        self._free_surface(self._gdi_full)
        self._gdi_full = self._make_surface(w, h)
        return self._gdi_full

    def _release_surface(self):
        self._free_surface(self._gdi)
        self._free_surface(self._gdi_full)
        self._gdi = None
        self._gdi_full = None

    def _is_unoccluded(self, hwnd):
        """目标窗口在其区域上方是否可见（未被其它窗口遮挡）。"""
        rect = _window_rect(hwnd)
        if rect is None:
            return False
        target_root = _user32.GetAncestor(hwnd, _GA_ROOT)
        w = rect.right - rect.left
        h = rect.bottom - rect.top
        pts = (
            (rect.left + w // 2, rect.top + h // 2),
            (rect.left + w // 4, rect.top + h // 4),
            (rect.left + 3 * w // 4, rect.top + 3 * h // 4),
        )
        for x, y in pts:
            top = _user32.WindowFromPoint(_POINT(x, y))
            if top and _user32.GetAncestor(top, _GA_ROOT) == target_root:
                return True
        return False

    def _capture(self):
        hwnd = self._hwnd
        if not hwnd or not _user32.IsWindow(hwnd):
            return None
        rect = _window_rect(hwnd)
        if rect is None:
            return None
        sx, sy = rect.left, rect.top
        w, h = _rect_size(rect)
        if w <= 0 or h <= 0:
            return None

        # 源裁剪区域（窗口坐标系）
        if self._crop_rect:
            cx, cy, cw, ch = (int(v) for v in self._crop_rect)
            cx = max(0, min(cx, w - 1))
            cy = max(0, min(cy, h - 1))
            cw = max(1, min(cw, w - cx))
            ch = max(1, min(ch, h - cy))
        else:
            cx, cy, cw, ch = 0, 0, w, h

        tw = self.req_width if self.req_width > 0 else cw
        th = self.req_height if self.req_height > 0 else ch

        surface = self._ensure_surface(tw, th)
        if surface is None:
            return None
        out_dc = surface["mem_dc"]

        method = self.method
        if method == "auto":
            method = "printwindow"
            self.method = method

        drawn = False
        if method == "bitblt":
            screen_dc = _user32.GetDC(0)
            if screen_dc:
                try:
                    drawn = bool(_gdi32.StretchBlt(out_dc, 0, 0, tw, th, screen_dc,
                                                   sx + cx, sy + cy, cw, ch, _SRCCOPY))
                finally:
                    _user32.ReleaseDC(0, screen_dc)
        if not drawn:
            full = self._ensure_full_surface(w, h)
            if full is None:
                return None
            full_dc = full["mem_dc"]
            ok = bool(_user32.PrintWindow(hwnd, full_dc, _PW_RENDERFULLCONTENT))
            if not ok:
                win_dc = _user32.GetWindowDC(hwnd)
                if not win_dc:
                    return None
                try:
                    _gdi32.BitBlt(full_dc, 0, 0, w, h, win_dc, 0, 0, _SRCCOPY)
                finally:
                    _user32.ReleaseDC(hwnd, win_dc)
            _gdi32.StretchBlt(out_dc, 0, 0, tw, th, full_dc, cx, cy, cw, ch, _SRCCOPY)

        bmi = _BITMAPINFO()
        bmi.bmiHeader.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
        bmi.bmiHeader.biWidth = tw
        bmi.bmiHeader.biHeight = -th  # 自上而下
        bmi.bmiHeader.biPlanes = 1
        bmi.bmiHeader.biBitCount = 32
        bmi.bmiHeader.biCompression = _BI_RGB
        lines = _gdi32.GetDIBits(out_dc, surface["bitmap"], 0, th, surface["buf"],
                                 ctypes.byref(bmi), _DIB_RGB_COLORS)
        if lines == 0:
            return None
        arr = np.frombuffer(surface["buf"], dtype=np.uint8).reshape(th, tw, 4)
        frame = np.ascontiguousarray(arr[:, :, :3])
        self._native_size = (cw, ch)
        self._actual_size = (tw, th)
        return frame

    def _is_uniform(self, frame):
        if frame.size == 0:
            return True
        sample = frame[:: max(1, frame.shape[0] // 32), :: max(1, frame.shape[1] // 32)]
        return float(sample.std()) < 1.0

    # ---- 生命周期 ----
    def start(self):
        if self._running:
            return
        _ensure_dpi_aware()
        self._resolve_window()
        frame = self._capture()
        if frame is None:
            raise RuntimeError("已找到预览窗口但无法抓取画面（可能被最小化或权限不足）。")
        if self._is_uniform(frame):
            self._uniform_frames += 1
            self._error = (
                "抓到的画面为纯色/黑屏：可能是窗口被最小化、被独占渲染，"
                "或 dtTest.exe 以管理员权限运行。请保持预览窗口可见。"
            )
        now_mono = time.perf_counter()
        now_wall = time.time()
        self._frozen_frames = 0
        self._prev_frame_hash = None
        self._error = None
        with self._lock:
            self._latest_frame = frame
            self._latest_wall = now_wall
            self._latest_mono = now_mono
            self._frame_count = 1
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="car-window-worker", daemon=True)
        self._thread.start()

    def _loop(self):
        period = 1.0 / self.req_fps
        last = time.perf_counter()
        frozen_hash = None
        frozen_count = 0
        check_i = 0
        while self._running:
            started = time.perf_counter()
            frame = self._capture()
            if frame is None:
                self._error = "抓取预览窗口失败（窗口可能已关闭）。"
                time.sleep(0.05)
                continue

            # 冻结检测：每30帧用行均值快速比对（避免 tobytes/hash 开销）
            check_i += 1
            if check_i >= 30:
                check_i = 0
                row_mean = frame.mean(axis=1).tobytes()
                h = hash(row_mean)
                if frozen_hash is not None and h == frozen_hash:
                    frozen_count += 1
                    if frozen_count >= 2:
                        self._error = "画面冻结：dtTest 预览窗口可能已丢失摄像头信号。"
                        time.sleep(period)
                        continue
                else:
                    frozen_count = 0
                    self._error = None
                frozen_hash = h

            now_mono = time.perf_counter()
            now_wall = time.time()
            dt = max(1e-6, now_mono - last)
            last = now_mono
            self._fps_smooth = 0.9 * self._fps_smooth + 0.1 / dt if self._fps_smooth else 1.0 / dt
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
                    callback(frame, now_wall, now_mono, frame_id)
                except Exception as exc:  # noqa: BLE001
                    self._error = f"录制投递失败: {exc}"
            elapsed = time.perf_counter() - started
            if elapsed < period:
                time.sleep(period - elapsed)

    def stop(self):
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None
        self._release_surface()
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
        """只取时间戳/帧号（不拷贝帧），供引擎判重，避免空转时反复拷贝大图。"""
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
        aw, ah = self._actual_size
        nw, nh = self._native_size
        return {
            "kind": "car_window",
            "index": self.index,
            "running": self._running,
            "req_width": self.req_width,
            "req_height": self.req_height,
            "req_fps": self.req_fps,
            "actual_width": aw,
            "actual_height": ah,
            "native_width": nw,
            "native_height": nh,
            "actual_fps": self.req_fps,
            "measured_fps": round(self._fps_smooth, 2),
            "frame_count": self._frame_count,
            "error": self._error,
            "capture_method": self._method_used or self.method,
            "hwnd": int(self._hwnd) if self._hwnd else None,
        }
