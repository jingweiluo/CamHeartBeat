"""dtTest 录制编排：由框架触发厂家软件录制车机原视频，并导入会话做同步。

背景
----
窗口采集受预览窗口大小限制、且吃 CPU；而厂家 ``dtTest.exe`` 自带 MP4/H.264 录制，
画质与帧率都更好。本模块让框架在开始/结束采集时自动触发 dtTest 录制：

1. 找到 ``dtTest.exe`` 预览窗口；
2. 开始录制：优先枚举菜单发送 ``WM_COMMAND``，失败则聚焦窗口发送空格键（手册说明空格控制录制）；
3. 结束录制：触发停止，等待 mp4 落盘（大小稳定），解析文件名 ``YYYYMMDD-HHMMSS.mp4`` 得到起点时间；
4. 把 mp4 收进会话目录，供与 CMS50E / Polar OH1 的 wall/mono 时间轴对齐。

注意
----
* 触发方式依赖 dtTest 版本/焦点，**必须在真机验证**；可用 ``python -m webapp.dt_recorder --test`` 单独测试。
* 对齐精度约 ±1s（文件名秒级）+ 触发延迟，不是采样级精确；需要更高精度时可在录制中加同步动作。
* 录出的 mp4 是压缩格式，建议在 ``base.ini`` 调 ``FpsVideo=30``、``CrfRate=0``（无损）或 18。
"""
import configparser
import ctypes
import os
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from ctypes import wintypes
from datetime import datetime

from webapp.car_window import (find_windows, find_dtTest_exe, _user32, _DEFAULT_PROCESSES,
                               _WNDENUMPROC, _process_name, _process_image_path, _window_rect)

if not sys.platform.startswith("win"):
    raise ImportError("dt_recorder 仅支持 Windows。")

_user32.GetMenu.argtypes = [wintypes.HWND]
_user32.GetMenu.restype = wintypes.HANDLE
_user32.GetMenuItemCount.argtypes = [wintypes.HANDLE]
_user32.GetMenuItemCount.restype = ctypes.c_int
_user32.GetMenuStringW.argtypes = [wintypes.HANDLE, wintypes.UINT, wintypes.LPWSTR,
                                   ctypes.c_int, wintypes.UINT]
_user32.GetMenuStringW.restype = ctypes.c_int
_user32.GetMenuItemID.argtypes = [wintypes.HANDLE, ctypes.c_int]
_user32.GetMenuItemID.restype = wintypes.UINT
_user32.GetMenuState.argtypes = [wintypes.HANDLE, wintypes.UINT, wintypes.UINT]
_user32.GetMenuState.restype = wintypes.UINT
_user32.GetSubMenu.argtypes = [wintypes.HANDLE, ctypes.c_int]
_user32.GetSubMenu.restype = wintypes.HANDLE
_user32.SendMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
_user32.SendMessageW.restype = wintypes.LPARAM
_user32.SetForegroundWindow.argtypes = [wintypes.HWND]
_user32.SetForegroundWindow.restype = wintypes.BOOL
_user32.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
_user32.PostMessageW.restype = wintypes.BOOL
_user32.GetClassNameW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
_user32.GetClassNameW.restype = ctypes.c_int
_user32.IsWindowEnabled.argtypes = [wintypes.HWND]
_user32.IsWindowEnabled.restype = wintypes.BOOL
_user32.GetParent.argtypes = [wintypes.HWND]
_user32.GetParent.restype = wintypes.HWND
_user32.GetDlgCtrlID.argtypes = [wintypes.HWND]
_user32.GetDlgCtrlID.restype = ctypes.c_int
_user32.SetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPCWSTR]
_user32.SetWindowTextW.restype = wintypes.BOOL

# dtTest Video 对话框的 Edit 控件 ID（本版本 V3.0.0.55）
_VIDEO_EDIT_PATH = 1369
_VIDEO_EDIT_FPS = 1370
_VIDEO_EDIT_CRF = 1371
_user32.GetCursorPos.argtypes = [ctypes.POINTER(wintypes.POINT)]
_user32.GetCursorPos.restype = wintypes.BOOL
_user32.SetCursorPos.argtypes = [ctypes.c_int, ctypes.c_int]
_user32.SetCursorPos.restype = wintypes.BOOL
_user32.mouse_event.argtypes = [wintypes.DWORD, wintypes.DWORD, wintypes.DWORD,
                                wintypes.DWORD, ctypes.c_void_p]
_user32.mouse_event.restype = None

_MOUSEEVENTF_LEFTDOWN = 0x0002
_MOUSEEVENTF_LEFTUP = 0x0004


def _window_text(hwnd):
    buf = ctypes.create_unicode_buffer(512)
    _user32.GetWindowTextW(hwnd, buf, 512)
    return buf.value


def _window_class(hwnd):
    buf = ctypes.create_unicode_buffer(256)
    _user32.GetClassNameW(hwnd, buf, 256)
    return buf.value


def _real_click(x, y):
    """把鼠标移到 (x, y) 并点击左键，随后恢复原光标位置。"""
    old = wintypes.POINT()
    has_old = bool(_user32.GetCursorPos(ctypes.byref(old)))
    _user32.SetCursorPos(int(x), int(y))
    time.sleep(0.05)
    _user32.mouse_event(_MOUSEEVENTF_LEFTDOWN, 0, 0, 0, None)
    time.sleep(0.03)
    _user32.mouse_event(_MOUSEEVENTF_LEFTUP, 0, 0, 0, None)
    time.sleep(0.05)
    if has_old:
        _user32.SetCursorPos(old.x, old.y)
    return True



class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [("wVk", wintypes.WORD), ("wScan", wintypes.WORD),
                ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD),
                ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong))]


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG),
                ("mouseData", wintypes.DWORD), ("dwFlags", wintypes.DWORD),
                ("time", wintypes.DWORD), ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong))]


class _HARDWAREINPUT(ctypes.Structure):
    _fields_ = [("uMsg", wintypes.DWORD), ("wParamL", wintypes.WORD),
                ("wParamH", wintypes.WORD)]


class _INPUTunion(ctypes.Union):
    _fields_ = [("mi", _MOUSEINPUT), ("ki", _KEYBDINPUT), ("hi", _HARDWAREINPUT)]


class _INPUT(ctypes.Structure):
    _fields_ = [("type", wintypes.DWORD), ("u", _INPUTunion)]


_INPUT_KEYBOARD = 1
_KEYEVENTF_KEYUP = 0x0002
_VK_SPACE = 0x20
_WM_COMMAND = 0x0111
_BM_CLICK = 0x00F5
_MF_BYPOSITION = 0x0400
_MF_BYCOMMAND = 0x0000
_MF_STRING = 0x0000

_START_HINTS = ("开始录制", "开始录像", "录制视频", "开始录", "录像", "开始",
                "startvideorecord", "startrecord", "start", "record", "video")
_STOP_HINTS = ("停止录制", "停止录像", "结束录制", "停止录", "停止", "结束",
               "stopvideorecord", "stoprecord", "stop", "end")


def _normalize(text):
    return "".join(ch for ch in (text or "").lower() if ch not in " &.\t\r\n")


def _match_action(text, action):
    norm = _normalize(text)
    if action == "start":
        return any(h in norm for h in _START_HINTS) and not any(h in norm for h in _STOP_HINTS)
    return any(h in norm for h in _STOP_HINTS)


def _iter_menu_items_with_hmenu(hmenu, depth=0, path=""):
    """与 _iter_menu_items 相同，但额外 yield hmenu 句柄。"""
    count = _user32.GetMenuItemCount(hmenu)
    if count <= 0:
        return
    for pos in range(count):
        buf = ctypes.create_unicode_buffer(256)
        _user32.GetMenuStringW(hmenu, pos, buf, 256, _MF_BYPOSITION | _MF_STRING)
        label = buf.value
        item_id = _user32.GetMenuItemID(hmenu, pos)
        sub = _user32.GetSubMenu(hmenu, pos)
        full = f"{path}/{label}" if path else label
        if sub:
            yield from _iter_menu_items_with_hmenu(sub, depth + 1, full)
        elif item_id not in (0, 0xFFFFFFFF):
            yield hmenu, item_id, label, full


def _is_recording_by_menu(hwnd):
    """检查 dtTest 菜单状态判断是否已在录制。

    如果"开始录制"菜单项被灰掉（MF_GRAYED），说明正在录制中。
    """
    hmenu = _user32.GetMenu(hwnd)
    if not hmenu:
        return False
    for h, item_id, label, full in _iter_menu_items_with_hmenu(hmenu):
        norm = _normalize(label) or _normalize(full)
        if any(h in norm for h in _START_HINTS):
            # 检查菜单项是否被禁用（MF_GRAYED = 0x0001）
            state = _user32.GetMenuState(h, item_id & 0xFFFF, _MF_BYCOMMAND)
            if state & 0x0001:  # MF_GRAYED
                return True
    return False


def _iter_menu_items(hmenu, depth=0, path=""):
    count = _user32.GetMenuItemCount(hmenu)
    if count <= 0:
        return
    for pos in range(count):
        buf = ctypes.create_unicode_buffer(256)
        _user32.GetMenuStringW(hmenu, pos, buf, 256, _MF_BYPOSITION | _MF_STRING)
        label = buf.value
        item_id = _user32.GetMenuItemID(hmenu, pos)
        sub = _user32.GetSubMenu(hmenu, pos)
        full = f"{path}/{label}" if path else label
        if sub:
            yield from _iter_menu_items(sub, depth + 1, full)
        elif item_id not in (0, 0xFFFFFFFF):
            yield item_id, label, full


def read_video_config(exe_path):
    """从 dtTest 的 base.ini 读取 [SetttingVideo]，返回 dict(path, fps, crf)。"""
    exe_dir = os.path.dirname(os.path.abspath(exe_path))
    cfg = {"path": None, "fps": None, "crf": None, "ini": None}
    ini = os.path.join(exe_dir, "base.ini")
    if not os.path.isfile(ini):
        return cfg
    cp = configparser.ConfigParser(strict=False)
    for enc in ("utf-8-sig", "utf-8", "gbk", "utf-16", None):
        try:
            cp.read(ini, encoding=enc)
            break
        except Exception:  # noqa: BLE001
            continue
    if cp.has_section("SetttingVideo"):
        cfg["ini"] = ini
        cfg["path"] = cp.get("SetttingVideo", "PathVideo", fallback=None)
        cfg["fps"] = cp.get("SetttingVideo", "FpsVideo", fallback=None)
        cfg["crf"] = cp.get("SetttingVideo", "CrfRate", fallback=None)
    return cfg


def _read_text(path):
    for enc in ("utf-8-sig", "gbk", "utf-16", "latin-1"):
        try:
            with open(path, "r", encoding=enc) as f:
                return f.read(), enc
        except (UnicodeError, OSError):
            continue
    return None, None


def ensure_video_config(exe_path, fps=30, crf=None):
    """把 dtTest base.ini 的 [SetttingVideo] 录制帧率改成 fps（可选 CrfRate）。

    采用逐行替换，尽量不破坏原文件格式/注释。dtTest 可能只在启动时读取该文件，
    若修改后帧率没变，请重启 dtTest。返回 dict(changed, fps, crf, ini)。
    """
    result = {"ini": None, "changed": False, "fps": fps, "crf": crf}
    if not exe_path:
        return result
    ini = os.path.join(os.path.dirname(os.path.abspath(exe_path)), "base.ini")
    if not os.path.isfile(ini):
        return result
    result["ini"] = ini
    text, enc = _read_text(ini)
    if text is None:
        result["error"] = "base.ini 读取失败"
        return result

    lines = text.splitlines()
    section = None
    seen_fps = seen_crf = False
    out = []
    insert_at = None
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            if section == "setttingvideo" and not (seen_fps and (crf is None or seen_crf)):
                insert_at = len(out)
            section = stripped[1:-1].strip().lower()
            out.append(line)
            continue
        if section == "setttingvideo":
            key = stripped.split("=", 1)[0].strip().lower() if "=" in stripped else ""
            if key == "fpsvideo":
                out.append(f"FpsVideo={int(fps)}")
                seen_fps = True
                continue
            if key == "crfrate" and crf is not None:
                out.append(f"CrfRate={int(crf)}")
                seen_crf = True
                continue
        out.append(line)
    if section == "setttingvideo" and not (seen_fps and (crf is None or seen_crf)):
        insert_at = len(out)

    if not seen_fps:
        add = [f"FpsVideo={int(fps)}"]
        if crf is not None and not seen_crf:
            add.append(f"CrfRate={int(crf)}")
        pos = insert_at if insert_at is not None else len(out)
        out[pos:pos] = add
    elif crf is not None and not seen_crf:
        pos = insert_at if insert_at is not None else len(out)
        out[pos:pos] = [f"CrfRate={int(crf)}"]

    new_text = "\n".join(out)
    if text.endswith("\n"):
        new_text += "\n"
    if new_text != text:
        try:
            # utf-8-sig 读取会剥离 BOM，写回时用 utf-8 避免再插入 BOM（否则 configparser 读不到首节）
            write_enc = "utf-8" if enc in ("utf-8-sig", None) else enc
            with open(ini, "w", encoding=write_enc, newline="") as f:
                f.write(new_text)
            result["changed"] = True
        except OSError as exc:
            result["error"] = str(exc)
    return result


def _parse_mp4_start(name):
    """从 YYYYMMDD-HHMMSS.mp4 解析开始时间（本地时间，返回 epoch 秒）。"""
    base = os.path.splitext(name)[0]
    for fmt in ("%Y%m%d-%H%M%S", "%Y%m%d_%H%M%S"):
        try:
            return datetime.strptime(base, fmt).timestamp()
        except ValueError:
            continue
    return None


def eval_fps_str(fps_str):
    """将 ffprobe 的 fps 字符串（如 "30/1" 或 "60000/1001"）转为浮点数。"""
    if not fps_str:
        return None
    try:
        if "/" in fps_str:
            num, den = fps_str.split("/")
            den = float(den)
            return float(num) / den if den != 0 else None
        return float(fps_str)
    except (ValueError, ZeroDivisionError):
        return None


def _find_ffmpeg():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:  # noqa: BLE001
        return shutil.which("ffmpeg")


def probe_video(path):
    """读取视频的 fps / 帧数 / 时长 / 分辨率；失败返回空值。"""
    out = {"fps": None, "frame_count": None, "duration": None, "width": None, "height": None}
    try:
        import cv2
        cap = cv2.VideoCapture(path)
        if cap.isOpened():
            fps = cap.get(cv2.CAP_PROP_FPS)
            fc = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            out["fps"] = fps or None
            out["frame_count"] = fc or None
            out["width"] = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or None
            out["height"] = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or None
            if out["fps"] and fc:
                out["duration"] = round(fc / out["fps"], 3)
        cap.release()
    except Exception:  # noqa: BLE001
        pass
    return out


def extract_frame_timestamps(path):
    """使用 ffprobe 提取视频每帧的 PTS 时间戳（秒）。

    返回 [(frame_idx, pts_seconds), ...]。用于精确对齐 dtTest 视频帧与生理数据。
    失败返回空列表。
    """
    exe = _find_ffmpeg()
    if not exe:
        return []
    cmd = [
        exe, "-v", "quiet", "-select_streams", "v:0",
        "-show_entries", "frame=pts_time,pkt_pts_time,pkt_duration_time,pts_time",
        "-of", "csv=p=0", path,
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120,
                                creationflags=0x08000000 if sys.platform.startswith("win") else 0)
        if result.returncode != 0 or not result.stdout.strip():
            return []
        frames = []
        for line in result.stdout.strip().splitlines():
            parts = line.strip().split(",")
            if len(parts) >= 2:
                try:
                    idx = int(parts[0])
                    pts = float(parts[1])
                    frames.append((idx, pts))
                except (ValueError, IndexError):
                    continue
        return frames
    except Exception:  # noqa: BLE001
        return []


def get_video_anchor_info(path):
    """获取视频的精确时间锚点信息。

    返回 dict 包含：
    - start_time_ffprobe: ffprobe 解析的首帧 PTS（秒）
    - first_frame_pts: 第一帧的 PTS 时间戳
    - fps: 视频帧率
    - frame_count: 总帧数
    - duration: 时长
    - frame_timestamps: 每帧时间戳列表（如果 ffprobe 可用）
    
    这些信息用于精确计算 dtTest 视频与 CMS50E PPG 的时钟偏移。
    """
    info = probe_video(path)
    result = {
        "fps": info.get("fps"),
        "frame_count": info.get("frame_count"),
        "duration": info.get("duration"),
        "width": info.get("width"),
        "height": info.get("height"),
        "ffprobe_start_pts": None,
        "frame_timestamps": [],
    }
    
    # 使用 ffprobe 提取首帧 PTS
    exe = _find_ffmpeg()
    if exe and path and os.path.isfile(path):
        cmd = [
            exe, "-v", "quiet", "-select_streams", "v:0",
            "-show_entries", "stream=avg_frame_rate,r_frame_rate,nb_frames,duration",
            "-of", "json", path,
        ]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=30,
                               creationflags=0x08000000 if sys.platform.startswith("win") else 0)
            if r.returncode == 0:
                import json as _json
                json_data = _json.loads(r.stdout)
                if "streams" in json_data and json_data["streams"]:
                    stream = json_data["streams"][0]
                    result["fps"] = eval_fps_str(stream.get("r_frame_rate", "")) or result["fps"]
                    result["frame_count"] = int(stream.get("nb_frames", 0)) or result["frame_count"]
                    result["duration"] = float(stream.get("duration", 0)) or result["duration"]
        except Exception:
            pass
    
    # 提取每帧时间戳（用于精确对齐）
    result["frame_timestamps"] = extract_frame_timestamps(path)
    if result["frame_timestamps"]:
        result["ffprobe_start_pts"] = result["frame_timestamps"][0][1]
    
    return result


def _move_into(src, dst):
    """把临时文件移入目标路径（目标可能含非 ASCII）。"""
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    try:
        shutil.move(src, dst)
    except OSError:
        shutil.copy2(src, dst)
        try:
            os.remove(src)
        except OSError:
            pass


def _ffmpeg_transcode_to_avi(src, dst, size=None, fps=None, codec="rawvideo"):
    """用 ffmpeg 把 mp4 转成 AVI；先经 ASCII 临时路径，规避 Windows 非 ASCII 路径问题。"""
    exe = _find_ffmpeg()
    if not exe:
        raise RuntimeError("未找到 ffmpeg")
    tmp_src = None
    src_for_ffmpeg = src
    if not str(src).isascii():
        tmp_src = os.path.join(tempfile.gettempdir(),
                               f"camhb_src_{uuid.uuid4().hex}{os.path.splitext(src)[1]}")
        shutil.copy2(src, tmp_src)
        src_for_ffmpeg = tmp_src
    tmp = os.path.join(tempfile.gettempdir(), f"camhb_dt_{uuid.uuid4().hex}.avi")
    cmd = [exe, "-y", "-loglevel", "error", "-i", src_for_ffmpeg]
    if codec == "copy":
        cmd += ["-c:v", "copy", "-an", tmp]
    else:
        vf = []
        if size and size[0] and size[1]:
            vf.append(f"scale={int(size[0])}:{int(size[1])}")
        if vf:
            cmd += ["-vf", ",".join(vf)]
        if fps:
            cmd += ["-r", str(int(fps))]
        cmd += ["-vcodec", "rawvideo", "-pix_fmt", "bgr24", "-an", tmp]
    creationflags = 0x08000000 if sys.platform.startswith("win") else 0
    try:
        subprocess.run(cmd, check=True, creationflags=creationflags,
                       stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        if not os.path.isfile(tmp) or os.path.getsize(tmp) == 0:
            raise RuntimeError("ffmpeg 未生成有效的 AVI 临时文件")
        _move_into(tmp, dst)
    finally:
        for leftover in (tmp, tmp_src):
            if leftover and os.path.isfile(leftover):
                try:
                    os.remove(leftover)
                except OSError:
                    pass
    return "ffmpeg"


def _cv2_transcode_to_avi(src, dst, size=None, fps=None):
    """用 OpenCV 兜底转码成 MJPG AVI，不依赖 ffmpeg。"""
    import cv2
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError("cv2 无法打开源视频")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 0
    out_fps = float(fps or src_fps or 30.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if size and size[0] and size[1]:
        w, h = int(size[0]), int(size[1])
    if w <= 0 or h <= 0:
        cap.release()
        raise RuntimeError("无法确定视频尺寸")
    writer = cv2.VideoWriter(dst, cv2.VideoWriter_fourcc(*"MJPG"), out_fps, (w, h))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError("cv2 无法创建 AVI 写入器")
    n = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if (frame.shape[1], frame.shape[0]) != (w, h):
                frame = cv2.resize(frame, (w, h))
            writer.write(frame)
            n += 1
    finally:
        writer.release()
        cap.release()
    if n == 0:
        raise RuntimeError("cv2 未读到任何帧")
    return n


def convert_to_avi(src, dst, size=None, fps=None, codec="rawvideo"):
    """把 mp4 转成会话目录里的 AVI。优先 ffmpeg（未压缩 rawvideo），失败用 cv2（MJPG）兜底。

    源/目标含非 ASCII 时统一走 ASCII 临时路径（cv2 与 ffmpeg 在 Windows 上都不稳）。
    """
    errors = []
    try:
        return _ffmpeg_transcode_to_avi(src, dst, size=size, fps=fps, codec=codec)
    except Exception as exc:  # noqa: BLE001
        errors.append(f"ffmpeg: {exc}")
    try:
        tmp_src = None
        src2 = src
        if not str(src).isascii():
            tmp_src = os.path.join(tempfile.gettempdir(),
                                   f"camhb_src_{uuid.uuid4().hex}{os.path.splitext(src)[1]}")
            shutil.copy2(src, tmp_src)
            src2 = tmp_src
        tmp_dst = os.path.join(tempfile.gettempdir(), f"camhb_cv_{uuid.uuid4().hex}.avi")
        try:
            _cv2_transcode_to_avi(src2, tmp_dst, size=size, fps=fps)
            _move_into(tmp_dst, dst)
        finally:
            for leftover in (tmp_src, tmp_dst):
                if leftover and os.path.isfile(leftover):
                    try:
                        os.remove(leftover)
                    except OSError:
                        pass
        return "cv2"
    except Exception as exc:  # noqa: BLE001
        errors.append(f"cv2: {exc}")
    raise RuntimeError("；".join(errors))


class DtTestRecorder:
    """触发 dtTest 录制并回收 mp4。"""

    def __init__(self, process=None, video_dir=None, trigger="auto", timeout=8.0,
                 record_fps=30, record_crf=None):
        self.processes = (process,) if process else _DEFAULT_PROCESSES
        self.trigger_mode = trigger  # auto | menu | key
        self.timeout = float(timeout)
        self.record_fps = int(record_fps) if record_fps else None
        self.record_crf = int(record_crf) if record_crf is not None else None
        self.exe_path = find_dtTest_exe()
        self._video_dir_explicit = video_dir is not None
        self.video_cfg = read_video_config(self.exe_path) if self.exe_path else {}
        self.video_dir = video_dir or self.video_cfg.get("path") or "D:\\"
        self.hwnd = None
        self.start_wall = None
        self.trigger_used = None
        self.config_change = None
        self._before = set()
        self._recording_file = None

    # ---- 窗口/文件 ----
    def find_window(self):
        hwnds = find_windows(self.processes)
        if not hwnds:
            raise RuntimeError(
                "未找到 dtTest 预览窗口，请先打开 dtTest.exe 并让车机出画。"
            )
        self.hwnd = hwnds[0]
        # 从运行进程获取 exe 路径（比磁盘搜索更可靠，dtTest 可能在任意目录）
        if not self.exe_path:
            path = _process_image_path(self.hwnd)
            if path and os.path.isfile(path):
                self.exe_path = path
                self.video_cfg = read_video_config(path)
                if not self._video_dir_explicit:
                    self.video_dir = self.video_cfg.get("path") or self.video_dir
        return self.hwnd

    def _candidate_dirs(self):
        """dtTest 可能的输出目录：配置目录、exe 目录、两者盘根、常见用户目录。"""
        dirs = []

        def add(d):
            if not d:
                return
            try:
                ap = os.path.abspath(d)
            except Exception:  # noqa: BLE001
                return
            if os.path.isdir(ap) and ap not in dirs:
                dirs.append(ap)

        add(self.video_dir)
        # dtTest 会在 PathVideo 下自动创建 Video 子目录存放录制文件
        if self.video_dir:
            add(os.path.join(self.video_dir, "Video"))
            add(os.path.join(self.video_dir, "video"))
        if self.exe_path:
            add(os.path.dirname(self.exe_path))
            add(os.path.join(os.path.dirname(self.exe_path), "Video"))
        for d in (self.video_dir, os.path.dirname(self.exe_path or "")):
            if d:
                try:
                    root = os.path.splitdrive(os.path.abspath(d))[0] + os.sep
                    add(root)
                    add(os.path.join(root, "Video"))
                except Exception:  # noqa: BLE001
                    pass
        home = os.path.expanduser("~")
        add(os.path.join(home, "Videos"))
        add(os.path.join(home, "Desktop"))
        return dirs

    def _snapshot_videos(self):
        before = {}
        for d in self._candidate_dirs():
            try:
                before[d] = {n for n in os.listdir(d) if n.lower().endswith(".mp4")}
            except OSError:
                before[d] = set()
        return before

    def _find_recorded_video(self, timeout):
        """在候选目录里找本次录制产生的 mp4：文件名时间最接近 start_wall，且大小稳定。"""
        deadline = time.time() + timeout
        stable = {"path": None, "size": -1, "count": 0}
        best = None
        while time.time() < deadline:
            candidates = []
            for d in self._candidate_dirs():
                try:
                    names = os.listdir(d)
                except OSError:
                    continue
                known = self._before.get(d, set())
                for n in names:
                    if not n.lower().endswith(".mp4"):
                        continue
                    p = os.path.join(d, n)
                    try:
                        mt = os.path.getmtime(p)
                        size = os.path.getsize(p)
                    except OSError:
                        continue
                    if n in known and mt < self.start_wall - 2:
                        continue
                    ft = _parse_mp4_start(n)
                    score = abs(ft - self.start_wall) if ft else 1e9
                    candidates.append((score, -mt, p, size))
            if candidates:
                candidates.sort(key=lambda t: (t[0], t[1]))
                best = candidates[0][2]
                size = candidates[0][3]
                if stable["path"] == best and stable["size"] == size and size > 0:
                    stable["count"] += 1
                    if stable["count"] >= 3:  # 约 0.9s 大小不变，认为写完
                        return best
                else:
                    stable = {"path": best, "size": size, "count": 0}
            time.sleep(0.3)
        return best

    # ---- 触发 ----
    def _trigger_menu(self, action):
        hmenu = _user32.GetMenu(self.hwnd)
        if not hmenu:
            return False
        for item_id, label, full in _iter_menu_items(hmenu):
            if _match_action(label, action) or _match_action(full, action):
                _user32.SendMessageW(self.hwnd, _WM_COMMAND, item_id & 0xFFFF, 0)
                return True
        return False

    def _send_space(self):
        down = _INPUT(type=_INPUT_KEYBOARD,
                      u=_INPUTunion(ki=_KEYBDINPUT(wVk=_VK_SPACE, wScan=0, dwFlags=0,
                                                   time=0, dwExtraInfo=None)))
        up = _INPUT(type=_INPUT_KEYBOARD,
                    u=_INPUTunion(ki=_KEYBDINPUT(wVk=_VK_SPACE, wScan=0,
                                                 dwFlags=_KEYEVENTF_KEYUP,
                                                 time=0, dwExtraInfo=None)))
        ctypes.windll.user32.SendInput(1, ctypes.byref(down), ctypes.sizeof(_INPUT))
        ctypes.windll.user32.SendInput(1, ctypes.byref(up), ctypes.sizeof(_INPUT))

    def _trigger_key(self):
        _user32.SetForegroundWindow(self.hwnd)
        time.sleep(0.15)
        self._send_space()
        return True

    # ---- 窗口/控件枚举 ----
    def _process_windows(self):
        """返回 dtTest 进程的所有顶层窗口（含弹出对话框）。"""
        wanted = {p.lower() for p in self.processes}
        found = []

        @_WNDENUMPROC
        def _cb(hwnd, _lparam):
            name = _process_name(hwnd)
            if name and name.lower() in wanted:
                found.append(hwnd)
            return True

        _user32.EnumWindows(_cb, 0)
        return found

    @staticmethod
    def _iter_children(hwnd):
        """递归枚举某窗口的所有子孙控件（EnumChildWindows 本身即递归）。"""
        result = []

        @_WNDENUMPROC
        def _cb(child, _lparam):
            result.append(child)
            return True

        _user32.EnumChildWindows(hwnd, _cb, 0)
        return result

    def _find_controls(self, text, cls=None):
        """在 dtTest 所有窗口中查找文本匹配的控件，返回 (hwnd, cls, text, enabled) 列表。"""
        hits = []
        needle = (text or "").lower()
        for top in self._process_windows():
            candidates = [top] + self._iter_children(top)
            for h in candidates:
                ccls = _window_class(h)
                if cls and ccls != cls:
                    continue
                ctext = _window_text(h)
                if needle and needle not in ctext.lower():
                    continue
                hits.append((h, ccls, ctext, bool(_user32.IsWindowEnabled(h))))
        return hits

    def _find_video_dialog(self):
        """定位 dtTest 的录像对话框（Video），只返回**可见**的对话框。"""
        main = self.hwnd
        tops = self._process_windows()
        # 1) 可见的、标题含 video / 录像 的非主窗口
        for top in tops:
            if top == main or not _user32.IsWindowVisible(top):
                continue
            title = _window_text(top)
            if "video" in title.lower() or "录像" in title:
                return top
        # 2) 兜底：非主窗口的可见标准对话框（#32770）
        for top in tops:
            if top == main or not _user32.IsWindowVisible(top):
                continue
            if _window_class(top) == "#32770":
                return top
        return None

    def _click_control(self, hwnd):
        """点击控件：依次尝试 BM_CLICK → WM_COMMAND(父窗口+控件ID) → 真实鼠标点击。"""
        try:
            _user32.SendMessageW(hwnd, _BM_CLICK, 0, 0)
            return True
        except Exception:  # noqa: BLE001
            pass
        parent = _user32.GetParent(hwnd)
        cid = _user32.GetDlgCtrlID(hwnd)
        if parent and cid:
            try:
                _user32.SendMessageW(parent, _WM_COMMAND, cid & 0xFFFF, hwnd)
                return True
            except Exception:  # noqa: BLE001
                pass
        rect = _window_rect(hwnd)
        if rect is None:
            return False
        x = (rect.left + rect.right) // 2
        y = (rect.top + rect.bottom) // 2
        return _real_click(x, y)

    def _click_main_button(self, button_id):
        """向主窗口发送 WM_COMMAND（带控件 ID），用于工具栏按钮。"""
        try:
            _user32.SendMessageW(self.hwnd, _WM_COMMAND, button_id & 0xFFFF, 0)
            return True
        except Exception:  # noqa: BLE001
            return False

    def _find_main_toggle(self):
        """主窗口的"播放/停止"切换按钮（录制中显示"停止"）。"""
        for c in self._iter_children(self.hwnd):
            if _window_class(c) != "Button":
                continue
            t = _window_text(c).strip()
            if t in ("停止", "播放"):
                return c, t
        return None, None

    def _click_menu_by_label(self, label):
        """按菜单项文本精确/包含匹配，发送 WM_COMMAND。"""
        hmenu = _user32.GetMenu(self.hwnd)
        if not hmenu:
            return False
        for item_id, lbl, full in _iter_menu_items(hmenu):
            if label in lbl or label in full:
                _user32.SendMessageW(self.hwnd, _WM_COMMAND, item_id & 0xFFFF, 0)
                return True
        return False

    def _wait_dialog(self, timeout=1.5):
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self._find_video_dialog() is not None:
                return True
            time.sleep(0.15)
        return False

    def _open_video_dialog(self):
        """打开录像对话框：dtTest 主窗口无菜单，"录像"是工具栏 Button。"""
        if self._find_video_dialog() is not None:
            return True
        # 1) 主窗口工具栏的"录像"按钮（精确文本匹配）
        for c in self._iter_children(self.hwnd):
            if _window_class(c) != "Button" or _window_text(c).strip() != "录像":
                continue
            if not _user32.IsWindowEnabled(c):
                continue
            print(f"[dt_recorder] 点击'录像'按钮 hwnd={hex(int(c))}")
            self._click_control(c)
            if self._wait_dialog(1.5):
                return True
        # 2) 菜单兜底（某些版本可能有菜单）
        if self._click_menu_by_label("录像") and self._wait_dialog(1.0):
            return True
        return self._find_video_dialog() is not None

    def _ensure_video_config_fields(self, dialog):
        """填写录像对话框的 存储路径/帧率/CRF 字段。

        dtTest 这三个字段默认为空或含乱码，必须写入合法值才能开始录制；
        这里总是覆写为配置值，避免残留的乱码导致 StartVideo 无效。
        """
        edits = {}
        for c in self._iter_children(dialog):
            if _window_class(c) == "Edit":
                edits[_user32.GetDlgCtrlID(c)] = c
        if not edits:
            print("[dt_recorder] 警告：录像对话框中未找到 Edit 控件")
            return False
        cfg = self.video_cfg or {}
        want = {
            _VIDEO_EDIT_PATH: self.video_dir or cfg.get("path") or "D:\\",
            _VIDEO_EDIT_FPS: str(self.record_fps or cfg.get("fps") or 30),
            _VIDEO_EDIT_CRF: str(self.record_crf if self.record_crf is not None
                                 else cfg.get("crf") if cfg.get("crf") is not None else 30),
        }
        changed = False
        for cid, val in want.items():
            h = edits.get(cid)
            if h is None:
                print(f"[dt_recorder] 未找到字段 id={cid}")
                continue
            old = _window_text(h)
            if old.strip() == str(val):
                continue
            _user32.SetWindowTextW(h, str(val))
            now = _window_text(h)
            print(f"[dt_recorder] 字段 id={cid}: {old!r} -> {now!r}")
            changed = True
        return changed

    def _trigger(self, action):
        """触发 dtTest 录制：只在**可见**录像对话框内查找并点击按钮。"""
        btn = "StartVideo" if action == "start" else "StopVideo"
        dlg = self._find_video_dialog()
        if dlg is None:
            if action == "start":
                self._open_video_dialog()
                dlg = self._find_video_dialog()
            if dlg is None:
                # 停止时对话框可能已关闭：尝试主窗口的"停止"按钮
                if action == "stop":
                    return self._stop_via_main()
                return None
        hits = []
        for c in self._iter_children(dlg):
            if _window_class(c) == "Button" and _window_text(c).strip() == btn:
                hits.append(c)
        print(f"[dt_recorder] 可见对话框内查找 {btn}：命中 {len(hits)} 个")
        for h in hits:
            print(f"[dt_recorder]   {btn}: hwnd={hex(int(h))} "
                  f"enabled={bool(_user32.IsWindowEnabled(h))}")
            if _user32.IsWindowEnabled(h) and self._click_control(h):
                print(f"[dt_recorder] 已点击 {btn}")
                return f"button:{btn}"
        # 停止兜底：主窗口"停止"按钮
        if action == "stop":
            return self._stop_via_main()
        return None

    def _stop_via_main(self):
        """兜底停止：向主窗口"播放/停止"切换按钮发送 WM_COMMAND。"""
        c, text = self._find_main_toggle()
        if c is None:
            return None
        cid = _user32.GetDlgCtrlID(c)
        if self._click_main_button(cid):
            print(f"[dt_recorder] 已通过主窗口切换按钮(id={cid}, text={text!r})停止")
            return f"main_toggle:id={cid}"
        return None

    # ---- 生命周期 ----
    def start(self):
        self.find_window()
        print(f"[dt_recorder] dtTest 主窗口 hwnd={hex(int(self.hwnd))} "
              f"title={_window_text(self.hwnd)!r}")
        if self.record_fps:
            self.config_change = ensure_video_config(self.exe_path, self.record_fps, self.record_crf)
        self._before = self._snapshot_videos()
        # 打开录像对话框并填写字段
        opened = self._open_video_dialog()
        print(f"[dt_recorder] 录像对话框打开：{opened}")
        dlg = self._find_video_dialog()
        if dlg is None:
            raise RuntimeError("无法打开 dtTest 录像对话框（请确认 dtTest 已打开且车机出画）。")
        self._ensure_video_config_fields(dlg)
        time.sleep(0.3)
        # 依次尝试多种点击方式，直到检测到新 mp4
        self.start_wall = time.time()
        self._recording_file, method = self._start_recording_with_verify(dlg)
        if self._recording_file is None:
            raise RuntimeError(
                "已尝试多种方式点击 StartVideo，但未检测到新的 mp4 文件。"
                f"请检查 dtTest 录像对话框的存储路径（当前候选：{self._candidate_dirs()}），"
                "或运行 tools/dt_check.py 排查。"
            )
        self.trigger_used = method
        print(f"[dt_recorder] 已开始录制（{method}）：{self._recording_file}")
        return {"trigger": self.trigger_used, "start_wall": self.start_wall,
                "video_dir": self.video_dir, "record_fps": self.record_fps,
                "config_change": self.config_change,
                "recording_file": self._recording_file}

    def _start_recording_with_verify(self, dialog):
        """尝试 BM_CLICK / WM_COMMAND / 真实鼠标点击，直到出现新 mp4。"""
        start_btn = None
        for c in self._iter_children(dialog):
            if _window_class(c) == "Button" and _window_text(c).strip() == "StartVideo":
                start_btn = c
                break
        if start_btn is None:
            return None, None
        cid = _user32.GetDlgCtrlID(start_btn)
        rect = _window_rect(start_btn)

        def _real():
            if rect is None:
                return False
            _real_click((rect.left + rect.right) // 2, (rect.top + rect.bottom) // 2)
            return True

        methods = [
            ("bm_click", lambda: _user32.SendMessageW(start_btn, _BM_CLICK, 0, 0)),
            ("wm_command", lambda: _user32.SendMessageW(dialog, _WM_COMMAND, cid & 0xFFFF, start_btn)),
            ("real_click", _real),
        ]
        for name, fn in methods:
            print(f"[dt_recorder] 尝试启动方式：{name}")
            try:
                fn()
            except Exception as exc:  # noqa: BLE001
                print(f"[dt_recorder]   {name} 异常: {exc}")
                continue
            path = self._wait_for_new_video(timeout=3.5)
            if path:
                return path, name
        return None, None

    def _wait_for_new_video(self, timeout=4.0):
        """等待候选目录出现新的 mp4（相对 _before 快照）。返回路径或 None。"""
        deadline = time.time() + timeout
        while time.time() < deadline:
            for d in self._candidate_dirs():
                try:
                    names = os.listdir(d)
                except OSError:
                    continue
                known = self._before.get(d, set())
                for n in names:
                    if not n.lower().endswith(".mp4") or n in known:
                        continue
                    p = os.path.join(d, n)
                    try:
                        if os.path.getsize(p) > 0:
                            return p
                    except OSError:
                        continue
            time.sleep(0.2)
        return None

    def _wait_file_stable(self, path, timeout):
        """等待文件大小稳定（连续约 0.9s 不变），表示录制写完。"""
        deadline = time.time() + timeout
        last_size = -1
        stable = 0
        while time.time() < deadline:
            try:
                size = os.path.getsize(path)
            except OSError:
                time.sleep(0.3)
                continue
            if size == last_size and size > 0:
                stable += 1
                if stable >= 3:
                    return True
            else:
                stable = 0
                last_size = size
            time.sleep(0.3)
        return False

    def _stop_recording_with_verify(self, timeout=3.0):
        """尝试多种方式停止录制，并验证文件停止增长。"""
        path = self._recording_file
        if not path or not os.path.isfile(path):
            self._trigger("stop")
            return None
        attempts = [
            ("stop_video", lambda: self._trigger("stop")),
            ("main_toggle", self._stop_via_main),
        ]
        for name, fn in attempts:
            print(f"[dt_recorder] 尝试停止方式：{name}")
            try:
                fn()
            except Exception as exc:  # noqa: BLE001
                print(f"[dt_recorder]   {name} 异常: {exc}")
                continue
            if self._wait_file_stable(path, timeout):
                print(f"[dt_recorder] 已停止录制（{name}）")
                return name
        print("[dt_recorder] 警告：未能确认录制已停止")
        return None

    def find_latest_recent(self, within_seconds=600):
        """兜底：候选目录里最近 within_seconds 秒内、mtime 最新的 mp4。"""
        newest = None
        base = self.start_wall or 0
        for d in self._candidate_dirs():
            try:
                names = os.listdir(d)
            except OSError:
                continue
            for n in names:
                if not n.lower().endswith(".mp4"):
                    continue
                p = os.path.join(d, n)
                try:
                    mt = os.path.getmtime(p)
                except OSError:
                    continue
                if mt >= base - within_seconds and (newest is None or mt > newest[0]):
                    newest = (mt, p)
        return newest[1] if newest else None

    def stop(self, wait_timeout=None):
        wait_timeout = wait_timeout or max(5.0, self.timeout)
        if self.hwnd:
            self._stop_recording_with_verify()
        # 优先使用启动时确认的录制文件（等它写完）
        path = self._recording_file
        if path and os.path.isfile(path):
            self._wait_file_stable(path, wait_timeout)
        else:
            path = self._find_recorded_video(wait_timeout)
        if path is None:
            path = self.find_latest_recent()
        info = {
            "file": path,
            "start_wall": self.start_wall,
            "trigger_wall": self.start_wall,
            "trigger": self.trigger_used,
            "fps": None,
            "frame_count": None,
            "duration": None,
            "video_dir": self.video_dir,
            "candidate_dirs": self._candidate_dirs(),
            "target_fps": self.record_fps,
            "config_change": self.config_change,
            # 新增：精确时间锚点
            "anchor_info": None,
        }
        if path:
            info["start_wall"] = _parse_mp4_start(os.path.basename(path)) or self.start_wall
            probe = probe_video(path)
            fps = probe["fps"]
            info["fps"] = round(fps, 3) if fps else None
            info["frame_count"] = probe["frame_count"]
            info["duration"] = probe["duration"]
            # 新增：获取精确 ffprobe 时间信息
            info["anchor_info"] = get_video_anchor_info(path)
            if self.record_fps and fps and abs(round(fps) - self.record_fps) > 1:
                info["fps_warning"] = (
                    f"dtTest 实际录制 {fps:.0f}fps，与目标 {self.record_fps}fps 不一致；"
                    "请在 dtTest 内确认录制帧率，或重启 dtTest 让 base.ini 生效。"
                )
        else:
            info["error"] = f"未在候选目录找到录制的 mp4：{self._candidate_dirs()}"
        self._last_info = info
        return info

    @property
    def last_info(self):
        return getattr(self, "_last_info", None)

    def import_to(self, session_dir, filename="vid.avi", size=None, fps=None, codec="rawvideo",
                  transcode=True, keep_original=True, remove_source=True):
        """把录制的原视频**移入**会话目录，并（可选）转成 AVI。

        - 原视频会移动到会话目录（保留原文件名），并删除 dtTest 输出目录里的残留。
        - 转码失败时再保留一份 vid.mp4，保证会话目录里一定有视频。
        返回 AVI 路径（未转码返回 None）。
        """
        info = getattr(self, "_last_info", None)
        if not info:
            raise RuntimeError("请先调用 stop() 再导入。")
        src = info.get("file")
        if not src or not os.path.isfile(src):
            raise RuntimeError(info.get("error") or "没有可导入的原始视频（未找到 dtTest 录制的 mp4）")
        os.makedirs(session_dir, exist_ok=True)

        src_abs = os.path.abspath(src)
        same_dir = os.path.dirname(src_abs).lower() == os.path.abspath(session_dir).lower()

        # 1) 把原视频移入会话目录（避免残留在 dtTest 输出目录 D:\Video\）
        local_src = src
        if not same_dir:
            orig_name = os.path.basename(src)
            dest_orig = os.path.join(session_dir, orig_name)
            if keep_original:
                local_src = self._move_into(src, dest_orig)
                info["original"] = os.path.basename(local_src)
            elif remove_source:
                self._try_remove(src)
        else:
            info["original"] = os.path.basename(src)

        if not transcode:
            info["import_mode"] = "original_only"
            return None

        # 2) 转成 AVI（从会话目录里的副本转，保证源可安全删除）
        dst = os.path.join(session_dir, filename)
        try:
            engine = convert_to_avi(local_src, dst, size=size, fps=fps, codec=codec)
            info["import_mode"] = f"transcode:{engine}"
            if engine == "ffmpeg":
                info["imported_codec"] = "rawvideo/bgr24" if codec != "copy" else "copy(h264)"
            else:
                info["imported_codec"] = "MJPG"
            info["imported"] = os.path.basename(dst)
            self._record_output_probe(info, dst)
            return dst
        except Exception as exc:  # noqa: BLE001
            info["import_error"] = str(exc)
            fallback = os.path.join(session_dir, "vid.mp4")
            try:
                if os.path.abspath(local_src) != os.path.abspath(fallback):
                    shutil.copy2(local_src, fallback)
                info["imported"] = "vid.mp4"
                self._record_output_probe(info, fallback)
            except OSError:
                pass
            return fallback

    @staticmethod
    def _move_into(src, dst):
        """把 src 移到 dst；跨盘或占用时回退为复制+删除。返回最终路径。"""
        try:
            shutil.move(src, dst)
            return dst
        except OSError:
            pass
        try:
            shutil.copy2(src, dst)
            DtTestRecorder._try_remove(src)
            return dst
        except OSError:
            return src

    @staticmethod
    def _try_remove(path, attempts=5):
        """尝试删除文件（dtTest 可能短暂占用，重试几次）。"""
        for i in range(attempts):
            try:
                if os.path.isfile(path):
                    os.remove(path)
                return True
            except OSError:
                time.sleep(0.4)
        return False

    @staticmethod
    def _record_output_probe(info, path):
        probe = probe_video(path)
        info["imported_fps"] = round(probe["fps"], 3) if probe["fps"] else None
        info["imported_frames"] = probe["frame_count"]
        info["imported_duration"] = probe["duration"]
        if probe["width"]:
            info["imported_size"] = [probe["width"], probe["height"]]


def _self_test():
    rec = DtTestRecorder()
    print("=" * 60)
    print("dtTest exe:", rec.exe_path)
    print("video cfg:", rec.video_cfg)
    print("video dir:", rec.video_dir)
    try:
        hwnd = rec.find_window()
    except Exception as exc:  # noqa: BLE001
        print("未找到 dtTest 窗口：", exc)
        return
    print("主窗口:", hex(int(hwnd)), _window_text(hwnd))
    print("-" * 60)
    print("窗口列表：")
    for h in rec._process_windows():
        print(f"  hwnd={hex(int(h))} class={_window_class(h)!r} "
              f"title={_window_text(h)!r} visible={bool(_user32.IsWindowVisible(h))}")
    print("-" * 60)
    print("录像对话框:", rec._find_video_dialog())
    print("StartVideo 命中:", rec._find_controls("StartVideo"))
    print("StopVideo 命中:", rec._find_controls("StopVideo"))
    print("=" * 60)
    print("触发开始录制 ...")
    print("start ->", rec.start())
    print("录制 5 秒 ...")
    time.sleep(5)
    info = rec.stop()
    rec._last_info = info
    print("stop ->", info)
    print("OK")


if __name__ == "__main__":
    if "--test" in sys.argv:
        _self_test()
    else:
        print(__doc__)
        print("用法: python -m webapp.dt_recorder --test")
