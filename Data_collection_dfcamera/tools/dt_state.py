r"""Dump 当前 dtTest 对话框状态（不点击任何东西）。"""
import ctypes
import sys

sys.path.insert(0, r"D:\Data_collection")
from webapp.car_window import _user32, _WNDENUMPROC
from webapp.dt_recorder import DtTestRecorder, _window_text, _window_class


def children(h):
    out = []

    @_WNDENUMPROC
    def _cb(c, _l):
        out.append(c)
        return True

    _user32.EnumChildWindows(h, _cb, 0)
    return out


def dump(h, label):
    print("=" * 70)
    print(f"{label} hwnd={hex(int(h))} class={_window_class(h)!r} "
          f"visible={bool(_user32.IsWindowVisible(h))} title={_window_text(h)!r}")
    for c in children(h):
        cls = _window_class(c)
        if cls in ("Button", "Static", "Edit"):
            print(f"  [{hex(int(c))}] {cls:8s} id={_user32.GetDlgCtrlID(c):6d} "
                  f"en={bool(_user32.IsWindowEnabled(c))} "
                  f"vis={bool(_user32.IsWindowVisible(c))} text={_window_text(c)!r}")


rec = DtTestRecorder()
rec.find_window()
print("主窗口:", hex(int(rec.hwnd)))
dump(rec.hwnd, "主窗口")
dlg = rec._find_video_dialog()
if dlg:
    dump(dlg, "可见 Video 对话框")
else:
    print("无可见 Video 对话框")
for h in rec._process_windows():
    if _window_class(h) == "#32770" and h != rec.hwnd and h != dlg:
        print(f"[其他对话框] {hex(int(h))} vis={bool(_user32.IsWindowVisible(h))} "
              f"title={_window_text(h)!r}")
