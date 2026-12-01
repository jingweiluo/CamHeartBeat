import ctypes
import sys
import time
from ctypes import wintypes

sys.path.insert(0, r"D:\Data_collection")

from webapp.car_window import _user32, _WNDENUMPROC, _process_name, _window_rect
from webapp.dt_recorder import (_window_text, _window_class, DtTestRecorder,
                                _iter_menu_items)

WANTED = {"dttest.exe", "dtteste.exe"}


def process_windows():
    found = []

    @_WNDENUMPROC
    def _cb(hwnd, _l):
        name = _process_name(hwnd)
        if name and name.lower() in WANTED:
            found.append(hwnd)
        return True

    _user32.EnumWindows(_cb, 0)
    return found


def iter_children(hwnd):
    result = []

    @_WNDENUMPROC
    def _cb(child, _l):
        result.append(child)
        return True

    _user32.EnumChildWindows(hwnd, _cb, 0)
    return result


print("=" * 70)
tops = process_windows()
print(f"dtTest 顶层窗口: {len(tops)}")
for h in tops:
    print(f"  hwnd={hex(int(h))} class={_window_class(h)!r} "
          f"visible={bool(_user32.IsWindowVisible(h))}")
    print(f"    title={_window_text(h)!r}")

print("-" * 70)
print("主窗口子控件（只显示有文本的 Button/Static/Edit）：")
for h in tops:
    for c in iter_children(h):
        cls = _window_class(c)
        txt = _window_text(c)
        if cls in ("Button", "Static", "Edit", "ComboBox") and txt.strip():
            print(f"  [{hex(int(c))}] class={cls!r} id={_user32.GetDlgCtrlID(c)} "
                  f"text={txt!r} enabled={bool(_user32.IsWindowEnabled(c))}")

print("-" * 70)
print("菜单树：")
for h in tops:
    hmenu = _user32.GetMenu(h)
    if not hmenu:
        print(f"  hwnd={hex(int(h))} 无菜单")
        continue
    for item_id, label, full in _iter_menu_items(hmenu):
        print(f"  id={item_id} label={label!r} full={full!r}")

print("-" * 70)
rec = DtTestRecorder()
rec.hwnd = tops[0] if tops else None
print("DtTestRecorder._find_video_dialog() ->", rec._find_video_dialog())
print("DtTestRecorder._find_controls('StartVideo') ->", rec._find_controls("StartVideo"))
print("DtTestRecorder._find_controls('StopVideo') ->", rec._find_controls("StopVideo"))
print("DtTestRecorder._find_controls('录像') ->", rec._find_controls("录像"))
print("=" * 70)
