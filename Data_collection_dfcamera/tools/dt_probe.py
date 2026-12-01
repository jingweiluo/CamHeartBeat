r"""dtTest 窗口结构探测工具。

用途
----
在 dtTest.exe 打开、车机出画、并手动打开"录像"对话框的情况下运行本脚本，
它会打印出 dtTest 的完整窗口/菜单/控件结构，用于确认：
  * "录像"菜单项的命令 ID
  * Video 对话框的窗口标题与类名
  * StartVideo / StopVideo 按钮的控件文本与 ID

用法
----
    python tools/dt_probe.py            # 打印一次
    python tools/dt_probe.py --watch    # 每秒打印一次（用于对比录制前后差异）
"""
import ctypes
import sys
import time
from ctypes import wintypes

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(
    __import__("os").path.abspath(__file__))))

from webapp.car_window import find_windows, _user32, _DEFAULT_PROCESSES  # noqa: E402

_WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

_user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
_user32.GetClassNameW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
_user32.GetDlgCtrlID.argtypes = [wintypes.HWND]
_user32.GetDlgCtrlID.restype = ctypes.c_int
_user32.GetMenu.argtypes = [wintypes.HWND]
_user32.GetMenu.restype = wintypes.HANDLE
_user32.GetMenuItemCount.argtypes = [wintypes.HANDLE]
_user32.GetMenuItemCount.restype = ctypes.c_int
_user32.GetMenuStringW.argtypes = [wintypes.HANDLE, wintypes.UINT, wintypes.LPWSTR,
                                   ctypes.c_int, wintypes.UINT]
_user32.GetMenuItemID.argtypes = [wintypes.HANDLE, ctypes.c_int]
_user32.GetMenuItemID.restype = wintypes.UINT
_user32.GetSubMenu.argtypes = [wintypes.HANDLE, ctypes.c_int]
_user32.GetSubMenu.restype = wintypes.HANDLE
_user32.GetMenuState.argtypes = [wintypes.HANDLE, wintypes.UINT, wintypes.UINT]
_user32.GetMenuState.restype = wintypes.UINT
_user32.IsWindowVisible.argtypes = [wintypes.HWND]
_user32.IsWindowEnabled.argtypes = [wintypes.HWND]
_user32.GetWindow.argtypes = [wintypes.HWND, wintypes.UINT]
_user32.GetWindow.restype = wintypes.HWND
_user32.GetParent.argtypes = [wintypes.HWND]
_user32.GetParent.restype = wintypes.HWND

_MF_BYPOSITION = 0x0400
_MF_STRING = 0x0000
_GW_OWNER = 4


def _text(hwnd):
    buf = ctypes.create_unicode_buffer(512)
    _user32.GetWindowTextW(hwnd, buf, 512)
    return buf.value


def _cls(hwnd):
    buf = ctypes.create_unicode_buffer(256)
    _user32.GetClassNameW(hwnd, buf, 256)
    return buf.value


def _dump_children(hwnd, depth=0, out=None):
    out = out if out is not None else []

    @_WNDENUMPROC
    def _cb(child, _lparam):
        out.append((child, depth))
        _dump_children(child, depth + 1, out)
        return True

    _user32.EnumChildWindows(hwnd, _cb, 0)
    return out


def _dump_menu(hmenu, depth=0, path=""):
    rows = []
    count = _user32.GetMenuItemCount(hmenu)
    for pos in range(count):
        buf = ctypes.create_unicode_buffer(256)
        _user32.GetMenuStringW(hmenu, pos, buf, 256, _MF_BYPOSITION | _MF_STRING)
        label = buf.value
        item_id = _user32.GetMenuItemID(hmenu, pos)
        sub = _user32.GetSubMenu(hmenu, pos)
        state = _user32.GetMenuState(hmenu, pos, _MF_BYPOSITION)
        flags = []
        if state & 0x0001:
            flags.append("GRAYED")
        if state & 0x0002:
            flags.append("DISABLED")
        if state & 0x0008:
            flags.append("CHECKED")
        full = f"{path}/{label}" if path else label
        rows.append((depth, pos, item_id, label, full, ",".join(flags)))
        if sub:
            rows.extend(_dump_menu(sub, depth + 1, full))
    return rows


def dump_once():
    hwnds = find_windows(_DEFAULT_PROCESSES)
    print("=" * 78)
    print(f"找到 dtTest 窗口 {len(hwnds)} 个")
    for i, h in enumerate(hwnds):
        print(f"  [{i}] hwnd={hex(int(h))} title={_text(h)!r} class={_cls(h)!r} "
              f"visible={bool(_user32.IsWindowVisible(h))}")

    # 主窗口菜单
    for h in hwnds:
        hmenu = _user32.GetMenu(h)
        if hmenu:
            print("-" * 78)
            print(f"菜单树 (hwnd={hex(int(h))})：")
            for depth, pos, item_id, label, full, flags in _dump_menu(hmenu):
                print(f"  {'  ' * depth}pos={pos} id={item_id} label={label!r} "
                      f"path={full!r} {flags}")

    # 所有顶层窗口（含对话框）
    print("-" * 78)
    print("所有顶层窗口：")
    toplevel = []

    @_WNDENUMPROC
    def _top(h, _lparam):
        if _user32.IsWindowVisible(h):
            toplevel.append(h)
        return True

    _user32.EnumWindows(_top, 0)
    for h in toplevel:
        title = _text(h)
        cls = _cls(h)
        # 只关注可能有用的：dtTest 主窗口 / Video 对话框
        if title or cls in ("#32770",):
            owner = _user32.GetWindow(h, _GW_OWNER)
            print(f"  hwnd={hex(int(h))} title={title!r} class={cls!r} "
                  f"owner={hex(int(owner)) if owner else None}")
            children = _dump_children(h)
            for child, depth in children:
                ctext = _text(child)
                ccls = _cls(child)
                cid = _user32.GetDlgCtrlID(child)
                enabled = bool(_user32.IsWindowEnabled(child))
                print(f"    {'  ' * depth}[{hex(int(child))}] "
                      f"class={ccls!r} id={cid} text={ctext!r} enabled={enabled}")


def main():
    watch = "--watch" in sys.argv
    if watch:
        while True:
            dump_once()
            time.sleep(1.0)
    else:
        dump_once()


if __name__ == "__main__":
    main()
