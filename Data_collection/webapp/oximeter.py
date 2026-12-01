"""康泰 CMS50E 指夹血氧仪读取线程（USB HID）。

CMS50E 通过 USB HID 连接（VID 0x28E9 / PID 0x028A），内部是 HID 转串口桥，
不会主动流数据，需按私有协议先发命令再持续读取。本模块用后台线程持续解析，
线程安全地保存最新 SpO₂ / 脉率 / 脉搏波，供预览叠加、状态轮询与录制真值使用。

协议参考开源实现 klimd/pulseoxdl（GPLv3）与 tobac/cms50ew，要点：
- 写：[0x00 报告号] + 命令 + 补零到 64 字节；读：64 字节报告，首字节为应答命令，
  末位有效字节为校验和（前面各字节之和 & 0x7f）。
- 启动实时：发 `9B 00 1B`(幅值/波形) + `9B 01 1C`(测量值) → 设备回 `0xEB` 开头帧。
- 每帧内打包多个子命令：`EB 00`=波形(6B: 波形=byte3, 柱状=byte4)，
  `EB 01`=测量(8B: 脉率=byte3+128·(byte2&0x2), SpO₂=byte4)。SpO₂ 字节==0x7f 表示手指移开。
- 每约 5 个测量帧发一次保活 `9A 1A`；结束发 `9B 7F 1A`。

设备缺失 / 未装 hidapi 时全部优雅降级，不影响平台其余功能。
"""
import threading
import time
from collections import deque

try:
    import hid  # hidapi
    _HID_OK = True
    _HID_IMPORT_ERROR = None
except Exception as _exc:  # noqa: BLE001
    _HID_OK = False
    _HID_IMPORT_ERROR = str(_exc)

VID, PID = 0x28E9, 0x028A
RLEN = 64
PING_INTERVAL = 5          # 每 N 个测量帧发一次保活
STALE_SECONDS = 3.0        # 超过此时长未更新视为读数过期

# 命令（末字节为已算好的校验和）
CMD_STOP = bytes([0x7d, 0x81, 0xa7, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80,
                  0x7d, 0x81, 0xa2, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80])
CMD_MODEL = bytes([0x81, 0x01])
CMD_LIVE_A = bytes([0x9b, 0x00, 0x1b])   # 请求幅值/波形
CMD_LIVE_M = bytes([0x9b, 0x01, 0x1c])   # 请求测量值 SpO₂/脉率
CMD_PING = bytes([0x9a, 0x1a])           # 保活
CMD_END = bytes([0x9b, 0x7f, 0x1a])      # 结束实时


def _parse_report(buf):
    """解析一个 64 字节报告，逐个产出打包的子命令。

    产出 ("meas", pr, spo2, finger_out) 或 ("amp", wave, bar, finger_out)。
    """
    i, n = 0, len(buf)
    while i + 1 < n and buf[i] == 0xEB:
        t = buf[i + 1]
        if t == 0x00:                       # 波形，6 字节
            if i + 6 > n:
                break
            wave, bar = buf[i + 3], buf[i + 4]
            yield ("amp", wave, bar, bar == 0x60)
            i += 6
        elif t == 0x01:                     # 测量，8 字节
            if i + 8 > n:
                break
            pr = buf[i + 3] + (0x80 if buf[i + 2] & 0x02 else 0)
            spo2 = buf[i + 4]
            yield ("meas", pr, spo2, spo2 == 0x7f)
            i += 8
        else:
            break


class OximeterWorker:
    """后台线程读取 CMS50E，保存最近一次有效读数。"""

    def __init__(self):
        self._dev = None
        self._thread = None
        self._running = False
        self._lock = threading.Lock()

        self._spo2 = None
        self._pr = None
        self._pleth = None
        self._finger = False
        self._sample_count = 0
        self._ppg_sample_count = 0
        self._last_mono = None
        self._last_wall = None
        self._pleth_history = deque(maxlen=256)
        self._ppg_samples = []

        self.product = None
        self.model = None
        self._error = None

    # ---- 生命周期 ----
    def start(self):
        if not _HID_OK:
            raise RuntimeError(f"未安装 hidapi，无法读取血氧仪（pip install hidapi）：{_HID_IMPORT_ERROR}")
        if self._running:
            return
        d = hid.device()
        try:
            d.open(VID, PID)          # 设备不存在 / 被占用会抛 OSError
        except OSError as exc:
            raise RuntimeError(f"打开血氧仪失败（未连接或被其他软件占用）：{exc}")
        d.set_nonblocking(False)
        self._dev = d
        try:
            self.product = d.get_product_string()
            # 初始化：复位 + 查询型号，模拟厂商上位机流程
            self._write(CMD_STOP)
            self._read(300)
            self._write(CMD_MODEL)
            r = self._read(300)
            if r and r[0] == 0xF1:
                self.model = bytes(r[1:9]).decode("ascii", "ignore").strip()
            # 启动实时数据流
            self._write(CMD_LIVE_A)
            self._write(CMD_LIVE_M)
        except Exception:
            d.close()
            self._dev = None
            raise

        self._running = True
        self._error = None
        self._thread = threading.Thread(target=self._loop, name="oximeter", daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._dev is not None:
            try:
                self._write(CMD_END)
                self._read(200)
            except Exception:  # noqa: BLE001
                pass
            try:
                self._dev.close()
            except Exception:  # noqa: BLE001
                pass
            self._dev = None
        with self._lock:
            self._finger = False

    # ---- 底层 IO（仅在启动/工作线程内调用，串行访问设备）----
    def _write(self, payload):
        buf = bytes([0x00]) + bytes(payload)
        buf = buf + b"\x00" * (1 + RLEN - len(buf))
        self._dev.write(buf)

    def _read(self, timeout_ms=1000):
        data = self._dev.read(RLEN, timeout_ms)
        return bytes(data) if data else None

    def _loop(self):
        meas_count = 0
        while self._running:
            try:
                r = self._read(1000)
            except OSError as exc:
                self._error = f"读取失败（设备可能断开）：{exc}"
                break
            if not r:
                continue
            for item in _parse_report(r):
                now_mono = time.perf_counter()
                now_wall = time.time()
                if item[0] == "meas":
                    _, pr, spo2, finger_out = item
                    with self._lock:
                        self._finger = not finger_out
                        if not finger_out:
                            self._pr = pr
                            self._spo2 = spo2
                            self._sample_count += 1
                            self._last_mono = now_mono
                            self._last_wall = now_wall
                    if not finger_out:
                        meas_count += 1
                        if meas_count % PING_INTERVAL == 0:
                            try:
                                self._write(CMD_PING)
                            except OSError as exc:
                                self._error = f"保活失败：{exc}"
                                self._running = False
                                break
                elif item[0] == "amp":
                    _, wave, _bar, finger_out = item
                    with self._lock:
                        self._pleth = wave
                        self._pleth_history.append(wave)
                        self._ppg_samples.append({
                            "sample_idx": self._ppg_sample_count,
                            "wall_time": now_wall,
                            "mono_time": now_mono,
                            "pleth": wave,
                            "finger": not finger_out,
                        })
                        self._ppg_sample_count += 1
                        if finger_out:
                            self._finger = False
        self._running = False

    # ---- 对外读取 ----
    def is_running(self):
        return self._running

    def reading(self):
        """线程安全地取最新读数快照。"""
        with self._lock:
            age = None
            if self._last_mono is not None:
                age = time.perf_counter() - self._last_mono
            stale = age is not None and age > STALE_SECONDS
            valid = self._finger and not stale and self._spo2 is not None
            return {
                "spo2": self._spo2 if valid else None,
                "pr": self._pr if valid else None,
                "pleth": self._pleth,
                "finger": self._finger,
                "sample_count": self._sample_count,
                "ppg_sample_count": self._ppg_sample_count,
                "age_seconds": None if age is None else round(age, 2),
                "stale": stale,
            }

    def info(self):
        return {
            "connected": self._running,
            "product": self.product,
            "model": self.model,
            "vid": f"0x{VID:04X}",
            "pid": f"0x{PID:04X}",
            "error": self._error,
        }

    def pleth_waveform(self):
        with self._lock:
            return list(self._pleth_history)

    def clear_ppg_samples(self):
        """清空原始 PPG 样本缓存，通常在开始新录制时调用。"""
        with self._lock:
            self._ppg_samples.clear()
            self._ppg_sample_count = 0

    def ppg_samples_between(self, start_mono=None, end_mono=None):
        """返回指定单调时间窗口内的原始 PPG 波形样本。"""
        with self._lock:
            samples = list(self._ppg_samples)
        if start_mono is not None:
            samples = [s for s in samples if s["mono_time"] >= start_mono]
        if end_mono is not None:
            samples = [s for s in samples if s["mono_time"] <= end_mono]
        return samples


def list_oximeters():
    """枚举已连接的 CMS50E（VID/PID 匹配）。"""
    if not _HID_OK:
        return []
    out = []
    try:
        for d in hid.enumerate(VID, PID):
            path = d.get("path")
            out.append({
                "path": path.decode("ascii", "ignore") if isinstance(path, bytes) else path,
                "product": d.get("product_string"),
                "vid": f"0x{d.get('vendor_id', 0):04X}",
                "pid": f"0x{d.get('product_id', 0):04X}",
            })
    except Exception:  # noqa: BLE001
        return out
    return out


def hid_available():
    return _HID_OK
