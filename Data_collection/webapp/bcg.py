"""uiSleep UART BCG 数据接收；每个 TAOSG 数据帧包含一秒的信号和指标。"""
import struct
import threading
import time
from collections import deque

try:
    import serial
    from serial.tools import list_ports
except ImportError:
    serial = None
    list_ports = None


STATE_NAMES = {0: "在床", 1: "离床", 2: "体动", 3: "弱呼吸", 4: "重物", 5: "打鼾"}
STALE_SECONDS = 3.0


def list_bcg_ports():
    if list_ports is None:
        return []
    return [{"device": port.device, "description": port.description} for port in list_ports.comports()]


def serial_available():
    return serial is not None


class BCGParser:
    def __init__(self):
        self.buffer = bytearray()

    def feed(self, data):
        self.buffer.extend(data)
        frames = []
        while True:
            start = self.buffer.find(b"Odata")
            if start < 0:
                # 保留可能被拆开的帧头。
                self.buffer[:] = self.buffer[-4:]
                break
            del self.buffer[:start]
            if len(self.buffer) < 66:
                break
            # 信号是二进制数据，不能在它内部搜索 Bdata。
            if self.buffer[57:62] != b"Bdata" or self.buffer[62] > 59:
                del self.buffer[0]
                continue
            packet = bytes(self.buffer[:66])
            del self.buffer[:66]
            samples = struct.unpack("<26h", packet[5:57])
            frames.append({
                "piezo": list(samples[:25]),
                "pressure": samples[25],
                "sequence": packet[62],
                "state": packet[63],
                "hr": packet[64],
                "respiration": packet[65] / 10.0,
            })
        return frames


class BCGWorker:
    def __init__(self, port):
        self.port = port
        self._device = None
        self._thread = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._connected = False
        self._error = None
        self._started_mono = None
        self._last_mono = None
        self._last = None
        self._waveform = deque(maxlen=250)
        self._sample_count = 0

    def _read_reply(self, size, label):
        reply = bytearray()
        deadline = time.monotonic() + 3.0
        while len(reply) < size and time.monotonic() < deadline:
            reply.extend(self._device.read(size - len(reply)))
        if len(reply) != size:
            raise RuntimeError(f"BCG {label}无应答，请确认串口和设备连接")
        return bytes(reply)

    def start(self):
        if serial is None:
            raise RuntimeError("未安装 pyserial，请运行 pip install pyserial")
        self._device = serial.Serial(
            port=self.port, baudrate=115200, bytesize=8, parity="N", stopbits=1,
            timeout=0.2, write_timeout=1,
        )
        try:
            self._device.write(b"TAOSE")
            # 先剥离完整数据帧，帧尾也可能恰好是 OK。
            deadline = time.monotonic() + 3.0
            pending = bytearray()
            acknowledged = False
            while time.monotonic() < deadline:
                chunk = self._device.read(256)
                pending.extend(chunk)
                while True:
                    start = pending.find(b"Odata")
                    if start < 0 or len(pending) - start < 66:
                        break
                    if pending[start + 57:start + 62] == b"Bdata" and pending[start + 62] <= 59:
                        del pending[:start + 66]
                    else:
                        del pending[:start + 1]
                if not chunk and start < 0 and pending.endswith(b"OK"):
                    acknowledged = True
                    break
            if not acknowledged:
                raise RuntimeError("BCG 停止指令无应答，请确认串口和设备连接")
            self._device.write(b"TAOSH")
            response = self._read_reply(3, "状态查询")
            if response[1:] != b"OK":
                raise RuntimeError("BCG 状态查询应答无效")
            if response[0] != 0:
                raise RuntimeError(f"BCG 硬件状态异常：{response[0]}")
            self._device.write(b"TAOSG")
        except Exception:
            self._device.close()
            self._device = None
            raise
        self._started_mono = time.monotonic()
        self._connected = True
        self._thread = threading.Thread(target=self._run, name="bcg-uart", daemon=True)
        self._thread.start()
        return self.info()

    def _run(self):
        parser = BCGParser()
        try:
            while not self._stop.is_set():
                data = self._device.read(256)
                for frame in parser.feed(data):
                    now = time.monotonic()
                    with self._lock:
                        if self._last is not None and (
                            now - self._last_mono > STALE_SECONDS
                            or frame["sequence"] != (self._last["sequence"] + 1) % 60
                        ):
                            self._waveform.clear()
                        self._last = frame
                        self._waveform.extend(frame["piezo"])
                        self._last_mono = now
                        self._sample_count += 1
        except Exception as exc:
            with self._lock:
                self._error = str(exc)
                self._connected = False
        finally:
            try:
                self._device.write(b"TAOSE")
            except Exception:
                pass
            self._device.close()
            with self._lock:
                self._connected = False

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join()

    def is_running(self):
        with self._lock:
            return self._connected

    def info(self):
        with self._lock:
            return {"connected": self._connected, "port": self.port, "error": self._error}

    def reading(self):
        with self._lock:
            last = self._last_mono if self._last_mono is not None else self._started_mono
            age = None if last is None else time.monotonic() - last
            stale = age is not None and age > STALE_SECONDS
            frame = self._last if self._connected and not stale else None
            return {
                "hr": frame["hr"] or None if frame else None,
                "respiration": frame["respiration"] if frame else None,
                "state": frame["state"] if frame else None,
                "state_name": STATE_NAMES.get(frame["state"], f"未知状态 {frame['state']}") if frame else None,
                "pressure": frame["pressure"] if frame else None,
                "sequence": frame["sequence"] if frame else None,
                "waveform": list(self._waveform) if frame else [],
                "sample_count": self._sample_count,
                "age_seconds": round(age, 2) if age is not None else None,
                "stale": stale,
            }
