"""Polar OH1（及任意标准 BLE 心率带）实时心率读取线程。

OH1 通过蓝牙低功耗（BLE）广播标准心率服务（Heart Rate Service 0x180D），
主机订阅心率测量特征 0x2A37 即可实时拿到 BPM（部分设备还带 RR 间期）。
bleak 基于 asyncio，这里用一个跑独立事件循环的后台线程把它包成与
OximeterWorker 一致的同步接口（start/stop/reading/info/is_running）。

未装 bleak / 蓝牙不可用 / 设备未激活时全部优雅降级，不影响平台其余功能。
注意：BLE 同一时刻只能被一个主机连接，若手机 App（Polar Flow 等）已连着 OH1，
电脑会连不上。
"""
import asyncio
import threading
import time

try:
    from bleak import BleakClient, BleakScanner
    _BLE_OK = True
    _BLE_IMPORT_ERROR = None
except Exception as _exc:  # noqa: BLE001
    _BLE_OK = False
    _BLE_IMPORT_ERROR = str(_exc)

# 已知的 Polar OH1 地址（可被 start(address=...) 覆盖）
DEFAULT_ADDRESS = "24:AC:AC:0A:DF:80"
DEFAULT_NAME = "Polar OH1"
HRM_CHAR = "00002a37-0000-1000-8000-00805f9b34fb"
STALE_SECONDS = 5.0
SCAN_TIMEOUT = 10.0
CONNECT_WAIT = 14.0        # start() 等待连接结果的上限


def parse_hrm(data):
    """解析标准心率测量特征；返回 (hr_bpm, [rr_ms...])。

    byte0 标志位：bit0=HR 为 uint16(否则 uint8)，bit3=能量存在，bit4=RR 存在。
    RR 单位 1/1024 秒。
    """
    flags = data[0]
    i = 1
    if flags & 0x01:
        hr = int.from_bytes(data[i:i + 2], "little")
        i += 2
    else:
        hr = data[i]
        i += 1
    if flags & 0x08:          # 能量消耗字段（跳过）
        i += 2
    rr = []
    if flags & 0x10:          # RR 间期
        while i + 2 <= len(data):
            val = int.from_bytes(data[i:i + 2], "little")
            i += 2
            rr.append(round(val / 1024.0 * 1000.0, 1))
    return hr, rr


class BleHrWorker:
    """后台线程 + asyncio 事件循环，连接 BLE 心率带并保存最新心率。"""

    def __init__(self, address=DEFAULT_ADDRESS, name=DEFAULT_NAME):
        self.address = address or DEFAULT_ADDRESS
        self.name = name or DEFAULT_NAME

        self._thread = None
        self._loop = None
        self._stop_evt = None            # asyncio.Event，在事件循环内创建
        self._ready = threading.Event()  # 连接成功或失败时置位
        self._running = False
        self._connected = False
        self._error = None

        self._lock = threading.Lock()
        self._hr = None
        self._rr = []
        self._sample_count = 0
        self._last_mono = None
        self._last_wall = None

    # ---- 生命周期 ----
    def start(self, timeout=CONNECT_WAIT):
        if not _BLE_OK:
            raise RuntimeError(f"未安装 bleak，无法读取蓝牙心率带（pip install bleak）：{_BLE_IMPORT_ERROR}")
        if self._running:
            return self.info()
        self._ready.clear()
        self._error = None
        self._connected = False
        self._running = True
        self._thread = threading.Thread(target=self._thread_main, name="ble-hr", daemon=True)
        self._thread.start()

        if not self._ready.wait(timeout):
            self.stop()
            raise RuntimeError("连接心率带超时（确认已戴上激活、未被手机 App 占用）")
        if self._error:
            err = self._error
            self.stop()
            raise RuntimeError(err)
        return self.info()

    def stop(self):
        self._running = False
        if self._loop is not None and self._stop_evt is not None:
            try:
                self._loop.call_soon_threadsafe(self._stop_evt.set)
            except Exception:  # noqa: BLE001
                pass
        if self._thread is not None:
            self._thread.join(timeout=6.0)
            self._thread = None
        self._connected = False

    # ---- asyncio 部分（均在工作线程内运行）----
    def _thread_main(self):
        try:
            asyncio.run(self._run())
        except Exception as exc:  # noqa: BLE001
            self._error = self._error or str(exc)
            self._ready.set()
        finally:
            self._running = False
            self._connected = False

    async def _run(self):
        self._loop = asyncio.get_running_loop()
        self._stop_evt = asyncio.Event()
        try:
            dev = await BleakScanner.find_device_by_address(self.address, timeout=SCAN_TIMEOUT)
            if dev is None:
                self._error = "未发现心率带（确认已激活、就近、未被手机连接）"
                self._ready.set()
                return
            if dev.name:
                self.name = dev.name

            def on_disconnect(_client):
                self._connected = False
                if self._loop is not None and self._stop_evt is not None:
                    self._loop.call_soon_threadsafe(self._stop_evt.set)

            async with BleakClient(dev, disconnected_callback=on_disconnect) as client:
                self._connected = bool(client.is_connected)
                await client.start_notify(HRM_CHAR, self._on_hr)
                self._ready.set()                 # 通知 start() 连接成功
                await self._stop_evt.wait()        # 阻塞直到 stop() 或断连
                try:
                    await client.stop_notify(HRM_CHAR)
                except Exception:  # noqa: BLE001
                    pass
        except Exception as exc:  # noqa: BLE001
            self._error = str(exc)
            self._ready.set()

    def _on_hr(self, _char, data):
        try:
            hr, rr = parse_hrm(bytes(data))
        except Exception:  # noqa: BLE001
            return
        now_mono = time.perf_counter()
        now_wall = time.time()
        with self._lock:
            self._hr = hr
            self._rr = rr
            self._sample_count += 1
            self._last_mono = now_mono
            self._last_wall = now_wall

    # ---- 对外读取 ----
    def is_running(self):
        return self._running and self._connected

    def reading(self):
        with self._lock:
            age = None
            if self._last_mono is not None:
                age = time.perf_counter() - self._last_mono
            stale = age is not None and age > STALE_SECONDS
            valid = self._hr is not None and not stale
            return {
                "hr": self._hr if valid else None,
                "rr": list(self._rr) if valid else [],
                "sample_count": self._sample_count,
                "age_seconds": None if age is None else round(age, 2),
                "stale": stale,
            }

    def info(self):
        return {
            "connected": self._connected,
            "address": self.address,
            "name": self.name,
            "error": self._error,
        }


async def _scan(timeout):
    out = []
    devices = await BleakScanner.discover(timeout=timeout, return_adv=True)
    hr_uuid = "0000180d-0000-1000-8000-00805f9b34fb"
    for addr, (dev, adv) in devices.items():
        name = adv.local_name or dev.name or ""
        uuids = [u.lower() for u in (adv.service_uuids or [])]
        if hr_uuid in uuids or "polar" in name.lower() or "oh1" in name.lower():
            out.append({"address": addr, "name": name or "(无名)",
                        "rssi": adv.rssi, "hr_service": hr_uuid in uuids})
    out.sort(key=lambda d: -(d["rssi"] or -999))
    return out


def scan_hr_devices(timeout=8.0):
    """扫描附近的心率带（名字含 Polar/OH1 或广播 0x180D）。"""
    if not _BLE_OK:
        return []
    try:
        return asyncio.run(_scan(timeout))
    except Exception:  # noqa: BLE001
        return []


def ble_available():
    return _BLE_OK
