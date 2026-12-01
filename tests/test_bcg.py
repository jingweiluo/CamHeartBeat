import importlib.util
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
APP_NAMES = ("Data_collection",)
EXAMPLE = bytes.fromhex(
    "4F 64 61 74 61 1C 06 B0 15 5B 21 62 23 C1 1A F6 12 FB 13 FB 15 "
    "77 12 A0 10 25 12 E4 14 1F 13 96 11 2D 0C 77 0B C8 13 D0 0B BA "
    "0C 2B 0E 2B 15 CC 19 E8 12 AC 12 8D 0F 94 0F 42 64 61 74 61 10 00 50 99"
)


@pytest.fixture(params=APP_NAMES)
def bcg(request):
    path = ROOT / request.param / "webapp" / "bcg.py"
    spec = importlib.util.spec_from_file_location("bcg_" + request.param, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_spec_example_decodes_signal_and_metrics(bcg):
    parser = bcg.BCGParser()
    frame, = parser.feed(EXAMPLE)
    assert len(frame["piezo"]) == 25
    assert frame["piezo"][:4] == [1564, 5552, 8539, 9058]
    assert frame["pressure"] == 3988
    assert (frame["sequence"], frame["state"], frame["hr"], frame["respiration"]) == (16, 0, 80, 15.3)


def test_stream_handles_fragments_noise_and_header_bytes_in_signal(bcg):
    packet = b"Odata" + b"Bdata!" + struct.pack("<h", -32768) + bytes(42) + struct.pack("<h", 4096) + b"Bdata\x3b\x03\x00\x00"
    parser = bcg.BCGParser()
    stream = b"garbage" + packet + EXAMPLE
    frames = []
    for start in range(0, len(stream), 7):
        frames.extend(parser.feed(stream[start:start + 7]))
    assert len(frames) == 2
    assert frames[0]["piezo"][3] == -32768
    assert (frames[0]["pressure"], frames[0]["state"], frames[0]["hr"], frames[0]["respiration"]) == (4096, 3, 0, 0.0)
    assert frames[1]["hr"] == 80


def test_corrupted_frame_resynchronizes_to_next_complete_frame(bcg):
    corrupt = bytearray(EXAMPLE)
    corrupt[57] = 0
    frames = bcg.BCGParser().feed(bytes(corrupt) + EXAMPLE)
    assert len(frames) == 1
    assert frames[0]["sequence"] == 16


class FakeSerial:
    def __init__(self, port, **settings):
        self.port = port
        self.settings = settings
        self.pending = bytearray()
        self.writes = []
        self.closed = False
        self.fail_read = False

    def write(self, command):
        self.writes.append(command)
        if command == b"TAOSE":
            self.pending.extend(b"OK")
        elif command == b"TAOSH":
            self.pending.extend(b"\x00OK")
        elif command == b"TAOSG":
            self.pending.extend(EXAMPLE)
        return len(command)

    def read(self, size):
        if self.fail_read:
            raise OSError("串口断开")
        if not self.pending:
            time.sleep(0.01)
        result = bytes(self.pending[:size])
        del self.pending[:size]
        return result

    def close(self):
        self.closed = True


def wait_for(predicate):
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    pytest.fail("timed out waiting for BCG output")


def test_worker_reads_without_camera_and_sends_stop(bcg, monkeypatch):
    devices = []
    def open_serial(*args, **kwargs):
        device = FakeSerial(*args, **kwargs)
        devices.append(device)
        return device
    monkeypatch.setattr(bcg.serial, "Serial", open_serial)
    worker = bcg.BCGWorker("COM7")
    worker.start()
    try:
        wait_for(lambda: worker.reading()["sample_count"] == 1)
        value = worker.reading()
        assert (value["hr"], value["respiration"], value["pressure"]) == (80, 15.3, 3988)
        assert len(value["waveform"]) == 25
        assert devices[0].settings["baudrate"] == 115200
        assert devices[0].writes[:3] == [b"TAOSE", b"TAOSH", b"TAOSG"]
    finally:
        worker.stop()
    assert devices[0].writes[-1] == b"TAOSE"
    assert devices[0].closed


def test_worker_reports_disconnect_and_stale_reading(bcg, monkeypatch):
    devices = []
    def open_serial(*args, **kwargs):
        device = FakeSerial(*args, **kwargs)
        devices.append(device)
        return device
    monkeypatch.setattr(bcg.serial, "Serial", open_serial)
    worker = bcg.BCGWorker("COM7")
    worker.start()
    try:
        wait_for(lambda: worker.reading()["sample_count"] == 1)
        devices[0].fail_read = True
        wait_for(lambda: worker.info()["error"] is not None)
        assert not worker.is_running()
        assert worker.reading()["hr"] is None
        assert "串口断开" in worker.info()["error"]
    finally:
        worker.stop()
    assert devices[0].closed


def test_worker_clears_old_readings_when_device_stops_sending(bcg, monkeypatch):
    monkeypatch.setattr(bcg.serial, "Serial", FakeSerial)
    monkeypatch.setattr(bcg, "STALE_SECONDS", 0.05)
    worker = bcg.BCGWorker("COM7")
    worker.start()
    try:
        wait_for(lambda: worker.reading()["sample_count"] == 1)
        wait_for(lambda: worker.reading()["stale"])
        reading = worker.reading()
        assert reading["hr"] is None
        assert reading["respiration"] is None
        assert reading["state"] is None
        assert reading["waveform"] == []
        assert worker.is_running()
    finally:
        worker.stop()


def test_stop_reply_ignores_ok_inside_streaming_binary_frame(bcg, monkeypatch):
    devices = []
    class StreamingSerial(FakeSerial):
        def write(self, command):
            if command == b"TAOSE" and not self.writes:
                self.writes.append(command)
                frame = bytearray(EXAMPLE)
                frame[5:7] = b"OK"
                self.pending.extend(frame + b"OK")
                return len(command)
            return super().write(command)
        def read(self, size):
            return super().read(min(size, 7))
    def open_serial(*args, **kwargs):
        device = StreamingSerial(*args, **kwargs)
        devices.append(device)
        return device
    monkeypatch.setattr(bcg.serial, "Serial", open_serial)
    worker = bcg.BCGWorker("COM7")
    worker.start()
    try:
        wait_for(lambda: worker.reading()["sample_count"] == 1)
        assert worker.reading()["hr"] == 80
    finally:
        worker.stop()
    assert devices[0].closed


def test_stop_reply_waits_for_delayed_ack_after_frame_ending_in_ok(bcg, monkeypatch):
    class DelayedSerial(FakeSerial):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.ack_at = None
            self.ack_sent = False
        def write(self, command):
            if command == b"TAOSE" and not self.writes:
                self.writes.append(command)
                frame = bytearray(EXAMPLE)
                frame[-2:] = b"OK"
                self.pending.extend(frame)
                self.ack_at = time.monotonic() + 0.10
                return len(command)
            if command == b"TAOSH" and not self.ack_sent:
                raise RuntimeError("status query sent before stop reply")
            return super().write(command)
        def read(self, size):
            if self.ack_at and not self.ack_sent and time.monotonic() >= self.ack_at:
                self.pending.extend(b"OK")
                self.ack_sent = True
            return super().read(size)
    monkeypatch.setattr(bcg.serial, "Serial", DelayedSerial)
    worker = bcg.BCGWorker("COM7")
    worker.start()
    try:
        wait_for(lambda: worker.reading()["sample_count"] == 1)
        assert worker.reading()["hr"] == 80
    finally:
        worker.stop()


def test_no_first_frame_eventually_reports_signal_timeout(bcg, monkeypatch):
    class SilentSerial(FakeSerial):
        def write(self, command):
            if command == b"TAOSG":
                self.writes.append(command)
                return len(command)
            return super().write(command)
    monkeypatch.setattr(bcg.serial, "Serial", SilentSerial)
    monkeypatch.setattr(bcg, "STALE_SECONDS", 0.05)
    worker = bcg.BCGWorker("COM7")
    worker.start()
    try:
        wait_for(lambda: worker.reading()["stale"])
        assert worker.reading()["sample_count"] == 0
        assert worker.is_running()
    finally:
        worker.stop()


def test_waveform_does_not_join_data_across_long_disconnect(bcg, monkeypatch):
    devices = []
    def open_serial(*args, **kwargs):
        device = FakeSerial(*args, **kwargs)
        devices.append(device)
        return device
    monkeypatch.setattr(bcg.serial, "Serial", open_serial)
    monkeypatch.setattr(bcg, "STALE_SECONDS", 0.05)
    worker = bcg.BCGWorker("COM7")
    worker.start()
    try:
        wait_for(lambda: worker.reading()["stale"])
        devices[0].pending.extend(EXAMPLE)
        wait_for(lambda: worker.reading()["sample_count"] == 2)
        assert len(worker.reading()["waveform"]) == 25
    finally:
        worker.stop()


def test_waveform_does_not_join_missing_sequences_and_accepts_wraparound(bcg, monkeypatch):
    def packet(sequence):
        result = bytearray(EXAMPLE)
        result[62] = sequence
        return result
    devices = []
    class SequenceSerial(FakeSerial):
        def write(self, command):
            if command == b"TAOSG":
                self.writes.append(command)
                self.pending.extend(packet(58) + packet(59) + packet(0))
                return len(command)
            return super().write(command)
    def open_serial(*args, **kwargs):
        device = SequenceSerial(*args, **kwargs)
        devices.append(device)
        return device
    monkeypatch.setattr(bcg.serial, "Serial", open_serial)
    worker = bcg.BCGWorker("COM7")
    worker.start()
    try:
        wait_for(lambda: worker.reading()["sample_count"] == 3)
        assert len(worker.reading()["waveform"]) == 75
        devices[0].pending.extend(packet(2))
        wait_for(lambda: worker.reading()["sample_count"] == 4)
        assert len(worker.reading()["waveform"]) == 25
    finally:
        worker.stop()


def test_hardware_fault_aborts_connection_and_closes_port(bcg, monkeypatch):
    devices = []
    class FaultySerial(FakeSerial):
        def write(self, command):
            if command == b"TAOSH":
                self.writes.append(command)
                self.pending.extend(b"\x01OK")
                return len(command)
            return super().write(command)
    def open_serial(*args, **kwargs):
        device = FaultySerial(*args, **kwargs)
        devices.append(device)
        return device
    monkeypatch.setattr(bcg.serial, "Serial", open_serial)
    worker = bcg.BCGWorker("COM7")
    with pytest.raises(RuntimeError, match="硬件状态异常"):
        worker.start()
    assert devices[0].closed
    assert not worker.is_running()
    assert b"TAOSG" not in devices[0].writes


@pytest.mark.parametrize("app_name", APP_NAMES)
def test_frontend_requires_explicit_port_and_renders_bcg(app_name):
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required for the frontend behavior test")
    result = subprocess.run(
        [node, str(ROOT / "tests" / "bcg_ui_check.js"), str(ROOT / app_name / "webapp" / "static" / "bcg.js")],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=10,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("app_name", APP_NAMES)
def test_flask_integration_for_each_standalone_app(app_name):
    result = subprocess.run(
        [sys.executable, str(ROOT / "tests" / "bcg_api_check.py"), str(ROOT / app_name)],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
