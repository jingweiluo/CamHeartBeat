import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Data_collection"))

from webapp import camera, respiration, server


def wait_until(predicate):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(.01)
    return False


class FakeCapture:
    def __init__(self, count):
        self.count = count
        self.next_id = 1

    def isOpened(self):
        return True

    def read(self):
        if self.next_id > self.count:
            return False, None
        frame = np.full((16, 16, 3), self.next_id, dtype=np.uint8)
        self.next_id += 1
        return True, frame

    def release(self):
        pass


def test_camera_queue_is_bounded_ordered_and_independent_of_recording(monkeypatch):
    worker = camera.CameraWorker()
    monkeypatch.setattr(worker, "_open_capture", lambda: FakeCapture(70))
    recorded = []

    def record(frame, wall, mono, frame_id):
        recorded.append((frame_id, int(frame[0, 0, 0])))
        frame[:] = 0

    worker.set_record_callback(record)
    try:
        worker.start()
        assert wait_until(lambda: len(recorded) == 69)
        frames = worker.read_since(0)
        assert [item[3] for item in frames] == list(range(7, 71))
        assert [int(item[0][0, 0, 0]) for item in frames] == list(range(7, 71))
        assert recorded == [(i, i) for i in range(2, 71)]
        assert [item[3] for item in worker.read_since(67)] == [68, 69, 70]
        assert all(a[2] < b[2] for a, b in zip(frames, frames[1:]))
        frames[-1][0][:] = 255
        assert int(worker.read_since(69)[0][0][0, 0, 0]) == 70
        assert worker.latest_frame_id() == 70
        assert worker.latest_frame_info()[0] == 70
    finally:
        worker.stop()
    assert worker.read_since(0) == []


class QueueCamera:
    def __init__(self, count=0):
        self.frames = []
        for i in range(1, count + 1):
            self.add(i)

    def add(self, frame_id):
        self.frames.append((np.full((100, 100, 3), frame_id, dtype=np.uint8),
                            1000 + frame_id / 20, 100 + frame_id / 20, frame_id))

    def read(self):
        return self.frames[-1] if self.frames else (None, None, None, None)

    def read_since(self, last_id):
        return [item for item in self.frames if item[3] > last_id]

    def latest_frame_id(self):
        return self.frames[-1][3] if self.frames else 0

    def latest_frame_info(self):
        return (self.frames[-1][3], self.frames[-1][2]) if self.frames else (0, None)

    def is_running(self):
        return True

    def info(self):
        return {}

    def stop(self):
        pass


def test_measurements_consume_every_frame_while_preview_thread_is_blocked():
    begun, release, finished = threading.Event(), threading.Event(), threading.Event()
    engine = server.Engine()
    source = QueueCamera(20)
    engine.camera = source

    def slow_preview(*_args, **_kwargs):
        begun.set()
        assert release.wait(5)
        return None

    engine.processor = SimpleNamespace(update=slow_preview)
    seen = {"face": [], "pos": [], "visual": [], "heart": []}

    def detect(frame):
        frame_id = int(frame[0, 0, 0])
        seen["face"].append(frame_id)
        return None if frame_id == 9 else (10, 10, 80, 80)

    def pos_update(rgb, timestamp, enabled=True):
        seen["pos"].append((timestamp, None if rgb is None else int(rgb[0])))

    def visual_update(frame, face, timestamp, enabled=True):
        seen["visual"].append((int(frame[0, 0, 0]), face, timestamp))

    def heart_update(frame, face, timestamp, enabled=True):
        seen["heart"].append((int(frame[0, 0, 0]), face, timestamp))
        if len(seen["heart"]) == 20:
            finished.set()

    engine.respiration = SimpleNamespace(update=pos_update, fail=lambda exc: (_ for _ in ()).throw(exc))
    engine.respiration_visual = SimpleNamespace(update=visual_update, fail=lambda exc: (_ for _ in ()).throw(exc))
    engine.rhythmformer = SimpleNamespace(update=heart_update, fail=lambda exc: (_ for _ in ()).throw(exc))
    engine._remember_frame_rgb = lambda *_: None
    engine._encode_preview = lambda *_: None
    engine._running = True
    preview = threading.Thread(target=engine._loop, daemon=True)
    measurement = threading.Thread(target=engine._measurement_loop, args=(source, SimpleNamespace(detect=detect)), daemon=True)
    try:
        preview.start()
        assert begun.wait(3)
        measurement.start()
        assert finished.wait(3)
        assert seen["face"] == list(range(1, 21))
        assert [x[0] for x in seen["visual"]] == list(range(1, 21))
        assert seen["visual"] == seen["heart"]
        assert [x[0] for x in seen["pos"]] == [100 + i / 20 for i in range(1, 21)]
        assert seen["pos"][8][1] is None and seen["visual"][8][1] is None
        assert all(value == i for i, (_t, value) in enumerate(seen["pos"], 1) if i != 9)
    finally:
        engine._running = False
        release.set()
        preview.join(3)
        measurement.join(3)


def test_temporary_detector_errors_preserve_respiration_collection():
    engine = server.Engine()
    source = QueueCamera(100)
    engine.camera = source
    engine._running = True
    errors = []
    engine.rhythmformer = SimpleNamespace(update=lambda *_a, **_k: None, fail=errors.append)

    def detect(frame):
        if 75 <= frame[0, 0, 0] <= 80:
            raise RuntimeError("temporary detector error")
        return (10, 10, 80, 80)

    worker = threading.Thread(target=engine._measurement_loop, args=(source, SimpleNamespace(detect=detect)), daemon=True)
    try:
        worker.start()
        assert wait_until(lambda: engine._measurement_completed_id == 100)
        for state in (engine.respiration.snapshot(), *engine.respiration_visual.snapshot_both()):
            assert state["status"] == "collecting"
            assert state["seconds"] > 4.5
        assert len(errors) == 6
    finally:
        engine._running = False
        worker.join(3)


def test_subject_change_rejects_prechange_queued_and_inflight_frames():
    begun, release, updated = threading.Event(), threading.Event(), threading.Event()
    engine = server.Engine()
    source = QueueCamera(1)
    engine.camera = source
    engine.vitals_subject = "old"
    seen = []

    def detect(frame):
        if int(frame[0, 0, 0]) == 1:
            begun.set()
            assert release.wait(5)
        return (10, 10, 80, 80)

    def heart_update(frame, _face, _timestamp, enabled=True):
        seen.append(int(frame[0, 0, 0]))
        updated.set()

    engine.respiration = SimpleNamespace(update=lambda *_a, **_k: None, reset=lambda: None)
    engine.respiration_visual = SimpleNamespace(update=lambda *_a, **_k: None, reset=lambda: None)
    engine.rhythmformer = SimpleNamespace(update=heart_update, reset=lambda: None)
    engine._running = True
    measurement = threading.Thread(target=engine._measurement_loop, args=(source, SimpleNamespace(detect=detect, reset=lambda: None)), daemon=True)
    try:
        measurement.start()
        assert begun.wait(3)
        engine.set_vitals_subject("new")
        source.add(2)
        release.set()
        assert updated.wait(3)
        assert seen == [2]
    finally:
        engine._running = False
        release.set()
        measurement.join(3)


def test_stopping_camera_rejects_inflight_detection_result():
    begun, release = threading.Event(), threading.Event()
    engine = server.Engine()
    source = QueueCamera(1)
    engine.camera = source
    updates = []

    def detect(_frame):
        begun.set()
        assert release.wait(5)
        return (10, 10, 80, 80)

    def update(*args, **kwargs):
        updates.append((args, kwargs))

    engine.respiration = SimpleNamespace(update=update, reset=lambda: None)
    engine.respiration_visual = SimpleNamespace(update=update, reset=lambda: None)
    engine.rhythmformer = SimpleNamespace(update=update, reset=lambda: None)
    engine._running = True
    measurement = threading.Thread(target=engine._measurement_loop, args=(source, SimpleNamespace(detect=detect)), daemon=True)
    engine._measurement_thread = measurement
    stopper = threading.Thread(target=engine.stop_camera, daemon=True)
    try:
        measurement.start()
        assert begun.wait(3)
        stopper.start()
        assert wait_until(lambda: not engine._running)
        release.set()
        stopper.join(3)
        measurement.join(3)
        assert not stopper.is_alive() and not measurement.is_alive()
        assert engine.camera is None
        assert not updates
    finally:
        release.set()


def test_status_uses_processed_time_during_fresh_backlog_and_real_time_when_stalled(monkeypatch):
    engine = server.Engine()
    source = QueueCamera(12)
    source.latest_frame_info = lambda: (12, 100.0)
    engine.camera = source
    engine._measurement_completed_id = 10
    engine._measurement_completed_mono = 99.5
    monkeypatch.setattr(server.time, "perf_counter", lambda: 100.1)
    observed = []

    def result(now):
        observed.append(now)
        return {"status": "waiting_face" if now - 99.5 > .15 else "measuring",
                "age_seconds": round(now - 98.5, 1)}

    engine.respiration = SimpleNamespace(snapshot=result)
    engine.respiration_visual = SimpleNamespace(snapshot_both=lambda now: (result(now), result(now)))
    engine.rhythmformer = SimpleNamespace(snapshot=lambda now: {**result(now), "hrv_age_seconds": round(now - 97.5, 1)})
    status = engine.status()
    assert observed == pytest.approx([99.6] * 3 + [99.5])
    assert status["respiration"]["status"] == "measuring"
    assert status["respiration"]["age_seconds"] == 1.6
    assert status["rhythmformer"]["hrv_age_seconds"] == 2.6

    observed.clear()
    source.latest_frame_info = lambda: (10, 99.5)
    status = engine.status()
    assert observed == [100.1] * 4
    assert status["rhythmformer"]["status"] == "waiting_face"
    observed.clear()
    source.latest_frame_info = lambda: (12, 99.5)
    status = engine.status()
    assert observed == [100.1] * 4
    assert status["rhythmformer"]["status"] == "waiting_face"


@pytest.mark.parametrize("processing_lag", [0.8, 5.2])
def test_neural_respiration_publishes_while_fresh_camera_frames_are_queued(monkeypatch, processing_lag):
    monkeypatch.setattr(respiration, "uniform", lambda _low, _high: 0.0)
    source_fps = 15
    first_timestamp = 100.0
    engine = server.Engine()
    window_seconds = engine.respiration_visual.window_seconds
    frame_count = round(window_seconds * source_fps) + 1
    now = first_timestamp + window_seconds
    monkeypatch.setattr(server.time, "perf_counter", lambda: now)
    started, release = threading.Event(), threading.Event()

    def predict(_window):
        started.set()
        assert release.wait(5)
        return {"visual": {"rr_bpm": 18.1, "valid": True}, "rppg": {"rr_bpm": 21.6, "valid": True}}

    engine.respiration_visual._predictor_factory = lambda: predict
    camera = QueueCamera()
    engine.camera = camera
    face = (12, 12, 24, 24)
    try:
        for i in range(frame_count):
            timestamp = first_timestamp + i / source_fps
            frame = np.full((64, 64, 3), (0, i // 256, i % 256), dtype=np.uint8)
            engine.respiration_visual.update(frame, face, timestamp)
        engine._measurement_completed_id = frame_count
        engine._measurement_completed_mono = now
        assert started.wait(5)

        now += processing_lag
        latest_frame = (frame_count + round(processing_lag * source_fps), now - 0.01)
        camera.latest_frame_info = lambda: latest_frame
        during = engine.status()["respiration_visual"]
        assert during["busy"] and during["seconds"] == round(window_seconds, 1)
        release.set()

        assert wait_until(lambda: not engine.status()["respiration_visual"]["busy"])
        status = engine.status()
        assert status["respiration_visual"]["rate"] == 18.1
        assert status["respiration_rppg"]["rate"] == 21.6
        assert status["respiration_visual"]["seconds"] == round(window_seconds, 1)

        now += 0.6
        status = engine.status()
        assert status["respiration_visual"]["rate"] == 18.1
        assert status["respiration_rppg"]["rate"] == 21.6
        assert status["respiration_visual"]["seconds"] == round(window_seconds, 1)

        now += 5.2
        status = engine.status()
        for route in ("respiration_visual", "respiration_rppg"):
            assert status[route]["rate"] is None
            assert status[route]["seconds"] == 0
    finally:
        release.set()
