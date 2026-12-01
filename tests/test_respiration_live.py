import math
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Data_collection"))

from webapp.respiration import RespirationEstimator, modulation_rr


def _rgb(t):
    pulse = (1 + 0.7 * np.sin(2 * np.pi * 0.25 * t)) * np.sin(2 * np.pi * 1.2 * t)
    return np.array([100 + 2 * pulse, 100 + 3.5 * pulse, 100 + 1.2 * pulse])


def test_branch_am_baseline_estimates_modulated_pulse_and_rejects_flat_input():
    t = np.arange(960) / 30
    wave = (1 + 0.7 * np.sin(2 * np.pi * 0.25 * t)) * np.sin(2 * np.pi * 1.2 * t)
    assert abs(modulation_rr(wave, 30) - 15) < 1
    assert math.isnan(modulation_rr(np.zeros(960), 30))
    assert math.isnan(modulation_rr(wave[:300], 30))


def test_live_estimator_requires_full_window_and_clears_stale_values():
    estimator = RespirationEstimator()
    for i in range(960):
        t = i / 30
        estimator.update(_rgb(t), t)
    assert estimator.snapshot()["rate"] is None
    estimator.update(_rgb(32), 32)
    result = estimator.snapshot()
    assert result["method"] == "POS+AM"
    assert abs(result["rate"] - 15) < 2
    assert result["status"] == "measuring"

    estimator.update(None, 32.1)
    assert estimator.snapshot()["rate"] is None
    assert estimator.snapshot()["status"] == "waiting_face"
    estimator.update(_rgb(34), 34, enabled=False)
    assert estimator.snapshot()["status"] == "disabled"
    estimator.reset()
    assert estimator.snapshot()["rate"] is None


def test_timestamp_gap_discards_old_window():
    estimator = RespirationEstimator()
    for i in range(30 * 32 + 1):
        t = i / 30
        estimator.update(_rgb(t), t)
    assert estimator.snapshot()["rate"] is not None
    estimator.update(_rgb(33), 33)
    result = estimator.snapshot()
    assert result["rate"] is None
    assert result["seconds"] == 0


def test_frozen_camera_expires_reading_without_another_frame():
    estimator = RespirationEstimator()
    for i in range(30 * 32 + 1):
        t = i / 30
        estimator.update(_rgb(t), t)
    assert estimator.snapshot(now=32.3)["rate"] is not None
    result = estimator.snapshot(now=32.6)
    assert result["rate"] is None
    assert result["status"] == "waiting_face"


def test_low_camera_frame_rate_does_not_turn_aliasing_into_a_breathing_rate():
    estimator = RespirationEstimator()
    for i in range(3 * 33 + 1):
        t = i / 3
        pulse = np.sin(2 * np.pi * 1.2 * t) + 0.8 * np.sin(2 * np.pi * 4 * t)
        estimator.update(np.array([100 + 2 * pulse, 100 + 3.5 * pulse, 100 + 1.2 * pulse]), t)
    result = estimator.snapshot()
    assert result["rate"] is None
    assert result["status"] == "low_fps"


def test_exactly_ten_fps_is_accepted_despite_timestamp_rounding():
    estimator = RespirationEstimator()
    for i in range(10 * 33 + 1):
        t = i / 10
        estimator.update(_rgb(t), t)
    result = estimator.snapshot()
    assert result["rate"] is not None
    assert abs(result["rate"] - 15) < 2


def test_slow_segment_clears_a_previous_rate_even_if_full_window_fps_was_high():
    estimator = RespirationEstimator()
    for i in range(30 * 33 + 1):
        t = i / 30
        estimator.update(_rgb(t), t)
    assert estimator.snapshot()["rate"] is not None
    for i in range(1, 10):
        t = 33 + i / 3
        estimator.update(_rgb(t), t)
    result = estimator.snapshot()
    assert result["rate"] is None
    assert result["status"] == "low_fps"


def test_periodic_missing_frames_are_not_mistaken_for_breathing():
    estimator = RespirationEstimator()
    for i in range(30 * 40 + 1):
        t = i / 30
        if i % 120 < 9:
            continue
        pulse = np.sin(2 * np.pi * 1.2 * t)
        estimator.update(np.array([100 + 2 * pulse, 100 + 3.5 * pulse, 100 + 1.2 * pulse]), t)
    assert estimator.snapshot()["rate"] is None


def test_respiration_face_signal_drops_on_detection_failure(monkeypatch):
    from webapp import pipeline

    monkeypatch.setattr(pipeline, "_load_detector_safe", lambda *args: None)
    detections = iter([(10, 10, 80, 80), None, (10, 10, 80, 80)])
    monkeypatch.setattr(pipeline.br, "detect_face", lambda *_: next(detections))
    processor = pipeline.RppgProcessor(detection_interval=0)
    frame = np.full((100, 100, 3), 100, dtype=np.uint8)
    assert processor.update(frame, 10, estimate=False) is not None
    assert processor.respiration_face_detected
    assert processor.update(frame, 10.4, estimate=False) is not None
    assert not processor.respiration_face_detected
    assert processor.update(frame, 10.8, estimate=False) is not None
    assert processor.respiration_face_detected


def test_api_and_page_expose_camera_respiration_separately():
    from webapp import server

    client = server.app.test_client()
    status = client.get("/api/status").get_json()
    assert status["respiration"]["rate"] is None
    assert status["respiration"]["method"] == "POS+AM"
    page = client.get("/").get_data(as_text=True)
    assert 'id="cameraResp"' in page and 'id="bcgResp"' in page
    assert page.index("/static/respiration.js") < page.index("/static/app.js")


def test_inference_switch_and_reset_report_current_state(monkeypatch):
    from webapp import server

    engine = server.Engine()
    monkeypatch.setattr(server, "engine", engine)
    client = server.app.test_client()
    client.post("/api/infer", json={"enabled": False})
    assert client.get("/api/status").get_json()["respiration"]["status"] == "disabled"
    client.post("/api/reset", json={})
    assert client.get("/api/status").get_json()["respiration"]["status"] == "disabled"
    client.post("/api/camera/stop", json={})
    assert client.get("/api/status").get_json()["respiration"]["status"] == "disabled"
    client.post("/api/infer", json={"enabled": True})
    status = client.get("/api/status").get_json()
    assert status["infer_enabled"] and status["respiration"]["status"] == "waiting_face"


def test_switching_heart_rate_method_does_not_clear_respiration(monkeypatch):
    from webapp import server

    engine = server.Engine()
    monkeypatch.setattr(server, "engine", engine)
    monkeypatch.setattr(server.time, "perf_counter", lambda: 32.0)
    for i in range(30 * 32 + 1):
        t = i / 30
        engine.respiration.update(_rgb(t), t)
    before = engine.status()["respiration"]["rate"]
    assert before is not None
    server.app.test_client().post("/api/infer", json={"enabled": True, "method": "chrom"})
    assert engine.status()["respiration"]["rate"] == before


def test_disabling_inference_cannot_be_overwritten_by_an_inflight_frame(monkeypatch):
    from types import SimpleNamespace
    from webapp import server

    engine = server.Engine()
    monkeypatch.setattr(server, "engine", engine)
    begun, release, disabled = threading.Event(), threading.Event(), threading.Event()
    original = engine.respiration.update
    def delayed(rgb, timestamp, enabled=True):
        if enabled:
            begun.set()
            assert release.wait(3)
        return original(rgb, timestamp, enabled)
    engine.respiration.update = delayed
    engine.processor = SimpleNamespace(update=lambda *_args, **_kwargs: _rgb(1), respiration_face_detected=True,
                                       overlay_geometry=lambda: (None, None), detect_visual_face=lambda _frame: None)
    frames = iter([(np.zeros((4, 4, 3)), 1.0, 1.0, 1)])
    engine.camera = SimpleNamespace(read=lambda: next(frames, (None, None, None, None)))
    engine._remember_frame_rgb = lambda *_: None
    engine._encode_preview = lambda *_: None
    engine._running = True
    worker = threading.Thread(target=engine._loop, daemon=True)
    worker.start()
    assert begun.wait(3)
    def disable():
        server.app.test_client().post("/api/infer", json={"enabled": False})
        disabled.set()
    request = threading.Thread(target=disable, daemon=True)
    request.start()
    disabled.wait(.2)
    release.set()
    assert disabled.wait(3)
    engine._running = False
    worker.join(3)
    request.join(3)
    assert engine.respiration.snapshot()["status"] == "disabled"


def test_stopped_camera_ignores_a_late_frame():
    from types import SimpleNamespace
    from webapp import server

    engine = server.Engine()
    begun, release = threading.Event(), threading.Event()
    def delayed(*_args, **_kwargs):
        begun.set()
        assert release.wait(5)
        return _rgb(1)
    engine.processor = SimpleNamespace(update=delayed, respiration_face_detected=True,
                                       overlay_geometry=lambda: (None, None), detect_visual_face=lambda _frame: None)
    frames = iter([(np.zeros((4, 4, 3)), 1.0, 1.0, 1)])
    engine.camera = SimpleNamespace(read=lambda: next(frames, (None, None, None, None)), stop=lambda: None)
    engine._remember_frame_rgb = lambda *_: None
    engine._encode_preview = lambda *_: None
    engine._running = True
    worker = threading.Thread(target=engine._loop, daemon=True)
    engine._engine_thread = worker
    worker.start()
    assert begun.wait(3)
    engine.stop_camera()
    assert engine.respiration.snapshot()["status"] == "waiting_face"
    release.set()
    worker.join(3)
    assert not worker.is_alive()
    assert engine.respiration.snapshot()["status"] == "waiting_face"
    assert engine.respiration.snapshot()["error"] is None


def test_browser_shows_and_clears_camera_respiration():
    node = shutil.which("node")
    if node is None:
        return
    result = subprocess.run(
        [node, str(ROOT / "tests" / "respiration_ui_check.js"),
         str(ROOT / "Data_collection" / "webapp" / "static" / "respiration.js")],
        capture_output=True, text=True, encoding="utf-8", timeout=10,
    )
    assert result.returncode == 0, result.stdout + result.stderr
