import math
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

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
    assert estimator.snapshot()["rate"] is not None
    assert estimator.snapshot()["status"] == "face_missing"
    for i in range(2, 82):
        estimator.update(None, 32 + i / 10)
    assert estimator.snapshot()["rate"] is None
    assert estimator.snapshot()["status"] == "waiting_face"
    estimator.update(_rgb(34), 34, enabled=False)
    assert estimator.snapshot()["status"] == "disabled"
    estimator.reset()
    assert estimator.snapshot()["rate"] is None


def test_pos_short_face_loss_preserves_reading_and_window():
    estimator = RespirationEstimator()
    for i in range(30 * 32 + 1):
        estimator.update(_rgb(i / 30), i / 30)
    before = estimator.snapshot()["rate"]
    assert before is not None
    for i in range(1, 121):
        estimator.update(None, 32 + i / 30)
    missing = estimator.snapshot(now=36.0)
    assert missing["status"] == "face_missing"
    assert missing["rate"] == before
    assert missing["age_seconds"] == 4.0
    estimator.update(_rgb(36.1), 36.1)
    assert estimator.snapshot(now=36.1)["rate"] == before
    assert estimator.snapshot()["seconds"] == 32.0
    for i in range(1, 34):
        t = 36.1 + i / 30
        estimator.update(_rgb(t), t)
    assert estimator.snapshot()["status"] == "measuring"
    assert estimator.snapshot(now=37.2)["age_seconds"] < 0.3
    assert estimator.snapshot()["rate"] is not None


def test_pos_face_loss_over_five_seconds_clears_reading_and_requires_new_window(monkeypatch):
    from webapp import respiration

    calls = []
    actual = respiration.modulation_rr

    def predict(wave, fs):
        calls.append(True)
        return actual(wave, fs)

    monkeypatch.setattr(respiration, "modulation_rr", predict)
    estimator = RespirationEstimator()
    for i in range(30 * 32 + 1):
        estimator.update(_rgb(i / 30), i / 30)
    before = estimator.snapshot()["rate"]
    assert before is not None and len(calls) == 1
    for i in range(1, 59):
        estimator.update(None, 32 + i / 10)
    missing = estimator.snapshot(now=37.8)
    assert missing["status"] == "waiting_face"
    assert missing["rate"] is None
    assert missing["age_seconds"] is None
    assert missing["seconds"] == 0
    for i in range(59, 81):
        t = 32 + i / 10
        estimator.update(_rgb(t), t)
    resumed = estimator.snapshot(now=40.0)
    assert resumed["status"] == "collecting"
    assert resumed["rate"] is None
    assert resumed["age_seconds"] is None
    assert resumed["seconds"] == 2.1
    assert len(calls) == 1
    for i in range(1, 300):
        t = 40 + i / 10
        estimator.update(_rgb(t), t)
    assert len(calls) > 1
    assert estimator.snapshot(now=69.9)["status"] == "measuring"
    assert estimator.snapshot(now=69.9)["age_seconds"] < 0.2


def test_pos_face_loss_clears_window_and_result_just_after_five_seconds():
    estimator = RespirationEstimator()
    for i in range(30 * 32 + 1):
        estimator.update(_rgb(i / 30), i / 30)
    assert estimator.snapshot()["rate"] is not None
    for i in range(1, 52):
        estimator.update(None, 32 + i / 10)
    result = estimator.snapshot(now=37.1)
    assert result["status"] == "waiting_face"
    assert result["rate"] is None
    assert result["seconds"] == 0


@pytest.mark.parametrize("outage", ["face", "camera"])
def test_pos_regular_short_gaps_keep_producing_fresh_estimates(outage):
    estimator = RespirationEstimator()
    for i in range(30 * 48 + 1):
        t = i / 30
        # Lose 0.6 seconds every 3 seconds, totaling more than 5 seconds per window.
        missing = 25 <= i % 90 < 43
        if missing and outage == "camera":
            continue
        estimator.update(None if missing else _rgb(t), t)
    result = estimator.snapshot(now=48.0)
    assert result["seconds"] == 32.0
    assert result["status"] == "measuring"
    assert abs(result["rate"] - 15) < 2
    assert result["age_seconds"] < 2


@pytest.mark.parametrize("next_sample", [37.0, 37.1])
def test_pos_camera_outage_has_a_five_second_continuity_limit(next_sample):
    estimator = RespirationEstimator()
    for i in range(30 * 32 + 1):
        estimator.update(_rgb(i / 30), i / 30)
    before = estimator.snapshot()["rate"]
    assert before is not None
    held = estimator.snapshot(now=37.0)
    assert held["rate"] == before
    assert held["status"] == "waiting_frame"
    estimator.update(_rgb(next_sample), next_sample)
    result = estimator.snapshot(now=next_sample)
    if next_sample == 37.0:
        assert result["seconds"] == 32.0
        assert result["rate"] is not None
        assert result["status"] == "measuring"
        assert result["age_seconds"] == 0
    else:
        assert result["seconds"] == 0.0
        assert result["rate"] is None
        assert result["status"] == "collecting"


def test_pos_camera_outage_expires_reading_without_another_frame():
    estimator = RespirationEstimator()
    for i in range(30 * 32 + 1):
        estimator.update(_rgb(i / 30), i / 30)
    assert estimator.snapshot(now=32.3)["rate"] is not None
    result = estimator.snapshot(now=37.01)
    assert result["rate"] is None
    assert result["status"] == "waiting_face"
    assert result["seconds"] == 0


@pytest.mark.parametrize("bad_sample", ["duplicate", "nonfinite", "wrong_shape"])
def test_pos_unusable_samples_hold_last_reading_then_expire(bad_sample):
    estimator = RespirationEstimator()
    for i in range(30 * 32 + 1):
        estimator.update(_rgb(i / 30), i / 30)
    before = estimator.snapshot()["rate"]
    assert before is not None
    sample = {
        "duplicate": _rgb(32),
        "nonfinite": np.array([100.0, np.nan, 100.0]),
        "wrong_shape": np.array([100.0, 100.0]),
    }[bad_sample]
    for i in range(1, 151):
        estimator.update(sample, 32 + i / 30)
    held = estimator.snapshot(now=37.0)
    assert held["rate"] == before
    assert held["status"] == "face_missing"
    assert held["seconds"] == 32.0
    assert held["age_seconds"] == 5.0
    estimator.update(sample, 37.1)
    expired = estimator.snapshot(now=37.1)
    assert expired["status"] == "waiting_face"
    assert expired["rate"] is None
    assert expired["seconds"] == 0
    for i in range(960):
        t = 38 + i / 30
        estimator.update(_rgb(t), t)
    assert estimator.snapshot()["rate"] is None
    estimator.update(_rgb(70), 70)
    recovered = estimator.snapshot(now=70)
    assert recovered["status"] == "measuring"
    assert abs(recovered["rate"] - 15) < 2


def test_pos_frozen_rgb_does_not_build_a_window_during_short_detection_losses():
    estimator = RespirationEstimator()
    frozen = np.array([110.0, 112.0, 114.0])
    for i in range(10 * 40 + 1):
        estimator.update(None if i % 10 == 5 else frozen, i / 10)
    result = estimator.snapshot(now=40.0)
    assert result["rate"] is None
    assert result["seconds"] == 0
    assert result["status"] == "waiting_face"


@pytest.mark.parametrize("fps", [3, 9, 10, 12])
def test_pos_accepts_slow_camera_with_a_usable_signal(fps):
    estimator = RespirationEstimator()
    for i in range(fps * 33 + 1):
        estimator.update(_rgb(i / fps), i / fps)
    result = estimator.snapshot(now=33.0)
    assert result["status"] == "measuring"
    assert result["seconds"] == 32.0
    assert result["fps"] == fps
    assert abs(result["rate"] - 15) < 2


def test_pos_slow_camera_segment_keeps_rolling_window():
    estimator = RespirationEstimator()
    for i in range(30 * 32 + 1):
        estimator.update(_rgb(i / 30), i / 30)
    assert estimator.snapshot()["rate"] is not None
    for i in range(1, 3 * 36 + 1):
        t = 32 + i / 3
        estimator.update(_rgb(t), t)
    result = estimator.snapshot(now=68.0)
    assert result["status"] == "measuring"
    assert result["fps"] == 3.0
    assert result["seconds"] == 32.0
    assert abs(result["rate"] - 15) < 2
    assert result["age_seconds"] < 4


def test_pos_ignores_invalid_and_out_of_order_timestamps():
    estimator = RespirationEstimator()
    for i in range(30 * 32 + 1):
        estimator.update(_rgb(i / 30), i / 30)
    before = estimator.snapshot(now=32.0)
    for bad_timestamp in (32.0, 31.9, np.nan, np.inf):
        estimator.update(None, bad_timestamp)
        assert estimator.snapshot(now=32.0) == before
    estimator.update(_rgb(32.1), 32.1)
    assert estimator.snapshot()["seconds"] == 32.0
    assert estimator.snapshot()["rate"] == before["rate"]


def test_pos_invalid_calculation_preserves_the_prior_result_and_its_age(monkeypatch):
    from webapp import respiration

    estimator = RespirationEstimator()
    for i in range(30 * 32 + 1):
        estimator.update(_rgb(i / 30), i / 30)
    before = estimator.snapshot()["rate"]
    assert before is not None
    attempts = []

    def unavailable(wave, fs):
        attempts.append((len(wave), fs))
        return math.nan

    with monkeypatch.context() as patch:
        patch.setattr(respiration, "modulation_rr", unavailable)
        for i in range(1, 151):
            t = 32 + i / 30
            estimator.update(_rgb(t), t)
    assert attempts == [(960, 30.0)]
    result = estimator.snapshot(now=37.0)
    assert result["rate"] == before
    assert result["age_seconds"] == 5.0
    assert result["seconds"] == 32.0
    for i in range(1, 151):
        t = 37 + i / 30
        estimator.update(_rgb(t), t)
    result = estimator.snapshot(now=42.0)
    assert result["status"] == "measuring"
    assert abs(result["rate"] - 15) < 2
    assert result["age_seconds"] == 0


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
    frames = [(np.zeros((4, 4, 3)), 1.0, 1.0, 1)]
    engine.camera = SimpleNamespace(read_since=lambda last_id: [x for x in frames if x[3] > last_id],
                                    latest_frame_id=lambda: 1)
    engine._running = True
    detector = SimpleNamespace(detect=lambda _frame: None)
    worker = threading.Thread(target=engine._measurement_loop, args=(engine.camera, detector), daemon=True)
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
