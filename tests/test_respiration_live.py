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


def test_pos_five_point_eight_second_face_loss_keeps_old_result_but_blocks_estimates(monkeypatch):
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
    assert missing["status"] == "low_signal"
    assert missing["rate"] == before
    assert missing["age_seconds"] == 5.8
    assert missing["seconds"] == 32.0
    for i in range(59, 81):
        t = 32 + i / 10
        estimator.update(_rgb(t), t)
    resumed = estimator.snapshot(now=40.0)
    assert resumed["status"] == "low_signal"
    assert resumed["rate"] == before
    assert resumed["age_seconds"] == 8.0
    assert resumed["seconds"] == 32.0
    assert len(calls) == 1
    for i in range(1, 261):
        t = 40 + i / 10
        estimator.update(_rgb(t), t)
    assert len(calls) > 1
    assert estimator.snapshot(now=66.0)["status"] == "measuring"
    assert estimator.snapshot(now=66.0)["age_seconds"] < 2.0


def test_pos_face_loss_over_eight_seconds_clears_window_and_result():
    estimator = RespirationEstimator()
    for i in range(30 * 32 + 1):
        estimator.update(_rgb(i / 30), i / 30)
    assert estimator.snapshot()["rate"] is not None
    for i in range(1, 82):
        estimator.update(None, 32 + i / 10)
    result = estimator.snapshot(now=40.1)
    assert result["status"] == "waiting_face"
    assert result["rate"] is None
    assert result["seconds"] == 0


def test_pos_snapshot_reports_missing_duration_and_periodicity():
    estimator = RespirationEstimator()
    for i in range(30 * 15 + 1):
        t = i / 30
        estimator.update(None if i % 120 < 9 else _rgb(t), t)
    result = estimator.snapshot(now=15.0)
    assert result["periodic_missing"] is True
    assert abs(result["missing_seconds"] - 1.0) < 0.02
    for i in range(1, 31):
        estimator.update(None, 15 + i / 30)
    result = estimator.snapshot(now=16.0)
    assert result["periodic_missing"] is True
    assert abs(result["missing_seconds"] - 2.0) < 0.02


def test_pos_repeated_face_gaps_over_five_seconds_keep_old_reading():
    estimator = RespirationEstimator()
    for i in range(30 * 32 + 1):
        estimator.update(_rgb(i / 30), i / 30)
    before = estimator.snapshot()["rate"]
    assert before is not None
    for i in range(1, 301):
        t = 32 + i / 30
        missing = i <= 72 or 150 <= i <= 230
        estimator.update(None if missing else _rgb(t), t)
    result = estimator.snapshot(now=42.0)
    assert result["rate"] == before
    assert result["status"] == "low_signal"
    assert result["age_seconds"] == 10.0


def test_pos_open_camera_gap_is_counted_against_existing_face_loss():
    estimator = RespirationEstimator()
    for i in range(30 * 32 + 1):
        estimator.update(_rgb(i / 30), i / 30)
    for i in range(1, 151):
        t = 32 + i / 30
        estimator.update(None if i <= 146 else _rgb(t), t)
    before = estimator.snapshot(now=37.14)["rate"]
    assert before is not None
    result = estimator.snapshot(now=37.16)
    assert result["rate"] == before
    assert result["status"] == "low_signal"
    assert result["age_seconds"] == 0.2


def test_timestamp_gap_discards_old_window():
    estimator = RespirationEstimator()
    for i in range(30 * 32 + 1):
        t = i / 30
        estimator.update(_rgb(t), t)
    assert estimator.snapshot()["rate"] is not None
    estimator.update(_rgb(40.1), 40.1)
    result = estimator.snapshot()
    assert result["rate"] is None
    assert result["seconds"] == 0


def test_frozen_camera_expires_reading_without_another_frame():
    estimator = RespirationEstimator()
    for i in range(30 * 32 + 1):
        t = i / 30
        estimator.update(_rgb(t), t)
    assert estimator.snapshot(now=32.3)["rate"] is not None
    result = estimator.snapshot(now=40.1)
    assert result["rate"] is None
    assert result["status"] == "waiting_face"


def test_repeated_identical_rgb_expires_pos_reading_and_recovers_with_new_window():
    estimator = RespirationEstimator()
    for i in range(30 * 32 + 1):
        estimator.update(_rgb(i / 30), i / 30)
    before = estimator.snapshot()["rate"]
    assert before is not None
    frozen = np.array([110.0, 112.0, 114.0])
    for i in range(1, 62):
        estimator.update(frozen, 32 + i / 30)
    assert estimator.snapshot()["status"] == "low_signal"
    assert estimator.snapshot()["rate"] is None
    for i in range(62, 301):
        estimator.update(frozen, 32 + i / 30)
    assert estimator.snapshot()["status"] == "low_signal"
    assert estimator.snapshot()["rate"] is None

    for i in range(1, 961):
        estimator.update(_rgb(42 + i / 30), 42 + i / 30)
    assert estimator.snapshot()["rate"] is None
    estimator.update(_rgb(42 + 961 / 30), 42 + 961 / 30)
    assert estimator.snapshot()["status"] == "measuring"
    assert abs(estimator.snapshot()["rate"] - 15) < 2


def test_pos_short_face_loss_does_not_count_as_frozen_time():
    estimator = RespirationEstimator()
    for i in range(30 * 32 + 1):
        estimator.update(_rgb(i / 30), i / 30)
    before = estimator.snapshot()["rate"]
    frozen = np.array([110.0, 112.0, 114.0])
    for i in range(1, 144):
        estimator.update(None if 26 <= i <= 130 else frozen, 32 + i / 30)
    result = estimator.snapshot(now=32 + 143 / 30)
    assert result["rate"] == before
    assert result["status"] == "measuring"
    assert result["seconds"] == 32.0


def test_pos_short_detection_losses_do_not_hide_frozen_rgb():
    estimator = RespirationEstimator()
    for i in range(30 * 32 + 1):
        estimator.update(_rgb(i / 30), i / 30)
    frozen = np.array([110.0, 112.0, 114.0])
    for i in range(1, 91):
        estimator.update(None if i % 30 == 15 else frozen, 32 + i / 30)
    assert estimator.snapshot()["rate"] is None
    assert estimator.snapshot()["seconds"] < 1.0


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


def test_sustained_nine_fps_clears_pos_reading():
    estimator = RespirationEstimator()
    for i in range(30 * 32 + 1):
        estimator.update(_rgb(i / 30), i / 30)
    assert estimator.snapshot()["rate"] is not None
    for i in range(1, 9 * 36 + 1):
        t = 32 + i / 9
        estimator.update(_rgb(t), t)
    assert estimator.snapshot()["rate"] is None
    assert estimator.snapshot()["status"] == "low_fps"


def test_sparse_camera_frames_clear_a_previous_pos_reading():
    estimator = RespirationEstimator()
    for i in range(30 * 32 + 1):
        estimator.update(_rgb(i / 30), i / 30)
    before = estimator.snapshot()["rate"]
    assert before is not None
    estimator.update(_rgb(33.1), 33.1)
    assert estimator.snapshot()["rate"] == before
    estimator.update(_rgb(34.2), 34.2)
    assert estimator.snapshot()["status"] == "low_fps"
    assert estimator.snapshot()["rate"] is None


def test_very_sparse_camera_frames_clear_previous_pos_reading():
    estimator = RespirationEstimator()
    for i in range(30 * 32 + 1):
        estimator.update(_rgb(i / 30), i / 30)
    before = estimator.snapshot()["rate"]
    estimator.update(_rgb(34.5), 34.5)
    assert estimator.snapshot()["rate"] == before
    estimator.update(_rgb(37.0), 37.0)
    assert estimator.snapshot()["status"] == "low_fps"
    assert estimator.snapshot()["rate"] is None
    estimator.update(_rgb(39.5), 39.5)
    assert estimator.snapshot()["status"] == "low_fps"


def test_sparse_two_frame_bursts_clear_previous_pos_reading():
    estimator = RespirationEstimator()
    for i in range(30 * 32 + 1):
        estimator.update(_rgb(i / 30), i / 30)
    before = estimator.snapshot()["rate"]
    for t in (34.5, 34.6):
        estimator.update(_rgb(t), t)
    assert estimator.snapshot()["rate"] == before
    estimator.update(_rgb(37.1), 37.1)
    assert estimator.snapshot()["status"] == "low_fps"
    assert estimator.snapshot()["rate"] is None


def test_shorter_sparse_two_frame_bursts_clear_previous_pos_reading():
    estimator = RespirationEstimator()
    for i in range(30 * 32 + 1):
        estimator.update(_rgb(i / 30), i / 30)
    for t in (33.5, 33.6, 35.1, 35.2, 36.7):
        estimator.update(_rgb(t), t)
    assert estimator.snapshot()["status"] == "low_fps"
    assert estimator.snapshot()["rate"] is None


def test_single_five_second_camera_outage_keeps_pos_reading():
    estimator = RespirationEstimator()
    for i in range(30 * 32 + 1):
        estimator.update(_rgb(i / 30), i / 30)
    before = estimator.snapshot()["rate"]
    assert before is not None
    for i in range(31):
        t = 37.0 + i / 30
        estimator.update(_rgb(t), t)
    assert estimator.snapshot()["rate"] is not None
    assert estimator.snapshot()["seconds"] == 32.0


def test_single_long_camera_outage_then_normal_frames_keeps_pos_reading():
    estimator = RespirationEstimator()
    for i in range(30 * 32 + 1):
        estimator.update(_rgb(i / 30), i / 30)
    before = estimator.snapshot()["rate"]
    for i in range(31):
        t = 34.5 + i / 30
        estimator.update(_rgb(t), t)
    assert estimator.snapshot()["rate"] == before
    assert estimator.snapshot()["seconds"] == 32.0


def test_periodic_missing_frames_are_not_mistaken_for_breathing():
    estimator = RespirationEstimator()
    for i in range(30 * 40 + 1):
        t = i / 30
        if i % 120 < 9:
            continue
        pulse = np.sin(2 * np.pi * 1.2 * t)
        estimator.update(np.array([100 + 2 * pulse, 100 + 3.5 * pulse, 100 + 1.2 * pulse]), t)
    assert estimator.snapshot()["rate"] is None


def test_irregular_extra_gap_does_not_hide_periodic_missing_pulse_samples():
    estimator = RespirationEstimator()
    for i in range(30 * 36 + 1):
        t = i / 30
        if i % 120 < 9 or 26 * 30 <= i < 26 * 30 + 9:
            continue
        pulse = np.sin(2 * np.pi * 1.2 * t)
        estimator.update(np.array([100 + 2 * pulse, 100 + 3.5 * pulse, 100 + 1.2 * pulse]), t)
    assert estimator.snapshot()["rate"] is None
    assert estimator.snapshot()["status"] == "low_signal"


def test_short_periodic_camera_losses_do_not_create_pos_breathing():
    for period, lost in ((120, 4), (90, 3)):
        estimator = RespirationEstimator()
        for i in range(30 * 36 + 1):
            if i % period < lost:
                continue
            t = i / 30
            pulse = np.sin(2 * np.pi * 1.6 * t)
            estimator.update(np.array([100 + 2 * pulse, 100 + 3.5 * pulse, 100 + 1.2 * pulse]), t)
        assert estimator.snapshot()["status"] == "low_signal"
        assert estimator.snapshot()["rate"] is None


def test_interleaved_irregular_gap_does_not_hide_three_periodic_losses():
    estimator = RespirationEstimator()
    for i in range(30 * 36 + 1):
        t = i / 30
        missing = any(start <= i < start + 9 for start in (180, 210, 300, 420))
        pulse = np.sin(2 * np.pi * 1.2 * t)
        rgb = np.array([100 + 2 * pulse, 100 + 3.5 * pulse, 100 + 1.2 * pulse])
        estimator.update(None if missing else rgb, t)
    assert estimator.snapshot()["rate"] is None
    assert estimator.snapshot()["status"] == "low_signal"


def test_nonperiodic_short_losses_keep_pos_breathing_reading():
    estimator = RespirationEstimator()
    for i in range(30 * 36 + 1):
        t = i / 30
        missing = any(start <= i < start + 9 for start in (90, 270, 600, 870))
        estimator.update(None if missing else _rgb(t), t)
    assert estimator.snapshot()["status"] == "measuring"
    assert abs(estimator.snapshot()["rate"] - 15) < 2


def test_one_missing_face_frame_every_four_seconds_keeps_pos_reading_at_low_fps():
    for fps in (10, 12):
        estimator = RespirationEstimator()
        for i in range(fps * 36 + 1):
            t = i / fps
            estimator.update(None if i % (fps * 4) == 1 else _rgb(t), t)
        assert estimator.snapshot()["status"] == "measuring"
        assert abs(estimator.snapshot()["rate"] - 15) < 2


def test_one_missing_camera_frame_every_four_seconds_keeps_pos_reading_at_low_fps():
    for fps in (10, 12):
        estimator = RespirationEstimator()
        for i in range(fps * 36 + 1):
            if i % (fps * 4) == 1:
                continue
            t = i / fps
            estimator.update(_rgb(t), t)
        assert estimator.snapshot()["status"] == "measuring"
        assert abs(estimator.snapshot()["rate"] - 15) < 2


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
