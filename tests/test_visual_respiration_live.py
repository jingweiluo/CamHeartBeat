import threading
import time
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Data_collection"))

from webapp import respiration


def make_estimator(predictor):
    assert hasattr(respiration, "VisualRespirationEstimator"), "Visual TCN is not connected to live respiration"
    return respiration.VisualRespirationEstimator(predictor_factory=lambda: predictor)


def feed_window(estimator, start=0):
    frame = np.full((24, 24, 3), (10, 20, 30), dtype=np.uint8)
    face = (4, 4, 12, 12)
    for i in range(321):
        frame[:, :, 0] = 10 + (i % 2)
        estimator.update(frame, face, start + i / 10)


def wait_until(predicate):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(.01)
    return False


def test_visual_model_uses_timestamped_rgb_window_without_blocking_camera():
    started, release = threading.Event(), threading.Event()
    shapes = []

    def predict(video):
        shapes.append((video.shape, video.dtype, tuple(video[0, 0, 0])))
        started.set()
        assert release.wait(5)
        return {"rr_bpm": 15.2, "valid": True}

    estimator = make_estimator(predict)
    feed_window(estimator)
    assert started.wait(5)
    assert estimator.snapshot()["status"] == "processing"
    assert shapes == [((960, 128, 128, 3), np.dtype("uint8"), (30, 20, 10))]
    release.set()
    assert wait_until(lambda: estimator.snapshot()["rate"] == 15.2)
    assert estimator.snapshot()["method"] == "RhythmFormer+TCN"


def test_visual_result_is_discarded_after_face_loss_during_inference():
    started, release = threading.Event(), threading.Event()

    def predict(_video):
        started.set()
        assert release.wait(5)
        return {"rr_bpm": 22.0, "valid": True}

    estimator = make_estimator(predict)
    feed_window(estimator)
    assert started.wait(5)
    estimator.update(None, None, 34.1)
    release.set()
    assert wait_until(lambda: not estimator.snapshot()["busy"])
    result = estimator.snapshot()
    assert result["status"] == "waiting_face"
    assert result["rate"] is None


def test_brief_face_detection_loss_keeps_the_accumulated_window():
    estimator = make_estimator(lambda _video: {"rr_bpm": 15.2, "valid": True})
    frame = np.full((24, 24, 3), (10, 20, 30), dtype=np.uint8)
    face = (4, 4, 12, 12)
    for i in range(301):
        frame[:, :, 0] = 10 + i % 2
        estimator.update(frame, face, i / 20)
    estimator.update(None, None, 15.2)
    frame[:, :, 0] = 11
    estimator.update(frame, face, 15.3)
    assert estimator.snapshot()["seconds"] >= 15


def test_large_face_movement_restarts_with_a_new_crop():
    estimator = make_estimator(lambda _video: {"rr_bpm": 15.2, "valid": True})
    frame = np.full((128, 128, 3), 80, dtype=np.uint8)
    for i in range(301):
        frame[:, :, 0] = 80 + i % 2
        estimator.update(frame, (20, 20, 30, 30), i / 20)
    estimator.update(frame, (80, 20, 30, 30), 15.05)
    assert estimator.snapshot()["seconds"] == 0
    assert estimator.snapshot(now=15.05)["status"] == "collecting"


def test_frozen_camera_frames_do_not_produce_a_tcn_reading():
    called = []
    estimator = make_estimator(lambda _video: called.append(True) or {"rr_bpm": 31.8, "valid": True})
    frame = np.full((24, 24, 3), (10, 20, 30), dtype=np.uint8)
    for i in range(321):
        estimator.update(frame, (4, 4, 12, 12), i / 10)
    assert estimator.snapshot()["status"] == "low_signal"
    assert estimator.snapshot()["rate"] is None
    assert not called


def test_frozen_model_window_ignores_older_frames_outside_the_window():
    called = []
    estimator = make_estimator(lambda _video: called.append(True) or {"rr_bpm": 31.8, "valid": True})
    frame = np.full((24, 24, 3), 10, dtype=np.uint8)
    estimator.update(np.full_like(frame, 20), (4, 4, 12, 12), 0)
    for i in range(1, 641):
        estimator.update(frame, (4, 4, 12, 12), i / 20)
    assert estimator.snapshot()["status"] == "low_signal"
    assert not called


def test_new_window_reports_wait_for_an_obsolete_background_job():
    started, release = threading.Event(), threading.Event()

    def predict(_video):
        started.set()
        assert release.wait(5)
        return {"rr_bpm": 22.0, "valid": True}

    estimator = make_estimator(predict)
    feed_window(estimator)
    assert started.wait(5)
    estimator.update(None, None, 34.1)
    feed_window(estimator, start=35)
    assert estimator.snapshot()["status"] == "waiting_worker"
    release.set()
    assert wait_until(lambda: not estimator.snapshot()["busy"])
    estimator.update(np.full((24, 24, 3), (11, 20, 30), dtype=np.uint8), (4, 4, 12, 12), 67.1)
    assert wait_until(lambda: estimator.snapshot()["rate"] == 22.0)


def test_changing_subject_clears_the_previous_visual_result():
    from webapp import server

    engine = server.Engine()
    engine.vitals_subject = "subject_a"
    engine.respiration_visual = make_estimator(lambda _video: {"rr_bpm": 17.5, "valid": True})
    feed_window(engine.respiration_visual)
    assert wait_until(lambda: engine.respiration_visual.snapshot()["rate"] == 17.5)
    engine.set_vitals_subject("subject_a")
    assert engine.respiration_visual.snapshot()["rate"] == 17.5
    engine.set_vitals_subject("subject_b")
    assert engine.respiration_visual.snapshot()["rate"] is None
    assert engine.respiration_visual.snapshot()["status"] == "waiting_face"


def test_changing_subject_invalidates_inflight_visual_result():
    from webapp import server

    started, release = threading.Event(), threading.Event()

    def predict(_video):
        started.set()
        assert release.wait(5)
        return {"rr_bpm": 17.5, "valid": True}

    engine = server.Engine()
    engine.vitals_subject = "subject_a"
    engine.respiration_visual = make_estimator(predict)
    feed_window(engine.respiration_visual)
    assert started.wait(5)
    engine.set_vitals_subject("subject_b")
    release.set()
    assert wait_until(lambda: not engine.respiration_visual.snapshot()["busy"])
    assert engine.respiration_visual.snapshot()["rate"] is None
    assert engine.respiration_visual.snapshot()["status"] == "waiting_face"


def test_page_requests_visual_tcn_result():
    from webapp import server

    client = server.app.test_client()
    status = client.get("/api/status").get_json()
    assert status["respiration_visual"]["method"] == "RhythmFormer+TCN"
    assert "视觉 TCN" in client.get("/").get_data(as_text=True)
    javascript = (ROOT / "Data_collection/webapp/static/app.js").read_text(encoding="utf-8")
    assert "receiveRespirationStatus(st.respiration_visual" in javascript


def test_face_returns_after_short_loss_without_restarting_or_using_background():
    windows = []

    def predict(video):
        windows.append(int(video.max()))
        return {"rr_bpm": 15.2 if len(windows) == 1 else 18.4, "valid": True}

    estimator = make_estimator(predict)
    feed_window(estimator)
    assert wait_until(lambda: estimator.snapshot()["rate"] == 15.2)
    for i in range(1, 16):
        estimator.update(np.full((24, 24, 3), 255, dtype=np.uint8), None, 32 + i / 10)
    missing = estimator.snapshot(now=33.5)
    assert missing["status"] == "face_missing"
    assert missing["rate"] == 15.2
    assert missing["age_seconds"] == 1.5
    assert missing["seconds"] == 32.0

    for i in range(16, 52):
        frame = np.full((24, 24, 3), (12 + i % 2, 20, 30), dtype=np.uint8)
        estimator.update(frame, (4, 4, 12, 12), 32 + i / 10)
        if i == 16:
            resumed = estimator.snapshot(now=33.6)
            assert resumed["rate"] == 15.2
            assert resumed["seconds"] == 32.0
            assert resumed["age_seconds"] == 1.6
    assert wait_until(lambda: estimator.snapshot()["rate"] == 18.4)
    assert windows == [30, 30]


def test_short_face_loss_during_initial_window_keeps_the_original_start_time():
    estimator = make_estimator(lambda _video: {"rr_bpm": 15.2, "valid": True})
    for i in range(321):
        frame = np.full((24, 24, 3), (10 + i % 2, 20, 30), dtype=np.uint8)
        face = None if 151 <= i <= 165 else (4, 4, 12, 12)
        estimator.update(frame, face, i / 10)
    assert wait_until(lambda: estimator.snapshot()["rate"] == 15.2)
    assert estimator.snapshot()["seconds"] == 32.0


def test_face_return_at_two_second_boundary_keeps_the_reading():
    estimator = make_estimator(lambda _video: {"rr_bpm": 15.2, "valid": True})
    feed_window(estimator)
    assert wait_until(lambda: estimator.snapshot()["rate"] == 15.2)
    for i in range(1, 20):
        estimator.update(np.full((24, 24, 3), 255, dtype=np.uint8), None, 32 + i / 10)
    frame = np.full((24, 24, 3), (12, 20, 30), dtype=np.uint8)
    estimator.update(frame, (4, 4, 12, 12), 34.0)
    resumed = estimator.snapshot(now=34.0)
    assert resumed["rate"] == 15.2
    assert resumed["seconds"] == 32.0


def test_inflight_result_keeps_the_face_missing_status():
    started, release = threading.Event(), threading.Event()

    def predict(_video):
        started.set()
        assert release.wait(5)
        return {"rr_bpm": 22.0, "valid": True}

    estimator = make_estimator(predict)
    feed_window(estimator)
    assert started.wait(5)
    for i in range(1, 10):
        estimator.update(np.full((24, 24, 3), 255, dtype=np.uint8), None, 32 + i / 10)
    release.set()
    assert wait_until(lambda: not estimator.snapshot()["busy"])
    result = estimator.snapshot(now=32.9)
    assert result["status"] == "face_missing"
    assert result["rate"] == 22.0
    assert result["age_seconds"] == 0.9


def test_stalled_camera_retains_then_expires_reading():
    estimator = make_estimator(lambda _video: {"rr_bpm": 15.2, "valid": True})
    feed_window(estimator)
    assert wait_until(lambda: estimator.snapshot()["rate"] == 15.2)
    stalled = estimator.snapshot(now=32.7)
    assert stalled["status"] == "waiting_frame"
    assert stalled["rate"] == 15.2
    assert stalled["age_seconds"] == 0.7
    expired = estimator.snapshot(now=34.1)
    assert expired["status"] == "waiting_face"
    assert expired["rate"] is None


def test_stalled_camera_invalidates_inflight_result():
    started, release = threading.Event(), threading.Event()

    def predict(_video):
        started.set()
        assert release.wait(5)
        return {"rr_bpm": 22.0, "valid": True}

    estimator = make_estimator(predict)
    feed_window(estimator)
    assert started.wait(5)
    assert estimator.snapshot(now=34.1)["status"] == "waiting_face"
    release.set()
    assert wait_until(lambda: not estimator.snapshot()["busy"])
    assert estimator.snapshot()["rate"] is None


def test_short_frame_outage_recovers_on_the_first_frame():
    calls = []

    def predict(_video):
        calls.append(True)
        return {"rr_bpm": 15.2 if len(calls) == 1 else 18.4, "valid": True}

    estimator = make_estimator(predict)
    feed_window(estimator)
    assert wait_until(lambda: estimator.snapshot()["rate"] == 15.2)
    assert estimator.snapshot(now=33.2)["status"] == "waiting_frame"
    for i in range(15, 52):
        frame = np.full((24, 24, 3), (12 + i % 2, 20, 30), dtype=np.uint8)
        estimator.update(frame, (4, 4, 12, 12), 32 + i / 10)
        if i == 15:
            resumed = estimator.snapshot(now=33.5)
            assert resumed["rate"] == 15.2
            assert resumed["seconds"] == 32.0
    assert wait_until(lambda: estimator.snapshot()["rate"] == 18.4)


def test_frozen_frames_clear_reading_and_invalidate_inflight_result():
    started, release = threading.Event(), threading.Event()
    calls = []

    def predict(_video):
        calls.append(True)
        if len(calls) == 1:
            return {"rr_bpm": 15.2, "valid": True}
        started.set()
        assert release.wait(5)
        return {"rr_bpm": 22.0, "valid": True}

    estimator = make_estimator(predict)
    feed_window(estimator)
    assert wait_until(lambda: estimator.snapshot()["rate"] == 15.2)
    for i in range(1, 51):
        frame = np.full((24, 24, 3), (12 + i % 2, 20, 30), dtype=np.uint8)
        estimator.update(frame, (4, 4, 12, 12), 32 + i / 10)
    assert started.wait(5)
    frozen = np.full((24, 24, 3), (18, 20, 30), dtype=np.uint8)
    for i in range(1, 23):
        estimator.update(frozen, (4, 4, 12, 12), 37 + i / 10)
    assert estimator.snapshot()["status"] == "low_signal"
    assert estimator.snapshot()["rate"] is None
    release.set()
    assert wait_until(lambda: not estimator.snapshot()["busy"])
    assert estimator.snapshot()["rate"] is None


def test_brief_detection_failures_do_not_hide_a_frozen_camera():
    estimator = make_estimator(lambda _video: {"rr_bpm": 15.2, "valid": True})
    feed_window(estimator)
    assert wait_until(lambda: estimator.snapshot()["rate"] == 15.2)
    frozen = np.full((24, 24, 3), (18, 20, 30), dtype=np.uint8)
    for i in range(1, 91):
        face = None if i % 30 == 15 else (4, 4, 12, 12)
        estimator.update(frozen, face, 32 + i / 30)
    assert estimator.snapshot()["rate"] is None
    assert estimator.snapshot()["seconds"] < 1.0


def test_repeated_short_face_losses_do_not_fill_a_window_with_background():
    calls = []
    estimator = make_estimator(lambda _video: calls.append(True) or {"rr_bpm": 15.2, "valid": True})
    for i in range(401):
        frame = np.full((24, 24, 3), (10 + i % 2, 20, 30), dtype=np.uint8)
        face = None if i % 40 < 10 else (4, 4, 12, 12)
        estimator.update(frame, face, i / 10)
    assert estimator.snapshot()["rate"] is None
    assert not calls


def test_many_single_frame_detection_losses_do_not_produce_a_reading():
    calls = []
    estimator = make_estimator(lambda _video: calls.append(True) or {"rr_bpm": 15.2, "valid": True})
    for i in range(30 * 36 + 1):
        frame = np.full((24, 24, 3), (10 + i % 2, 20, 30), dtype=np.uint8)
        face = None if i % 9 == 0 else (4, 4, 12, 12)
        estimator.update(frame, face, i / 30)
    assert estimator.snapshot()["rate"] is None
    assert not calls


def test_repeated_small_camera_outages_do_not_create_a_model_window():
    calls = []
    estimator = make_estimator(lambda _video: calls.append(True) or {"rr_bpm": 15.2, "valid": True})
    for i in range(30 * 36 + 1):
        if i % 30 < 5:
            continue
        frame = np.full((24, 24, 3), (10 + i % 2, 20, 30), dtype=np.uint8)
        estimator.update(frame, (4, 4, 12, 12), i / 30)
    assert estimator.snapshot()["rate"] is None
    assert not calls


def test_repeated_short_face_losses_expire_existing_and_inflight_readings():
    started, release = threading.Event(), threading.Event()
    calls = []

    def predict(_video):
        calls.append(True)
        if len(calls) == 1:
            return {"rr_bpm": 15.2, "valid": True}
        started.set()
        assert release.wait(5)
        return {"rr_bpm": 22.0, "valid": True}

    estimator = make_estimator(predict)
    feed_window(estimator)
    assert wait_until(lambda: estimator.snapshot()["rate"] == 15.2)
    for i in range(1, 121):
        frame = np.full((24, 24, 3), (10 + i % 2, 20, 30), dtype=np.uint8)
        face = None if 51 <= i <= 60 or 91 <= i <= 100 else (4, 4, 12, 12)
        estimator.update(frame, face, 32 + i / 10)
        if i == 50:
            assert started.wait(5)
    assert estimator.snapshot()["rate"] is None
    assert estimator.snapshot()["status"] == "low_signal"
    release.set()
    assert wait_until(lambda: not estimator.snapshot()["busy"])
    assert estimator.snapshot()["rate"] is None


def test_open_face_loss_exceeding_total_limit_invalidates_inflight_result():
    started, release = threading.Event(), threading.Event()
    calls = []

    def predict(_video):
        calls.append(True)
        if len(calls) == 1:
            return {"rr_bpm": 15.2, "valid": True}
        started.set()
        assert release.wait(5)
        return {"rr_bpm": 22.0, "valid": True}

    estimator = make_estimator(predict)
    feed_window(estimator)
    assert wait_until(lambda: estimator.snapshot()["rate"] == 15.2)
    for i in range(1, 51):
        frame = np.full((24, 24, 3), (10 + i % 2, 20, 30), dtype=np.uint8)
        face = None if i <= 18 else (4, 4, 12, 12)
        estimator.update(frame, face, 32 + i / 10)
    assert started.wait(5)
    try:
        frame = np.full((24, 24, 3), 255, dtype=np.uint8)
        estimator.update(frame, None, 37.1)
        assert estimator.snapshot()["rate"] == 15.2
        estimator.update(frame, None, 37.2)
        assert estimator.snapshot()["rate"] is None
    finally:
        release.set()
    assert wait_until(lambda: not estimator.snapshot()["busy"])
    assert estimator.snapshot()["rate"] is None


def test_snapshot_counts_open_face_loss_even_without_another_frame():
    estimator = make_estimator(lambda _video: {"rr_bpm": 15.2, "valid": True})
    feed_window(estimator)
    assert wait_until(lambda: estimator.snapshot()["rate"] == 15.2)
    for i in range(1, 51):
        frame = np.full((24, 24, 3), (10 + i % 2, 20, 30), dtype=np.uint8)
        face = None if i <= 18 else (4, 4, 12, 12)
        estimator.update(frame, face, 32 + i / 10)
    estimator.update(np.full((24, 24, 3), 255, dtype=np.uint8), None, 37.1)
    assert estimator.snapshot(now=37.1)["rate"] == 15.2
    assert estimator.snapshot(now=37.2)["rate"] is None


def test_snapshot_invalidates_inflight_result_for_open_camera_gap():
    started, release = threading.Event(), threading.Event()
    calls = []

    def predict(_video):
        calls.append(True)
        if len(calls) == 1:
            return {"rr_bpm": 15.2, "valid": True}
        started.set()
        assert release.wait(5)
        return {"rr_bpm": 22.0, "valid": True}

    estimator = make_estimator(predict)
    feed_window(estimator)
    assert wait_until(lambda: estimator.snapshot()["rate"] == 15.2)
    for i in range(1, 51):
        frame = np.full((24, 24, 3), (10 + i % 2, 20, 30), dtype=np.uint8)
        face = None if i <= 18 else (4, 4, 12, 12)
        estimator.update(frame, face, 32 + i / 10)
    assert started.wait(5)
    try:
        assert estimator.snapshot(now=37.14)["rate"] == 15.2
        assert estimator.snapshot(now=37.16)["rate"] is None
    finally:
        release.set()
    assert wait_until(lambda: not estimator.snapshot()["busy"])
    assert estimator.snapshot()["rate"] is None


def test_open_face_loss_and_camera_gap_are_not_counted_twice():
    estimator = make_estimator(lambda _video: {"rr_bpm": 15.2, "valid": True})
    feed_window(estimator)
    assert wait_until(lambda: estimator.snapshot()["rate"] == 15.2)
    for i in range(1, 51):
        frame = np.full((24, 24, 3), (10 + i % 2, 20, 30), dtype=np.uint8)
        face = None if i <= 9 else (4, 4, 12, 12)
        estimator.update(frame, face, 32 + i / 10)
    estimator.update(np.full((24, 24, 3), 255, dtype=np.uint8), None, 37.1)
    assert estimator.snapshot(now=37.9)["rate"] == 15.2
    assert estimator.snapshot(now=38.1)["rate"] is None


def test_sustained_slow_camera_does_not_produce_a_visual_reading():
    calls = []
    estimator = make_estimator(lambda _video: calls.append(True) or {"rr_bpm": 15.2, "valid": True})
    for i in range(3 * 40 + 1):
        frame = np.full((24, 24, 3), (10 + i % 2, 20, 30), dtype=np.uint8)
        estimator.update(frame, (4, 4, 12, 12), i / 3)
    assert estimator.snapshot()["rate"] is None
    assert not calls


def test_nine_fps_clears_a_previous_reading():
    calls = []
    estimator = make_estimator(lambda _video: calls.append(True) or {"rr_bpm": 15.2, "valid": True})
    feed_window(estimator)
    assert wait_until(lambda: estimator.snapshot()["rate"] == 15.2)
    for i in range(1, 9 * 36 + 1):
        frame = np.full((24, 24, 3), (10 + i % 2, 20, 30), dtype=np.uint8)
        estimator.update(frame, (4, 4, 12, 12), 32 + i / 9)
    assert estimator.snapshot()["rate"] is None
    assert len(calls) == 1
