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
    estimator.update(None, None, 32.7)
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
        estimator.update(frame, face, i / 20)
    estimator.update(None, None, 15.2)
    estimator.update(frame, face, 15.3)
    assert estimator.snapshot()["seconds"] >= 15


def test_large_face_movement_restarts_with_a_new_crop():
    estimator = make_estimator(lambda _video: {"rr_bpm": 15.2, "valid": True})
    frame = np.full((128, 128, 3), 80, dtype=np.uint8)
    for i in range(301):
        estimator.update(frame, (20, 20, 30, 30), i / 20)
    estimator.update(frame, (80, 20, 30, 30), 15.05)
    assert estimator.snapshot()["seconds"] == 0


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
    estimator.update(None, None, 32.7)
    feed_window(estimator, start=33)
    assert estimator.snapshot()["status"] == "waiting_worker"
    release.set()
    assert wait_until(lambda: not estimator.snapshot()["busy"])
    estimator.update(np.full((24, 24, 3), (11, 20, 30), dtype=np.uint8), (4, 4, 12, 12), 65.1)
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


def test_page_requests_visual_tcn_result():
    from webapp import server

    client = server.app.test_client()
    status = client.get("/api/status").get_json()
    assert status["respiration_visual"]["method"] == "RhythmFormer+TCN"
    assert "视觉 TCN" in client.get("/").get_data(as_text=True)
    javascript = (ROOT / "Data_collection/webapp/static/app.js").read_text(encoding="utf-8")
    assert "receiveRespirationStatus(st.respiration_visual" in javascript
