import threading
import time
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Data_collection"))

from webapp import respiration


def make_estimator(predictor, clock=None):
    assert hasattr(respiration, "VisualRespirationEstimator"), "Visual TCN is not connected to live respiration"
    estimator = None
    if clock is None:
        clock = lambda: estimator._last_frame_time if estimator._last_frame_time is not None else 0.0
    estimator = respiration.VisualRespirationEstimator(predictor_factory=lambda: predictor, clock=clock)
    return estimator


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
    estimator.update(None, None, 40.1)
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
    estimator.update(None, None, 40.1)
    feed_window(estimator, start=41)
    assert estimator.snapshot()["status"] == "waiting_worker"
    release.set()
    assert wait_until(lambda: not estimator.snapshot()["busy"])
    estimator.update(np.full((24, 24, 3), (11, 20, 30), dtype=np.uint8), (4, 4, 12, 12), 73.1)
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


def test_four_second_face_loss_preserves_reading_and_window():
    estimator = make_estimator(lambda _video: {"rr_bpm": 15.2, "valid": True})
    feed_window(estimator)
    assert wait_until(lambda: estimator.snapshot()["rate"] == 15.2)
    for i in range(1, 41):
        estimator.update(np.full((24, 24, 3), 255, dtype=np.uint8), None, 32 + i / 10)
    missing = estimator.snapshot(now=36.0)
    assert missing["status"] == "face_missing"
    assert missing["rate"] == 15.2
    assert missing["age_seconds"] == 4.0
    estimator.update(np.full((24, 24, 3), (12, 20, 30), dtype=np.uint8), (4, 4, 12, 12), 36.1)
    assert estimator.snapshot(now=36.1)["rate"] == 15.2
    assert estimator.snapshot()["seconds"] == 32.0


def test_neural_face_loss_over_five_seconds_expires_both_results_and_discards_inflight():
    started, release = threading.Event(), threading.Event()
    calls = []

    def predict(_video):
        calls.append(True)
        if len(calls) == 2:
            started.set()
            assert release.wait(5)
            return {"visual": {"rr_bpm": 30.0, "valid": True},
                    "rppg": {"rr_bpm": 31.0, "valid": True}}
        return {"visual": {"rr_bpm": 16.0, "valid": True},
                "rppg": {"rr_bpm": 21.0, "valid": True}}

    estimator = make_estimator(predict)
    feed_window(estimator)
    assert wait_until(lambda: not estimator.snapshot()["busy"])
    for i in range(1, 51):
        frame = np.full((24, 24, 3), (10 + i % 2, 20, 30), dtype=np.uint8)
        estimator.update(frame, (4, 4, 12, 12), 32 + i / 10)
    assert started.wait(5)
    try:
        for i in range(1, 59):
            estimator.update(np.full((24, 24, 3), 255, dtype=np.uint8), None, 37 + i / 10)
        visual, rppg = estimator.snapshot_both(now=42.8)
        assert visual["status"] == rppg["status"] == "waiting_face"
        assert visual["rate"] is None and rppg["rate"] is None
        assert visual["age_seconds"] is None and rppg["age_seconds"] is None
        assert visual["seconds"] == rppg["seconds"] == 0
        estimator.update(np.full((24, 24, 3), (12, 20, 30), dtype=np.uint8), (4, 4, 12, 12), 42.9)
    finally:
        release.set()
    assert wait_until(lambda: not estimator.snapshot()["busy"])
    for i in range(1, 22):
        frame = np.full((24, 24, 3), (10 + i % 2, 20, 30), dtype=np.uint8)
        estimator.update(frame, (4, 4, 12, 12), 42.9 + i / 10)
    visual, rppg = estimator.snapshot_both(now=45.0)
    assert visual["status"] == rppg["status"] == "collecting"
    assert visual["rate"] is None and rppg["rate"] is None
    assert visual["seconds"] == rppg["seconds"] == 2.1
    assert len(calls) == 2
    for i in range(1, 300):
        frame = np.full((24, 24, 3), (10 + i % 2, 20, 30), dtype=np.uint8)
        estimator.update(frame, (4, 4, 12, 12), 45 + i / 10)
    assert wait_until(lambda: len(calls) > 2 and not estimator.snapshot()["busy"])
    visual, rppg = estimator.snapshot_both(now=74.9)
    assert visual["status"] == rppg["status"] == "measuring"
    assert visual["rate"] == 16.0 and rppg["rate"] == 21.0
    assert visual["age_seconds"] == rppg["age_seconds"] < 2.0


def test_unpolled_camera_outage_discards_expired_background_result():
    started, release = threading.Event(), threading.Event()
    clock = [32.0]
    calls = []

    def predict(_video):
        calls.append(True)
        if len(calls) == 2:
            started.set()
            assert release.wait(5)
            return {"visual": {"rr_bpm": 30.0, "valid": True},
                    "rppg": {"rr_bpm": 31.0, "valid": True}}
        return {"visual": {"rr_bpm": 16.0, "valid": True},
                "rppg": {"rr_bpm": 21.0, "valid": True}}

    estimator = make_estimator(predict, clock=lambda: clock[0])
    feed_window(estimator)
    assert wait_until(lambda: not estimator.snapshot()["busy"])
    for i in range(1, 51):
        frame = np.full((24, 24, 3), (10 + i % 2, 20, 30), dtype=np.uint8)
        clock[0] = 32 + i / 10
        estimator.update(frame, (4, 4, 12, 12), 32 + i / 10)
    assert started.wait(5)
    clock[0] = 43.0
    release.set()
    assert wait_until(lambda: not estimator.snapshot()["busy"])
    visual, rppg = estimator.snapshot_both(now=43.0)
    assert visual["status"] == rppg["status"] == "waiting_face"
    assert visual["rate"] is None and rppg["rate"] is None
    assert visual["age_seconds"] is None and rppg["age_seconds"] is None


def test_unpolled_camera_outage_discards_expired_background_error():
    started, release = threading.Event(), threading.Event()
    clock = [32.0]
    calls = []

    def predict(_video):
        calls.append(True)
        if len(calls) == 2:
            started.set()
            assert release.wait(5)
            raise RuntimeError("expired prediction")
        return {"visual": {"rr_bpm": 16.0, "valid": True},
                "rppg": {"rr_bpm": 21.0, "valid": True}}

    estimator = make_estimator(predict, clock=lambda: clock[0])
    feed_window(estimator)
    assert wait_until(lambda: not estimator.snapshot()["busy"])
    for i in range(1, 51):
        frame = np.full((24, 24, 3), (10 + i % 2, 20, 30), dtype=np.uint8)
        clock[0] = 32 + i / 10
        estimator.update(frame, (4, 4, 12, 12), 32 + i / 10)
    assert started.wait(5)
    clock[0] = 43.0
    release.set()
    assert wait_until(lambda: not estimator.snapshot()["busy"])
    visual, rppg = estimator.snapshot_both(now=43.0)
    assert visual["status"] == rppg["status"] == "waiting_face"
    assert visual["rate"] is None and rppg["rate"] is None
    assert visual["error"] is None and rppg["error"] is None


def test_neural_face_loss_clears_both_results_just_after_five_seconds():
    estimator = make_estimator(lambda _video: {
        "visual": {"rr_bpm": 16.0, "valid": True}, "rppg": {"rr_bpm": 21.0, "valid": True}})
    feed_window(estimator)
    assert wait_until(lambda: not estimator.snapshot()["busy"])
    for i in range(1, 52):
        estimator.update(np.full((24, 24, 3), 255, dtype=np.uint8), None, 32 + i / 10)
    visual, rppg = estimator.snapshot_both(now=37.1)
    assert visual["status"] == rppg["status"] == "waiting_face"
    assert visual["rate"] is None and rppg["rate"] is None
    assert visual["seconds"] == rppg["seconds"] == 0


def test_neural_snapshots_report_same_missing_duration_and_periodicity():
    estimator = make_estimator(lambda _video: {"rr_bpm": 15.2, "valid": True})
    for i in range(30 * 15 + 1):
        missing = i % 120 < 9
        frame = np.full((24, 24, 3), 255 if missing else (10 + i % 2), dtype=np.uint8)
        estimator.update(frame, None if missing else (4, 4, 12, 12), i / 30)
    visual, rppg = estimator.snapshot_both(now=15.0)
    assert visual["periodic_missing"] is rppg["periodic_missing"] is True
    assert abs(visual["missing_seconds"] - 1.0) < 0.02
    assert visual["missing_seconds"] == rppg["missing_seconds"]
    for i in range(1, 31):
        estimator.update(np.full((24, 24, 3), 255, dtype=np.uint8), None, 15 + i / 30)
    visual, rppg = estimator.snapshot_both(now=16.0)
    assert visual["periodic_missing"] is rppg["periodic_missing"] is True
    assert abs(visual["missing_seconds"] - 2.0) < 0.02
    assert visual["missing_seconds"] == rppg["missing_seconds"]


def test_face_return_at_five_second_boundary_keeps_both_readings():
    estimator = make_estimator(lambda _video: {
        "visual": {"rr_bpm": 16.3, "valid": True},
        "rppg": {"rr_bpm": 21.2, "valid": True},
    })
    feed_window(estimator)
    assert wait_until(lambda: not estimator.snapshot()["busy"])
    for i in range(1, 50):
        estimator.update(np.full((24, 24, 3), 255, dtype=np.uint8), None, 32 + i / 10)
    frame = np.full((24, 24, 3), (12, 20, 30), dtype=np.uint8)
    estimator.update(frame, (4, 4, 12, 12), 37.0)
    assert estimator.snapshot(now=37.0)["rate"] == 16.3
    assert estimator.snapshot_rppg(now=37.0)["rate"] == 21.2
    assert estimator.snapshot()["seconds"] == 32.0


def test_two_neural_routes_have_independent_results_and_share_expiry():
    def predict(_video):
        return {"visual": {"rr_bpm": 16.3, "valid": True},
                "rppg": {"rr_bpm": 21.2, "valid": True}}

    estimator = make_estimator(predict)
    feed_window(estimator)
    assert wait_until(lambda: not estimator.snapshot()["busy"])
    assert estimator.snapshot(now=32.0)["rate"] == 16.3
    assert estimator.snapshot_rppg(now=32.0)["rate"] == 21.2
    assert estimator.snapshot_rppg(now=32.0)["method"] == "RhythmFormer+RRWaveNet"
    for i in range(1, 31):
        estimator.update(np.full((24, 24, 3), 255, dtype=np.uint8), None, 32 + i / 10)
    assert estimator.snapshot_rppg(now=35.0)["status"] == "face_missing"
    assert estimator.snapshot_rppg(now=35.0)["age_seconds"] == 3.0
    assert estimator.snapshot(now=40.1)["rate"] is None
    assert estimator.snapshot_rppg(now=40.1)["rate"] is None


def test_snapshot_both_is_atomic_during_background_completion():
    started, release, completed = threading.Event(), threading.Event(), threading.Event()

    def predict(_video):
        started.set()
        assert release.wait(5)
        completed.set()
        return {"visual": {"rr_bpm": 16.3, "valid": True},
                "rppg": {"rr_bpm": 21.2, "valid": True}}

    class ReleaseDuringSnapshot(float):
        def __sub__(self, other):
            release.set()
            assert completed.wait(5)
            return float(self) - other

    estimator = make_estimator(predict)
    feed_window(estimator)
    assert started.wait(5)
    try:
        visual, rppg = estimator.snapshot_both(now=ReleaseDuringSnapshot(32.0))
        assert visual["rate"] is None and rppg["rate"] is None
        assert visual["busy"] and rppg["busy"]
        assert visual["age_seconds"] == rppg["age_seconds"]
    finally:
        release.set()
    assert wait_until(lambda: not estimator.snapshot()["busy"])
    visual, rppg = estimator.snapshot_both(now=33.0)
    assert visual["rate"] == 16.3 and rppg["rate"] == 21.2
    assert visual["age_seconds"] == rppg["age_seconds"] == 1.0


def test_one_neural_head_error_does_not_hide_the_other_route():
    def predict(_video):
        return {"visual": {"rr_bpm": 16.3, "valid": True},
                "rppg": {"rr_bpm": None, "valid": False, "error": "RRWaveNet failed"}}

    estimator = make_estimator(predict)
    feed_window(estimator)
    assert wait_until(lambda: not estimator.snapshot()["busy"])
    assert estimator.snapshot()["rate"] == 16.3
    rppg = estimator.snapshot_rppg()
    assert rppg["rate"] is None
    assert rppg["status"] == "error"
    assert rppg["error"] == "RRWaveNet failed"


def test_visual_head_error_does_not_stop_the_rppg_head():
    calls = []

    def predict(_video):
        calls.append(True)
        return {"visual": {"rr_bpm": None, "valid": False, "error": "TCN failed"},
                "rppg": {"rr_bpm": 20.0 + len(calls), "valid": True}}

    estimator = make_estimator(predict)
    feed_window(estimator)
    assert wait_until(lambda: not estimator.snapshot()["busy"])
    assert estimator.snapshot()["status"] == "error"
    assert estimator.snapshot_rppg()["rate"] == 21.0
    for i in range(1, 52):
        frame = np.full((24, 24, 3), (10 + i % 2, 20, 30), dtype=np.uint8)
        estimator.update(frame, (4, 4, 12, 12), 32 + i / 10)
    assert wait_until(lambda: estimator.snapshot_rppg()["rate"] == 22.0)


def test_invalid_neural_head_result_does_not_invalidate_other_head():
    estimator = make_estimator(lambda _video: {
        "visual": {"rr_bpm": 16.3, "valid": True},
        "rppg": {"rr_bpm": "invalid", "valid": True},
    })
    feed_window(estimator)
    assert wait_until(lambda: not estimator.snapshot()["busy"])
    assert estimator.snapshot()["rate"] == 16.3
    assert estimator.snapshot_rppg()["rate"] is None
    assert estimator.snapshot_rppg()["status"] == "error"


def test_reset_invalidates_both_inflight_neural_results():
    started, release = threading.Event(), threading.Event()

    def predict(_video):
        started.set()
        assert release.wait(5)
        return {"visual": {"rr_bpm": 16.3, "valid": True},
                "rppg": {"rr_bpm": 21.2, "valid": True}}

    estimator = make_estimator(predict)
    feed_window(estimator)
    assert started.wait(5)
    estimator.reset()
    release.set()
    assert wait_until(lambda: not estimator.snapshot()["busy"])
    assert estimator.snapshot()["rate"] is None
    assert estimator.snapshot_rppg()["rate"] is None


def test_transient_errors_in_both_heads_retry_on_the_next_window():
    calls = []

    def predict(_video):
        calls.append(True)
        if len(calls) == 1:
            return {"visual": {"error": "visual failed"}, "rppg": {"error": "rppg failed"}}
        return {"visual": {"rr_bpm": 16.3, "valid": True},
                "rppg": {"rr_bpm": 21.2, "valid": True}}

    estimator = make_estimator(predict)
    feed_window(estimator)
    assert wait_until(lambda: not estimator.snapshot()["busy"])
    assert estimator.snapshot()["status"] == "error"
    assert estimator.snapshot_rppg()["status"] == "error"
    for i in range(1, 52):
        frame = np.full((24, 24, 3), (10 + i % 2, 20, 30), dtype=np.uint8)
        estimator.update(frame, (4, 4, 12, 12), 32 + i / 10)
    assert wait_until(lambda: estimator.snapshot()["rate"] == 16.3)
    assert estimator.snapshot_rppg()["rate"] == 21.2


def test_shared_predictor_uses_one_frontend_for_both_heads(monkeypatch):
    import torch
    from respiration import experiment, inference, models
    from respiration.inference_paths import (DEFAULT_FRONTEND, DEFAULT_RPPG, DEFAULT_RPPG_SHA256,
                                            DEFAULT_VISUAL, DEFAULT_VISUAL_SHA256)

    hashes = {DEFAULT_FRONTEND: inference.OFFICIAL_FRONTEND_SHA256,
              DEFAULT_RPPG: DEFAULT_RPPG_SHA256,
              DEFAULT_VISUAL: DEFAULT_VISUAL_SHA256}
    calls = []
    wave = np.arange(960, dtype=np.float32)
    features = np.ones((960, 64), dtype=np.float32)

    class Head:
        def __init__(self, path, _device):
            self.kind = "rppg" if path == DEFAULT_RPPG else "visual_long"
            self.device = torch.device("cpu")
            self.config = {}

        def predict_window(self, values):
            calls.append((self.kind, values.shape))
            return {"rr_bpm": 21.0 if self.kind == "rppg" else 16.0, "valid": True}

    def extract(_extractor, video, chunk, stride):
        calls.append(("frontend", (video.shape, chunk, stride)))
        return wave, features

    monkeypatch.setattr(experiment, "sha256", lambda path: hashes[path])
    monkeypatch.setattr(inference, "RRHead", Head)
    monkeypatch.setattr(inference, "extract_representations", extract)
    monkeypatch.setattr(models, "RhythmFormerExtractor", lambda *_args: object())
    predictor = respiration._load_visual_predictor()
    result = predictor(np.zeros((960, 1), dtype=np.uint8))
    assert result["visual"]["rr_bpm"] == 16.0
    assert result["rppg"]["rr_bpm"] == 21.0
    assert calls == [("frontend", ((960, 1), 640, 320)),
                     ("visual_long", (960, 64)), ("rppg", (960,))]

    def failing_rppg(self, values):
        if self.kind == "rppg":
            raise RuntimeError("RRWaveNet failed")
        return {"rr_bpm": 16.0, "valid": True}

    monkeypatch.setattr(Head, "predict_window", failing_rppg)
    result = predictor(np.zeros((960, 1), dtype=np.uint8))
    assert result["visual"]["rr_bpm"] == 16.0
    assert result["rppg"]["error"] == "RRWaveNet failed"


def test_short_face_loss_during_initial_window_waits_only_for_remaining_valid_time():
    estimator = make_estimator(lambda _video: {"rr_bpm": 15.2, "valid": True})
    for i in range(321):
        frame = np.full((24, 24, 3), (10 + i % 2, 20, 30), dtype=np.uint8)
        face = None if 151 <= i <= 165 else (4, 4, 12, 12)
        estimator.update(frame, face, i / 10)
    assert estimator.snapshot()["rate"] is None
    assert not estimator.snapshot()["busy"]
    for i in range(321, 337):
        frame = np.full((24, 24, 3), (10 + i % 2, 20, 30), dtype=np.uint8)
        estimator.update(frame, (4, 4, 12, 12), i / 10)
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


def test_first_inflight_result_does_not_publish_during_short_face_loss():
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
    assert result["rate"] is None
    assert result["age_seconds"] is None


def test_stalled_camera_retains_then_expires_reading():
    estimator = make_estimator(lambda _video: {"rr_bpm": 15.2, "valid": True})
    feed_window(estimator)
    assert wait_until(lambda: estimator.snapshot()["rate"] == 15.2)
    stalled = estimator.snapshot(now=32.7)
    assert stalled["status"] == "waiting_frame"
    assert stalled["rate"] == 15.2
    assert stalled["age_seconds"] == 0.7
    expired = estimator.snapshot(now=40.1)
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
    assert estimator.snapshot(now=40.1)["status"] == "waiting_face"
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


def test_periodic_short_losses_do_not_create_a_neural_breathing_rate():
    calls = []
    estimator = make_estimator(lambda _video: calls.append(True) or {"rr_bpm": 15.2, "valid": True})
    for i in range(30 * 40 + 1):
        frame = np.full((24, 24, 3), (10 + i % 2, 20, 30), dtype=np.uint8)
        face = None if i % 120 < 9 else (4, 4, 12, 12)
        estimator.update(frame, face, i / 30)
    assert estimator.snapshot()["rate"] is None
    assert not calls


def test_irregular_extra_gap_does_not_hide_periodic_neural_input_loss():
    calls = []
    estimator = make_estimator(lambda _video: calls.append(True) or {
        "visual": {"rr_bpm": 16.0, "valid": True}, "rppg": {"rr_bpm": 21.0, "valid": True}})
    for i in range(30 * 36 + 1):
        missing = i % 120 < 9 or 26 * 30 <= i < 26 * 30 + 9
        frame = np.full((24, 24, 3), 255 if missing else (10 + i % 2), dtype=np.uint8)
        estimator.update(frame, None if missing else (4, 4, 12, 12), i / 30)
    assert estimator.snapshot()["rate"] is None
    assert estimator.snapshot_rppg()["rate"] is None
    assert not calls


def test_short_periodic_camera_losses_do_not_create_neural_readings():
    for period, lost in ((120, 4), (90, 3)):
        calls = []
        estimator = make_estimator(lambda _video: calls.append(True) or {
            "visual": {"rr_bpm": 16.0, "valid": True}, "rppg": {"rr_bpm": 21.0, "valid": True}})
        for i in range(30 * 36 + 1):
            if i % period < lost:
                continue
            frame = np.full((24, 24, 3), (10 + i % 2, 20, 30), dtype=np.uint8)
            estimator.update(frame, (4, 4, 12, 12), i / 30)
        assert estimator.snapshot()["rate"] is None
        assert estimator.snapshot_rppg()["rate"] is None
        assert not calls


def test_nonperiodic_short_losses_keep_both_neural_readings():
    windows = []

    def predict(video):
        windows.append(int(video.max()))
        return {"visual": {"rr_bpm": 16.0, "valid": True}, "rppg": {"rr_bpm": 21.0, "valid": True}}

    estimator = make_estimator(predict)
    for i in range(30 * 36 + 1):
        missing = any(start <= i < start + 9 for start in (90, 270, 600, 870))
        frame = np.full((24, 24, 3), 255 if missing else (10 + i % 2), dtype=np.uint8)
        estimator.update(frame, None if missing else (4, 4, 12, 12), i / 30)
    assert wait_until(lambda: not estimator.snapshot()["busy"])
    assert estimator.snapshot()["rate"] == 16.0
    assert estimator.snapshot_rppg()["rate"] == 21.0
    assert windows and max(windows) < 255


def test_one_missing_face_frame_every_four_seconds_keeps_neural_readings_at_low_fps():
    for fps in (10, 12):
        estimator = make_estimator(lambda _video: {
            "visual": {"rr_bpm": 16.0, "valid": True}, "rppg": {"rr_bpm": 21.0, "valid": True}})
        for i in range(fps * 36 + 1):
            missing = i % (fps * 4) == 1
            frame = np.full((24, 24, 3), 255 if missing else (10 + i % 2), dtype=np.uint8)
            estimator.update(frame, None if missing else (4, 4, 12, 12), i / fps)
        assert wait_until(lambda: not estimator.snapshot()["busy"])
        assert estimator.snapshot()["rate"] == 16.0
        assert estimator.snapshot_rppg()["rate"] == 21.0


def test_one_missing_camera_frame_every_four_seconds_keeps_neural_readings_at_low_fps():
    for fps in (10, 12):
        estimator = make_estimator(lambda _video: {
            "visual": {"rr_bpm": 16.0, "valid": True}, "rppg": {"rr_bpm": 21.0, "valid": True}})
        for i in range(fps * 36 + 1):
            if i % (fps * 4) == 1:
                continue
            frame = np.full((24, 24, 3), 10 + i % 2, dtype=np.uint8)
            estimator.update(frame, (4, 4, 12, 12), i / fps)
        assert wait_until(lambda: not estimator.snapshot()["busy"])
        assert estimator.snapshot()["rate"] == 16.0
        assert estimator.snapshot_rppg()["rate"] == 21.0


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


def test_repeated_short_face_losses_keep_old_and_discard_inflight_readings():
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
    for i in range(1, 201):
        frame = np.full((24, 24, 3), (10 + i % 2, 20, 30), dtype=np.uint8)
        face = None if 51 <= i <= 74 or 121 <= i <= 145 else (4, 4, 12, 12)
        estimator.update(frame, face, 32 + i / 10)
        if i == 50:
            assert started.wait(5)
    assert estimator.snapshot(now=52.0)["rate"] == 15.2
    assert estimator.snapshot()["status"] == "low_signal"
    release.set()
    assert wait_until(lambda: not estimator.snapshot()["busy"])
    assert estimator.snapshot()["rate"] == 15.2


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
        face = None if i <= 48 else (4, 4, 12, 12)
        estimator.update(frame, face, 32 + i / 10)
    assert started.wait(5)
    try:
        frame = np.full((24, 24, 3), 255, dtype=np.uint8)
        estimator.update(frame, None, 37.1)
        assert estimator.snapshot()["rate"] == 15.2
        estimator.update(frame, None, 37.2)
        assert estimator.snapshot()["rate"] == 15.2
        assert estimator.snapshot()["status"] == "low_signal"
    finally:
        release.set()
    assert wait_until(lambda: not estimator.snapshot()["busy"])
    assert estimator.snapshot()["rate"] == 15.2


def test_snapshot_counts_open_face_loss_even_without_another_frame():
    estimator = make_estimator(lambda _video: {"rr_bpm": 15.2, "valid": True})
    feed_window(estimator)
    assert wait_until(lambda: estimator.snapshot()["rate"] == 15.2)
    for i in range(1, 51):
        frame = np.full((24, 24, 3), (10 + i % 2, 20, 30), dtype=np.uint8)
        face = None if i <= 48 else (4, 4, 12, 12)
        estimator.update(frame, face, 32 + i / 10)
    estimator.update(np.full((24, 24, 3), 255, dtype=np.uint8), None, 37.1)
    assert estimator.snapshot(now=37.1)["rate"] == 15.2
    result = estimator.snapshot(now=37.2)
    assert result["rate"] == 15.2
    assert result["status"] == "low_signal"
    assert result["age_seconds"] == 0.2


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
        face = None if i <= 48 else (4, 4, 12, 12)
        estimator.update(frame, face, 32 + i / 10)
    assert started.wait(5)
    try:
        assert estimator.snapshot(now=37.14)["rate"] == 15.2
        result = estimator.snapshot(now=37.16)
        assert result["rate"] == 15.2
        assert result["status"] == "low_signal"
    finally:
        release.set()
    assert wait_until(lambda: not estimator.snapshot()["busy"])
    assert estimator.snapshot()["rate"] == 15.2


def test_open_face_loss_and_camera_gap_are_not_counted_twice():
    estimator = make_estimator(lambda _video: {"rr_bpm": 15.2, "valid": True})
    feed_window(estimator)
    assert wait_until(lambda: estimator.snapshot()["rate"] == 15.2)
    for i in range(1, 51):
        frame = np.full((24, 24, 3), (10 + i % 2, 20, 30), dtype=np.uint8)
        face = None if i <= 39 else (4, 4, 12, 12)
        estimator.update(frame, face, 32 + i / 10)
    estimator.update(np.full((24, 24, 3), 255, dtype=np.uint8), None, 37.1)
    assert estimator.snapshot(now=37.9)["rate"] == 15.2
    result = estimator.snapshot(now=38.1)
    assert result["rate"] == 15.2
    assert result["status"] == "low_signal"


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


def test_sparse_camera_frames_clear_both_previous_neural_readings():
    estimator = make_estimator(lambda _video: {
        "visual": {"rr_bpm": 16.0, "valid": True}, "rppg": {"rr_bpm": 21.0, "valid": True}})
    for i in range(30 * 32 + 1):
        frame = np.full((24, 24, 3), (10 + i % 2, 20, 30), dtype=np.uint8)
        estimator.update(frame, (4, 4, 12, 12), i / 30)
    assert wait_until(lambda: not estimator.snapshot()["busy"])
    assert estimator.snapshot()["rate"] == 16.0
    assert estimator.snapshot_rppg()["rate"] == 21.0
    estimator.update(np.full((24, 24, 3), (12, 20, 30), dtype=np.uint8), (4, 4, 12, 12), 33.1)
    assert estimator.snapshot()["rate"] == 16.0
    estimator.update(np.full((24, 24, 3), (13, 20, 30), dtype=np.uint8), (4, 4, 12, 12), 34.2)
    visual, rppg = estimator.snapshot_both()
    assert visual["status"] == rppg["status"] == "low_fps"
    assert visual["rate"] is None and rppg["rate"] is None


def test_very_sparse_camera_frames_clear_both_neural_readings():
    estimator = make_estimator(lambda _video: {
        "visual": {"rr_bpm": 16.0, "valid": True}, "rppg": {"rr_bpm": 21.0, "valid": True}})
    feed_window(estimator)
    assert wait_until(lambda: not estimator.snapshot()["busy"])
    for timestamp, value in ((34.5, 12), (37.0, 13)):
        frame = np.full((24, 24, 3), (value, 20, 30), dtype=np.uint8)
        estimator.update(frame, (4, 4, 12, 12), timestamp)
        if timestamp == 34.5:
            assert estimator.snapshot()["rate"] == 16.0
    visual, rppg = estimator.snapshot_both()
    assert visual["status"] == rppg["status"] == "low_fps"
    assert visual["rate"] is None and rppg["rate"] is None
    estimator.update(np.full((24, 24, 3), (14, 20, 30), dtype=np.uint8), (4, 4, 12, 12), 39.5)
    assert estimator.snapshot()["status"] == "low_fps"


def test_sparse_two_frame_bursts_clear_both_neural_readings():
    estimator = make_estimator(lambda _video: {
        "visual": {"rr_bpm": 16.0, "valid": True}, "rppg": {"rr_bpm": 21.0, "valid": True}})
    feed_window(estimator)
    assert wait_until(lambda: not estimator.snapshot()["busy"])
    for t, value in ((34.5, 12), (34.6, 13)):
        estimator.update(np.full((24, 24, 3), (value, 20, 30), dtype=np.uint8), (4, 4, 12, 12), t)
    assert estimator.snapshot()["rate"] == 16.0
    estimator.update(np.full((24, 24, 3), (14, 20, 30), dtype=np.uint8), (4, 4, 12, 12), 37.1)
    visual, rppg = estimator.snapshot_both()
    assert visual["status"] == rppg["status"] == "low_fps"
    assert visual["rate"] is None and rppg["rate"] is None


def test_shorter_sparse_two_frame_bursts_clear_both_neural_readings():
    estimator = make_estimator(lambda _video: {
        "visual": {"rr_bpm": 16.0, "valid": True}, "rppg": {"rr_bpm": 21.0, "valid": True}})
    for i in range(30 * 32 + 1):
        frame = np.full((24, 24, 3), (10 + i % 2, 20, 30), dtype=np.uint8)
        estimator.update(frame, (4, 4, 12, 12), i / 30)
    assert wait_until(lambda: not estimator.snapshot()["busy"])
    for i, t in enumerate((33.5, 33.6, 35.1, 35.2, 36.7)):
        frame = np.full((24, 24, 3), (12 + i % 2, 20, 30), dtype=np.uint8)
        estimator.update(frame, (4, 4, 12, 12), t)
    visual, rppg = estimator.snapshot_both()
    assert visual["status"] == rppg["status"] == "low_fps"
    assert visual["rate"] is None and rppg["rate"] is None


def test_single_five_second_camera_outage_keeps_neural_readings():
    estimator = make_estimator(lambda _video: {
        "visual": {"rr_bpm": 16.0, "valid": True}, "rppg": {"rr_bpm": 21.0, "valid": True}})
    feed_window(estimator)
    assert wait_until(lambda: not estimator.snapshot()["busy"])
    for i in range(31):
        frame = np.full((24, 24, 3), (10 + i % 2, 20, 30), dtype=np.uint8)
        estimator.update(frame, (4, 4, 12, 12), 37.0 + i / 30)
    assert estimator.snapshot()["rate"] == 16.0
    assert estimator.snapshot_rppg()["rate"] == 21.0
    assert estimator.snapshot()["seconds"] == 32.0


def test_single_long_camera_outage_then_normal_frames_keeps_neural_readings():
    estimator = make_estimator(lambda _video: {
        "visual": {"rr_bpm": 16.0, "valid": True}, "rppg": {"rr_bpm": 21.0, "valid": True}})
    feed_window(estimator)
    assert wait_until(lambda: not estimator.snapshot()["busy"])
    for i in range(31):
        frame = np.full((24, 24, 3), (10 + i % 2, 20, 30), dtype=np.uint8)
        estimator.update(frame, (4, 4, 12, 12), 34.5 + i / 30)
    assert estimator.snapshot()["rate"] == 16.0
    assert estimator.snapshot_rppg()["rate"] == 21.0
    assert estimator.snapshot()["seconds"] == 32.0
