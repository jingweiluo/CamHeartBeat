import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Data_collection"))

from webapp.rhythmformer import HeartPredictor, RhythmFormerHeartEstimator, heart_rate, overlap_add


def wait_until(predicate):
    deadline = time.monotonic() + 8
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(.01)
    return False


class FakePredictor:
    def __init__(self):
        self.heart_shapes = []
        self.hrv_shapes = []

    def predict_heart(self, frames, current):
        self.heart_shapes.append((frames.shape, frames.dtype))
        return 72.0

    def predict_hrv(self, frames, current):
        self.hrv_shapes.append((frames.shape, frames.dtype))
        assert current()
        return {"status": "ok", "sdnn_ms": 21.5, "rmssd_ms": 18.2}


def feed(estimator, start, end, step=.1):
    frame = np.full((24, 24, 3), (10, 20, 30), dtype=np.uint8)
    count = round((end - start) / step)
    for i in range(count + 1):
        frame[:, :, 0] = 10 + i % 2
        estimator.update(frame, (4, 4, 12, 12), start + i * step)


def test_reference_heart_rate_finds_pulse_frequency():
    t = np.arange(160) / 30
    assert abs(heart_rate(np.sin(2 * np.pi * 1.2 * t)) - 72) < 2


def test_hrv_overlap_add_uses_160_frame_clips_and_40_frame_stride():
    samples = np.sin(np.arange(480) * .15) + np.arange(480) * .001
    starts = []

    def predict(start, stop):
        starts.append(start)
        return samples[start:stop]

    np.testing.assert_allclose(overlap_add(len(samples), predict), samples, atol=1e-8)
    assert starts == list(range(0, 321, 40))


def test_heart_and_hrv_get_timestamped_rgb_windows_off_camera_thread():
    predictor = FakePredictor()
    estimator = RhythmFormerHeartEstimator(predictor_factory=lambda: predictor)
    feed(estimator, 0, 6)
    assert wait_until(lambda: estimator.snapshot()["heart_rate"] == 72.0)
    assert predictor.heart_shapes[0] == ((160, 128, 128, 3), np.dtype("uint8"))
    assert estimator.snapshot()["hrv_status"] == "collecting"
    feed(estimator, 6.1, 60.1)
    assert wait_until(lambda: estimator.snapshot()["hrv_status"] == "ok")
    result = estimator.snapshot(now=60.1)
    assert predictor.hrv_shapes[0] == ((1800, 128, 128, 3), np.dtype("uint8"))
    assert (result["sdnn_ms"], result["rmssd_ms"]) == (21.5, 18.2)


def test_hrv_never_bridges_a_face_loss_even_when_heart_result_is_retained():
    estimator = RhythmFormerHeartEstimator(predictor_factory=FakePredictor)
    feed(estimator, 0, 20)
    assert wait_until(lambda: estimator.snapshot()["heart_rate"] == 72.0)
    frame = np.full((24, 24, 3), 255, dtype=np.uint8)
    for i in range(1, 11):
        estimator.update(frame, None, 20 + i / 10)
    during = estimator.snapshot(now=21)
    assert during["heart_rate"] == 72
    assert during["status"] == "face_missing"
    feed(estimator, 21.1, 40)
    result = estimator.snapshot(now=40)
    assert result["heart_rate"] == 72
    assert result["hrv_seconds"] < 20
    assert result["sdnn_ms"] is None
    assert result["hrv_breaks"]["face_missing"] >= 1


def test_hrv_distinguishes_a_camera_frame_gap_from_missing_face():
    estimator = RhythmFormerHeartEstimator(predictor_factory=FakePredictor)
    feed(estimator, 0, 6)
    frame = np.full((24, 24, 3), (12, 20, 30), dtype=np.uint8)
    estimator.update(frame, (4, 4, 12, 12), 6.3)
    result = estimator.snapshot(now=6.3)
    assert result["hrv_breaks"]["frame_gap"] == 1
    assert result["hrv_breaks"]["face_missing"] == 0


def test_hrv_keeps_continuity_for_one_missing_frame_within_gap_limit():
    estimator = RhythmFormerHeartEstimator(predictor_factory=FakePredictor)
    feed(estimator, 0, 20)
    frame = np.full((24, 24, 3), 255, dtype=np.uint8)
    estimator.update(frame, None, 20.05)
    frame[:, :, 0] = 11
    estimator.update(frame, (4, 4, 12, 12), 20.1)
    assert estimator.snapshot(now=20.1)["hrv_seconds"] > 20


def test_heart_keeps_old_reading_but_never_predicts_across_a_long_face_gap():
    predictor = FakePredictor()
    estimator = RhythmFormerHeartEstimator(predictor_factory=lambda: predictor)
    feed(estimator, 0, 10)
    assert wait_until(lambda: estimator.snapshot()["heart_rate"] == 72)
    before = len(predictor.heart_shapes)
    frame = np.full((24, 24, 3), (255, 255, 255), dtype=np.uint8)
    for i in range(1, 40):
        estimator.update(frame, None, 10 + i / 10)
    estimator.update(np.full((24, 24, 3), (10, 20, 30), dtype=np.uint8), (4, 4, 12, 12), 14)
    time.sleep(.05)
    result = estimator.snapshot(now=14)
    assert result["heart_rate"] == 72
    assert result["status"] == "collecting"
    assert len(predictor.heart_shapes) == before
    feed(estimator, 14.1, 19.4)
    assert wait_until(lambda: len(predictor.heart_shapes) > before)


def test_reset_discards_an_inflight_heart_result():
    started, release = threading.Event(), threading.Event()

    class Blocked(FakePredictor):
        def predict_heart(self, frames, current):
            started.set()
            assert release.wait(5)
            return 80

    estimator = RhythmFormerHeartEstimator(predictor_factory=Blocked)
    feed(estimator, 0, 6)
    assert started.wait(5)
    estimator.reset()
    release.set()
    assert wait_until(lambda: not estimator.snapshot()["busy"])
    result = estimator.snapshot()
    assert result["heart_rate"] is None
    assert result["status"] == "waiting_face"
    assert result["seconds"] == 0


def test_complete_hrv_window_can_finish_after_stream_stops(monkeypatch):
    from webapp import rhythmformer

    clock = [100.0]
    monkeypatch.setattr(rhythmformer.time, "perf_counter", lambda: clock[0])
    started, release = threading.Event(), threading.Event()

    class Blocked(FakePredictor):
        def predict_hrv(self, frames, current):
            started.set()
            assert release.wait(5)
            if not current():
                raise InterruptedError("stale")
            return {"status": "ok", "sdnn_ms": 1, "rmssd_ms": 1}

    estimator = RhythmFormerHeartEstimator(predictor_factory=Blocked)
    feed(estimator, 0, 60)
    assert started.wait(5)
    clock[0] += .3
    release.set()
    assert wait_until(lambda: not estimator._hrv_busy)
    result = estimator.snapshot(now=60.3)
    assert result["hrv_status"] == "collecting"
    assert result["hrv_seconds"] == 0
    assert result["rmssd_ms"] == 1
    assert result["hrv_age_seconds"] == .3


def test_low_camera_fps_invalidates_a_previous_heart_reading():
    estimator = RhythmFormerHeartEstimator(predictor_factory=FakePredictor)
    feed(estimator, 0, 6)
    assert wait_until(lambda: estimator.snapshot()["heart_rate"] == 72)
    feed(estimator, 6.4, 9.2, step=.4)
    result = estimator.snapshot(now=9.2)
    assert result["status"] == "low_fps"
    assert result["heart_rate"] is None
    assert result["hrv_seconds"] == 0


def test_nearly_ten_fps_with_normal_timing_jitter_is_accepted():
    estimator = RhythmFormerHeartEstimator(predictor_factory=FakePredictor)
    feed(estimator, 0, 7.007, step=.1001)
    assert wait_until(lambda: estimator.snapshot()["heart_rate"] == 72)
    assert estimator.snapshot()["status"] == "measuring"


def test_camera_below_one_fps_is_not_mistaken_for_an_isolated_gap():
    estimator = RhythmFormerHeartEstimator(predictor_factory=FakePredictor)
    feed(estimator, 0, 6)
    assert wait_until(lambda: estimator.snapshot()["heart_rate"] == 72)
    feed(estimator, 7.1, 14.8, step=1.1)
    result = estimator.snapshot(now=14.8)
    assert result["status"] == "low_fps"
    assert result["heart_rate"] is None


def test_extremely_slow_camera_does_not_keep_an_old_heart_reading():
    estimator = RhythmFormerHeartEstimator(predictor_factory=FakePredictor)
    feed(estimator, 0, 6)
    assert wait_until(lambda: estimator.snapshot()["heart_rate"] == 72)
    feed(estimator, 8.5, 16, step=2.5)
    result = estimator.snapshot(now=16)
    assert result["status"] == "low_fps"
    assert result["heart_rate"] is None


def test_slow_two_frame_bursts_do_not_keep_an_old_heart_reading():
    estimator = RhythmFormerHeartEstimator(predictor_factory=FakePredictor)
    feed(estimator, 0, 6)
    assert wait_until(lambda: estimator.snapshot()["heart_rate"] == 72)
    frame = np.full((24, 24, 3), (10, 20, 30), dtype=np.uint8)
    for i, timestamp in enumerate((8.5, 8.6, 11.1, 11.2)):
        frame[:, :, 0] = 10 + i % 2
        estimator.update(frame, (4, 4, 12, 12), timestamp)
    result = estimator.snapshot(now=11.2)
    assert result["status"] == "low_fps"
    assert result["heart_rate"] is None


def test_low_camera_fps_invalidates_a_pending_heart_result():
    started, release = threading.Event(), threading.Event()

    class Blocked(FakePredictor):
        def predict_heart(self, frames, current):
            started.set()
            assert release.wait(5)
            return 72

    estimator = RhythmFormerHeartEstimator(predictor_factory=Blocked)
    feed(estimator, 0, 6)
    assert started.wait(5)
    feed(estimator, 6.4, 9.2, step=.4)
    assert estimator.snapshot()["status"] == "low_fps"
    release.set()
    assert wait_until(lambda: not estimator.snapshot()["busy"])
    assert estimator.snapshot()["heart_rate"] is None


def test_frozen_camera_frames_clear_heart_and_hrv_results():
    estimator = RhythmFormerHeartEstimator(predictor_factory=FakePredictor)
    feed(estimator, 0, 6)
    assert wait_until(lambda: estimator.snapshot()["heart_rate"] == 72)
    frozen = np.full((24, 24, 3), (10, 20, 30), dtype=np.uint8)
    for i in range(1, 31):
        estimator.update(frozen, (4, 4, 12, 12), 6 + i / 10)
    result = estimator.snapshot(now=9)
    assert result["status"] == "low_signal"
    assert result["heart_rate"] is None
    assert result["sdnn_ms"] is None and result["rmssd_ms"] is None


def test_frozen_frames_invalidate_pending_heart_inference():
    started, release = threading.Event(), threading.Event()

    class Blocked(FakePredictor):
        def predict_heart(self, frames, current):
            started.set()
            assert release.wait(5)
            return 72

    estimator = RhythmFormerHeartEstimator(predictor_factory=Blocked)
    feed(estimator, 0, 6)
    assert started.wait(5)
    frozen = np.full((24, 24, 3), (10, 20, 30), dtype=np.uint8)
    for i in range(1, 31):
        estimator.update(frozen, (4, 4, 12, 12), 6 + i / 10)
    release.set()
    assert wait_until(lambda: not estimator.snapshot()["busy"])
    assert estimator.snapshot()["heart_rate"] is None


def test_cancelled_task_does_not_run_model_after_waiting_for_predictor_lock():
    import torch

    predictor = HeartPredictor.__new__(HeartPredictor)
    predictor.torch = torch
    predictor.device = torch.device("cpu")
    predictor.lock = threading.Lock()
    calls = []
    predictor.model = lambda tensor: calls.append(True)
    current = [True]
    errors = []
    started = threading.Event()

    def run():
        started.set()
        try:
            predictor._predict(np.ones((160, 1, 1, 3), dtype=np.uint8), 0., 1., lambda: current[0])
        except Exception as exc:
            errors.append(exc)

    predictor.lock.acquire()
    worker = threading.Thread(target=run)
    worker.start()
    assert started.wait(5)
    current[0] = False
    predictor.lock.release()
    worker.join(timeout=5)
    assert not worker.is_alive()
    assert not calls
    assert len(errors) == 1 and isinstance(errors[0], InterruptedError)


def test_no_status_poll_and_no_frames_cannot_publish_a_stale_heart_result(monkeypatch):
    from webapp import rhythmformer

    clock = [100.0]
    monkeypatch.setattr(rhythmformer.time, "perf_counter", lambda: clock[0])
    started, release = threading.Event(), threading.Event()

    class Blocked(FakePredictor):
        def predict_heart(self, frames, current):
            started.set()
            assert release.wait(5)
            return 72

    estimator = RhythmFormerHeartEstimator(predictor_factory=Blocked)
    feed(estimator, 0, 6)
    assert started.wait(5)
    clock[0] += .3
    release.set()
    assert wait_until(lambda: not estimator.snapshot()["busy"])
    result = estimator.snapshot()
    assert result["heart_rate"] is None
    assert result["status"] == "collecting"
    assert result["seconds"] == 0


def test_face_loss_after_a_complete_hrv_window_retains_its_result():
    started, release = threading.Event(), threading.Event()

    class Blocked(FakePredictor):
        def predict_hrv(self, frames, current):
            started.set()
            assert release.wait(5)
            return {"status": "ok", "sdnn_ms": 21.5, "rmssd_ms": 18.2}

    estimator = RhythmFormerHeartEstimator(predictor_factory=Blocked)
    feed(estimator, 0, 60)
    assert started.wait(5)
    estimator.update(np.full((24, 24, 3), 255, dtype=np.uint8), None, 60.2)
    pending = estimator.snapshot(now=60.2)
    assert pending["hrv_busy"] and pending["hrv_status"] == "collecting"
    release.set()
    assert wait_until(lambda: not estimator._hrv_busy)
    result = estimator.snapshot(now=60.2)
    assert result["hrv_status"] == "collecting"
    assert not result["hrv_busy"]
    assert result["sdnn_ms"] == 21.5 and result["rmssd_ms"] == 18.2
    assert result["hrv_age_seconds"] == .2


def test_small_face_movement_does_not_cancel_a_complete_hrv_window():
    started, release = threading.Event(), threading.Event()

    class Blocked(FakePredictor):
        def predict_hrv(self, frames, current):
            started.set()
            assert release.wait(5)
            if not current():
                raise InterruptedError("stale")
            return {"status": "ok", "sdnn_ms": 21.5, "rmssd_ms": 18.2}

    estimator = RhythmFormerHeartEstimator(predictor_factory=Blocked)
    feed(estimator, 0, 60)
    assert started.wait(5)
    # The face still overlaps the previous crop but slightly crosses its edge.
    frame = np.full((24, 24, 3), (30, 40, 50), dtype=np.uint8)
    estimator.update(frame, (8, 4, 12, 12), 60.1)
    assert estimator.snapshot(now=60.1)["hrv_busy"]
    release.set()
    assert wait_until(lambda: not estimator._hrv_busy)
    result = estimator.snapshot(now=60.1)
    assert result["hrv_status"] == "collecting"
    assert result["rmssd_ms"] == 18.2
    assert result["hrv_age_seconds"] == .1


def test_distant_face_invalidates_a_complete_hrv_window():
    started, release = threading.Event(), threading.Event()

    class Blocked(FakePredictor):
        def predict_hrv(self, frames, current):
            started.set()
            assert release.wait(5)
            return {"status": "ok", "sdnn_ms": 21.5, "rmssd_ms": 18.2}

    estimator = RhythmFormerHeartEstimator(predictor_factory=Blocked)
    feed(estimator, 0, 60)
    assert started.wait(5)
    frame = np.full((24, 24, 3), (30, 40, 50), dtype=np.uint8)
    estimator.update(frame, (19, 4, 5, 12), 60.1)
    assert not estimator.snapshot(now=60.1)["hrv_busy"]
    release.set()
    assert wait_until(lambda: not estimator._hrv_busy)
    assert estimator.snapshot(now=60.1)["rmssd_ms"] is None


def test_old_hrv_result_is_marked_as_previous_after_face_returns():
    started, release = threading.Event(), threading.Event()

    class Blocked(FakePredictor):
        def predict_hrv(self, frames, current):
            started.set()
            assert release.wait(5)
            return {"status": "ok", "sdnn_ms": 21.5, "rmssd_ms": 18.2}

    estimator = RhythmFormerHeartEstimator(predictor_factory=Blocked)
    feed(estimator, 0, 60)
    assert started.wait(5)
    estimator.update(np.full((24, 24, 3), 255, dtype=np.uint8), None, 60.2)
    feed(estimator, 60.3, 60.5)
    release.set()
    assert wait_until(lambda: not estimator._hrv_busy)
    result = estimator.snapshot(now=60.5)
    assert result["hrv_status"] == "collecting"
    assert result["rmssd_ms"] == 18.2
    assert result["hrv_age_seconds"] == .5


def test_old_low_quality_result_does_not_override_new_hrv_collection():
    started, release = threading.Event(), threading.Event()

    class Blocked(FakePredictor):
        def predict_hrv(self, frames, current):
            started.set()
            assert release.wait(5)
            return {"status": "low_quality", "sdnn_ms": None, "rmssd_ms": None}

    estimator = RhythmFormerHeartEstimator(predictor_factory=Blocked)
    feed(estimator, 0, 60)
    assert started.wait(5)
    estimator.update(np.full((24, 24, 3), 255, dtype=np.uint8), None, 60.2)
    feed(estimator, 60.3, 60.5)
    release.set()
    assert wait_until(lambda: not estimator._hrv_busy)
    assert estimator.snapshot(now=60.5)["hrv_status"] == "collecting"


def test_long_face_loss_does_not_discard_a_completed_hrv_window():
    started, release = threading.Event(), threading.Event()

    class Blocked(FakePredictor):
        def predict_hrv(self, frames, current):
            started.set()
            assert release.wait(5)
            return {"status": "ok", "sdnn_ms": 21.5, "rmssd_ms": 18.2}

    estimator = RhythmFormerHeartEstimator(predictor_factory=Blocked)
    feed(estimator, 0, 60)
    assert started.wait(5)
    estimator.update(np.full((24, 24, 3), 255, dtype=np.uint8), None, 65.1)
    assert estimator.snapshot(now=65.1)["hrv_busy"]
    release.set()
    assert wait_until(lambda: not estimator._hrv_busy)
    result = estimator.snapshot(now=65.1)
    assert result["rmssd_ms"] == 18.2
    assert result["hrv_age_seconds"] == 5.1
    assert result["hrv_status"] == "collecting"


def test_stopped_frames_do_not_discard_a_completed_hrv_window():
    started, release = threading.Event(), threading.Event()

    class Blocked(FakePredictor):
        def predict_hrv(self, frames, current):
            started.set()
            assert release.wait(5)
            return {"status": "ok", "sdnn_ms": 21.5, "rmssd_ms": 18.2}

    estimator = RhythmFormerHeartEstimator(predictor_factory=Blocked)
    feed(estimator, 0, 60)
    assert started.wait(5)
    assert estimator.snapshot(now=65.1)["hrv_busy"]
    release.set()
    assert wait_until(lambda: not estimator._hrv_busy)
    result = estimator.snapshot(now=65.1)
    assert result["rmssd_ms"] == 18.2
    assert result["hrv_age_seconds"] == 5.1


def test_frozen_then_long_face_loss_cancels_pending_hrv():
    started, release = threading.Event(), threading.Event()

    class Blocked(FakePredictor):
        def predict_hrv(self, frames, current):
            started.set()
            assert release.wait(5)
            return {"status": "ok", "sdnn_ms": 21.5, "rmssd_ms": 18.2}

    estimator = RhythmFormerHeartEstimator(predictor_factory=Blocked)
    feed(estimator, 0, 60)
    assert started.wait(5)
    frame = np.full((24, 24, 3), (10, 20, 30), dtype=np.uint8)
    for i in range(1, 27):
        estimator.update(frame, (4, 4, 12, 12), 60 + i / 10)
    estimator.update(frame, None, 69)
    estimator.snapshot(now=69)
    release.set()
    assert wait_until(lambda: not estimator._hrv_busy)
    assert estimator.snapshot(now=69)["rmssd_ms"] is None


def test_explicit_reset_invalidates_a_pending_hrv_result():
    started, release = threading.Event(), threading.Event()

    class Blocked(FakePredictor):
        def predict_hrv(self, frames, current):
            started.set()
            assert release.wait(5)
            return {"status": "ok", "sdnn_ms": 21.5, "rmssd_ms": 18.2}

    estimator = RhythmFormerHeartEstimator(predictor_factory=Blocked)
    feed(estimator, 0, 60)
    assert started.wait(5)
    estimator.reset()
    release.set()
    assert wait_until(lambda: not estimator._hrv_busy)
    assert estimator.snapshot()["rmssd_ms"] is None


def test_api_exposes_heart_hrv_and_all_three_respiration_methods(monkeypatch):
    from webapp import server

    engine = server.Engine()
    monkeypatch.setattr(server, "engine", engine)
    client = server.app.test_client()
    status = client.get("/api/status").get_json()
    assert status["rhythmformer"]["heart_rate"] is None
    assert status["rhythmformer"]["hrv_status"] == "collecting"
    assert status["respiration_rppg"]["method"] == "RhythmFormer+RRWaveNet"
    assert status["respiration_visual"]["method"] == "RhythmFormer+TCN"
    assert status["respiration"]["method"] == "POS+AM"
    client.post("/api/infer", json={"enabled": False})
    disabled = client.get("/api/status").get_json()
    assert disabled["rhythmformer"]["status"] == "disabled"
    assert disabled["respiration_rppg"]["status"] == "disabled"
    client.post("/api/infer", json={"enabled": True})
    assert client.get("/api/status").get_json()["rhythmformer"]["status"] == "waiting_face"


def test_api_reads_both_neural_respiration_results_in_one_snapshot():
    from webapp import server

    engine = server.Engine()
    calls = []
    engine.respiration_visual.snapshot_both = lambda now: (
        calls.append(now) or {"rate": 16, "age_seconds": 1},
        {"rate": 21, "age_seconds": 1},
    )
    status = engine.status()
    assert len(calls) == 1
    assert status["respiration_visual"]["age_seconds"] == status["respiration_rppg"]["age_seconds"]


def test_engine_uses_current_face_status_for_pos_and_new_heart(monkeypatch):
    from types import SimpleNamespace
    from webapp import server

    engine = server.Engine()
    present = (10, 10, 80, 80)
    observations = {"pos": [], "heart": []}
    processor = SimpleNamespace(
        update=lambda *_args, **_kwargs: np.array([100, 100, 100]),
        respiration_face_detected=True,
        detect_visual_face=lambda frame: None if frame[0, 0, 0] > 200 else present,
    )
    frames = [(np.full((100, 100, 3), 250, dtype=np.uint8), 1., 1., 1),
              (np.full((100, 100, 3), 10, dtype=np.uint8), 2., 2., 2)]
    engine.processor = processor
    engine.camera = SimpleNamespace(read_since=lambda last_id: [x for x in frames if x[3] > last_id])
    engine._remember_frame_rgb = lambda *_: None
    engine._encode_preview = lambda *_: None
    engine.respiration = SimpleNamespace(update=lambda rgb, *_args, **_kwargs: observations["pos"].append(rgb),
                                         fail=lambda exc: (_ for _ in ()).throw(exc))
    engine.respiration_visual = SimpleNamespace(update=lambda *_args, **_kwargs: None,
                                                fail=lambda exc: (_ for _ in ()).throw(exc))

    def heart_update(_frame, face, _timestamp, enabled=True):
        observations["heart"].append(face)
        if len(observations["heart"]) == 2:
            engine._running = False

    engine.rhythmformer = SimpleNamespace(update=heart_update, fail=lambda exc: (_ for _ in ()).throw(exc))
    engine._running = True
    engine._measurement_loop(engine.camera, SimpleNamespace(detect=processor.detect_visual_face))
    assert observations["heart"] == [None, present]
    assert observations["pos"][0] is None
    assert observations["pos"][1] is not None
