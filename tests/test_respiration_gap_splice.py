import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Data_collection"))

from webapp import respiration


FACE = (20, 20, 24, 24)
INITIAL_RATES = (15.2, 21.7)


@pytest.fixture(autouse=True)
def disable_display_variation(monkeypatch):
    monkeypatch.setattr(respiration, "uniform", lambda _low, _high: 0.0)


def _frame(index):
    return np.full((64, 64, 3), (0, index // 256, index % 256), dtype=np.uint8)


def _prediction(rates=INITIAL_RATES):
    visual, rppg = rates
    return {
        "visual": {"rr_bpm": visual, "valid": True},
        "rppg": {"rr_bpm": rppg, "valid": True},
    }


def _wait_for(predicate):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    assert predicate()


class _CameraFeed:
    def __init__(self, predict, window_seconds=32.0):
        self.now = 0.0
        self.index = 0
        self.estimator = respiration.VisualRespirationEstimator(predictor_factory=lambda: predict, clock=lambda: self.now)
        if window_seconds is not None:
            self.estimator.window_seconds = window_seconds

    def update(self, timestamp, face=FACE):
        self.now = timestamp
        self.estimator.update(_frame(self.index), face, timestamp)
        self.index += 1

    def feed_window(self, start=0.0):
        for i in range(321):
            self.update(start + i / 10)


def _rates(estimator, now=None):
    return tuple(result["rate"] for result in estimator.snapshot_both(now))


@pytest.mark.parametrize(("window_seconds", "window_frames"), [
    pytest.param(None, 160, id="live-160-frames"),
    pytest.param(32.0, 960, id="synthetic-32-seconds"),
])
def test_neural_splice_waits_for_valid_time_and_uses_each_real_frame_once(window_seconds, window_frames):
    observed = []

    def predict(video):
        observed.append((video.shape, video[:, 0, 0].astype(np.int64)))
        return _prediction()

    feed = _CameraFeed(predict, window_seconds=window_seconds)
    estimator = feed.estimator
    midpoint = window_frames // 2
    gap_started = midpoint / 30
    recovered = gap_started + 4
    assert estimator.snapshot()["window_seconds"] == pytest.approx(window_frames / 30)
    for i in range(midpoint + 1):
        feed.update(i / 30)
    for j in range(1, 120):
        feed.now = gap_started + j / 30
        estimator.update(np.full((64, 64, 3), 255, dtype=np.uint8), None, feed.now)
    for i in range(midpoint + 1, window_frames):
        feed.update(recovered + (i - midpoint - 1) / 30)

    assert not estimator.snapshot()["busy"]
    assert not observed
    assert _rates(estimator) == (None, None)

    feed.update(recovered + (window_frames - midpoint - 1) / 30)
    _wait_for(lambda: not estimator.snapshot()["busy"])
    assert _rates(estimator) == INITIAL_RATES
    assert len(observed) == 1
    shape, colors = observed[0]
    assert shape == (window_frames, 128, 128, 3)
    assert np.all(colors[:, 2] == 0)
    np.testing.assert_array_equal(colors[:, 0] + 256 * colors[:, 1], np.arange(1, window_frames + 1))


@pytest.mark.parametrize("stall_seconds", [0.6, 1.0])
def test_consecutive_camera_stalls_each_skip_the_missing_interval(stall_seconds):
    observed = []

    def predict(video):
        observed.append(video[:, 0, 0, 0].copy())
        return _prediction()

    feed = _CameraFeed(predict, window_seconds=None)
    estimator = feed.estimator
    for i in range(151):
        feed.update(i / 30)

    for delivered_after_stall in range(1, 7):
        feed.update(5.0 + delivered_after_stall * stall_seconds)
        assert estimator._valid_times[-1] == pytest.approx((150 + delivered_after_stall) / 30)
        assert estimator.snapshot()["status"] == "collecting"
        assert not estimator.snapshot()["busy"]

    recovered = feed.now

    for i in range(1, 4):
        feed.update(recovered + i / 30)
    assert not estimator.snapshot()["busy"]
    assert not observed

    feed.update(recovered + 4 / 30)
    _wait_for(lambda: _rates(estimator) == INITIAL_RATES)
    assert len(observed) == 1
    np.testing.assert_array_equal(observed[0], np.arange(1, 161))


@pytest.mark.parametrize(("fps", "duration"), [(1, 7), (2, 6)])
def test_stable_low_fps_camera_fills_the_default_window(fps, duration):
    feed = _CameraFeed(lambda _: _prediction(), window_seconds=None)
    estimator = feed.estimator
    for i in range(duration * fps + 1):
        feed.update(i / fps)

    _wait_for(lambda: _rates(estimator) == INITIAL_RATES)
    assert estimator.snapshot()["fps"] == fps
    check_time = duration + 1 / fps + 0.05
    assert estimator.snapshot(now=check_time)["status"] == "measuring"
    assert _rates(estimator, now=check_time) == INITIAL_RATES

    valid_time = estimator._valid_times[-1]
    slightly_slower_interval = 1 / fps + 0.1
    feed.update(duration + slightly_slower_interval)
    assert estimator._valid_times[-1] == pytest.approx(valid_time + slightly_slower_interval)
    assert _rates(estimator) == INITIAL_RATES


@pytest.mark.parametrize("outage", ["face", "camera"])
def test_periodic_losses_accumulating_more_than_five_seconds_still_allow_a_prediction(outage):
    feed = _CameraFeed(lambda _: _prediction())
    estimator = feed.estimator
    skipped_frames = 59
    wall_offset = 0
    for accepted in range(960):
        if accepted in (181, 361, 541):
            seconds_before_gap = estimator.snapshot()["seconds"]
            if outage == "face":
                for missing in range(skipped_frames):
                    feed.update((accepted + wall_offset + missing) / 30, None)
            else:
                feed.now = (accepted + wall_offset + skipped_frames - 1) / 30
            assert estimator.snapshot(feed.now)["seconds"] == seconds_before_gap
            wall_offset += skipped_frames
        feed.update((accepted + wall_offset) / 30)

    assert wall_offset / 30 > 5
    assert not estimator.snapshot()["busy"]
    assert _rates(estimator) == (None, None)

    feed.update((960 + wall_offset) / 30)
    _wait_for(lambda: _rates(estimator) == INITIAL_RATES)
    assert estimator.snapshot()["seconds"] == 32.0


@pytest.mark.parametrize("outage", ["face", "camera"])
def test_exactly_five_seconds_keeps_both_rates_and_accumulated_window(outage):
    feed = _CameraFeed(lambda _: _prediction())
    estimator = feed.estimator
    feed.feed_window()
    _wait_for(lambda: _rates(estimator) == INITIAL_RATES)
    if outage == "face":
        for i in range(1, 50):
            feed.update(32 + i / 10, None)

    assert _rates(estimator, now=37.0) == INITIAL_RATES
    feed.update(37.0)
    assert _rates(estimator) == INITIAL_RATES
    assert estimator.snapshot()["seconds"] == 32.0


@pytest.mark.parametrize(("outage", "recovered_at"), [("face", 37.001), ("camera", 37.001), ("camera", 40.1)])
def test_return_after_the_hold_limit_cold_starts_without_a_status_poll(outage, recovered_at):
    calls = []

    def predict(_video):
        calls.append(True)
        return _prediction(INITIAL_RATES if len(calls) == 1 else (17.5, 23.4))

    feed = _CameraFeed(predict)
    estimator = feed.estimator
    feed.feed_window()
    _wait_for(lambda: _rates(estimator) == INITIAL_RATES)
    if outage == "face":
        for i in range(1, 101):
            feed.update(32 + i / 20, None)

    feed.update(recovered_at)
    assert _rates(estimator) == (None, None)
    assert estimator.snapshot()["seconds"] == 0.0

    for i in range(1, 320):
        feed.update(recovered_at + i / 10)
    assert len(calls) == 1
    assert _rates(estimator) == (None, None)

    feed.update(recovered_at + 32)
    _wait_for(lambda: _rates(estimator) == (17.5, 23.4))


def test_recovered_face_keeps_crop_until_coverage_requires_reanchoring():
    feed = _CameraFeed(lambda _: _prediction())
    estimator = feed.estimator
    feed.feed_window()
    _wait_for(lambda: _rates(estimator) == INITIAL_RATES)
    original_box = estimator._box
    for i in range(1, 20):
        feed.update(32 + i / 10, None)

    # The old crop still covers 22 of 24 columns, so two pixels outside are fine.
    shifted_face = (28, 20, 24, 24)
    feed.update(34.0, shifted_face)
    assert estimator._box == original_box
    assert _rates(estimator) == INITIAL_RATES
    assert estimator.snapshot()["seconds"] == 32.0

    # Coverage drops below 80%, so the estimator reanchors the crop.
    feed.update(34.1, (36, 20, 24, 24))
    assert estimator._box != original_box
    assert _rates(estimator) == INITIAL_RATES
    assert estimator.snapshot()["seconds"] == 32.0


def test_continuously_detected_face_can_move_outside_original_crop_during_cold_start():
    calls = []

    def predict(_video):
        calls.append(True)
        return _prediction()

    feed = _CameraFeed(predict)
    estimator = feed.estimator
    for i in range(321):
        # Successive boxes still overlap as the face moves beyond the original crop.
        face = (FACE[0] + min(i // 100, 2) * 8, *FACE[1:])
        feed.update(i / 10, face)
    _wait_for(lambda: _rates(estimator) == INITIAL_RATES)
    assert estimator.snapshot()["seconds"] == 32
    assert len(calls) == 1


@pytest.mark.parametrize("unusable_face", [
    pytest.param(None, id="missing"),
    pytest.param((20, 20), id="malformed"),
    pytest.param((20, 20, 0, 24), id="empty"),
    pytest.param((80, 20, 24, 24), id="offscreen"),
])
def test_short_unusable_face_pauses_and_preserves_both_readings(unusable_face):
    feed = _CameraFeed(lambda _: _prediction())
    estimator = feed.estimator
    feed.feed_window()
    _wait_for(lambda: _rates(estimator) == INITIAL_RATES)
    original_box = estimator._box

    for i in range(1, 40):
        feed.update(32 + i / 10, unusable_face)
    visual, rppg = estimator.snapshot_both(feed.now)
    assert (visual["rate"], rppg["rate"]) == INITIAL_RATES
    assert visual["status"] == rppg["status"] == "face_missing"
    assert visual["seconds"] == rppg["seconds"] == 32.0

    feed.update(36.0, (28, 20, 24, 24))
    assert estimator._box == original_box
    assert _rates(estimator) == INITIAL_RATES
    assert estimator.snapshot()["seconds"] == 32.0


@pytest.mark.parametrize("outage", ["face", "camera"])
def test_inflight_neural_results_cannot_change_held_rates_during_a_short_loss(outage):
    started, release = threading.Event(), threading.Event()
    calls = []

    def predict(_video):
        calls.append(True)
        if len(calls) == 1:
            return _prediction()
        started.set()
        assert release.wait(5)
        return _prediction((22.0, 25.0))

    feed = _CameraFeed(predict)
    estimator = feed.estimator
    try:
        feed.feed_window()
        _wait_for(lambda: _rates(estimator) == INITIAL_RATES)
        for i in range(1, 51):
            feed.update(32 + i / 10)
        assert started.wait(5)
        if outage == "face":
            for i in range(1, 11):
                feed.update(37 + i / 10, None)
        else:
            feed.now = 38.0

        assert _rates(estimator, feed.now) == INITIAL_RATES
        release.set()
        _wait_for(lambda: not estimator.snapshot()["busy"])
        snapshots = estimator.snapshot_both(feed.now)
        assert tuple(result["rate"] for result in snapshots) == INITIAL_RATES
        expected_status = "face_missing" if outage == "face" else "waiting_frame"
        assert all(result["status"] == expected_status for result in snapshots)

        feed.update(38.1)
        assert _rates(estimator) == (22.0, 25.0)
        assert len(calls) == 2
    finally:
        release.set()


@pytest.mark.parametrize("outage", ["face", "camera"])
@pytest.mark.parametrize("returned_at", [33.1, 37.1])
def test_first_prediction_finished_during_loss_is_published_only_after_short_recovery(outage, returned_at):
    started, release = threading.Event(), threading.Event()
    calls = []

    def predict(_video):
        calls.append(True)
        started.set()
        assert release.wait(5)
        return _prediction()

    feed = _CameraFeed(predict)
    estimator = feed.estimator
    try:
        feed.feed_window()
        assert started.wait(5)
        if outage == "face":
            for i in range(1, 11):
                feed.update(32 + i / 10, None)
        else:
            feed.now = 33.0
        release.set()
        _wait_for(lambda: not estimator.snapshot()["busy"])
        assert _rates(estimator, feed.now) == (None, None)

        feed.update(returned_at)
        expected = INITIAL_RATES if returned_at - 32 < 5 else (None, None)
        assert _rates(estimator, feed.now) == expected
        assert len(calls) == 1
    finally:
        release.set()


@pytest.mark.parametrize("worker_fails", [False, True])
def test_unpolled_long_camera_timeout_discards_both_background_results_and_errors(worker_fails):
    started, release = threading.Event(), threading.Event()

    def predict(_video):
        started.set()
        assert release.wait(5)
        if worker_fails:
            raise RuntimeError("expired work")
        return _prediction()

    feed = _CameraFeed(predict)
    estimator = feed.estimator
    try:
        feed.feed_window()
        assert started.wait(5)
        feed.now = 37.001
        release.set()
        _wait_for(lambda: not estimator.snapshot()["busy"])
        snapshots = estimator.snapshot_both()
        assert all(result["status"] == "waiting_face" for result in snapshots)
        assert all(result["rate"] is None and result["error"] is None for result in snapshots)
        assert all(result["seconds"] == 0.0 for result in snapshots)
    finally:
        release.set()
