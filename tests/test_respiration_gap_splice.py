import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Data_collection"))

from webapp.respiration import VisualRespirationEstimator


FACE = (20, 20, 24, 24)
INITIAL_RATES = (15.2, 21.7)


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
    def __init__(self, predict):
        self.now = 0.0
        self.index = 0
        self.estimator = VisualRespirationEstimator(predictor_factory=lambda: predict, clock=lambda: self.now)

    def update(self, timestamp, face=FACE):
        self.now = timestamp
        self.estimator.update(_frame(self.index), face, timestamp)
        self.index += 1

    def feed_window(self, start=0.0):
        for i in range(321):
            self.update(start + i / 10)


def _rates(estimator, now=None):
    return tuple(result["rate"] for result in estimator.snapshot_both(now))


def test_neural_splice_waits_for_32_valid_seconds_and_uses_each_real_frame_once():
    observed = []

    def predict(video):
        observed.append((video.shape, video[:, 0, 0].astype(np.int64)))
        return _prediction()

    feed = _CameraFeed(predict)
    estimator = feed.estimator
    for i in range(481):
        feed.update(i / 30)
    for j in range(1, 120):
        feed.now = 16 + j / 30
        estimator.update(np.full((64, 64, 3), 255, dtype=np.uint8), None, feed.now)
    for i in range(481, 960):
        feed.update(20 + (i - 481) / 30)

    assert not estimator.snapshot()["busy"]
    assert not observed
    assert _rates(estimator) == (None, None)

    feed.update(20 + 479 / 30)
    _wait_for(lambda: not estimator.snapshot()["busy"])
    assert _rates(estimator) == INITIAL_RATES
    assert len(observed) == 1
    shape, colors = observed[0]
    assert shape == (960, 128, 128, 3)
    assert np.all(colors[:, 2] == 0)
    np.testing.assert_array_equal(colors[:, 0] + 256 * colors[:, 1], np.arange(1, 961))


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


def test_overlapping_face_reanchors_after_a_short_loss_without_clearing_window():
    feed = _CameraFeed(lambda _: _prediction())
    estimator = feed.estimator
    feed.feed_window()
    _wait_for(lambda: _rates(estimator) == INITIAL_RATES)
    original_box = estimator._box
    for i in range(1, 20):
        feed.update(32 + i / 10, None)

    # The new face has IoU 0.5 with the last one but exceeds the old crop by two pixels.
    shifted_face = (28, 20, 24, 24)
    feed.update(34.0, shifted_face)
    assert estimator._box != original_box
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
