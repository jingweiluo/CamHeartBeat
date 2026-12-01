"""Live camera respiration using the Respiratory-Rate branch's AM baseline."""
from collections import deque
from pathlib import Path
import sys
import threading

import numpy as np

import base_rppg as br

_ROOT = str(Path(__file__).resolve().parents[2])
if _ROOT not in sys.path:
    sys.path.append(_ROOT)

from respiration.baselines import modulation_rr  # noqa: E402
from respiration.signals import resample_signal  # noqa: E402


class RespirationEstimator:
    """Apply the source baseline to timestamped POS facial RGB samples."""

    window_seconds = 32.0
    interval_seconds = 5.0
    target_fs = 30.0
    max_gap_seconds = 0.15
    stale_seconds = 0.5
    min_source_fps = 10.0

    def __init__(self):
        self._lock = threading.Lock()
        self._clear("waiting_face")

    def _clear(self, status):
        self._times = deque()
        self._rgbs = deque()
        self._fps_times = deque()
        self._last_estimate = None
        self._rate = None
        self._status = status
        self._error = None

    def reset(self):
        with self._lock:
            self._clear("waiting_face")

    def fail(self, error):
        with self._lock:
            self._clear("error")
            self._error = str(error)

    def update(self, mean_rgb, timestamp, enabled=True):
        with self._lock:
            if not enabled:
                self._clear("disabled")
                return
            if mean_rgb is None:
                self._clear("waiting_face")
                return
            rgb = np.asarray(mean_rgb, dtype=np.float64)
            if rgb.shape != (3,) or not np.isfinite(rgb).all() or not np.isfinite(timestamp):
                self._clear("low_signal")
                return
            if self._fps_times and timestamp <= self._fps_times[-1]:
                self._clear("collecting")
            elif self._fps_times and timestamp - self._fps_times[-1] > self.max_gap_seconds:
                self._clear("low_fps")
                self._fps_times.append(float(timestamp))
                return
            self._fps_times.append(float(timestamp))
            while self._fps_times and timestamp - self._fps_times[0] > 2.0:
                self._fps_times.popleft()
            recent_duration = timestamp - self._fps_times[0]
            if recent_duration >= 1.0 and (len(self._fps_times) - 1) / recent_duration + 1e-6 < self.min_source_fps:
                self._times.clear()
                self._rgbs.clear()
                self._last_estimate = None
                self._rate = None
                self._status = "low_fps"
                return
            self._times.append(float(timestamp))
            self._rgbs.append(rgb)
            while self._times and timestamp - self._times[0] > self.window_seconds + self.max_gap_seconds:
                self._times.popleft()
                self._rgbs.popleft()
            if timestamp - self._times[0] < self.window_seconds - 1e-8:
                self._status = "collecting"
                return
            if self._last_estimate is not None and timestamp - self._last_estimate < self.interval_seconds:
                return
            times = np.asarray(self._times)
            rgbs = np.asarray(self._rgbs)
            source_fps = (len(times) - 1) / (times[-1] - times[0])
            if source_fps + 1e-6 < self.min_source_fps:
                self._rate = None
                self._status = "low_fps"
                self._last_estimate = float(timestamp)
                return
            target = timestamp - (np.arange(int(self.window_seconds * self.target_fs))[::-1] / self.target_fs)
            samples = np.column_stack([
                resample_signal(rgbs[:, i], times, target, max_gap_s=self.max_gap_seconds)
                for i in range(3)
            ])
            rate = modulation_rr(br.pos_signal(samples, self.target_fs), self.target_fs)
            self._rate = round(float(rate), 1) if np.isfinite(rate) else None
            self._status = "measuring" if self._rate is not None else "low_signal"
            self._last_estimate = float(timestamp)

    def snapshot(self, now=None):
        with self._lock:
            if now is not None and self._fps_times and now - self._fps_times[-1] > self.stale_seconds:
                self._clear("waiting_face")
            seconds = min(self.window_seconds, self._times[-1] - self._times[0]) if self._times else 0.0
            fps = (len(self._times) - 1) / (self._times[-1] - self._times[0]) if len(self._times) > 1 else 0.0
            return {"rate": self._rate, "status": self._status, "method": "POS+AM", "error": self._error,
                    "seconds": round(seconds, 1), "window_seconds": self.window_seconds, "fps": round(fps, 1)}
