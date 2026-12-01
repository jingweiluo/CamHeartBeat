"""Live camera respiration using the Respiratory-Rate branch's AM baseline."""
from collections import deque
from pathlib import Path
import sys
import threading
import time

import cv2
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


def _load_visual_predictor():
    import torch
    from respiration.inference import (RRHead, extract_representations, OFFICIAL_FRONTEND_SHA256,
                                       resolve_frontend_context, resolve_frontend_signature)
    from respiration.inference_paths import DEFAULT_FRONTEND, DEFAULT_VISUAL
    from respiration.experiment import sha256
    from respiration.models import RhythmFormerExtractor

    if sha256(DEFAULT_FRONTEND) != OFFICIAL_FRONTEND_SHA256:
        raise ValueError("RhythmFormer 前端权重哈希不匹配")
    if sha256(DEFAULT_VISUAL) != "484d98c4a4f7b583e6af4ac3cd0d4a9bababa9ef16e709fc9b9f7368e403c12d":
        raise ValueError("视觉 TCN 后端权重哈希不匹配")
    head = RRHead(DEFAULT_VISUAL, "cpu")
    if head.kind != "visual_short":
        raise ValueError("视觉呼吸率权重不是短 TCN 模型")
    resolve_frontend_context([head], 640, 320)
    resolve_frontend_signature([head], OFFICIAL_FRONTEND_SHA256)
    if head.device.type == "cpu":
        torch.set_num_threads(min(2, torch.get_num_threads()))
    extractor = RhythmFormerExtractor(DEFAULT_FRONTEND, head.device)

    def predict(video):
        _, features = extract_representations(extractor, video, chunk=640, stride=320)
        return head.predict_window(features)

    return predict


class VisualRespirationEstimator:
    """Buffer camera face crops and run the visual TCN away from the camera thread."""

    window_seconds = 32.0
    target_fs = 30.0
    interval_seconds = 5.0
    max_gap_seconds = 0.5
    stale_seconds = 0.5
    min_source_fps = 10.0

    def __init__(self, predictor_factory=None):
        self._lock = threading.Lock()
        self._predictor_factory = predictor_factory or _load_visual_predictor
        self._predictor = None
        self._busy = False
        self._active_generation = None
        self._generation = 0
        self._clear("waiting_face")

    def _clear(self, status):
        self._generation += 1
        self._times = deque()
        self._frames = deque()
        self._fps_times = deque()
        self._box = None
        self._last_submitted = None
        self._sample_time = None
        self._compute_seconds = None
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

    def _run(self, video, generation, sample_time):
        started = time.perf_counter()
        try:
            if self._predictor is None:
                self._predictor = self._predictor_factory()
            result = self._predictor(video)
            elapsed = time.perf_counter() - started
            with self._lock:
                self._busy = False
                self._active_generation = None
                if generation != self._generation:
                    return
                value = result.get("rr_bpm")
                valid = result.get("valid") and value is not None and np.isfinite(value)
                self._rate = round(float(value), 1) if valid else None
                self._status = "measuring" if valid else "low_signal"
                self._sample_time = sample_time
                self._compute_seconds = round(elapsed, 1)
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                self._busy = False
                self._active_generation = None
                if generation == self._generation:
                    self._clear("error")
                    self._error = str(exc)

    def update(self, frame, face, timestamp, enabled=True):
        with self._lock:
            if not enabled:
                self._clear("disabled")
                return
            if frame is None or face is None:
                if self._times and np.isfinite(timestamp) and timestamp - self._times[-1] <= self.max_gap_seconds:
                    return
                self._clear("waiting_face")
                return
            if self._status == "error":
                return
            if not np.isfinite(timestamp):
                self._clear("low_signal")
                return
            if self._times and (timestamp <= self._times[-1] or timestamp - self._times[-1] > self.max_gap_seconds):
                self._clear("low_fps")
            x, y, w, h = face
            if self._box is not None:
                left, top, right, bottom = self._box
                if x < left or y < top or x + w > right or y + h > bottom:
                    self._clear("collecting")
            if self._box is None:
                height, width = frame.shape[:2]
                self._box = (max(0, int(np.floor(x + w / 2 - w * .75))),
                             max(0, int(np.floor(y + h / 2 - h * .75))),
                             min(width, int(np.ceil(x + w / 2 + w * .75))),
                             min(height, int(np.ceil(y + h / 2 + h * .75))))
            left, top, right, bottom = self._box
            crop = frame[top:bottom, left:right]
            if crop.size == 0:
                self._clear("low_signal")
                return
            rgb = cv2.cvtColor(cv2.resize(crop, (128, 128), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            self._times.append(float(timestamp))
            self._frames.append(rgb)
            self._fps_times.append(float(timestamp))
            while self._times and timestamp - self._times[0] > self.window_seconds + self.max_gap_seconds:
                self._times.popleft()
                self._frames.popleft()
            while self._fps_times and timestamp - self._fps_times[0] > 2:
                self._fps_times.popleft()
            recent_duration = timestamp - self._fps_times[0]
            if recent_duration >= 1 and (len(self._fps_times) - 1) / recent_duration + 1e-6 < self.min_source_fps:
                self._clear("low_fps")
                return
            if timestamp - self._times[0] < self.window_seconds - 1e-8:
                self._status = "collecting"
                return
            if self._busy:
                if self._active_generation != self._generation:
                    self._status = "waiting_worker"
                return
            if self._last_submitted is not None and timestamp - self._last_submitted < self.interval_seconds:
                return
            times = np.asarray(self._times)
            target = timestamp - np.arange(int(self.window_seconds * self.target_fs) - 1, -1, -1) / self.target_fs
            right_idx = np.clip(np.searchsorted(times, target), 1, len(times) - 1)
            indices = np.where(target - times[right_idx - 1] <= times[right_idx] - target, right_idx - 1, right_idx)
            frames = list(self._frames)
            if all(np.array_equal(frames[indices[0]], frames[i]) for i in indices[1:]):
                self._rate = None
                self._sample_time = None
                self._last_submitted = float(timestamp)
                self._status = "low_signal"
                return
            video = np.stack([frames[i] for i in indices])
            self._busy = True
            self._active_generation = self._generation
            self._last_submitted = float(timestamp)
            if self._rate is None:
                self._status = "processing"
            worker = threading.Thread(target=self._run, args=(video, self._generation, float(timestamp)), daemon=True)
            worker.start()

    def snapshot(self, now=None):
        with self._lock:
            if now is not None and self._times and now - self._times[-1] > self.stale_seconds:
                self._clear("waiting_face")
            seconds = min(self.window_seconds, self._times[-1] - self._times[0]) if self._times else 0.0
            fps = (len(self._times) - 1) / (self._times[-1] - self._times[0]) if len(self._times) > 1 else 0.0
            age = max(0.0, now - self._sample_time) if now is not None and self._sample_time is not None else None
            return {"rate": self._rate, "status": self._status, "method": "RhythmFormer+TCN", "error": self._error,
                    "seconds": round(seconds, 1), "window_seconds": self.window_seconds, "fps": round(fps, 1),
                    "busy": self._busy, "age_seconds": round(age, 1) if age is not None else None,
                    "compute_seconds": self._compute_seconds}
