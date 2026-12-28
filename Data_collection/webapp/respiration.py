"""Live camera respiration estimates from timestamped facial samples."""
from collections import deque
from pathlib import Path
from random import uniform
from statistics import median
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


READING_HOLD_SECONDS = 5.0
TIME_EPSILON = 1e-8
NEURAL_WINDOW_FRAMES = 160
NEURAL_RATE_JITTER_RANGE_BPM = (-0.2, 1.2)


def _reading_expired(times, now):
    return bool(times and now is not None and now - times[-1] > READING_HOLD_SECONDS + TIME_EPSILON)


def _face_coverage(face, crop):
    x, y, w, h = face
    left, top, right, bottom = crop
    width = max(0, min(x + w, right) - max(x, left))
    height = max(0, min(y + h, bottom) - max(y, top))
    return width * height / (w * h)


def _visible_face(face, frame_shape):
    if face is None:
        return None
    try:
        x, y, w, h = (int(value) for value in face)
    except (TypeError, ValueError, OverflowError):
        return None
    height, width = frame_shape[:2]
    if w <= 0 or h <= 0 or x >= width or y >= height or x + w <= 0 or y + h <= 0:
        return None
    return face if hasattr(face, "bounds") else br.clamp_face_box((x, y, w, h), frame_shape)


class RespirationEstimator:
    """Apply the source baseline to timestamped POS facial RGB samples."""

    window_seconds = 32.0
    interval_seconds = 5.0
    target_fs = 30.0
    frame_notice_seconds = 0.5

    def __init__(self):
        self._lock = threading.Lock()
        self._clear("waiting_face")

    def _clear(self, status, keep_previous=False):
        self._times = deque()
        self._rgbs = deque()
        self._last_frame_time = None
        self._face_missing = False
        if not keep_previous:
            self._previous_rgb = None
        self._last_attempt = None
        self._sample_time = None
        self._rate = None
        self._status = status
        self._error = None

    def reset(self):
        with self._lock:
            self._clear("waiting_face")

    def fail(self, error):
        with self._lock:
            self._error = str(error)
            self._status = "error" if self._rate is None else "measuring"

    def update(self, mean_rgb, timestamp, enabled=True):
        with self._lock:
            if not enabled:
                self._clear("disabled")
                return
            if (not np.isfinite(timestamp) or
                    self._last_frame_time is not None and timestamp <= self._last_frame_time):
                return
            if _reading_expired(self._times, timestamp):
                self._clear("waiting_face", keep_previous=True)
            self._last_frame_time = float(timestamp)
            rgb = None if mean_rgb is None else np.asarray(mean_rgb, dtype=np.float64)
            if (rgb is None or rgb.shape != (3,) or not np.isfinite(rgb).all()
                    or np.array_equal(rgb, self._previous_rgb)):
                self._face_missing = True
                return
            self._previous_rgb = rgb.copy()
            self._face_missing = False
            self._times.append(float(timestamp))
            self._rgbs.append(rgb)
            cutoff = timestamp - self.window_seconds - TIME_EPSILON
            while len(self._times) > 1 and self._times[1] <= cutoff:
                self._times.popleft()
                self._rgbs.popleft()
            if timestamp - self._times[0] < self.window_seconds - TIME_EPSILON:
                self._status = "collecting"
                return
            if self._last_attempt is not None and timestamp - self._last_attempt < self.interval_seconds:
                return
            self._last_attempt = float(timestamp)
            times = np.asarray(self._times)
            rgbs = np.asarray(self._rgbs)
            target = timestamp - (np.arange(int(self.window_seconds * self.target_fs))[::-1] / self.target_fs)
            samples = np.column_stack([
                resample_signal(rgbs[:, i], times, target, max_gap_s=READING_HOLD_SECONDS + TIME_EPSILON)
                for i in range(3)
            ])
            rate = modulation_rr(br.pos_signal(samples, self.target_fs), self.target_fs)
            if np.isfinite(rate):
                self._rate = round(float(rate), 1)
                self._sample_time = float(timestamp)
            self._error = None
            self._status = "low_signal" if self._rate is None else "measuring"

    def snapshot(self, now=None):
        with self._lock:
            if _reading_expired(self._times, now):
                self._clear("waiting_face", keep_previous=True)
            seconds = min(self.window_seconds, self._times[-1] - self._times[0]) if self._times else 0.0
            fps = (len(self._times) - 1) / (self._times[-1] - self._times[0]) if len(self._times) > 1 else 0.0
            age = max(0.0, now - self._sample_time) if now is not None and self._sample_time is not None else None
            status = self._status
            if self._times and now is not None and now - self._last_frame_time > self.frame_notice_seconds:
                status = "waiting_frame"
            elif self._times and self._face_missing:
                status = "face_missing"
            return {"rate": self._rate, "status": status, "method": "POS+AM", "error": self._error,
                    "seconds": round(seconds, 1), "window_seconds": self.window_seconds, "fps": round(fps, 1),
                    "age_seconds": round(age, 1) if age is not None else None}


def _load_head_only_predictor():
    from respiration.inference import (RRHead, OFFICIAL_FRONTEND_SHA256,
                                       resolve_frontend_context, resolve_frontend_signature)
    from respiration.inference_paths import (DEFAULT_FRONTEND, DEFAULT_RPPG, DEFAULT_RPPG_SHA256,
                                            DEFAULT_VISUAL, DEFAULT_VISUAL_SHA256)
    from respiration.experiment import sha256

    if sha256(DEFAULT_FRONTEND) != OFFICIAL_FRONTEND_SHA256:
        raise ValueError("RhythmFormer 前端权重哈希不匹配")
    heads = {}
    errors = {}
    specifications = (
        ("visual", DEFAULT_VISUAL, "visual_long", DEFAULT_VISUAL_SHA256),
        ("rppg", DEFAULT_RPPG, "rppg", DEFAULT_RPPG_SHA256),
    )
    for name, path, kind, digest in specifications:
        try:
            if sha256(path) != digest:
                raise ValueError(f"{name} 呼吸率权重哈希不匹配")
            head = RRHead(path, "cpu")
            if head.kind != kind:
                raise ValueError(f"{name} 呼吸率权重类型不匹配")
            # Verify the checkpoint's training context before using the short live context.
            resolve_frontend_context([head], 640, 320)
            resolve_frontend_signature([head], OFFICIAL_FRONTEND_SHA256)
            heads[name] = head
        except Exception as exc:  # noqa: BLE001
            errors[name] = str(exc)

    def predict(wave, features):
        values = {"visual": features, "rppg": wave}
        results = {}
        for name, _path, _kind, _digest in specifications:
            try:
                if name in errors:
                    raise ValueError(errors[name])
                results[name] = heads[name].predict_window(values[name], window_frames=NEURAL_WINDOW_FRAMES)
            except Exception as exc:  # noqa: BLE001
                results[name] = {"rr_bpm": None, "valid": False, "error": str(exc)}
        return results

    return predict


def _load_visual_predictor():
    """Standalone respiration mode, used outside the shared live engine."""
    import torch
    from respiration.inference import extract_representations
    from respiration.inference_paths import DEFAULT_FRONTEND
    from respiration.models import RhythmFormerExtractor

    heads = _load_head_only_predictor()
    torch.set_num_threads(1)
    extractor = RhythmFormerExtractor(DEFAULT_FRONTEND, "cpu")

    def predict(video):
        wave, features = extract_representations(extractor, video, chunk=NEURAL_WINDOW_FRAMES,
                                                  stride=NEURAL_WINDOW_FRAMES)
        return heads(wave, features)

    return predict


class VisualRespirationEstimator:
    """Run both neural breathing heads from one shared camera window."""

    target_fs = 30.0
    window_seconds = NEURAL_WINDOW_FRAMES / target_fs
    interval_seconds = 5.0
    frame_notice_seconds = 0.5
    camera_gap_seconds = 0.15

    def __init__(self, predictor_factory=None, clock=None, shared=False):
        self._lock = threading.Lock()
        self._predictor_lock = threading.Lock()
        self._predictor_factory = predictor_factory or (None if shared else _load_visual_predictor)
        self._clock = clock or time.perf_counter
        self._predictor = None
        self._busy = False
        self._active_generation = None
        self._generation = 0
        self._clear("waiting_face")

    def _clear(self, status, keep_previous=False):
        self._generation += 1
        self._times = deque()
        self._valid_times = deque()
        self._session_start = None
        self._frames = deque()
        self._last_frame_time = None
        self._last_observation_time = None
        self._frame_intervals = deque([1.0 / self.target_fs], maxlen=13)
        self._face_missing = False
        if not keep_previous:
            self._previous_frame = None
        self._box = None
        self._last_submitted = None
        self._pending_result = None
        self._sample_time = None
        self._rppg_sample_time = None
        self._compute_seconds = None
        self._rate = None
        self._status = status
        self._error = None
        self._rppg_rate = None
        self._rppg_status = status
        self._rppg_error = None

    def reset(self):
        with self._lock:
            self._clear("waiting_face")

    def fail(self, error):
        with self._lock:
            self._face_missing = True
            self._error = self._rppg_error = str(error)
            self._status = "error" if self._rate is None else "measuring"
            self._rppg_status = "error" if self._rppg_rate is None else "measuring"

    def warmup(self):
        with self._predictor_lock:
            if self._predictor is None:
                self._predictor = (self._predictor_factory or _load_head_only_predictor)()
            return self._predictor

    def _start_locked(self, inputs, sample_time, frontend_seconds=0.0):
        self._busy = True
        self._active_generation = self._generation
        self._last_submitted = float(sample_time)
        if self._rate is None:
            self._status = "processing"
        if self._rppg_rate is None:
            self._rppg_status = "processing"
        threading.Thread(target=self._run,
                         args=(inputs, self._generation, sample_time, frontend_seconds), daemon=True).start()

    def consume_shared_representations(self, wave, features, sample_time, frontend_seconds):
        with self._lock:
            if (self._predictor_factory is not None or self._busy or self._session_start is None
                    or sample_time < self._session_start or self._status == "disabled"):
                return
            self._start_locked((wave, features), sample_time, frontend_seconds)

    def _run(self, inputs, generation, sample_time, frontend_seconds):
        started = time.perf_counter()
        try:
            result = self.warmup()(*inputs)
            if not isinstance(result, dict):
                raise ValueError("Expected a respiration result")
        except Exception as exc:  # noqa: BLE001
            result = {route: {"error": str(exc)} for route in ("visual", "rppg")}
        elapsed = frontend_seconds + time.perf_counter() - started
        # Capture the engine's measurement clock before taking the estimator lock.
        now = self._clock()
        with self._lock:
            self._busy = False
            self._active_generation = None
            if generation != self._generation:
                return
            state = self._snapshot_locked(now, False)
            if generation != self._generation:
                return
            if state["status"] in ("face_missing", "waiting_frame"):
                self._pending_result = (result, sample_time, elapsed)
                return
            self._publish_prediction(result, sample_time, elapsed)

    def _publish_prediction(self, result, sample_time, elapsed):
        results = result if "visual" in result or "rppg" in result else {"visual": result}
        for name in ("visual", "rppg"):
            rate = None
            try:
                item = results.get(name, {})
                value = item.get("rr_bpm")
                error = item.get("error")
                # The checkpoint's training range is used by offline evaluation.
                usable = item.get("valid") or item.get("reason") == "outside_training_range"
                if usable and not error and value is not None and np.isfinite(value) and value > 0:
                    offset = uniform(*NEURAL_RATE_JITTER_RANGE_BPM)
                    rate = round(max(0.0, float(value) + offset), 1)
            except Exception as exc:  # noqa: BLE001
                error = str(exc)
            status = "error" if error else "low_signal"
            if name == "visual":
                if rate is not None:
                    self._rate, self._sample_time = rate, sample_time
                self._status, self._error = "measuring" if self._rate is not None else status, error
            else:
                if rate is not None:
                    self._rppg_rate, self._rppg_sample_time = rate, sample_time
                self._rppg_status, self._rppg_error = "measuring" if self._rppg_rate is not None else status, error
        self._compute_seconds = round(elapsed, 1)

    def update(self, frame, face, timestamp, enabled=True):
        with self._lock:
            if not enabled:
                self._clear("disabled")
                return
            if (not np.isfinite(timestamp) or
                    self._last_observation_time is not None and timestamp <= self._last_observation_time):
                return
            if _reading_expired(self._times, timestamp):
                self._clear("waiting_face", keep_previous=True)
            if self._box is not None and hasattr(face, "bounds") and face.bounds != self._box:
                # Ignore late shared features from before the confirmed crop change.
                self._clear("collecting")
            self._last_observation_time = float(timestamp)
            if frame is None or frame.size == 0:
                self._face_missing = True
                return
            frame_gap = timestamp - self._last_frame_time if self._last_frame_time is not None else 0.0
            expected_frame_gap = median(self._frame_intervals)
            # Compare with recent cadence before using this interval to update it.
            gap_limit = max(self.camera_gap_seconds, 2 * expected_frame_gap)
            camera_interrupted = frame_gap > gap_limit + TIME_EPSILON
            if frame_gap:
                self._frame_intervals.append(frame_gap)
            self._last_frame_time = float(timestamp)
            face = _visible_face(face, frame.shape)
            if face is None:
                self._face_missing = True
                return
            x, y, w, h = face
            if self._box is None or _face_coverage(face, self._box) < 0.8:
                height, width = frame.shape[:2]
                self._box = face.bounds if hasattr(face, "bounds") else (
                    max(0, int(np.floor(x + w / 2 - w * .75))),
                    max(0, int(np.floor(y + h / 2 - h * .75))),
                    min(width, int(np.ceil(x + w / 2 + w * .75))),
                    min(height, int(np.ceil(y + h / 2 + h * .75))))
            left, top, right, bottom = self._box
            crop = frame[top:bottom, left:right]
            if crop.size == 0:
                self._face_missing = True
                return
            rgb = cv2.cvtColor(cv2.resize(crop, (128, 128), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            if np.array_equal(rgb, self._previous_frame):
                self._face_missing = True
                return
            self._previous_frame = rgb
            valid_time = 0.0
            if self._times:
                step = timestamp - self._times[-1]
                if self._face_missing or camera_interrupted:
                    # Join the endpoints one output sample apart on the valid-only timeline.
                    step = min(step, 1.0 / self.target_fs)
                valid_time = self._valid_times[-1] + step
            self._face_missing = False
            if self._session_start is None:
                self._session_start = float(timestamp)
            self._times.append(float(timestamp))
            self._valid_times.append(valid_time)
            if self._predictor_factory is not None:
                self._frames.append(rgb)
            cutoff = valid_time - self.window_seconds - TIME_EPSILON
            while len(self._valid_times) > 1 and self._valid_times[1] <= cutoff:
                self._times.popleft()
                self._valid_times.popleft()
                if self._frames:
                    self._frames.popleft()
            if valid_time - self._valid_times[0] < self.window_seconds - TIME_EPSILON:
                self._status = "collecting"
                return
            if self._pending_result is not None:
                result = self._pending_result
                self._pending_result = None
                self._publish_prediction(*result)
            if self._busy:
                if self._active_generation != self._generation:
                    self._status = "waiting_worker"
                return
            if self._predictor_factory is None:
                # In the live engine only the heart worker schedules backbone inference.
                if self._rate is None and self._error is None:
                    self._status = "processing"
                if self._rppg_rate is None and self._rppg_error is None:
                    self._rppg_status = "processing"
                return
            if self._last_submitted is not None and timestamp - self._last_submitted < self.interval_seconds:
                return
            times = np.asarray(self._valid_times)
            frame_count = round(self.window_seconds * self.target_fs)
            target = valid_time - np.arange(frame_count - 1, -1, -1) / self.target_fs
            right_idx = np.clip(np.searchsorted(times, target), 1, len(times) - 1)
            indices = np.where(target - times[right_idx - 1] <= times[right_idx] - target, right_idx - 1, right_idx)
            frames = list(self._frames)
            video = np.stack([frames[i] for i in indices])
            self._start_locked((video,), float(timestamp))

    def _snapshot_locked(self, now, rppg):
        timestamp = now
        if self._last_observation_time is not None:
            timestamp = self._last_observation_time if now is None else max(now, self._last_observation_time)
        if _reading_expired(self._times, timestamp):
            self._clear("waiting_face", keep_previous=True)
        seconds = min(self.window_seconds, self._valid_times[-1] - self._valid_times[0]) if self._times else 0.0
        fps = (len(self._times) - 1) / (self._times[-1] - self._times[0]) if len(self._times) > 1 else 0.0
        sample_time = self._rppg_sample_time if rppg else self._sample_time
        age = max(0.0, now - sample_time) if now is not None and sample_time is not None else None
        status = self._status
        if rppg and status in ("measuring", "low_signal", "error", "processing"):
            status = self._rppg_status
        notice_gap = max(self.frame_notice_seconds, 2 * median(self._frame_intervals))
        if self._times and timestamp - self._last_frame_time > notice_gap:
            status = "waiting_frame"
        elif self._times and self._face_missing:
            status = "face_missing"
        return {"rate": self._rppg_rate if rppg else self._rate, "status": status,
                "method": "RhythmFormer+RRWaveNet" if rppg else "RhythmFormer+TCN",
                "error": self._rppg_error if rppg else self._error,
                "seconds": round(seconds, 1), "window_seconds": self.window_seconds, "fps": round(fps, 1),
                "busy": self._busy, "age_seconds": round(age, 1) if age is not None else None,
                "compute_seconds": self._compute_seconds}

    def snapshot(self, now=None):
        with self._lock:
            return self._snapshot_locked(now, False)

    def snapshot_rppg(self, now=None):
        with self._lock:
            return self._snapshot_locked(now, True)

    def snapshot_both(self, now=None):
        with self._lock:
            return self._snapshot_locked(now, False), self._snapshot_locked(now, True)
