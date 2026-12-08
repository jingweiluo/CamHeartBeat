"""Live camera respiration estimates from timestamped facial samples."""
from bisect import bisect_left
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


READING_HOLD_SECONDS = 5.0
TIME_EPSILON = 1e-8


def _reading_expired(times, now):
    return bool(times and now is not None and now - times[-1] > READING_HOLD_SECONDS + TIME_EPSILON)


def _same_face_region(previous, current):
    if previous is None:
        return False
    ax, ay, aw, ah = previous
    bx, by, bw, bh = current
    width = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    height = max(0, min(ay + ah, by + bh) - max(ay, by))
    intersection = width * height
    union = aw * ah + bw * bh - intersection
    return intersection > 0 and intersection >= 0.5 * union


def _significant_missing(duration, frame_interval):
    return duration - frame_interval > max(0.075, 1.1 * frame_interval) + 1e-8


def _low_fps_history(times, frame_interval, min_fps):
    steps = np.diff(np.asarray(times))
    if not len(steps):
        return False
    duration = float(np.sum(steps))
    if len(steps) >= 2 and steps.max() > 0.15 + 1e-8 and steps.max() > 1.5 * frame_interval + 1e-8:
        index = int(np.argmax(steps))
        duration -= steps[index]
        steps = np.delete(steps, index)
    minor = (steps > 1.5 * frame_interval + 1e-8) & (
        steps - frame_interval <= max(0.075, 1.1 * frame_interval) + 1e-8)
    duration -= np.sum(steps[minor] - frame_interval)
    return duration >= 1.0 - 1e-8 and len(steps) / duration + 1e-6 < min_fps


def _periodic_missing(intervals):
    starts = [start for start, end, frame_interval in intervals
              if _significant_missing(end - start, frame_interval)]
    for i, first in enumerate(starts[:-2]):
        for j in range(i + 1, len(starts) - 1):
            spacing = starts[j] - first
            if spacing < 1.5:
                continue
            if spacing > 10.0:
                break
            index = bisect_left(starts, starts[j] + spacing, lo=j + 1)
            for k in (index - 1, index):
                if j < k < len(starts):
                    next_spacing = starts[k] - starts[j]
                    if (1.5 <= next_spacing <= 10.0 and
                            abs(spacing - next_spacing) < 0.1 * (spacing + next_spacing)):
                        return True
    return False


class RespirationEstimator:
    """Apply the source baseline to timestamped POS facial RGB samples."""

    window_seconds = 32.0
    interval_seconds = 5.0
    target_fs = 30.0
    max_gap_seconds = 8.0
    frame_notice_seconds = 0.5
    frozen_seconds = 2.0
    camera_gap_seconds = 0.15
    fps_window_seconds = 2.0
    fps_history_seconds = 6.0
    max_missing_seconds = 5.0
    min_source_fps = 10.0

    def __init__(self):
        self._lock = threading.Lock()
        self._clear("waiting_face")

    def _clear(self, status):
        self._times = deque()
        self._rgbs = deque()
        self._fps_times = deque()
        self._fps_history_times = deque()
        self._frame_interval = 1.0 / self.min_source_fps
        self._missing_intervals = deque()
        self._missing_seconds = 0.0
        self._periodic_missing_flag = False
        self._quality_blocked = False
        self._last_frame_time = None
        self._face_missing = False
        self._previous_rgb = None
        self._last_change_time = None
        self._frozen = False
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

    def _reject_missing(self, timestamp, open_start=None):
        cutoff = timestamp - self.window_seconds
        intervals = [(start, end, interval) for start, end, interval in self._missing_intervals
                     if end > cutoff and start < timestamp]
        missing = sum(max(0.0, min(end, timestamp) - max(start, cutoff))
                      for start, end, _interval in intervals)
        if open_start is not None:
            missing += max(0.0, timestamp - max(open_start, cutoff))
        self._missing_seconds = missing
        self._periodic_missing_flag = _periodic_missing(intervals)
        if missing <= self.max_missing_seconds + 1e-8 and not self._periodic_missing_flag:
            self._quality_blocked = False
            return False
        self._quality_blocked = True
        self._status = "low_signal"
        return True

    def update(self, mean_rgb, timestamp, enabled=True):
        with self._lock:
            if not enabled:
                self._clear("disabled")
                return
            if not np.isfinite(timestamp):
                self._clear("low_signal")
                return
            gap = timestamp - self._last_frame_time if self._last_frame_time is not None else 0.0
            if mean_rgb is not None and _reading_expired(self._times, timestamp):
                self._clear("waiting_face")
            elif self._last_frame_time is not None and gap <= 0:
                self._clear("collecting")
            elif self._last_frame_time is not None and gap > self.max_gap_seconds:
                self._clear("low_fps")
            self._last_frame_time = float(timestamp)
            self._fps_times.append(float(timestamp))
            self._fps_history_times.append(float(timestamp))
            while self._fps_times and timestamp - self._fps_times[0] > self.fps_window_seconds + 1e-8:
                self._fps_times.popleft()
            while self._fps_history_times and timestamp - self._fps_history_times[0] > self.fps_history_seconds + 1e-8:
                self._fps_history_times.popleft()
            intervals = np.diff(np.asarray(self._fps_times))
            normal = intervals[intervals <= self.camera_gap_seconds + 1e-8]
            if len(normal):
                self._frame_interval = float(np.median(normal))
            recent_duration = self._fps_times[-1] - self._fps_times[0]
            recent_intervals = len(intervals)
            if (len(intervals) >= 2 and intervals.max() > self.camera_gap_seconds + 1e-8 and
                    intervals.max() > 1.5 * self._frame_interval + 1e-8):
                recent_duration -= intervals.max()
                recent_intervals -= 1
            if ((recent_duration >= 1.0 - 1e-8 and recent_intervals / recent_duration + 1e-6 < self.min_source_fps) or
                    _low_fps_history(self._fps_history_times, self._frame_interval, self.min_source_fps)):
                self._clear("low_fps")
                self._last_frame_time = float(timestamp)
                self._fps_times.append(float(timestamp))
                self._fps_history_times.append(float(timestamp))
                return
            if self._status == "low_fps" and recent_duration < 1.0 - 1e-8:
                return
            if mean_rgb is None:
                if self._times and not _reading_expired(self._times, timestamp):
                    self._face_missing = True
                    self._reject_missing(timestamp, self._times[-1])
                    return
                self._clear("waiting_face")
                self._last_frame_time = float(timestamp)
                self._fps_times.append(float(timestamp))
                self._fps_history_times.append(float(timestamp))
                return
            rgb = np.asarray(mean_rgb, dtype=np.float64)
            if rgb.shape != (3,) or not np.isfinite(rgb).all():
                self._clear("low_signal")
                return
            if self._previous_rgb is not None and np.array_equal(rgb, self._previous_rgb):
                if self._frozen:
                    return
                if self._times and (self._face_missing or gap > self.frame_notice_seconds):
                    self._last_change_time += timestamp - self._times[-1]
                if timestamp - self._last_change_time >= self.frozen_seconds - 1e-8:
                    self._clear("low_signal")
                    self._last_frame_time = float(timestamp)
                    self._fps_times.append(float(timestamp))
                    self._fps_history_times.append(float(timestamp))
                    self._previous_rgb = rgb.copy()
                    self._frozen = True
                    return
            else:
                self._previous_rgb = rgb.copy()
                self._last_change_time = float(timestamp)
                self._frozen = False
            if self._times and self._face_missing:
                self._missing_intervals.append((self._times[-1], float(timestamp), self._frame_interval))
            elif self._times and (gap > self.camera_gap_seconds + 1e-8 or
                                  _significant_missing(gap, self._frame_interval)):
                self._missing_intervals.append((float(timestamp - gap), float(timestamp), self._frame_interval))
            self._face_missing = False
            self._times.append(float(timestamp))
            self._rgbs.append(rgb)
            while self._times and timestamp - self._times[0] > self.window_seconds + self.max_gap_seconds:
                self._times.popleft()
                self._rgbs.popleft()
            while self._missing_intervals and self._missing_intervals[0][1] <= timestamp - self.window_seconds:
                self._missing_intervals.popleft()
            if timestamp - self._times[0] < self.window_seconds - 1e-8:
                self._status = "collecting"
                return
            if self._reject_missing(timestamp):
                return
            if self._last_estimate is not None and timestamp - self._last_estimate < self.interval_seconds:
                return
            times = np.asarray(self._times)
            rgbs = np.asarray(self._rgbs)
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
            if _reading_expired(self._times, now):
                self._clear("waiting_face")
            elif self._times:
                timestamp = self._last_frame_time if now is None else now
                if self._face_missing:
                    self._reject_missing(timestamp, self._times[-1])
                elif now is not None and now - self._last_frame_time > self.camera_gap_seconds + 1e-8:
                    self._reject_missing(timestamp, self._last_frame_time)
                else:
                    self._reject_missing(timestamp)
            seconds = min(self.window_seconds, self._times[-1] - self._times[0]) if self._times else 0.0
            fps = (len(self._times) - 1) / (self._times[-1] - self._times[0]) if len(self._times) > 1 else 0.0
            age = max(0.0, now - self._last_estimate) if now is not None and self._last_estimate is not None else None
            status = self._status
            if self._quality_blocked:
                status = "low_signal"
            elif self._times and now is not None and now - self._last_frame_time > self.frame_notice_seconds:
                status = "waiting_frame"
            elif self._times and self._face_missing:
                status = "face_missing"
            return {"rate": self._rate, "status": status, "method": "POS+AM", "error": self._error,
                    "seconds": round(seconds, 1), "window_seconds": self.window_seconds, "fps": round(fps, 1),
                    "age_seconds": round(age, 1) if age is not None else None,
                    "missing_seconds": round(self._missing_seconds, 2),
                    "periodic_missing": self._periodic_missing_flag}


def _load_visual_predictor():
    import torch
    from respiration.inference import (RRHead, extract_representations, OFFICIAL_FRONTEND_SHA256,
                                       resolve_frontend_context, resolve_frontend_signature)
    from respiration.inference_paths import (DEFAULT_FRONTEND, DEFAULT_RPPG, DEFAULT_RPPG_SHA256,
                                            DEFAULT_VISUAL, DEFAULT_VISUAL_SHA256)
    from respiration.experiment import sha256
    from respiration.models import RhythmFormerExtractor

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
            resolve_frontend_context([head], 640, 320)
            resolve_frontend_signature([head], OFFICIAL_FRONTEND_SHA256)
            heads[name] = head
        except Exception as exc:  # noqa: BLE001
            errors[name] = str(exc)
    if heads:
        torch.set_num_threads(1)
        extractor = RhythmFormerExtractor(DEFAULT_FRONTEND, next(iter(heads.values())).device)

    def predict(video):
        values = {}
        if heads:
            wave, features = extract_representations(extractor, video, chunk=640, stride=320)
            values = {"visual": features, "rppg": wave}
        results = {}
        for name, _path, _kind, _digest in specifications:
            try:
                if name in errors:
                    raise ValueError(errors[name])
                results[name] = heads[name].predict_window(values[name])
            except Exception as exc:  # noqa: BLE001
                results[name] = {"rr_bpm": None, "valid": False, "error": str(exc)}
        return results

    return predict


class VisualRespirationEstimator:
    """Run both neural breathing heads from one shared camera window."""

    window_seconds = 32.0
    target_fs = 30.0
    interval_seconds = 5.0
    max_gap_seconds = 8.0
    frame_notice_seconds = 0.5
    frozen_seconds = 2.0
    camera_gap_seconds = 0.15
    fps_window_seconds = 2.0
    fps_history_seconds = 6.0
    max_missing_seconds = 5.0
    min_source_fps = 10.0

    def __init__(self, predictor_factory=None, clock=None):
        self._lock = threading.Lock()
        self._predictor_factory = predictor_factory or _load_visual_predictor
        self._clock = clock or time.perf_counter
        self._predictor = None
        self._busy = False
        self._active_generation = None
        self._generation = 0
        self._clear("waiting_face")

    def _clear(self, status):
        self._generation += 1
        self._times = deque()
        self._valid_times = deque()
        self._frames = deque()
        self._fps_times = deque()
        self._fps_history_times = deque()
        self._frame_interval = 1.0 / self.min_source_fps
        self._missing_intervals = deque()
        self._missing_seconds = 0.0
        self._periodic_missing_flag = False
        self._quality_blocked = False
        self._last_frame_time = None
        self._last_observation_time = None
        self._face_missing = False
        self._previous_frame = None
        self._last_change_time = None
        self._frozen = False
        self._box = None
        self._last_face = None
        self._last_submitted = None
        self._sample_time = None
        self._compute_seconds = None
        self._rate = None
        self._status = status
        self._error = None
        self._rppg_rate = None
        self._rppg_status = status
        self._rppg_error = None
        self._fatal_error = False

    def reset(self):
        with self._lock:
            self._clear("waiting_face")

    def fail(self, error):
        with self._lock:
            self._clear("error")
            self._error = str(error)
            self._rppg_error = str(error)
            self._fatal_error = True

    def _reject_missing(self, timestamp, open_start=None):
        cutoff = timestamp - self.window_seconds
        window_start = self._window_start()
        if window_start is not None:
            cutoff = min(cutoff, window_start)
        intervals = [(start, end, interval) for start, end, interval in self._missing_intervals
                     if end > cutoff and start < timestamp]
        missing = sum(max(0.0, min(end, timestamp) - max(start, cutoff))
                      for start, end, _interval in intervals)
        if open_start is not None:
            missing += max(0.0, timestamp - max(open_start, cutoff))
        self._missing_seconds = missing
        self._periodic_missing_flag = _periodic_missing(intervals)
        if missing <= self.max_missing_seconds + 1e-8 and not self._periodic_missing_flag:
            self._quality_blocked = False
            return False
        if not self._quality_blocked:
            self._generation += 1
        self._quality_blocked = True
        self._last_submitted = None
        self._status = "low_signal"
        self._rppg_status = "low_signal"
        return True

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
                state = self._snapshot_locked(self._clock(), False)
                if generation != self._generation or state["status"] in ("face_missing", "waiting_frame"):
                    return
                results = result if "visual" in result or "rppg" in result else {"visual": result}
                for name in ("visual", "rppg"):
                    try:
                        item = results.get(name, {})
                        value = item.get("rr_bpm")
                        valid = item.get("valid") and value is not None and np.isfinite(value)
                        rate = round(float(value), 1) if valid else None
                        error = item.get("error")
                        status = "error" if error else "measuring" if valid else "low_signal"
                    except Exception as exc:  # noqa: BLE001
                        rate, status, error = None, "error", str(exc)
                    if name == "visual":
                        self._rate, self._status, self._error = rate, status, error
                    else:
                        self._rppg_rate, self._rppg_status, self._rppg_error = rate, status, error
                self._sample_time = sample_time
                self._compute_seconds = round(elapsed, 1)
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                self._busy = False
                self._active_generation = None
                if generation != self._generation:
                    return
                state = self._snapshot_locked(self._clock(), False)
                if generation == self._generation and state["status"] not in ("face_missing", "waiting_frame"):
                    self._clear("error")
                    self._error = str(exc)
                    self._rppg_error = str(exc)
                    self._fatal_error = True

    def update(self, frame, face, timestamp, enabled=True):
        with self._lock:
            if not enabled:
                self._clear("disabled")
                return
            if self._fatal_error:
                return
            if not np.isfinite(timestamp):
                self._clear("low_signal")
                return
            if frame is None:
                if not self._times or _reading_expired(self._times, timestamp):
                    self._clear("waiting_face")
                else:
                    self._last_observation_time = float(timestamp)
                    open_start = self._times[-1] if self._face_missing else self._last_frame_time
                    self._reject_missing(timestamp, open_start=open_start)
                return
            frame_gap = timestamp - self._last_frame_time if self._last_frame_time is not None else 0.0
            if face is not None and _reading_expired(self._times, timestamp):
                self._clear("waiting_face")
            elif self._last_frame_time is not None and (frame_gap <= 0 or frame_gap > self.max_gap_seconds):
                self._clear("low_fps")
            self._last_frame_time = float(timestamp)
            self._last_observation_time = float(timestamp)
            self._fps_times.append(float(timestamp))
            self._fps_history_times.append(float(timestamp))
            while self._fps_times and timestamp - self._fps_times[0] > self.fps_window_seconds + 1e-8:
                self._fps_times.popleft()
            while self._fps_history_times and timestamp - self._fps_history_times[0] > self.fps_history_seconds + 1e-8:
                self._fps_history_times.popleft()
            fps_times = np.asarray(self._fps_times)
            intervals = np.diff(fps_times)
            normal = intervals[intervals <= self.camera_gap_seconds + 1e-8]
            if len(normal):
                self._frame_interval = float(np.median(normal))
            recent_duration = fps_times[-1] - fps_times[0]
            recent_intervals = len(intervals)
            # One isolated outage should not be mistaken for a continuously slow camera.
            if (len(intervals) >= 2 and intervals.max() > self.camera_gap_seconds + 1e-8 and
                    intervals.max() > 1.5 * self._frame_interval + 1e-8):
                recent_duration -= intervals.max()
                recent_intervals -= 1
            if ((recent_duration >= 1.0 - 1e-8 and recent_intervals / recent_duration + 1e-6 < self.min_source_fps) or
                    _low_fps_history(self._fps_history_times, self._frame_interval, self.min_source_fps)):
                self._clear("low_fps")
                self._last_frame_time = float(timestamp)
                self._fps_times.append(float(timestamp))
                self._fps_history_times.append(float(timestamp))
                return
            if self._status == "low_fps" and recent_duration < 1.0 - 1e-8:
                return
            if face is None:
                if self._times and not _reading_expired(self._times, timestamp):
                    self._face_missing = True
                    self._reject_missing(timestamp, open_start=self._times[-1])
                    return
                self._clear("waiting_face")
                self._last_frame_time = float(timestamp)
                self._fps_times.append(float(timestamp))
                self._fps_history_times.append(float(timestamp))
                return
            resumed_face = self._face_missing
            camera_interrupted = (frame_gap > self.camera_gap_seconds + TIME_EPSILON
                                  or _significant_missing(frame_gap, self._frame_interval))
            self._face_missing = False
            x, y, w, h = face
            if self._box is not None:
                left, top, right, bottom = self._box
                if x < left or y < top or x + w > right or y + h > bottom:
                    if (resumed_face or camera_interrupted) and _same_face_region(self._last_face, face):
                        self._box = None
                    else:
                        self._clear("collecting")
                        self._last_frame_time = float(timestamp)
                        self._last_observation_time = float(timestamp)
                        self._fps_times.append(float(timestamp))
                        self._fps_history_times.append(float(timestamp))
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
            if self._previous_frame is not None and np.array_equal(rgb, self._previous_frame):
                if self._frozen:
                    return
                if self._times and (resumed_face or frame_gap > self.frame_notice_seconds):
                    self._last_change_time += timestamp - self._times[-1]
                if timestamp - self._last_change_time >= self.frozen_seconds - 1e-8:
                    self._clear("low_signal")
                    self._last_frame_time = float(timestamp)
                    self._fps_times.append(float(timestamp))
                    self._fps_history_times.append(float(timestamp))
                    self._previous_frame = rgb
                    self._frozen = True
                    return
            else:
                self._previous_frame = rgb
                self._last_change_time = float(timestamp)
                self._frozen = False
            valid_time = 0.0
            if self._times:
                step = timestamp - self._times[-1]
                if resumed_face or camera_interrupted:
                    self._missing_intervals.append((self._times[-1], float(timestamp), self._frame_interval))
                    # Join the endpoints one output sample apart on the valid-only timeline.
                    step = min(step, 1.0 / self.target_fs)
                valid_time = self._valid_times[-1] + step
            self._times.append(float(timestamp))
            self._valid_times.append(valid_time)
            self._frames.append(rgb)
            self._last_face = tuple(face)
            self._last_observation_time = float(timestamp)
            while self._times and timestamp - self._times[0] > self.window_seconds + self.max_gap_seconds:
                self._times.popleft()
                self._valid_times.popleft()
                self._frames.popleft()
            while self._missing_intervals and self._missing_intervals[0][1] <= min(
                    timestamp - self.window_seconds, self._times[0]):
                self._missing_intervals.popleft()
            if valid_time - self._valid_times[0] < self.window_seconds - TIME_EPSILON:
                self._reject_missing(timestamp)
                self._status = "collecting"
                return
            if self._reject_missing(timestamp):
                return
            if self._busy:
                if self._active_generation != self._generation:
                    self._status = "waiting_worker"
                return
            if self._last_submitted is not None and timestamp - self._last_submitted < self.interval_seconds:
                return
            times = np.asarray(self._valid_times)
            target = valid_time - np.arange(int(self.window_seconds * self.target_fs) - 1, -1, -1) / self.target_fs
            right_idx = np.clip(np.searchsorted(times, target), 1, len(times) - 1)
            indices = np.where(target - times[right_idx - 1] <= times[right_idx] - target, right_idx - 1, right_idx)
            frames = list(self._frames)
            if all(np.array_equal(frames[indices[0]], frames[i]) for i in indices[1:]):
                self._rate = None
                self._rppg_rate = None
                self._sample_time = None
                self._last_submitted = float(timestamp)
                self._status = "low_signal"
                self._rppg_status = "low_signal"
                return
            video = np.stack([frames[i] for i in indices])
            self._busy = True
            self._active_generation = self._generation
            self._last_submitted = float(timestamp)
            if self._rate is None:
                self._status = "processing"
            worker = threading.Thread(target=self._run, args=(video, self._generation, float(timestamp)), daemon=True)
            worker.start()

    def _snapshot_locked(self, now, rppg):
        timestamp = now
        if self._last_observation_time is not None:
            timestamp = self._last_observation_time if now is None else max(now, self._last_observation_time)
        if _reading_expired(self._times, timestamp):
            self._clear("waiting_face")
        elif self._times:
            if self._face_missing:
                self._reject_missing(timestamp, open_start=self._times[-1])
            elif timestamp - self._last_frame_time > self.camera_gap_seconds + 1e-8:
                self._reject_missing(timestamp, open_start=self._last_frame_time)
            else:
                self._reject_missing(timestamp)
        seconds = min(self.window_seconds, self._valid_times[-1] - self._valid_times[0]) if self._times else 0.0
        fps = (len(self._times) - 1) / (self._times[-1] - self._times[0]) if len(self._times) > 1 else 0.0
        age = max(0.0, now - self._sample_time) if now is not None and self._sample_time is not None else None
        status = self._status
        if rppg and (status in ("measuring", "low_signal", "error") or
                     (status == "processing" and self._rppg_rate is not None)):
            status = self._rppg_status
        if self._quality_blocked:
            status = "low_signal"
        elif self._times and timestamp - self._last_frame_time > self.frame_notice_seconds:
            status = "waiting_frame"
        elif self._times and self._face_missing:
            status = "face_missing"
        return {"rate": self._rppg_rate if rppg else self._rate, "status": status,
                "method": "RhythmFormer+RRWaveNet" if rppg else "RhythmFormer+TCN",
                "error": self._rppg_error if rppg else self._error,
                "seconds": round(seconds, 1), "window_seconds": self.window_seconds, "fps": round(fps, 1),
                "busy": self._busy, "age_seconds": round(age, 1) if age is not None else None,
                "compute_seconds": self._compute_seconds,
                "missing_seconds": round(self._missing_seconds, 2),
                "periodic_missing": self._periodic_missing_flag}

    def _window_start(self):
        if not self._valid_times or self._valid_times[-1] - self._valid_times[0] < self.window_seconds - TIME_EPSILON:
            return None
        start = bisect_left(self._valid_times, self._valid_times[-1] - self.window_seconds)
        return self._times[start]

    def snapshot(self, now=None):
        with self._lock:
            return self._snapshot_locked(now, False)

    def snapshot_rppg(self, now=None):
        with self._lock:
            return self._snapshot_locked(now, True)

    def snapshot_both(self, now=None):
        with self._lock:
            return self._snapshot_locked(now, False), self._snapshot_locked(now, True)
