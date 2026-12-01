"""Live RhythmFormer heart rate and rPPG-derived pulse variability."""
from collections import deque
from pathlib import Path
import sys
import threading
import time

import cv2
import numpy as np
from scipy import signal, sparse
from scipy.sparse.linalg import spsolve

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

FS = 30
CLIP = 160
HRV_SECONDS = 60
HRV_STRIDE = 40


def heart_rate(waveform):
    """Use the provided reference's detrending, bandpass and Welch peak."""
    waveform = np.asarray(waveform, dtype=float)
    count = len(waveform)
    differences = sparse.diags([1, -2, 1], [0, 1, 2], shape=(count - 2, count), dtype=float)
    trend = spsolve(sparse.eye(count, format="csc") + 100**2 * (differences.T @ differences), waveform)
    b, a = signal.butter(1, [.75, 2.5], btype="bandpass", fs=FS)
    filtered = signal.filtfilt(b, a, waveform - trend)
    frequencies, power = signal.welch(filtered, fs=FS, nfft=100_000 // FS,
                                      nperseg=min(count - 1, 256))
    band = (frequencies > .75) & (frequencies < 2.5)
    return float(60 * frequencies[band][np.argmax(power[band])])


def overlap_add(length, predict):
    """Blend contiguous 160-frame predictions with the supplied 40-frame hop."""
    if length < CLIP or (length - CLIP) % HRV_STRIDE:
        raise ValueError("HRV input must be covered by 160-frame windows at a 40-frame hop")
    weights = np.maximum(np.hanning(CLIP), 1e-3)
    total = np.zeros(length, dtype=float)
    normalization = np.zeros(length, dtype=float)
    for start in range(0, length - CLIP + 1, HRV_STRIDE):
        raw = np.asarray(predict(start, start + CLIP), dtype=float)
        if raw.shape != (CLIP,) or not np.isfinite(raw).all() or raw.std() <= 1e-8:
            raise ValueError("RhythmFormer produced an unusable rPPG window")
        total[start:start + CLIP] += weights * raw
        normalization[start:start + CLIP] += weights
    return total / normalization


class HeartPredictor:
    def __init__(self):
        import torch
        from neural_methods.model.RhythmFormer import RhythmFormer
        from respiration.models import load_checkpoint_strict

        self.torch = torch
        self.device = torch.device("cpu")
        torch.set_num_threads(1)
        self.model = RhythmFormer()
        load_checkpoint_strict(self.model, ROOT / "PreTrainedModels/UBFC_cross_RhythmFormer.pth")
        self.model.to(self.device).eval().requires_grad_(False)
        self.lock = threading.Lock()

    def _predict(self, frames, mean, std, current=None):
        if not np.isfinite(std) or std <= 1e-8:
            raise ValueError("Selected face region has no pixel variation")
        block = (frames.astype(np.float32) - mean) / std
        tensor = self.torch.from_numpy(block).permute(0, 3, 1, 2)[None].to(self.device)
        with self.lock, self.torch.inference_mode():
            if current is not None and not current():
                raise InterruptedError("The sampled window is no longer current")
            output = self.model(tensor)[0].cpu().numpy()
        if output.shape != (CLIP,) or not np.isfinite(output).all() or output.std() <= 1e-8:
            raise ValueError("RhythmFormer produced an unusable rPPG window")
        return output

    def predict_heart(self, frames, current=None):
        from respiration.models import blockwise_video_moments

        mean, std = blockwise_video_moments(frames)
        raw = self._predict(frames, mean, std, current)
        normalized = (raw - raw.mean()) / raw.std(ddof=1)
        return heart_rate(normalized)

    def predict_hrv(self, frames, current):
        from respiration.models import blockwise_video_moments
        from webapp.hrv import calculate_hrv

        mean, std = blockwise_video_moments(frames)

        def predict(start, stop):
            if not current():
                raise InterruptedError("HRV input is no longer continuous")
            raw = self._predict(frames[start:stop], mean, std, current)
            # Allow the short heart-rate job to acquire the model between HRV clips.
            time.sleep(.001)
            return raw

        wave = overlap_add(len(frames), predict)
        if not current():
            raise InterruptedError("HRV input is no longer continuous")
        return calculate_hrv(wave, sample_rate=FS, min_duration_s=HRV_SECONDS)


class RhythmFormerHeartEstimator:
    """Collect one face, then run heart and HRV inference on background threads."""

    max_gap_seconds = 5.0
    continuous_gap_seconds = .15
    frozen_seconds = 2.0
    min_source_fps = 10.0
    heart_interval = 5.0
    hrv_interval = 60.0

    def __init__(self, predictor_factory=None):
        self._lock = threading.Lock()
        self._predictor_lock = threading.Lock()
        self._predictor_factory = predictor_factory or HeartPredictor
        self._predictor = None
        self._busy = False
        self._hrv_busy = False
        self._hrv_task_session = None
        self._generation = 0
        self._session_generation = 0
        self._hrv_continuity = 0
        self._hrv = None
        self._hrv_time = None
        self._last_observation_time = None
        self._hrv_breaks = {"face_missing": 0, "frame_gap": 0, "face_moved": 0}
        self._clear("waiting_face")

    def _clear(self, status):
        self._generation += 1
        self._hrv_continuity += 1
        self._times = deque()
        self._frames = deque()
        self._fps_times = deque()
        self._fps_long_times = deque()
        self._box = None
        self._previous_frame = None
        self._last_change_time = None
        self._frozen = False
        self._last_frame_time = None
        self._face_missing = False
        self._heart = None
        self._heart_time = None
        self._heart_started = None
        self._heart_submitted = None
        self._hrv_started = None
        self._hrv_submitted = None
        self._status = status
        self._hrv_status = "disabled" if status == "disabled" else "collecting"
        self._error = None

    def _new_session(self):
        self._session_generation += 1
        self._hrv = None
        self._hrv_time = None

    def reset(self):
        with self._lock:
            self._new_session()
            self._clear("waiting_face")

    def fail(self, error):
        with self._lock:
            self._new_session()
            self._clear("error")
            self._error = str(error)

    def _invalidate_hrv(self, reason=None):
        if self._hrv_started is not None:
            self._hrv_continuity += 1
            if reason is not None:
                self._hrv_breaks[reason] += 1
        self._hrv_started = None
        self._hrv_submitted = None
        self._hrv_status = "collecting"

    def _invalidate_heart_window(self):
        if self._heart_started is not None:
            self._generation += 1
        self._heart_started = None
        self._heart_submitted = None
        self._status = "collecting"

    def _observation_stale(self):
        return (self._last_observation_time is None or
                time.perf_counter() - self._last_observation_time > self.continuous_gap_seconds)

    def _cancel_stale_window(self):
        self._invalidate_hrv("frame_gap")
        self._invalidate_heart_window()

    def _get_predictor(self):
        with self._predictor_lock:
            if self._predictor is None:
                self._predictor = self._predictor_factory()
            return self._predictor

    def _run_heart(self, frames, generation, sample_time):
        def current():
            with self._lock:
                return (generation == self._generation and self._last_observation_time is not None
                        and time.perf_counter() - self._last_observation_time <= self.continuous_gap_seconds)

        try:
            value = self._get_predictor().predict_heart(frames, current)
            if not np.isfinite(value):
                raise ValueError("Non-finite heart rate")
            with self._lock:
                self._busy = False
                if generation != self._generation:
                    return
                if self._observation_stale():
                    self._cancel_stale_window()
                    return
                self._heart = round(float(value), 1)
                self._heart_time = sample_time
                self._status = "measuring"
        except InterruptedError:
            with self._lock:
                self._busy = False
                if generation == self._generation and self._observation_stale():
                    self._cancel_stale_window()
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                self._busy = False
                if generation == self._generation:
                    if self._observation_stale():
                        self._cancel_stale_window()
                    else:
                        self._heart = None
                        self._status = "error"
                        self._error = str(exc)

    def _run_hrv(self, frames, generation, continuity, sample_time):
        def current():
            with self._lock:
                return generation == self._session_generation

        try:
            result = self._get_predictor().predict_hrv(frames, current)
            with self._lock:
                self._hrv_busy = False
                self._hrv_task_session = None
                if generation != self._session_generation:
                    return
                if result["status"] == "ok" or self._hrv is None:
                    self._hrv = result
                    self._hrv_time = sample_time
                self._hrv_status = "collecting" if continuity != self._hrv_continuity else result["status"]
        except InterruptedError:
            with self._lock:
                self._hrv_busy = False
                self._hrv_task_session = None
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                self._hrv_busy = False
                self._hrv_task_session = None
                if generation == self._session_generation:
                    self._hrv_status = "collecting" if continuity != self._hrv_continuity else "error"
                    self._error = str(exc)

    def _resample(self, timestamp, count):
        times = np.asarray(self._times)
        target = timestamp - np.arange(count - 1, -1, -1) / FS
        right = np.clip(np.searchsorted(times, target), 1, len(times) - 1)
        indices = np.where(target - times[right - 1] <= times[right] - target, right - 1, right)
        frames = list(self._frames)
        return np.stack([frames[index] for index in indices])

    def _slow_source(self, times):
        intervals = np.diff(np.asarray(times))
        duration = sum(intervals)
        count = len(intervals)
        if count > 1 and intervals.max() > max(.15, 1.5 * np.median(intervals)) + 1e-8:
            duration -= intervals.max()
            count -= 1
        return duration >= 1.0 - 1e-8 and count / duration < self.min_source_fps * .98

    def update(self, frame, face, timestamp, enabled=True):
        with self._lock:
            if not enabled:
                if self._status != "disabled":
                    self._new_session()
                    self._clear("disabled")
                return
            if not np.isfinite(timestamp):
                self._new_session()
                self._clear("low_signal")
                return
            if frame is not None:
                self._last_observation_time = time.perf_counter()
            if frame is None or face is None:
                if self._times and timestamp - self._times[-1] > self.continuous_gap_seconds:
                    self._invalidate_hrv("face_missing")
                    self._invalidate_heart_window()
                if self._times and timestamp - self._times[-1] <= self.max_gap_seconds:
                    self._face_missing = True
                    return
                if self._times:
                    self._clear("waiting_face")
                return
            if self._times and timestamp <= self._times[-1]:
                self._new_session()
                self._clear("waiting_face")
            elif self._times and timestamp - self._times[-1] > self.max_gap_seconds:
                # Losing the live stream does not change a previously completed window.
                self._clear("waiting_face")
            gap = timestamp - self._last_frame_time if self._last_frame_time is not None else 0
            resumed_face = self._face_missing
            if gap > self.continuous_gap_seconds:
                self._invalidate_hrv("face_missing" if resumed_face else "frame_gap")
                self._invalidate_heart_window()
            self._face_missing = False
            self._last_frame_time = float(timestamp)
            x, y, w, h = face
            if self._box is not None:
                left, top, right, bottom = self._box
                if x < left or y < top or x + w > right or y + h > bottom:
                    if self._hrv_started is not None:
                        self._hrv_breaks["face_moved"] += 1
                    overlap_w = max(0, min(x + w, right) - max(x, left))
                    overlap_h = max(0, min(y + h, bottom) - max(y, top))
                    # Small tracking jitter requires a new crop, but cannot alter an already captured window.
                    if overlap_w * overlap_h < .8 * w * h:
                        self._new_session()
                    self._clear("collecting")
                    self._last_frame_time = float(timestamp)
            if self._box is None:
                height, width = frame.shape[:2]
                self._box = (max(0, int(np.floor(x + w / 2 - w * .75))),
                             max(0, int(np.floor(y + h / 2 - h * .75))),
                             min(width, int(np.ceil(x + w / 2 + w * .75))),
                             min(height, int(np.ceil(y + h / 2 + h * .75))))
            left, top, right, bottom = self._box
            crop = frame[top:bottom, left:right]
            if crop.size == 0:
                self._new_session()
                self._clear("low_signal")
                return
            rgb = cv2.cvtColor(cv2.resize(crop, (128, 128), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            if self._previous_frame is not None and np.array_equal(rgb, self._previous_frame):
                if self._frozen:
                    return
                if self._times and (resumed_face or gap > .5):
                    self._last_change_time += timestamp - self._times[-1]
                if timestamp - self._last_change_time >= self.frozen_seconds - 1e-8:
                    self._new_session()
                    self._clear("low_signal")
                    self._last_frame_time = float(timestamp)
                    self._previous_frame = rgb
                    self._frozen = True
                    return
            else:
                self._previous_frame = rgb
                self._last_change_time = float(timestamp)
                self._frozen = False
            self._times.append(float(timestamp))
            self._frames.append(rgb)
            self._fps_times.append(float(timestamp))
            self._fps_long_times.append(float(timestamp))
            while self._fps_times and timestamp - self._fps_times[0] > 2.0 + 1e-8:
                self._fps_times.popleft()
            while len(self._fps_long_times) > 2 and timestamp - self._fps_long_times[1] > 6.0:
                self._fps_long_times.popleft()
            if self._hrv_started is None:
                self._hrv_started = float(timestamp)
            if self._heart_started is None:
                self._heart_started = float(timestamp)
            while self._times and timestamp - self._times[0] > HRV_SECONDS + self.max_gap_seconds:
                self._times.popleft()
                self._frames.popleft()
            duration = timestamp - self._heart_started
            if self._slow_source(self._fps_times) or self._slow_source(self._fps_long_times):
                if self._status != "low_fps":
                    self._generation += 1
                self._heart = None
                self._heart_time = None
                self._heart_submitted = None
                self._heart_started = None
                self._invalidate_hrv()
                self._status = "low_fps"
                return
            if duration < CLIP / FS:
                self._status = "collecting"
                return
            if not self._busy and (self._heart_submitted is None or timestamp - self._heart_submitted >= self.heart_interval):
                frames = self._resample(timestamp, CLIP)
                self._busy = True
                self._heart_submitted = float(timestamp)
                if self._heart is None:
                    self._status = "processing"
                threading.Thread(target=self._run_heart,
                                 args=(frames, self._generation, float(timestamp)), daemon=True).start()
            hrv_seconds = timestamp - self._hrv_started
            if hrv_seconds >= HRV_SECONDS and not self._hrv_busy and (
                    self._hrv_submitted is None or timestamp - self._hrv_submitted >= self.hrv_interval):
                frames = self._resample(timestamp, HRV_SECONDS * FS)
                self._hrv_busy = True
                self._hrv_task_session = self._session_generation
                self._hrv_submitted = float(timestamp)
                self._hrv_status = "processing"
                threading.Thread(target=self._run_hrv,
                                 args=(frames, self._session_generation, self._hrv_continuity, float(timestamp)), daemon=True).start()

    def snapshot(self, now=None):
        with self._lock:
            if now is not None and self._times and now - self._times[-1] > self.max_gap_seconds:
                self._clear("waiting_face")
            elif now is not None and self._times and now - self._times[-1] > self.continuous_gap_seconds:
                self._invalidate_hrv("face_missing" if self._face_missing else "frame_gap")
                self._invalidate_heart_window()
            seconds = (min(CLIP / FS, self._times[-1] - self._heart_started)
                       if self._times and self._heart_started is not None else 0.0)
            hrv_seconds = (min(HRV_SECONDS, self._times[-1] - self._hrv_started)
                           if self._times and self._hrv_started is not None else 0.0)
            age = max(0., now - self._heart_time) if now is not None and self._heart_time is not None else None
            hrv_age = max(0., now - self._hrv_time) if now is not None and self._hrv_time is not None else None
            status = "face_missing" if self._face_missing else self._status
            hrv = self._hrv or {}
            return {"heart_rate": self._heart, "sdnn_ms": hrv.get("sdnn_ms"), "rmssd_ms": hrv.get("rmssd_ms"),
                    "status": status, "seconds": round(seconds, 1), "window_seconds": round(CLIP / FS, 1),
                    "age_seconds": round(age, 1) if age is not None else None, "busy": self._busy,
                    "hrv_status": self._hrv_status, "hrv_seconds": round(hrv_seconds, 1),
                    "hrv_busy": self._hrv_busy and self._hrv_task_session == self._session_generation,
                    "hrv_age_seconds": round(hrv_age, 1) if hrv_age is not None else None,
                    "hrv_breaks": dict(self._hrv_breaks), "error": self._error}
