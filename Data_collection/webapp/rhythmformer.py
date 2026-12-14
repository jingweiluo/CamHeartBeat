"""Live RhythmFormer heart rate and rPPG-derived pulse variability."""
from collections import deque
import os
from pathlib import Path
import sys
import threading
import time

import cv2
import numpy as np
from scipy import signal, sparse
from scipy.sparse.linalg import spsolve

_DATA_COLLECTION = Path(__file__).resolve().parents[1]
ROOT = Path(__file__).resolve().parents[2]
for _path in (_DATA_COLLECTION, ROOT):
    if str(_path) not in sys.path:
        sys.path.append(str(_path))

from webapp.runtime import (  # noqa: E402
    configure_torch_cpu_threads,
    cpu_inference_guard,
    resolve_torch_device,
)
from webapp.smoothing import HeartRateSmoother  # noqa: E402

FS = 30
CLIP = 160
STREAM_STRIDE = 80
MAX_STREAM_STRIDE = 148
HR_WAVE_SECONDS = 16.0
HRV_MIN_SECONDS = 20
HRV_SECONDS = 60
HRV_STRIDE = 40
HRV_UPDATE_INTERVAL = 5.0
HRV_MAX_REJECTED_FRACTION = 0.35

_HANN_WEIGHTS = np.maximum(np.hanning(CLIP), 1e-3)


def estimate_heart_rate(waveform, prior_bpm=None):
    """Detrend, bandpass, Welch PSD peak with harmonic and prior jump protection.

    Returns (bpm, confidence) where confidence is the spectral power fraction
    concentrated within +/- 6 BPM of the selected peak (in [0, 1]).
    """
    waveform = np.asarray(waveform, dtype=float)
    count = len(waveform)
    differences = sparse.diags([1, -2, 1], [0, 1, 2], shape=(count - 2, count), dtype=float)
    trend = spsolve(sparse.eye(count, format="csc") + 100**2 * (differences.T @ differences), waveform)
    b, a = signal.butter(1, [.75, 2.5], btype="bandpass", fs=FS)
    filtered = signal.filtfilt(b, a, waveform - trend)
    frequencies, power = signal.welch(filtered, fs=FS, nfft=100_000 // FS,
                                      nperseg=min(count - 1, 256))
    band = (frequencies > .75) & (frequencies < 2.5)
    bf = 60.0 * frequencies[band]
    bp = power[band]
    top_idx = int(np.argmax(bp))
    top_bpm = float(bf[top_idx])
    top_power = float(bp[top_idx])

    peak_indices, _ = signal.find_peaks(bp)
    if top_idx not in peak_indices:
        peak_indices = np.append(peak_indices, top_idx)
    peak_bpms = bf[peak_indices]
    peak_powers = bp[peak_indices]

    chosen_bpm = top_bpm
    # Guard against 2nd-harmonic doubling (e.g., 72 BPM jumping to 144 BPM).
    if top_bpm >= 95.0 and top_power > 0:
        half = 0.5 * top_bpm
        fund_mask = (peak_bpms >= max(46.0, half - 8.0)) & (peak_bpms <= half + 8.0) & (peak_powers >= 0.25 * top_power)
        if np.any(fund_mask):
            fund_candidates = np.where(fund_mask)[0]
            best_fund = fund_candidates[int(np.argmax(peak_powers[fund_candidates]))]
            chosen_bpm = float(peak_bpms[best_fund])

    # Guard against single-window noise spikes when a strong peak remains near prior_bpm.
    if (prior_bpm is not None and np.isfinite(prior_bpm)
            and abs(chosen_bpm - float(prior_bpm)) > 15.0 and top_power > 0):
        prior = float(prior_bpm)
        prior_mask = (np.abs(peak_bpms - prior) <= 12.0) & (peak_powers >= 0.50 * top_power)
        if np.any(prior_mask):
            prior_candidates = np.where(prior_mask)[0]
            best_prior = prior_candidates[int(np.argmax(peak_powers[prior_candidates]))]
            chosen_bpm = float(peak_bpms[best_prior])

    total_power = float(np.sum(bp))
    if total_power > 1e-12:
        near = np.abs(bf - chosen_bpm) <= 6.0
        confidence = float(np.sum(bp[near]) / total_power)
    else:
        confidence = 0.0
    return chosen_bpm, confidence


def heart_rate(waveform, prior_bpm=None):
    """Use detrending, bandpass and harmonic-aware Welch peak to estimate BPM."""
    bpm, _ = estimate_heart_rate(waveform, prior_bpm=prior_bpm)
    return bpm


def overlap_add(length, predict):
    """Blend contiguous 160-frame predictions with the supplied 40-frame hop."""
    if length < CLIP or (length - CLIP) % HRV_STRIDE:
        raise ValueError("HRV input must be covered by 160-frame windows at a 40-frame hop")
    weights = _HANN_WEIGHTS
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
    def __init__(self, device=None, num_threads=None):
        import torch
        from neural_methods.model.RhythmFormer import RhythmFormer
        from respiration.models import load_checkpoint_strict

        self.torch = torch
        self.device = resolve_torch_device(torch, device)
        if self.device.type == "cpu":
            configure_torch_cpu_threads(torch, num_threads=num_threads)
        self.model = RhythmFormer()
        load_checkpoint_strict(self.model, ROOT / "PreTrainedModels/UBFC_cross_RhythmFormer.pth")
        self.model.to(self.device).eval().requires_grad_(False)
        self.lock = threading.Lock()

    def _predict(self, frames, mean, std, current=None, capture_features=False):
        if not np.isfinite(std) or std <= 1e-8:
            raise ValueError("Selected face region has no pixel variation")
        block = (frames.astype(np.float32) - mean) / std
        tensor = self.torch.from_numpy(block).permute(0, 3, 1, 2)[None].to(self.device)
        captured = []
        hook = None
        with self.lock, cpu_inference_guard(self.device), self.torch.inference_mode():
            if current is not None and not current():
                raise InterruptedError("The sampled window is no longer current")
            if capture_features and hasattr(self.model, "ConvBlockLast"):
                def _capture(_module, inputs):
                    x = inputs[0].detach().cpu().numpy()
                    if x.shape == (1, 64, CLIP) and np.isfinite(x).all():
                        captured.append(x[0].T.copy())

                hook = self.model.ConvBlockLast.register_forward_pre_hook(_capture)
            try:
                output = self.model(tensor)[0].cpu().numpy()
            finally:
                if hook is not None:
                    hook.remove()
        if output.shape != (CLIP,) or not np.isfinite(output).all() or output.std() <= 1e-8:
            raise ValueError("RhythmFormer produced an unusable rPPG window")
        if capture_features:
            features = captured[0].astype(np.float32) if captured else None
            return output, features
        return output

    def predict_clip(self, frames, current=None):
        from respiration.models import blockwise_video_moments

        mean, std = blockwise_video_moments(frames)
        return np.asarray(self._predict(frames, mean, std, current), dtype=np.float64)

    def predict_clip_with_features(self, frames, current=None):
        from respiration.models import blockwise_video_moments

        mean, std = blockwise_video_moments(frames)
        output, features = self._predict(frames, mean, std, current, capture_features=True)
        return np.asarray(output, dtype=np.float64), features

    def predict_heart(self, frames, current=None, prior_bpm=None):
        raw = self.predict_clip(frames, current)
        normalized = (raw - raw.mean()) / raw.std(ddof=1)
        return heart_rate(normalized, prior_bpm=prior_bpm)

    def predict_hrv(self, frames, current, expected_hr_bpm=None):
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
        min_dur = min(float(HRV_SECONDS), len(frames) / float(FS))
        return calculate_hrv(
            wave,
            sample_rate=FS,
            min_duration_s=min_dur,
            max_rejected_fraction=HRV_MAX_REJECTED_FRACTION,
            expected_hr_bpm=expected_hr_bpm,
        )


class RhythmFormerHeartEstimator:
    """Collect one face, then run streaming heart and HRV inference off the camera thread."""

    max_gap_seconds = 5.0
    continuous_gap_seconds = .40
    frozen_seconds = 2.0
    min_source_fps = 10.0
    heart_interval = 2.5
    hrv_min_seconds = float(HRV_MIN_SECONDS)
    hrv_max_seconds = float(HRV_SECONDS)
    hrv_interval = float(HRV_UPDATE_INTERVAL)
    stream_stride = STREAM_STRIDE
    max_stream_stride = MAX_STREAM_STRIDE
    hrv_max_rejected_fraction = HRV_MAX_REJECTED_FRACTION

    def __init__(self, predictor_factory=None, on_clip_representations=None):
        self._lock = threading.Lock()
        self._predictor_lock = threading.Lock()
        self._predictor_factory = predictor_factory or HeartPredictor
        self._on_clip_representations = on_clip_representations
        self._predictor = None
        self._supports_streaming = None
        self._busy = False
        self._hrv_busy = False
        self._hrv_task_session = None
        self._generation = 0
        self._session_generation = 0
        self._hrv_continuity = 0
        self._hrv = None
        self._hrv_time = None
        self._hrv_duration_s = None
        self._rmssd_history = deque(maxlen=3)
        self._sdnn_history = deque(maxlen=3)
        self._hr_smoother = self._make_hr_smoother()
        self._last_observation_time = None
        self._hrv_breaks = {"face_missing": 0, "frame_gap": 0, "face_moved": 0}
        self._clear("waiting_face")

    @staticmethod
    def _make_hr_smoother():
        return HeartRateSmoother(
            window_size=5,
            max_jump_bpm=12.0,
            max_step_bpm=5.0,
            ema_alpha=0.45,
            confirm_count=3,
            min_confidence=0.14,
            low_conf_jump_bpm=6.0,
        )

    def _reset_stream_wave(self):
        self._stream_t0 = None
        self._stream_base_idx = 0
        self._stream_covered_end = 0
        self._wave_num = np.zeros(0, dtype=np.float64)
        self._wave_den = np.zeros(0, dtype=np.float64)
        self._hrv_last_eval_end = 0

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
        self._raw_heart = None
        self._heart_time = None
        self._heart_started = None
        self._heart_submitted = None
        self._hrv_started = None
        self._hrv_submitted = None
        self._hr_smoother.reset()
        self._reset_stream_wave()
        self._status = status
        self._hrv_status = "disabled" if status == "disabled" else "collecting"
        self._error = None

    def _new_session(self):
        self._session_generation += 1
        self._hrv = None
        self._hrv_time = None
        self._hrv_duration_s = None
        self._rmssd_history.clear()
        self._sdnn_history.clear()
        self._hr_smoother.reset()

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
        self._reset_stream_wave()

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

    def warmup(self):
        """Pre-load PyTorch/RhythmFormer weights off the measurement thread."""
        self._get_predictor()

    def _blend_clip_locked(self, start_idx, raw_wave):
        clip = np.asarray(raw_wave, dtype=np.float64)
        if clip.shape != (CLIP,) or not np.isfinite(clip).all():
            raise ValueError("RhythmFormer produced an unusable rPPG window")
        std = float(clip.std(ddof=1))
        if not np.isfinite(std) or std <= 1e-8:
            raise ValueError("RhythmFormer produced an unusable rPPG window")
        clip = (clip - float(clip.mean())) / std
        end_idx = start_idx + CLIP
        max_samples = int(round(self.hrv_max_seconds * FS))

        if len(self._wave_num) == 0 or start_idx > self._stream_covered_end:
            self._stream_base_idx = start_idx
            self._wave_num = _HANN_WEIGHTS * clip
            self._wave_den = _HANN_WEIGHTS.copy()
            self._stream_covered_end = end_idx
            self._hrv_last_eval_end = start_idx
            return

        if start_idx < self._stream_base_idx:
            offset = self._stream_base_idx - start_idx
            clip = clip[offset:]
            weights = _HANN_WEIGHTS[offset:]
            start_idx = self._stream_base_idx
        else:
            weights = _HANN_WEIGHTS

        rel_start = start_idx - self._stream_base_idx
        rel_end = end_idx - self._stream_base_idx
        if rel_end > len(self._wave_num):
            grow = rel_end - len(self._wave_num)
            self._wave_num = np.concatenate([self._wave_num, np.zeros(grow, dtype=np.float64)])
            self._wave_den = np.concatenate([self._wave_den, np.zeros(grow, dtype=np.float64)])

        self._wave_num[rel_start:rel_end] += weights * clip
        self._wave_den[rel_start:rel_end] += weights
        self._stream_covered_end = max(self._stream_covered_end, end_idx)

        if len(self._wave_num) > max_samples:
            drop = len(self._wave_num) - max_samples
            self._wave_num = self._wave_num[drop:].copy()
            self._wave_den = self._wave_den[drop:].copy()
            self._stream_base_idx += drop

    def _smooth_hrv_locked(self, result):
        if result.get("status") != "ok":
            return result
        smoothed = dict(result)
        sdnn = result.get("sdnn_ms")
        rmssd = result.get("rmssd_ms")
        if sdnn is not None and np.isfinite(sdnn):
            self._sdnn_history.append(float(sdnn))
            smoothed["raw_sdnn_ms"] = round(float(sdnn), 1)
            smoothed["sdnn_ms"] = round(float(np.median(self._sdnn_history)), 1)
        if rmssd is not None and np.isfinite(rmssd):
            self._rmssd_history.append(float(rmssd))
            smoothed["raw_rmssd_ms"] = round(float(rmssd), 1)
            smoothed["rmssd_ms"] = round(float(np.median(self._rmssd_history)), 1)
        return smoothed

    def _maybe_start_legacy_hrv_locked(self, timestamp):
        if self._hrv_started is None or self._hrv_busy or not self._times:
            return
        hrv_seconds = timestamp - self._hrv_started
        if hrv_seconds < self.hrv_min_seconds:
            return
        if self._hrv_submitted is not None and timestamp - self._hrv_submitted < self.hrv_interval:
            return
        target_seconds = min(self.hrv_max_seconds, hrv_seconds)
        raw_count = int(round(target_seconds * FS))
        steps = max(0, (raw_count - CLIP) // HRV_STRIDE)
        frame_count = CLIP + steps * HRV_STRIDE
        frames = self._resample(timestamp, frame_count)
        self._hrv_busy = True
        self._hrv_task_session = self._session_generation
        self._hrv_submitted = float(timestamp)
        self._hrv_status = "processing"
        threading.Thread(
            target=self._run_hrv,
            args=(frames, self._session_generation, self._hrv_continuity, float(timestamp)),
            daemon=True,
        ).start()

    def _run_heart(self, frames, start_idx, generation, session_generation, continuity, sample_time):
        def current():
            with self._lock:
                return (generation == self._generation and self._last_observation_time is not None
                        and time.perf_counter() - self._last_observation_time <= self.continuous_gap_seconds)

        while True:
            hrv_wave = None
            expected_hr = None
            try:
                predictor = self._get_predictor()
                supports_streaming = hasattr(predictor, "predict_clip")
                with self._lock:
                    self._supports_streaming = supports_streaming

                if supports_streaming:
                    clip_started = time.perf_counter()
                    if (self._on_clip_representations is not None
                            and hasattr(predictor, "predict_clip_with_features")):
                        raw_wave, clip_features = predictor.predict_clip_with_features(frames, current)
                    else:
                        raw_wave = predictor.predict_clip(frames, current)
                        clip_features = None
                    clip_elapsed = time.perf_counter() - clip_started
                    with self._lock:
                        if generation != self._generation:
                            self._busy = False
                            return
                        if self._observation_stale():
                            self._busy = False
                            self._cancel_stale_window()
                            return
                        self._blend_clip_locked(start_idx, raw_wave)
                        full_wave = self._wave_num / np.maximum(self._wave_den, 1e-8)
                        hr_samples = min(len(full_wave), int(round(HR_WAVE_SECONDS * FS)))
                        hr_wave = full_wave[-hr_samples:]
                        prior = self._hr_smoother.value if self._hr_smoother.is_confirmed else None
                        raw_bpm, confidence = estimate_heart_rate(hr_wave, prior_bpm=prior)
                        if not np.isfinite(raw_bpm):
                            raise ValueError("Non-finite heart rate")
                        smoothed = self._hr_smoother.update(raw_bpm, confidence=confidence)
                        self._raw_heart = round(float(raw_bpm), 1)
                        self._heart = round(float(smoothed), 1)
                        self._heart_time = sample_time
                        self._status = "measuring"

                        min_hrv_samples = int(round(self.hrv_min_seconds * FS))
                        covered_samples = len(full_wave)
                        eval_step = int(round(self.hrv_interval * FS))
                        needs_first = self._hrv is None or self._hrv.get("rmssd_ms") is None
                        due = needs_first or (self._stream_covered_end - self._hrv_last_eval_end >= eval_step)
                        if (covered_samples >= min_hrv_samples and due
                                and not self._hrv_busy and continuity == self._hrv_continuity):
                            hrv_wave = full_wave.copy()
                            expected_hr = self._heart
                            self._hrv_last_eval_end = self._stream_covered_end
                            self._hrv_busy = True
                            self._hrv_task_session = session_generation
                            if needs_first:
                                self._hrv_status = "processing"
                    if clip_features is not None and self._on_clip_representations is not None:
                        try:
                            self._on_clip_representations(
                                np.asarray(raw_wave, dtype=np.float32),
                                clip_features,
                                sample_time,
                                clip_elapsed,
                            )
                        except Exception:  # noqa: BLE001
                            pass
                else:
                    value = predictor.predict_heart(frames, current)
                    if not np.isfinite(value):
                        raise ValueError("Non-finite heart rate")
                    with self._lock:
                        self._busy = False
                        if generation != self._generation:
                            return
                        if self._observation_stale():
                            self._cancel_stale_window()
                            return
                        smoothed = self._hr_smoother.update(float(value))
                        self._raw_heart = round(float(value), 1)
                        self._heart = round(float(smoothed), 1)
                        self._heart_time = sample_time
                        self._status = "measuring"
                        if self._times:
                            self._maybe_start_legacy_hrv_locked(self._times[-1])
                    return
            except InterruptedError:
                with self._lock:
                    self._busy = False
                    if generation == self._generation and self._observation_stale():
                        self._cancel_stale_window()
                return
            except Exception as exc:  # noqa: BLE001
                with self._lock:
                    self._busy = False
                    if generation == self._generation:
                        if self._observation_stale():
                            self._cancel_stale_window()
                        else:
                            self._heart = None
                            self._raw_heart = None
                            self._hr_smoother.reset()
                            self._status = "error"
                            self._error = str(exc)
                return

            # Streaming HRV evaluation runs on the already-stitched waveform (~20-50 ms).
            if hrv_wave is not None:
                try:
                    from webapp.hrv import calculate_hrv

                    result = calculate_hrv(
                        hrv_wave,
                        sample_rate=FS,
                        min_duration_s=self.hrv_min_seconds,
                        max_rejected_fraction=self.hrv_max_rejected_fraction,
                        expected_hr_bpm=expected_hr,
                    )
                    with self._lock:
                        self._hrv_busy = False
                        self._hrv_task_session = None
                        if session_generation == self._session_generation:
                            if result["status"] == "ok":
                                self._hrv = self._smooth_hrv_locked(result)
                                self._hrv_time = sample_time
                                self._hrv_duration_s = round(float(result["duration_s"]), 1)
                            elif self._hrv is None:
                                self._hrv = result
                                self._hrv_time = sample_time
                            self._hrv_status = "collecting" if continuity != self._hrv_continuity else result["status"]
                except Exception as exc:  # noqa: BLE001
                    with self._lock:
                        self._hrv_busy = False
                        self._hrv_task_session = None
                        if session_generation == self._session_generation:
                            self._hrv_status = "collecting" if continuity != self._hrv_continuity else "error"
                            self._error = str(exc)

            # Drain any already-buffered next streaming clip before exiting the worker.
            with self._lock:
                if (generation != self._generation or not self._times
                        or self._observation_stale() or self._heart_started is None):
                    self._busy = False
                    return
                next_spec = self._next_stream_clip_locked(self._times[-1])
                if next_spec is None:
                    self._busy = False
                    return
                start_idx, _end_idx, sample_time = next_spec
                clip_start_time = self._stream_t0 + start_idx / FS
                frames = self._resample_from(clip_start_time, CLIP)
                self._heart_submitted = float(self._times[-1])
                continuity = self._hrv_continuity
                session_generation = self._session_generation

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
                if result["status"] == "ok":
                    self._hrv = self._smooth_hrv_locked(result)
                    self._hrv_time = sample_time
                    self._hrv_duration_s = round(float(result.get("duration_s", len(frames) / FS)), 1)
                elif self._hrv is None:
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

    def _resample_from(self, start_time, count):
        times = np.asarray(self._times)
        target = start_time + np.arange(count) / FS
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

    def _next_stream_clip_locked(self, timestamp):
        """Determine (start_idx, end_idx, sample_time) for the next streaming clip, or None."""
        if self._stream_t0 is None:
            self._stream_t0 = float(self._heart_started)
        latest_idx = int(np.floor((timestamp - self._stream_t0) * FS + 1e-6)) + 1
        if latest_idx < CLIP:
            return None

        if self._stream_covered_end == 0:
            start_idx, end_idx = 0, CLIP
        else:
            new_samples = latest_idx - self._stream_covered_end
            min_hrv_samples = int(round(self.hrv_min_seconds * FS))
            needs_first_hrv = (self._hrv is None or self._hrv.get("rmssd_ms") is None
                               or self._hrv_status == "collecting")
            hrv_milestone = (needs_first_hrv
                             and self._stream_covered_end < min_hrv_samples <= latest_idx)
            if new_samples < self.stream_stride and not hrv_milestone:
                return None
            if new_samples > self.max_stream_stride:
                candidate_end = self._stream_covered_end + self.max_stream_stride
                candidate_start = candidate_end - CLIP
                earliest_needed = self._stream_t0 + candidate_start / FS
                lag_samples = latest_idx - candidate_end
                if earliest_needed >= self._times[0] - 0.1 and lag_samples <= 30 * FS:
                    start_idx, end_idx = candidate_start, candidate_end
                else:
                    # Extreme CPU lag: jump to live frames so HR stays current.
                    end_idx = latest_idx
                    start_idx = end_idx - CLIP
            else:
                end_idx = latest_idx
                start_idx = end_idx - CLIP

        clip_end_time = self._stream_t0 + (end_idx - 1) / FS
        return start_idx, end_idx, min(float(timestamp), float(clip_end_time))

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
                overlap_w = max(0, min(x + w, right) - max(x, left))
                overlap_h = max(0, min(y + h, bottom) - max(y, top))
                coverage = (overlap_w * overlap_h) / max(1.0, float(w * h))
                if coverage < 0.80:
                    if self._hrv_started is not None:
                        self._hrv_breaks["face_moved"] += 1
                    if coverage < 0.50:
                        self._new_session()
                        self._clear("collecting")
                    else:
                        # Moderate shift: re-center crop while retaining displayed HR and completed HRV.
                        self._box = None
                        self._times.clear()
                        self._frames.clear()
                        self._previous_frame = None
                        self._last_change_time = None
                        self._invalidate_hrv()
                        self._invalidate_heart_window()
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
                if self._stream_t0 is None:
                    self._stream_t0 = float(timestamp)
            max_buffer_seconds = self.hrv_max_seconds + self.max_gap_seconds + 10.0
            while self._times and timestamp - self._times[0] > max_buffer_seconds:
                self._times.popleft()
                self._frames.popleft()
            duration = timestamp - self._heart_started
            if self._slow_source(self._fps_times) or self._slow_source(self._fps_long_times):
                if self._status != "low_fps":
                    self._generation += 1
                self._heart = None
                self._raw_heart = None
                self._heart_time = None
                self._heart_submitted = None
                self._heart_started = None
                self._hr_smoother.reset()
                self._invalidate_hrv()
                self._status = "low_fps"
                return
            if duration < CLIP / FS:
                self._status = "collecting"
                return

            if not self._busy:
                if self._supports_streaming is False:
                    if self._heart_submitted is None or timestamp - self._heart_submitted >= self.heart_interval:
                        frames = self._resample(timestamp, CLIP)
                        self._busy = True
                        self._heart_submitted = float(timestamp)
                        if self._heart is None:
                            self._status = "processing"
                        threading.Thread(
                            target=self._run_heart,
                            args=(frames, 0, self._generation, self._session_generation,
                                  self._hrv_continuity, float(timestamp)),
                            daemon=True,
                        ).start()
                else:
                    spec = self._next_stream_clip_locked(timestamp)
                    if spec is not None:
                        start_idx, _end_idx, sample_time = spec
                        clip_start_time = self._stream_t0 + start_idx / FS
                        frames = self._resample_from(clip_start_time, CLIP)
                        self._busy = True
                        self._heart_submitted = float(timestamp)
                        if self._heart is None:
                            self._status = "processing"
                        threading.Thread(
                            target=self._run_heart,
                            args=(frames, start_idx, self._generation, self._session_generation,
                                  self._hrv_continuity, sample_time),
                            daemon=True,
                        ).start()

            # Legacy batch HRV fallback for non-streaming mock predictors.
            if self._supports_streaming is False:
                self._maybe_start_legacy_hrv_locked(timestamp)

    def snapshot(self, now=None):
        with self._lock:
            if now is not None and self._times and now - self._times[-1] > self.max_gap_seconds:
                self._clear("waiting_face")
            elif now is not None and self._times and now - self._times[-1] > self.continuous_gap_seconds:
                self._invalidate_hrv("face_missing" if self._face_missing else "frame_gap")
                self._invalidate_heart_window()
            seconds = (min(CLIP / FS, self._times[-1] - self._heart_started)
                       if self._times and self._heart_started is not None else 0.0)
            hrv_seconds = (min(self.hrv_max_seconds, self._times[-1] - self._hrv_started)
                           if self._times and self._hrv_started is not None else 0.0)
            age = max(0., now - self._heart_time) if now is not None and self._heart_time is not None else None
            hrv_age = max(0., now - self._hrv_time) if now is not None and self._hrv_time is not None else None
            status = "face_missing" if self._face_missing else self._status
            hrv = self._hrv or {}
            hrv_busy = self._hrv_busy and self._hrv_task_session == self._session_generation
            hrv_status = self._hrv_status
            if (self._supports_streaming is not False and hrv.get("rmssd_ms") is None
                    and hrv_status == "collecting" and hrv_seconds >= self.hrv_min_seconds and self._busy):
                hrv_status = "processing"
                hrv_busy = True
            return {"heart_rate": self._heart, "raw_heart_rate": self._raw_heart,
                    "sdnn_ms": hrv.get("sdnn_ms"), "rmssd_ms": hrv.get("rmssd_ms"),
                    "status": status, "seconds": round(seconds, 1), "window_seconds": round(CLIP / FS, 1),
                    "age_seconds": round(age, 1) if age is not None else None, "busy": self._busy,
                    "hrv_status": hrv_status, "hrv_seconds": round(hrv_seconds, 1),
                    "hrv_window_seconds": round(self.hrv_min_seconds, 1),
                    "hrv_max_seconds": round(self.hrv_max_seconds, 1),
                    "hrv_duration_s": self._hrv_duration_s,
                    "hrv_busy": hrv_busy,
                    "hrv_age_seconds": round(hrv_age, 1) if hrv_age is not None else None,
                    "hrv_breaks": dict(self._hrv_breaks), "error": self._error}
