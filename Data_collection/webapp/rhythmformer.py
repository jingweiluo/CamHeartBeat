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

from .hrv import calculate_hrv
from .smoothing import HeartRateSmoother

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

FS = 30
CLIP = 160
STREAM_STRIDE = 80
MAX_STREAM_STRIDE = 148
HR_WAVE_SECONDS = 8.0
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

    def _predict(self, frames, mean, std, current=None, capture_features=False):
        if not np.isfinite(std) or std <= 1e-8:
            raise ValueError("Selected face region has no pixel variation")
        block = (frames.astype(np.float32) - mean) / std
        tensor = self.torch.from_numpy(block).permute(0, 3, 1, 2)[None].to(self.device)
        with self.lock, self.torch.inference_mode():
            if current is not None and not current():
                raise InterruptedError("The sampled window is no longer current")
            # The visual respiration head uses the input of the final rPPG projection.
            features = []
            if capture_features:
                def capture(_module, inputs):
                    features.append(inputs[0][0].detach().cpu().numpy().T.copy())

                hook = self.model.ConvBlockLast.register_forward_pre_hook(capture)
            try:
                output = self.model(tensor)[0].cpu().numpy()
            finally:
                if capture_features:
                    hook.remove()
        if output.shape != (CLIP,) or not np.isfinite(output).all() or output.std() <= 1e-8:
            raise ValueError("RhythmFormer produced an unusable rPPG window")
        if capture_features:
            if features[0].shape != (CLIP, 64) or not np.isfinite(features[0]).all():
                raise ValueError("Invalid RhythmFormer visual features")
            return output, features[0]
        return output

    def predict_clip(self, frames, current=None):
        from respiration.models import blockwise_video_moments

        mean, std = blockwise_video_moments(frames)
        return np.asarray(self._predict(frames, mean, std, current), dtype=np.float64)

    def predict_clip_with_features(self, frames, current=None):
        from respiration.models import blockwise_video_moments

        mean, std = blockwise_video_moments(frames)
        return self._predict(frames, mean, std, current, capture_features=True)

    def predict_heart(self, frames, current=None, prior_bpm=None):
        raw = self.predict_clip(frames, current)
        normalized = (raw - raw.mean()) / raw.std(ddof=1)
        return heart_rate(normalized, prior_bpm=prior_bpm)

    def predict_hrv(self, frames, current, expected_hr_bpm=None):
        from respiration.models import blockwise_video_moments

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
        min_dur = max(HRV_MIN_SECONDS, min(HRV_SECONDS, len(frames) / FS))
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
    max_heart_age = 10.0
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
            window_size=3,
            max_jump_bpm=12.0,
            max_step_bpm=5.0,
            ema_alpha=0.75,
            confirm_count=2,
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

        if start_idx > self._stream_covered_end:
            # Skipping queued frames breaks the waveform, even if the face never disappeared.
            self._hrv_started = self._stream_t0 + start_idx / FS
            self._hrv_status = "collecting"
            if self._stream_covered_end:
                self._hrv_breaks["frame_gap"] += 1
            self._rmssd_history.clear()
            self._sdnn_history.clear()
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
                return generation == self._generation and not self._observation_stale()

        while True:
            try:
                predictor = self._get_predictor()
                shared = self._on_clip_representations is not None and hasattr(predictor, "predict_clip_with_features")
                streaming = shared or hasattr(predictor, "predict_clip")
                with self._lock:
                    self._supports_streaming = streaming
                features = None
                if shared:
                    started = time.perf_counter()
                    raw_wave, features = predictor.predict_clip_with_features(frames, current)
                    frontend_seconds = time.perf_counter() - started
                elif streaming:
                    raw_wave = predictor.predict_clip(frames, current)
                else:
                    raw_bpm = predictor.predict_heart(frames, current)
                    confidence = None

                with self._lock:
                    if generation != self._generation:
                        self._busy = False
                        return
                    if self._observation_stale():
                        self._busy = False
                        self._cancel_stale_window()
                        return
                    if self._heart_time is not None and sample_time - self._heart_time > self.max_heart_age:
                        self._hr_smoother.reset()
                    if streaming:
                        self._blend_clip_locked(start_idx, raw_wave)
                        wave = self._wave_num / self._wave_den
                        hr_wave = wave[-int(HR_WAVE_SECONDS * FS):]
                        prior = self._hr_smoother.value if self._hr_smoother.is_confirmed else None
                        raw_bpm, confidence = estimate_heart_rate(hr_wave, prior_bpm=prior)

                    if not np.isfinite(raw_bpm):
                        raise ValueError("Non-finite heart rate")
                    smoothed = self._hr_smoother.update(raw_bpm, confidence=confidence)
                    self._raw_heart = round(float(raw_bpm), 1)
                    self._heart = round(float(smoothed), 1)
                    self._heart_time = sample_time
                    self._status = "measuring"
                    if self._hrv_status != "error":
                        self._error = None

                    if not streaming:
                        self._busy = False
                        if self._times:
                            self._maybe_start_legacy_hrv_locked(self._times[-1])
                        return

                    needs_first = self._hrv is None or self._hrv.get("rmssd_ms") is None
                    new_samples = self._stream_covered_end - self._hrv_last_eval_end
                    due = needs_first or new_samples >= round(self.hrv_interval * FS)
                    run_hrv = (len(wave) >= round(self.hrv_min_seconds * FS) and due
                               and not self._hrv_busy and continuity == self._hrv_continuity)
                    if run_hrv:
                        expected_hr = self._heart
                        self._hrv_last_eval_end = self._stream_covered_end
                        self._hrv_busy = True
                        self._hrv_task_session = session_generation
                        if needs_first:
                            self._hrv_status = "processing"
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
                            # A failed clip must not pin the next prediction to the same start time.
                            if self._supports_streaming:
                                self._invalidate_hrv()
                                self._invalidate_heart_window()
                            self._heart = None
                            self._raw_heart = None
                            self._heart_time = None
                            self._hr_smoother.reset()
                            self._status = "error"
                            self._error = str(exc)
                return

            if features is not None:
                self._on_clip_representations(raw_wave, features, sample_time, frontend_seconds)
            # The completed waveform is independent of later frames and needs no extra model passes.
            if run_hrv:
                self._run_hrv(wave, session_generation, continuity, sample_time, expected_hr)

            # Drain any already-buffered next streaming clip before exiting the worker.
            with self._lock:
                if (generation != self._generation or not self._times
                        or self._observation_stale() or self._heart_started is None):
                    self._busy = False
                    return
                next_clip = self._next_heart_clip_locked(self._times[-1])
                if next_clip is None:
                    self._busy = False
                    return
                frames, start_idx, sample_time = next_clip
                continuity = self._hrv_continuity
                session_generation = self._session_generation

    def _run_hrv(self, samples, generation, continuity, sample_time, expected_hr_bpm=None):
        def current():
            with self._lock:
                return generation == self._session_generation

        try:
            if samples.ndim == 1:
                result = calculate_hrv(
                    samples, sample_rate=FS, min_duration_s=self.hrv_min_seconds,
                    max_rejected_fraction=self.hrv_max_rejected_fraction,
                    expected_hr_bpm=expected_hr_bpm,
                )
            else:
                result = self._get_predictor().predict_hrv(samples, current)
            with self._lock:
                self._hrv_busy = False
                self._hrv_task_session = None
                if generation != self._session_generation:
                    return
                if result["status"] == "ok":
                    self._hrv = self._smooth_hrv_locked(result)
                    self._hrv_time = sample_time
                    self._hrv_duration_s = round(float(result.get("duration_s", len(samples) / FS)), 1)
                    if self._status != "error":
                        self._error = None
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
        return self._resample_from(timestamp - (count - 1) / FS, count)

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

    def _next_heart_clip_locked(self, timestamp):
        """Keep streaming clips on one time grid, even if the model falls behind."""
        if self._supports_streaming is False:
            if self._heart_submitted is not None and timestamp - self._heart_submitted < self.heart_interval:
                return None
            self._heart_submitted = float(timestamp)
            return self._resample(timestamp, CLIP), 0, float(timestamp)
        latest_idx = int(np.floor((timestamp - self._stream_t0) * FS + 1e-6)) + 1
        if latest_idx < CLIP:
            return None

        end_idx = CLIP if latest_idx - CLIP <= round(self.continuous_gap_seconds * FS) else latest_idx
        if self._stream_covered_end:
            new_samples = latest_idx - self._stream_covered_end
            min_hrv_samples = self._stream_base_idx + round(self.hrv_min_seconds * FS)
            needs_first_hrv = (self._hrv is None or self._hrv.get("rmssd_ms") is None
                               or self._hrv_status == "collecting")
            hrv_milestone = (needs_first_hrv
                             and self._stream_covered_end < min_hrv_samples <= latest_idx)
            if new_samples < self.stream_stride and not hrv_milestone:
                return None
            # Keep a small overlap if the last forward ran slightly over budget.
            # Never accumulate a backlog of old clips to catch up with live video.
            if self.max_stream_stride < new_samples <= CLIP:
                end_idx = self._stream_covered_end + self.max_stream_stride

        start_idx = end_idx - CLIP
        start_time = self._stream_t0 + start_idx / FS
        end_time = self._stream_t0 + (end_idx - 1) / FS
        self._heart_submitted = float(timestamp)
        return self._resample_from(start_time, CLIP), start_idx, min(float(timestamp), end_time)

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
                # A confirmed change also matters when the new crop fits inside the old one.
                if coverage < 0.80 or (hasattr(face, "bounds") and face.bounds != self._box):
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
                self._box = face.bounds if hasattr(face, "bounds") else (
                    max(0, int(np.floor(x + w / 2 - w * .75))),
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
            # Streaming HRV keeps waveforms, not a minute of RGB frames.
            max_buffer_seconds = (CLIP / FS + 1.0 if self._supports_streaming
                                  else self.hrv_max_seconds + self.max_gap_seconds)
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
                clip = self._next_heart_clip_locked(timestamp)
                if clip is not None:
                    frames, start_idx, sample_time = clip
                    self._busy = True
                    if self._heart is None:
                        self._status = "processing"
                    threading.Thread(
                        target=self._run_heart,
                        args=(frames, start_idx, self._generation, self._session_generation,
                              self._hrv_continuity, sample_time),
                        daemon=True,
                    ).start()

            # Preserve the batch interface for predictors without predict_clip.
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
            if (self._supports_streaming is not False and self._status != "error"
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
