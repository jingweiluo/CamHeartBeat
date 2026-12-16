"""Time-domain pulse variability estimated from a continuous predicted rPPG signal.

No ECG, labels, dataset loaders or error evaluation are needed. Values are PRV
estimates (a surrogate for HRV), not ECG-derived, verified NN measurements.
"""

from fractions import Fraction

import numpy as np
from scipy.signal import butter, filtfilt, resample_poly


def _time_domain(intervals_ms, valid):
    """Do not connect successive differences across a rejected interval."""
    intervals_ms = np.asarray(intervals_ms, dtype=float)
    valid = np.asarray(valid, dtype=bool)
    successive = np.diff(intervals_ms)[valid[:-1] & valid[1:]]
    sdnn = float(np.std(intervals_ms[valid], ddof=1)) if valid.sum() >= 2 else None
    rmssd = float(np.sqrt(np.mean(successive**2))) if len(successive) else None
    return sdnn, rmssd, len(successive)


def _apply_hr_bandpass(waveform, sampling_rate, expected_hr_bpm):
    """Attenuate harmonics and out-of-band noise around the tracked heart rate."""
    if expected_hr_bpm is None or not np.isfinite(expected_hr_bpm):
        return waveform
    hr_hz = float(expected_hr_bpm) / 60.0
    if not (0.70 <= hr_hz <= 2.60):
        return waveform
    low_hz = max(0.55, 0.55 * hr_hz)
    high_hz = min(3.00, 1.55 * hr_hz)
    nyquist = 0.5 * float(sampling_rate)
    if high_hz <= low_hz + 0.35 or high_hz >= 0.90 * nyquist:
        return waveform
    b, a = butter(3, [low_hz, high_hz], btype="bandpass", fs=float(sampling_rate))
    padlen = 3 * max(len(a), len(b))
    if len(waveform) <= padlen:
        return waveform
    return filtfilt(b, a, waveform)


def _fallback_artifact_mask(intervals_ms, valid):
    """Robust MAD fallback when Kubios cannot evaluate a short or noisy sequence."""
    out = valid.copy()
    usable = intervals_ms[out]
    if len(usable) < 4:
        return out
    med = float(np.median(usable))
    mad = float(np.median(np.abs(usable - med)))
    limit = max(180.0, 0.30 * med, 3.5 * 1.4826 * mad)
    out &= np.abs(intervals_ms - med) <= limit
    return out


def calculate_hrv(rppg, sample_rate=30.0, *, min_duration_s=60.0,
                  max_rejected_fraction=0.20, min_intervals=None,
                  min_pairs=None, expected_hr_bpm=None,
                  return_details=False):
    """Return a JSON-serializable SDNN/RMSSD estimate, both in milliseconds.

    rppg: finite, one-dimensional, uniformly sampled, continuous waveform.
    sample_rate: actual waveform sampling frequency (Hz), at least 20 Hz.
    min_duration_s: demo buffering policy, not a physiological validity threshold.
    max_rejected_fraction: engineering quality gate, not a validated confidence score.
    min_intervals / min_pairs: optional minimum accepted interval/pair counts;
        defaults scale down safely for ultra-short-term windows (< 45 s) while
        keeping 20 / 10 for >= 45 s windows.
    expected_hr_bpm: optional tracked heart rate (BPM) used for zero-phase
        anti-harmonic bandpass conditioning before Elgendi peak detection.

    The signal is interpolated to 300 Hz for NeuroKit's Elgendi algorithm. This
    does not increase the native timing information. Kubios classifications
    flag suspect intervals; no missing peaks are synthesized. RMSSD uses only
    pairs of originally adjacent accepted intervals. Non-ok results have null
    metrics so a demo can show 'collecting' or 'unreliable' instead of a number.
    """
    x = np.asarray(rppg, dtype=float)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("rppg must be a finite one-dimensional continuous waveform.")
    if not np.isfinite(sample_rate) or sample_rate < 20:
        raise ValueError("sample_rate must be finite and >= 20 Hz.")
    if not np.isfinite(min_duration_s) or min_duration_s <= 0:
        raise ValueError("min_duration_s must be finite and positive.")
    if not np.isfinite(max_rejected_fraction) or not 0 <= max_rejected_fraction < 1:
        raise ValueError("max_rejected_fraction must be in [0, 1).")

    if min_intervals is None:
        min_intervals = 20 if min_duration_s >= 45.0 else max(8, int(round(min_duration_s * 0.45)))
    if min_pairs is None:
        min_pairs = 10 if min_duration_s >= 45.0 else max(5, int(min_intervals) // 2)

    duration = len(x) / float(sample_rate)
    result = {
        "status": "insufficient_data", "measurement": "rPPG-derived PRV / HRV estimate",
        "sdnn_ms": None, "rmssd_ms": None, "duration_s": duration,
        "sample_rate_hz": float(sample_rate), "minimum_duration_s": float(min_duration_s),
        "peak_count": 0, "interval_count": 0, "accepted_interval_count": 0,
        "successive_pair_count": 0, "rejected_fraction": None,
        "warnings": [],
    }
    if duration < min_duration_s or len(x) < 3:
        return result
    if np.std(x) <= np.finfo(float).eps * max(1.0, float(np.max(np.abs(x)))):
        result["status"] = "unusable_signal"
        result["warnings"].append("flat_waveform")
        return result

    try:
        import neurokit2 as nk
    except ImportError as error:
        raise RuntimeError("Install the HRV dependency: pip install neurokit2==0.2.12") from error

    ratio = (Fraction(300) / Fraction(str(float(sample_rate)))).limit_denominator(10000)
    processing_rate = float(sample_rate) * ratio.numerator / ratio.denominator
    waveform = resample_poly(x, ratio.numerator, ratio.denominator)
    try:
        cleaned = nk.ppg_clean(waveform, sampling_rate=processing_rate, method="elgendi")
        cleaned = _apply_hr_bandpass(cleaned, processing_rate, expected_hr_bpm)
        info = nk.ppg_findpeaks(cleaned, sampling_rate=processing_rate, method="elgendi")
        peaks = np.asarray(info["PPG_Peaks"], dtype=int)
    except (ValueError, IndexError) as error:
        result["status"] = "unusable_signal"
        result["warnings"].append("peak_detection_failed: " + str(error))
        return result

    # Protect both ends from filtering transients.
    times = peaks / processing_rate
    peaks = peaks[(times >= 1.0) & (times < duration - 1.0)]
    result["peak_count"] = len(peaks)
    result["detector"] = "NeuroKit2 Elgendi"
    result["neurokit2_version"] = nk.__version__
    if len(peaks) < 4:
        result["status"] = "unusable_signal"
        result["warnings"].append("too_few_detected_beats")
        return result

    intervals = np.diff(peaks) / processing_rate * 1000.0
    valid = (intervals >= 300.0) & (intervals <= 2000.0)
    try:
        artifacts, _ = nk.signal_fixpeaks(peaks, sampling_rate=processing_rate,
                                          method="Kubios", iterative=False)
    except (ValueError, IndexError, ArithmeticError):
        valid = _fallback_artifact_mask(intervals, valid)
        result["warnings"].append("kubios_fallback_mad_filter")
    else:
        # NeuroKit's artifact index i denotes the interval ending at peak i.
        # Also exclude the interval following that peak, conservatively retaining gaps.
        for kind in ("ectopic", "missed", "extra", "longshort"):
            for index in artifacts[kind]:
                for interval_index in (int(index) - 1, int(index)):
                    if 0 <= interval_index < len(valid):
                        valid[interval_index] = False

    rejected = float(1.0 - np.mean(valid))
    sdnn, rmssd, pairs = _time_domain(intervals, valid)
    result.update(interval_count=len(intervals), accepted_interval_count=int(valid.sum()),
                  successive_pair_count=pairs, rejected_fraction=rejected)
    if return_details:
        result.update(peak_times_s=(peaks / processing_rate).tolist(),
                      intervals_ms=intervals.tolist(), accepted_interval_mask=valid.tolist())
    if valid.sum() < min_intervals or pairs < min_pairs or rejected > max_rejected_fraction:
        result["status"] = "low_quality"
        result["warnings"].append("too_many_rejected_or_too_few_usable_intervals")
        return result
    result.update(status="ok", sdnn_ms=sdnn, rmssd_ms=rmssd)
    if duration < 300:
        result["warnings"].append("short_window_estimate_use_consistent_duration")
    return result
