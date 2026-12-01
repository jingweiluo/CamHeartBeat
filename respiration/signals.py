"""Offline respiratory signal utilities; estimates are research measurements."""
from collections import defaultdict

import numpy as np
from scipy.signal import butter, detrend, periodogram, sosfiltfilt


def standardize(wave):
    values = np.asarray(wave, dtype=np.float64)
    if not values.size or not np.isfinite(values).all():
        raise ValueError('Signal must be nonempty and finite')
    std = values.std()
    return (values - values.mean()) / std if std > 1e-12 else np.zeros_like(values)


def resample_signal(values, times, target_times, max_gap_s=None):
    """Interpolation with anti-alias filtering when reducing the sample rate.

    Default gap limit is three times the median source interval. Explicit limits
    are useful when timestamps have a known acquisition tolerance.
    """
    values, times, target = (np.asarray(x, dtype=np.float64) for x in (values, times, target_times))
    if values.ndim != 1 or times.ndim != 1 or target.ndim != 1 or len(values) != len(times) or len(times) < 2:
        raise ValueError('Expected matching one-dimensional values/times with at least two samples')
    if not all(np.isfinite(x).all() for x in (values, times, target)):
        raise ValueError('Nonfinite samples or timestamps')
    steps = np.diff(times)
    if np.any(steps <= 0):
        raise ValueError('Source timestamps must strictly increase')
    if target.size and (target.min() < times[0] - 1e-9 or target.max() > times[-1] + 1e-9):
        raise ValueError('Signal extrapolation is forbidden')
    limit = float(max_gap_s) if max_gap_s is not None else 3 * np.median(steps)
    if limit <= 0 or not np.isfinite(limit):
        raise ValueError('Invalid maximum gap')
    # A target exactly at an observed sample does not bridge the adjacent gap.
    right = np.searchsorted(times, target, side='left')
    right = np.clip(right, 1, len(times)-1)
    interior = (target > times[right-1]+1e-9) & (target < times[right]-1e-9)
    if np.any((steps[right-1] > limit + 1e-9) & interior):
        raise ValueError('Interpolation across a long timestamp gap is forbidden')
    if len(target) > 1 and np.all(np.diff(target) > 0):
        target_fs = 1 / np.median(np.diff(target))
        source_fs = (len(times)-1)/(times[-1]-times[0])
        if target_fs < source_fs * .99:
            if np.any(steps > limit + 1e-9):
                raise ValueError('Anti-alias filtering across a long timestamp gap is forbidden')
            # Regularize timestamp jitter before applying a time-domain filter.
            # Preserve both endpoints, without extending source support.
            uniform = np.linspace(times[0], times[-1], len(times))
            values = np.interp(uniform, times, values)
            times = uniform
            sos = butter(8, .45*target_fs, fs=source_fs, output='sos')
            try:
                values = sosfiltfilt(sos, values)
            except ValueError as error:
                raise ValueError('Too few samples for anti-alias filtering') from error
    return np.interp(target, times, values)


def estimate_rr(wave, fs, low_bpm=6, high_bpm=36):
    """Estimate dominant breathing frequency; return NaN for unusable windows.

    Requires at least three cycles at the lower band edge. A spectral estimate
    cannot establish label validity or physiological/clinical reliability.
    """
    x = np.asarray(wave, dtype=np.float64).reshape(-1)
    if (not np.isfinite(fs) or fs <= 0 or not 0 < low_bpm < high_bpm < fs*30
            or len(x) < max(16, 3*60*fs/low_bpm) or not np.isfinite(x).all()
            or np.std(x) < 1e-10):
        return float('nan')
    x = detrend(x)
    if np.std(x) < 1e-10:
        return float('nan')
    freq, power = periodogram(x, fs, window='hann', nfft=max(4096, 4*len(x)))
    strongest = freq[1:][np.argmax(power[1:])]*60
    if strongest < low_bpm or strongest > high_bpm:
        return float('nan')
    filtered = sosfiltfilt(butter(3, [low_bpm/60, high_bpm/60], btype='bandpass', fs=fs, output='sos'), x)
    freq, power = periodogram(filtered, fs, window='hann', nfft=max(4096, 4*len(x)))
    keep = (freq*60 >= low_bpm) & (freq*60 <= high_bpm)
    return float(freq[keep][np.argmax(power[keep])]*60)


def metrics(rows):
    """Window metrics and equal-subject MAE, grouping dataset+subject.

    Coverage counts finite reference/prediction pairs with quality not False.
    Invalid estimates remain in n_total, so rejection cannot hide poor coverage.
    """
    rows = list(rows)
    valid = [r for r in rows if np.isfinite(r['reference']) and np.isfinite(r['prediction'])
             and r.get('quality', True) is not False]
    errors = np.asarray([r['prediction']-r['reference'] for r in valid], dtype=float)
    subjects = defaultdict(list)
    for r, error in zip(valid, errors):
        subjects[(r.get('dataset', ''), str(r['subject']))].append(abs(error))
    reference = np.asarray([r['reference'] for r in valid])
    prediction = np.asarray([r['prediction'] for r in valid])
    correlation = float(np.corrcoef(reference, prediction)[0,1]) if len(valid)>1 and reference.std()>0 and prediction.std()>0 else float('nan')
    return dict(window_mae=float(np.mean(abs(errors))) if len(errors) else float('nan'),
                subject_macro_mae=float(np.mean([np.mean(e) for e in subjects.values()])) if subjects else float('nan'),
                rmse=float(np.sqrt(np.mean(errors**2))) if len(errors) else float('nan'),
                bias=float(errors.mean()) if len(errors) else float('nan'), pearson=correlation,
                coverage=len(valid)/len(rows) if rows else 0., n_total=len(rows), n_valid=len(valid),
                n_subjects=len(subjects), n_rejected=len(rows)-len(valid))
