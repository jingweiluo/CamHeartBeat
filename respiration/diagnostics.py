"""Reference audit and exploratory AM/FM/BW controls, not a RRest reproduction.

No reference is changed by this module. Fusion quality and component selection
depend only on the input pulse waveform, never RESP. Uniform cache timestamps
cannot independently confirm synchronization with the recording hardware.
"""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.signal import butter, detrend, find_peaks, hilbert, periodogram, sosfiltfilt

from .data import load_index
from .signals import estimate_rr, metrics


def _spectrum(x, fs):
    return periodogram(detrend(x), fs, window='hann', nfft=max(4096, 4*len(x)))


def _filter(x, fs, low=.1, high=.6):
    return sosfiltfilt(butter(3, [low, high], fs=fs, btype='bandpass', output='sos'), x)


def reference_diagnostics(wave, fs, low_bpm=6, high_bpm=36):
    """Expose global versus in-band spectra and automated count sensitivity."""
    x = np.asarray(wave, dtype=float).reshape(-1)
    reference = estimate_rr(x, fs, low_bpm, high_bpm)
    result = dict(reference=reference, global_peak_bpm=float('nan'),
                  inband_peak_bpm=float('nan'), filtered_peak_bpm=float('nan'),
                  peak_count_sensitivity=[], reason='accepted' if np.isfinite(reference) else 'invalid_reference')
    if len(x) < 20 or not np.isfinite(x).all() or np.std(x) < 1e-10:
        result['reason'] = 'nonfinite_flat_or_short_reference'
        return result
    if np.std(detrend(x)) < 1e-10:
        result['reason'] = 'flat_after_detrend'
        return result
    freq, power = _spectrum(x, fs)
    keep = (freq*60 >= low_bpm) & (freq*60 <= high_bpm)
    result['global_peak_bpm'] = float(freq[1:][np.argmax(power[1:])]*60)
    result['inband_peak_bpm'] = float(freq[keep][np.argmax(power[keep])]*60)
    if not low_bpm <= result['global_peak_bpm'] <= high_bpm:
        result['reason'] = 'global_peak_outside_band'
    elif not np.isfinite(reference):
        result['reason'] = 'insufficient_cycles_or_invalid_reference'
    filtered = _filter(detrend(x), fs, low_bpm/60, high_bpm/60)
    f, p = _spectrum(filtered, fs)
    band = (f*60 >= low_bpm) & (f*60 <= high_bpm)
    result['filtered_peak_bpm'] = float(f[band][np.argmax(p[band])]*60)
    for prominence in (.1, .3, .5):
        peaks, _ = find_peaks(filtered, prominence=prominence*np.std(filtered),
                              distance=max(1, int(fs*60/high_bpm)))
        result['peak_count_sensitivity'].append(dict(prominence_std=prominence,
            automatic_peak_count=int(len(peaks)), count_rate_bpm=float(len(peaks)*60*fs/len(x))))
    return result


def _component(wave, fs, source_scale):
    """Fixed signal-only quality: respiratory power fraction and narrow peak mass."""
    x = detrend(wave)
    invalid = dict(prediction=float('nan'), quality_score=0., usable=False)
    if not np.isfinite(x).all() or np.std(x) < max(1e-8, source_scale*1e-4):
        return invalid
    freq, power = _spectrum(x, fs)
    keep = (freq >= .1) & (freq <= .6)
    total = power[freq > .03].sum()
    if total <= 0:
        return invalid
    peak = freq[keep][np.argmax(power[keep])]
    band_fraction = power[keep].sum()/total
    concentration = power[keep & (abs(freq-peak) <= .05)].sum()/max(power[keep].sum(), 1e-30)
    score = float(band_fraction*concentration)
    return dict(prediction=float(peak*60) if score >= .2 else float('nan'),
                quality_score=score, usable=bool(score >= .2))


def modulation_fusion(wave, fs):
    """Exploratory AM envelope, FM instantaneous frequency, BW baseline fusion.

    A cardiac bandpass feeds Hilbert AM/FM; BW uses the input's low frequencies.
    Bandfiltered official BVP may already have lost BW: absence cannot be fixed
    here. Two seconds of edge support are trimmed before component spectra.
    The strongest quality-supported rate cluster (within 3 bpm) is averaged.
    """
    x = np.asarray(wave, dtype=float)
    result = dict(prediction=float('nan'), quality=False, components={},
                  failure='nonfinite_flat_or_short_input')
    if (x.ndim != 1 or not np.isfinite(fs) or fs <= 6.2 or len(x) < 30*fs
            or not np.isfinite(x).all() or np.std(x) < 1e-10):
        return result
    x = (x-x.mean())/x.std()
    cardiac = _filter(x, fs, .7, min(3., fs*.45))
    analytic = hilbert(cardiac)
    envelope = abs(analytic)
    frequency = np.gradient(np.unwrap(np.angle(analytic)))*fs/(2*np.pi)
    baseline = sosfiltfilt(butter(3, .6, fs=fs, output='sos'), x)
    trim = int(2*fs)
    signals = dict(AM=(envelope, np.std(cardiac)), FM=(frequency, 1.), BW=(baseline, 1.))
    result['components'] = {name: _component(values[trim:-trim], fs, scale)
                             for name, (values, scale) in signals.items()}
    usable = [c for c in result['components'].values() if c['usable']]
    if not usable:
        result['failure'] = 'no_usable_modulation'
        return result
    clusters = [[other for other in usable if abs(other['prediction']-c['prediction']) <= 3]
                for c in usable]
    cluster = max(clusters, key=lambda group: sum(c['quality_score'] for c in group))
    result.update(prediction=float(np.average([c['prediction'] for c in cluster],
        weights=[c['quality_score'] for c in cluster])), quality=True, failure='')
    return result


def _clean(value):
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


def _write_csv(path, rows, fields):
    with Path(path).open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def _plot_reference(path, row, raw, fs):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    t = np.arange(len(raw))/fs
    filtered = _filter(detrend(raw), fs) if np.isfinite(raw).all() and len(raw) >= 30 else np.full(len(raw), np.nan)
    fig, axes = plt.subplots(3, 1, figsize=(10, 6), constrained_layout=True)
    axes[0].plot(t, raw, linewidth=.7)
    axes[0].set_ylabel('Raw RESP')
    axes[1].plot(t, filtered, linewidth=.7)
    axes[1].set_ylabel('RESP 6-36 bpm')
    axes[1].set_xlabel('Window time (s)')
    if np.isfinite(raw).all() and len(raw) >= 20:
        f, p = _spectrum(raw, fs)
        axes[2].plot(f*60, p, linewidth=.8)
    axes[2].axvspan(6, 36, alpha=.1)
    axes[2].set_xlim(0, 90)
    axes[2].set_xlabel('Frequency (breaths/min)')
    axes[2].set_ylabel('Raw PSD')
    fig.suptitle(f"{row['reference_id']} | {row['reason']}\nManual annotation PENDING; synchronization unverified")
    fig.savefig(path, dpi=100)
    plt.close(fig)


def audit_index(index, output, window_s=32, stride_s=5, max_plots_per_record=4):
    """Audit every raw window; comparison denominator is original valid RESP.

    Enumeration deliberately mirrors WindowDataset without requiring usable
    pulse inputs or at least one accepted reference. Missing estimates remain
    in the shared valid-reference denominator.
    """
    if window_s <= 0 or stride_s <= 0 or max_plots_per_record < 0:
        raise ValueError('Window/stride must be positive and plot count nonnegative')
    output = Path(output)
    (output/'plots').mkdir(parents=True, exist_ok=True)
    rows, annotations, records_summary = [], [], []
    route_rows = dict(contact=[], rppg=[])
    for record in load_index(index):
        cache, fs = Path(record['cache_dir']), float(record['fs'])
        length, stride = round(window_s*fs), max(1, round(stride_s*fs))
        if not np.isclose(length, window_s*fs) or length < 20:
            raise ValueError('Window must contain an integer number of at least 20 samples')
        raw = np.load(cache/'resp.npy', mmap_mode='r', allow_pickle=False)
        times = np.load(cache/'times.npy', mmap_mode='r', allow_pickle=False)
        if raw.ndim != 1 or times.ndim != 1 or len(raw) != record['n_frames'] or len(times) != len(raw):
            raise ValueError('RESP/time cache length mismatch')
        if not np.isfinite(times).all() or not np.allclose(np.diff(times), 1/fs, atol=1e-6, rtol=1e-4):
            raise ValueError('Cache requires uniform timestamps consistent with fs')
        inputs, input_failures = {}, {}
        for route, filename in [('contact', 'bvp.npy'), ('rppg', 'rppg.npy')]:
            path = cache/filename
            if not path.exists():
                input_failures[route] = 'missing_'+filename
                continue
            signal = np.load(path, mmap_mode='r', allow_pickle=False)
            if signal.ndim != 1 or len(signal) != len(raw):
                input_failures[route] = 'input_shape_or_length_mismatch'
            else:
                inputs[route] = signal
        session_rows = []
        for start in range(0, len(raw)-length+1, stride):
            stop = start+length
            row = {key: record[key] for key in ('id', 'dataset', 'subject', 'session', 'split')}
            row.update(reference_id=f"{record['id']}:{start}:{stop}", start=start, stop=stop,
                time_s=float(times[start]), fs=fs, sync_unverified=True, annotation_status='pending')
            detail = reference_diagnostics(raw[start:stop], fs)
            row.update({key: value for key, value in detail.items() if key != 'peak_count_sensitivity'})
            row['reference_valid'] = bool(np.isfinite(detail['reference']))
            for sensitivity in detail['peak_count_sensitivity']:
                suffix = str(sensitivity['prominence_std'])
                row['automatic_count_'+suffix] = sensitivity['automatic_peak_count']
                row['count_rate_bpm_'+suffix] = sensitivity['count_rate_bpm']
            for route in route_rows:
                result = modulation_fusion(inputs[route][start:stop], fs) if route in inputs else dict(
                    prediction=float('nan'), quality=False, failure=input_failures[route], components={})
                row.update({route+'_'+key: result[key] for key in ('prediction', 'quality', 'failure')})
                for mode, component in result['components'].items():
                    row[route+'_'+mode+'_bpm'] = component['prediction']
                    row[route+'_'+mode+'_quality'] = component['quality_score']
                if row['reference_valid']:
                    route_rows[route].append(dict(row, prediction=result['prediction'], quality=result['quality']))
            rows.append(row)
            session_rows.append(row)
            annotations.append(dict(reference_id=row['reference_id'], annotation_status='pending',
                manual_breath_count='', reviewer='', notes='', plot=''))
        # Alternate accepted/rejected candidates so both appear under a small cap.
        groups = [[r for r in session_rows if r['reference_valid'] == value] for value in (False, True)]
        candidates = []
        for i in range(max(map(len, groups), default=0)):
            for group in groups:
                if i < len(group):
                    candidates.append(group[i])
        plot_map = {}
        for row in candidates[:max_plots_per_record]:
            slug = hashlib.sha256(row['reference_id'].encode()).hexdigest()[:16]+'.png'
            _plot_reference(output/'plots'/slug, row, raw[row['start']:row['stop']], fs)
            plot_map[row['reference_id']] = 'plots/'+slug
        for annotation in annotations:
            if annotation['reference_id'] in plot_map:
                annotation['plot'] = plot_map[annotation['reference_id']]
        records_summary.append(dict(id=record['id'], split=record['split'], n_samples=len(raw),
            whole_record_reference=reference_diagnostics(raw, fs),
            n_timestamps=len(times), fs=fs, start_s=float(times[0]), end_s=float(times[-1]),
            max_timestamp_step_error_s=float(np.max(abs(np.diff(times)-1/fs))),
            n_windows=len(session_rows), n_reference_valid=sum(r['reference_valid'] for r in session_rows),
            rejection_counts=dict(Counter(r['reason'] for r in session_rows if not r['reference_valid'])),
            short_record=len(raw) < length, input_failures=input_failures,
            uncertainty_flags=record.get('uncertainty_flags', []), provenance=record.get('provenance', {}),
            sync_unverified=True))
    summary = dict(diagnostic_only=True, complete_rrest_reproduction=False, sync_unverified=True,
        index_sha256=hashlib.sha256(Path(index).read_bytes()).hexdigest(),
        window_s=window_s, stride_s=stride_s, reference_band_bpm=[6, 36],
        n_windows=len(rows), n_reference_valid=sum(r['reference_valid'] for r in rows),
        rejection_counts=dict(Counter(r['reason'] for r in rows if not r['reference_valid'])),
        routes={route: metrics(values) for route, values in route_rows.items()},
        by_split={split: {route: metrics([r for r in values if r['split'] == split])
            for route, values in route_rows.items()} for split in ('train', 'val', 'test')},
        records=records_summary, manual_annotation_status='pending',
        limitations=['Automated spectral and peak counts do not establish reference validity.',
            'Both routes share original valid-reference IDs; missing predictions stay in coverage denominator.',
            'Bandfiltered official BVP may have lost baseline wander (BW).',
            'Cache length/timestamp consistency is not independent synchronization evidence.',
            'All split outputs are exposed diagnostic development results, not model-selection evidence.'])
    fields = list(dict.fromkeys(key for row in rows for key in row))
    _write_csv(output/'windows.csv', rows, fields or ['reference_id'])
    _write_csv(output/'manual_annotations.csv', annotations,
        ['reference_id', 'annotation_status', 'manual_breath_count', 'reviewer', 'notes', 'plot'])
    (output/'audit_summary.json').write_text(json.dumps(_clean(summary), indent=2, allow_nan=False), encoding='utf-8')
    return summary
