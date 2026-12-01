"""Standalone BIDMC contact PPG pretraining data, not camera rPPG evidence.

Source: https://physionet.org/content/bidmc/1.0.0/ (ODC attribution license).
CSV breath locations are MATLAB signal sample numbers (one based). Labels are
60 / mean(within-window interbreath interval), averaged over two annotators;
monitor numerics are never used as a fallback reference.
"""
import csv
import hashlib
import re
import time
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from scipy.signal import resample_poly


SOURCE = 'https://physionet.org/files/bidmc/1.0.0/'


class ManualAnnotationError(ValueError):
    """A record has unusable independent annotations; log and exclude it."""


def patient_id(text):
    match = re.search(r'^MIMIC II matched wdb ID:\s*(s\d+)\s*$', text, re.M)
    if not match:
        raise ValueError('Missing unambiguous MIMIC patient ID in Fix.txt')
    return match.group(1)


def subject_splits(records, seed=42):
    """Stable 70/15/15 split of actual MIMIC patient IDs, before windowing."""
    subjects = sorted({r['subject'] for r in records})
    if len(subjects) < 7:
        raise ValueError('At least seven distinct patients required')
    rng = np.random.default_rng(seed)
    rng.shuffle(subjects)
    n_train, n_val = int(.70*len(subjects)), max(1, int(.15*len(subjects)))
    assignment = {s: ('train' if i < n_train else 'val' if i < n_train+n_val else 'test')
                  for i, s in enumerate(subjects)}
    return dict(sorted(assignment.items()))


def _breaths(values):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or not np.isfinite(values).all() or np.any(np.diff(values) <= 0):
        raise ManualAnnotationError('Manual breath annotations must be finite and strictly increasing')
    return values


def manual_reference(ann1, ann2, start_s, stop_s, disagreement_bpm=2.):
    if not 0 <= start_s < stop_s or disagreement_bpm < 0:
        raise ValueError('Invalid reference window or disagreement threshold')
    rates = []
    for values in (ann1, ann2):
        values = _breaths(values)
        inside = values[(values >= start_s) & (values < stop_s)]
        if len(inside) < 3:
            return float('nan')
        rates.append(60. / np.diff(inside).mean())
    return float(np.mean(rates)) if abs(rates[0]-rates[1]) <= disagreement_bpm else float('nan')


def resample_ppg(values):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError('PPG must be a finite nonempty vector')
    # scipy FIR low-pass filtering before decimation prevents >15Hz aliasing.
    return resample_poly(values, 6, 25).astype(np.float32)


def _csv(path):
    with Path(path).open(newline='', encoding='utf-8-sig') as handle:
        rows = list(csv.reader(handle))
    if len(rows) < 2:
        raise ValueError(f'Empty CSV: {path}')
    header = [h.strip() for h in rows[0]]
    if len(header) != len(set(header)):
        raise ValueError(f'Duplicate CSV columns: {path}')
    return header, rows[1:]


def load_record(csv_root, recording):
    prefix = Path(csv_root) / f'bidmc_{int(recording):02d}'
    fixed=Path(str(prefix)+'_Fix.txt').read_text(encoding='utf-8-sig')
    subject=patient_id(fixed)
    if not re.search(r'^Signals sampling frequency:\s*125\s*Hz\s*$',fixed,re.M):
        raise ValueError('Independent metadata must declare Signals sampling frequency: 125 Hz')
    header, rows = _csv(str(prefix)+'_Signals.csv')
    if 'Time [s]' not in header or 'PLETH' not in header:
        raise ValueError('Signals CSV requires Time [s] and PLETH')
    try:
        ti, pi = header.index('Time [s]'), header.index('PLETH')
        times = np.array([float(r[ti]) for r in rows])
        ppg = np.array([float(r[pi]) for r in rows])
    except (ValueError, IndexError) as error:
        raise ValueError('Malformed PPG CSV') from error
    # Official CSV timestamps use five significant digits: beyond 100 seconds,
    # rounding a 0.008s sample grid to 0.01s creates duplicate displayed times.
    # Validate against the separately declared hardware sample grid, not a
    # fictitious variable rate inferred from those rounded text timestamps.
    expected=np.arange(len(times))/125.
    if (len(times)<2 or not np.isfinite(times).all() or abs(times[0])>1e-6
            or np.any(np.diff(times)<0) or np.max(abs(times-expected))>.00500001):
        raise ValueError('Signals timestamps do not match declared 125 Hz grid within CSV precision')
    header, rows = _csv(str(prefix)+'_Breaths.csv')
    required = [f'breaths ann{i} [signal sample no]' for i in (1, 2)]
    if any(h not in header for h in required):
        raise ValueError('Two independent manual annotation columns required')
    annotations = []
    for field in required:
        values = []
        for row in rows:
            cell = row[header.index(field)].strip() if len(row) > header.index(field) else ''
            # Official unequal-length annotator columns use missing trailing cells.
            if cell.lower() in ('', 'nan'):
                continue
            try:
                sample = float(cell)
            except ValueError as error:
                raise ValueError('Malformed manual breath sample') from error
            if not np.isfinite(sample) or sample != int(sample) or not 1 <= sample <= len(ppg):
                raise ManualAnnotationError('Manual breath sample outside signal bounds')
            values.append((sample-1)/125.)
        annotations.append(_breaths(values))
    return dict(id=f'bidmc_{int(recording):02d}', dataset='bidmc', subject=subject,
                timestamp_basis='declared_125Hz_sample_index_quantized_csv',
                session=f'{int(recording):02d}', ppg=resample_ppg(ppg), breaths=annotations)


def discover_records(data_root):
    roots = sorted({p.parent for p in Path(data_root).rglob('bidmc_01_Fix.txt')})
    if len(roots) != 1:
        raise ValueError('Expected exactly one bidmc_csv directory under data-root')
    root = roots[0]
    records = []
    for i in range(1, 54):
        prefix = root/f'bidmc_{i:02d}'
        for suffix in ('_Fix.txt', '_Signals.csv', '_Breaths.csv'):
            if not Path(str(prefix)+suffix).is_file():
                raise ValueError(f'Incomplete BIDMC record: {prefix}{suffix}')
        records.append(dict(id=f'bidmc_{i:02d}', dataset='bidmc', session=f'{i:02d}',
                            subject=patient_id(Path(str(prefix)+'_Fix.txt').read_text(encoding='utf-8'))))
    return root, records


def build_windows(csv_root, records, split, window_s=32, stride_s=16, disagreement_bpm=2.):
    if window_s <= 0 or stride_s <= 0 or not float(window_s*30).is_integer() or not float(stride_s*30).is_integer():
        raise ValueError('Window/stride must be positive integer sample counts at 30Hz')
    inputs, targets, metadata, rejected = [], [], [], []
    length, stride = round(window_s*30), round(stride_s*30)
    for declaration in records:
        if declaration['split'] != split:
            continue
        try:
            record = load_record(csv_root, declaration['session'])
        except ManualAnnotationError as error:
            rejected.append(dict(declaration,reason='invalid_manual_annotation_record',detail=str(error)))
            continue
        if record['subject'] != declaration['subject']:
            raise ValueError('Patient metadata changed after split declaration')
        for start in range(0, len(record['ppg'])-length+1, stride):
            row = dict(declaration, start=start, stop=start+length, time_s=start/30, fs=30)
            rr = manual_reference(*record['breaths'], start/30, (start+length)/30, disagreement_bpm)
            if not np.isfinite(rr):
                rejected.append(dict(row, reason='missing_or_disagreeing_manual_reference'))
                continue
            x = record['ppg'][start:start+length].copy()
            std = float(x.std())
            if not np.isfinite(x).all() or std < 1e-10:
                rejected.append(dict(row, reason='invalid_or_flat_ppg'))
                continue
            inputs.append((x-x.mean())/std)
            targets.append(rr)
            metadata.append(dict(row, reference=rr))
    if not inputs:
        raise ValueError(f'No usable manual-reference windows in {split}')
    return np.stack(inputs).astype(np.float32), np.array(targets, dtype=np.float32), metadata, rejected


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def download_csv(data_root, retries=3, base_url=SOURCE):
    """Fetch official CSVs and verify published hashes, including mirror bytes.

    If an official mirror lacks SHA256SUMS.txt, place the published version's
    manifest in data_root first. Missing hashes fail closed, never count as
    independently verified downloads.
    """
    base_url = base_url.rstrip('/')+'/'
    if base_url not in (SOURCE, 'https://archive.physionet.org/physiobank/database/bidmc/'):
        raise ValueError('Download base must be a supported official PhysioNet BIDMC URL')
    root = Path(data_root)
    root.mkdir(parents=True, exist_ok=True)

    def fetch(relative, expected=None):
        destination = root/relative
        if expected and destination.exists() and file_sha256(destination) == expected:
            return
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(destination.name+'.partial')
        for attempt in range(retries):
            try:
                with urlopen(base_url+relative, timeout=60) as response, temporary.open('wb') as out:
                    while True:
                        chunk = response.read(1024*1024)
                        if not chunk:
                            break
                        out.write(chunk)
                if expected and file_sha256(temporary) != expected:
                    raise ValueError(f'SHA256 mismatch: {relative}')
                temporary.replace(destination)
                return
            except Exception:
                if attempt == retries-1:
                    raise
                time.sleep(2**attempt)

    if not (root/'SHA256SUMS.txt').exists():
        fetch('SHA256SUMS.txt')
    hashes = {}
    for line in (root/'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines():
        digest, relative = line.split(maxsplit=1)
        hashes[relative.lstrip('*').removeprefix('./')] = digest
    files = ['LICENSE', 'README'] + [f'bidmc_csv/bidmc_{i:02d}{suffix}'
             for i in range(1, 54) for suffix in ('_Fix.txt', '_Signals.csv', '_Breaths.csv')]
    for relative in files:
        if relative not in hashes:
            raise ValueError(f'Official checksum missing: {relative}')
        fetch(relative, hashes[relative])
    return root
