"""Explicit, auditable preparation of synchronized video/independent RESP labels.

All offsets add to source timestamps on a common timeline measured in seconds.
Without timestamps, callers must explicitly attest frame_index/fs timing. Cache
times begin at the intersection supported by video and all supplied labels.
The cache is written frame by frame; source videos are never held in memory.
"""
import csv
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from .signals import resample_signal
from .protocol import group_key, split_protocol


def _path(value, base):
    path = Path(value)
    return path if path.is_absolute() else base / path


def _positive(value, name):
    if value is None or not np.isfinite(float(value)) or float(value) <= 0:
        raise ValueError(f'{name} must be explicit, finite and positive')
    return float(value)


def _column(array, column, name):
    if column is None:
        if np.asarray(array).ndim != 1:
            raise ValueError(f'{name} requires an explicit value_column')
        return array
    if np.asarray(array).ndim != 2:
        raise ValueError(f'{name} column requires a two-dimensional array')
    return array[:, int(column)]


def _read_csv(path, value_column, time_column=None):
    if value_column is None:
        raise ValueError('CSV requires explicit value_column')
    named = isinstance(value_column, str) or isinstance(time_column, str)
    with path.open(newline='', encoding='utf-8-sig') as handle:
        reader = csv.DictReader(handle) if named else csv.reader(handle)
        rows = list(reader)
    def get(column):
        return np.asarray([float(row[column if named else int(column)]) for row in rows])
    return get(value_column), get(time_column) if time_column is not None else None


def _read_signal(record, prefix, base):
    path = _path(record[prefix], base)
    fs = _positive(record.get(prefix+'_fs'), prefix+'_fs')
    key = record.get(prefix+'_key')
    tc, vc = record.get(prefix+'_time_column'), record.get(prefix+'_value_column')
    suffix = path.suffix.lower()
    times = None
    if suffix == '.csv':
        values, times = _read_csv(path, vc, tc)
    elif suffix == '.npy':
        array = np.load(path, mmap_mode='r', allow_pickle=False)
        values = _column(array, vc, prefix)
        times = _column(array, tc, prefix) if tc is not None else None
    elif suffix in ('.npz', '.mat'):
        if not key:
            raise ValueError(f'{prefix}_key is required for {suffix}')
        if suffix == '.npz':
            with np.load(path, allow_pickle=False) as archive:
                array = np.asarray(archive[key]).squeeze()
                times = np.asarray(archive[tc]).squeeze() if isinstance(tc, str) else None
        else:
            from scipy.io import loadmat
            archive = loadmat(path, variable_names=[key] + ([tc] if isinstance(tc, str) else []))
            array = np.asarray(archive[key]).squeeze()
            times = np.asarray(archive[tc]).squeeze() if isinstance(tc, str) else None
        values = _column(array, vc, prefix)
        if tc is not None and not isinstance(tc, str):
            times = _column(array, tc, prefix)
    else:
        raise ValueError(f'Unsupported {prefix} format: {suffix}')
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    if len(values) < 2 or not np.isfinite(values).all():
        raise ValueError(f'{prefix} requires at least two finite independent label samples')
    times = np.arange(len(values))/fs if times is None else np.asarray(times, dtype=float).reshape(-1)
    if len(times) != len(values) or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError(f'{prefix} timestamps must match samples and strictly increase')
    if prefix+'_offset_s' not in record:
        raise ValueError(f'{prefix}_offset_s must be explicit, including zero')
    offset = float(record[prefix+'_offset_s'])
    if not np.isfinite(offset):
        raise ValueError(f'{prefix}_offset_s must be finite')
    return values, times + offset


def validate_splits(records):
    """Reject leakage by subject, or by explicitly authorized session grouping."""
    records = list(records)
    protocol = split_protocol(records)
    seen, caches = {}, {}
    for record in records:
        group, split = group_key(record, protocol), record['split']
        if split not in ('train', 'val', 'test'):
            raise ValueError(f'Unknown split {split!r}')
        if group in seen and seen[group] != split:
            label = 'subject' if protocol == 'subject_disjoint' else 'session_group'
            raise ValueError(f'{label} {group!r} occurs in multiple splits')
        seen[group] = split
        if record.get('cache_dir'):
            cache = str(Path(record['cache_dir']).resolve())
            if cache in caches and caches[cache] != split:
                raise ValueError(f'cache directory {cache!r} occurs in multiple splits')
            caches[cache] = split
    return True


def _assign_splits(records, seed):
    protocol = split_protocol(records)
    explicit = [r.get('split') is not None for r in records]
    if protocol == 'session_disjoint' and not all(explicit):
        raise ValueError('session_disjoint requires explicit splits for every record; automatic assignment is forbidden')
    if any(explicit) and not all(explicit):
        raise ValueError('Specify split for every record or none')
    if not any(explicit):
        subjects = sorted({str(r['subject']) for r in records})
        if len(subjects) < 3:
            raise ValueError('At least three subjects required for train/val/test')
        np.random.default_rng(seed).shuffle(subjects)
        n_holdout = max(1, int(round(len(subjects)*.1)))
        mapping = {s: 'test' if i < n_holdout else 'val' if i < 2*n_holdout else 'train'
                   for i, s in enumerate(subjects)}
        for record in records:
            record['split'] = mapping[str(record['subject'])]
    validate_splits(records)
    if {r['split'] for r in records} != {'train', 'val', 'test'}:
        raise ValueError('Each of train/val/test must contain at least one independent group')


def _video_timeline(record, base, count):
    timestamps = record.get('video_timestamps')
    if timestamps:
        path = _path(timestamps, base)
        column = record.get('timestamp_column')
        if path.suffix.lower() == '.csv':
            times, _ = _read_csv(path, column)
        else:
            times = _column(np.load(path, allow_pickle=False), column, 'video timestamps')
    else:
        if record.get('video_time_assumption') != 'frame_index/fs':
            raise ValueError('Missing video timestamps: explicit video_time_assumption="frame_index/fs" required')
        times = np.arange(count)/_positive(record.get('video_fs'), 'video_fs')
    times = np.asarray(times, dtype=float).reshape(-1)
    if len(times) != count or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError('Video timestamps must match decoded frames and strictly increase')
    max_gap = _positive(record.get('max_video_gap_s', .2), 'max_video_gap_s')
    if np.any(np.diff(times) > max_gap+1e-9):
        raise ValueError('Video timestamp gap exceeds max_video_gap_s')
    offset = float(record.get('video_offset_s', 0))
    if not np.isfinite(offset):
        raise ValueError('video_offset_s must be finite')
    return times + offset


def _frame_count(video):
    import cv2
    capture = cv2.VideoCapture(str(video))
    count = 0
    try:
        while capture.read()[0]:
            count += 1
    finally:
        capture.release()
    if count < 2:
        raise ValueError(f'Video has fewer than two decodable frames: {video}')
    return count


def _crop_face(frame, box, scale=1.5):
    """Enlarge detected face by the upstream default, bounded by image edges."""
    scale = _positive(scale, 'face_scale')
    x, y, w, h = box
    left = max(0, int(np.floor(x + w/2 - w*scale/2)))
    top = max(0, int(np.floor(y + h/2 - h*scale/2)))
    right = min(frame.shape[1], int(np.ceil(x + w/2 + w*scale/2)))
    bottom = min(frame.shape[0], int(np.ceil(y + h/2 + h*scale/2)))
    if right <= left or bottom <= top:
        raise ValueError('Invalid detected face box')
    return frame[top:bottom, left:right]


def _write_frames(video, directory, source_times, target, face_crop, face_scale=1.5,
                  face_detection_mode='per_frame'):
    import cv2
    if face_detection_mode not in ('per_frame','static'):
        raise ValueError('face_detection_mode must be per_frame or static')
    right = np.clip(np.searchsorted(source_times, target), 1, len(source_times)-1)
    selected = np.where(target-source_times[right-1] <= source_times[right]-target, right-1, right)
    frames = np.lib.format.open_memmap(directory/'frames.npy', mode='w+', dtype=np.uint8,
                                       shape=(len(target), 128, 128, 3))
    detector = None
    if not face_crop:
        # OpenCV's filename loader can fail on Windows paths containing Chinese characters.
        cascade = Path(cv2.data.haarcascades) / 'haarcascade_frontalface_default.xml'
        storage = cv2.FileStorage(cascade.read_text(encoding='utf-8'), cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY)
        detector = cv2.CascadeClassifier()
        if not detector.read(storage.getFirstTopLevelNode()):
            raise ValueError(f'Cannot load Haar cascade: {cascade}')
    capture = cv2.VideoCapture(str(video))
    source_index = output_index = 0
    static_box = None
    try:
        while output_index < len(target):
            ok, frame = capture.read()
            if not ok:
                raise ValueError('Video decode ended before selected frame')
            if detector is not None and face_detection_mode=='static' and source_index==0:
                faces=detector.detectMultiScale(cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY),1.1,4)
                if len(faces)==0:
                    raise ValueError('No face detected in first video frame; supply verified face crops')
                static_box=max(faces,key=lambda b:b[2]*b[3])
            if source_index == selected[output_index]:
                if detector is not None:
                    if face_detection_mode=='static':
                        box=static_box
                    else:
                        faces = detector.detectMultiScale(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), 1.1, 4)
                        if len(faces) == 0:
                            raise ValueError(f'No face detected in selected frame {source_index}; supply verified face crops')
                        box=max(faces,key=lambda b:b[2]*b[3])
                    frame = _crop_face(frame, box, face_scale)
                frame = cv2.cvtColor(cv2.resize(frame, (128,128), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
                while output_index < len(target) and selected[output_index] == source_index:
                    frames[output_index] = frame
                    output_index += 1
            source_index += 1
        frames.flush()
    finally:
        capture.release()
        del frames


def _fingerprint_digest(fingerprint):
    return hashlib.sha256(json.dumps(fingerprint, sort_keys=True).encode()).hexdigest()


def _atomic_json(path, payload):
    """Publish a complete JSON file using a same-filesystem atomic replace."""
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                     prefix='.'+path.name+'.', suffix='.tmp', delete=False) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            handle.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _validate_cache(directory, fingerprint=None, n_frames=None, fs=None,
                    identifier=None, source_fingerprint=None, validate_arrays=True):
    """A full-shaped NPY alone never proves the writer completed its frames."""
    try:
        marker = json.loads((directory/'complete.json').read_text(encoding='utf-8'))
        stored = marker['source_fingerprint']
        digest = _fingerprint_digest(stored)
        if marker['version'] != 1 or marker['fingerprint_digest'] != digest:
            raise ValueError('Invalid cache completion fingerprint')
        if fingerprint is not None and stored != fingerprint:
            raise ValueError('Cache source fingerprint mismatch')
        if identifier is not None and digest[:16] != identifier:
            raise ValueError('Cache identifier mismatch')
        if source_fingerprint is not None and digest != source_fingerprint:
            raise ValueError('Index/cache fingerprint mismatch')
        count, rate = marker['n_frames'], marker['fs']
        if type(count) is not int or count < 2 or not np.isfinite(rate) or rate <= 0:
            raise ValueError('Invalid cache dimensions or sampling rate')
        if (n_frames is not None and count != n_frames) or (fs is not None and rate != fs):
            raise ValueError('Index/cache length or rate mismatch')
        if stored['fs'] != rate:
            raise ValueError('Cache sampling rate differs from source fingerprint')
        expected = {'frames.npy': ((count,128,128,3), 'uint8'),
                    'times.npy': ((count,), 'float64'), 'resp.npy': ((count,), 'float32')}
        if stored['record'].get('bvp'):
            expected['bvp.npy'] = ((count,), 'float32')
        if set(marker['files']) != set(expected):
            raise ValueError('Cache completion file inventory mismatch')
        for name, (shape, dtype) in expected.items():
            file = directory/name
            specification = marker['files'][name]
            if (specification.get('shape') != list(shape) or specification.get('dtype') != dtype
                    or type(specification.get('size_bytes')) is not int or specification['size_bytes'] <= 0):
                raise ValueError('Cache file schema mismatch')
            # Index traversal must not read held-out arrays. Training consumers
            # validate actual files only after selecting their allowed split.
            if not validate_arrays:
                continue
            if specification['size_bytes'] != file.stat().st_size:
                raise ValueError('Cache file size mismatch')
            array = np.load(file, mmap_mode='r', allow_pickle=False)
            try:
                if array.shape != shape or str(array.dtype) != dtype:
                    raise ValueError('Cache array shape or dtype mismatch')
                if name != 'frames.npy' and not np.isfinite(array).all():
                    raise ValueError('Nonfinite cache signal or time')
                if name == 'times.npy' and not np.allclose(np.diff(array), 1/rate, rtol=1e-7, atol=1e-9):
                    raise ValueError('Cache times do not match sampling rate')
            finally:
                del array
        return marker
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        raise ValueError(f'Incomplete or invalid cache {directory}: {error}') from error


def prepare_manifest(manifest_path, output_dir, fs=30, seed=42):
    """Prepare an index of memory-mappable records; fails on unknown synchronization.

    No minimum training-window length is imposed here: consumers enforce their
    window duration. video_is_face_crop must explicitly be True or False.
    """
    fs = _positive(fs, 'target fs')
    manifest_path = Path(manifest_path).resolve()
    base = manifest_path.parent
    records = json.loads(manifest_path.read_text(encoding='utf-8'))['records']
    if not isinstance(records, list) or not records:
        raise ValueError('Manifest records must be a nonempty list')
    records = [dict(r) for r in records]
    # Validate all provenance before creating any caches.
    for record in records:
        for field in ('dataset', 'subject', 'session', 'video', 'resp'):
            if field not in record or record[field] is None or not str(record[field]).strip():
                raise ValueError(f'Record requires {field}')
        sync_assumption = record.get('sync_assumption')
        if (sync_assumption not in (None, 'published_frame_index') or
                not (record.get('sync_confirmed') is True or
                     (record.get('sync_confirmed') is False and sync_assumption == 'published_frame_index'))):
            raise ValueError('sync_confirmed must explicitly confirm independent RESP/video synchronization; '
                             'unverified alignment requires sync_confirmed=false and '
                             'sync_assumption="published_frame_index"')
        if type(record.get('video_is_face_crop')) is not bool:
            raise ValueError('video_is_face_crop must explicitly be true or false')
        _positive(record.get('face_scale', 1.5), 'face_scale')
        if record.get('face_detection_mode','per_frame') not in ('per_frame','static'):
            raise ValueError('face_detection_mode must be per_frame or static')
        _positive(record.get('resp_fs'), 'resp_fs')
        if not record.get('video_timestamps') and record.get('video_time_assumption') != 'frame_index/fs':
            raise ValueError('Explicit video timing assumption required without timestamps')
    _assign_splits(records, seed)
    video_splits = {}
    for record in records:
        video = str(_path(record['video'], base).resolve())
        previous = video_splits.setdefault(video, [])
        if any(other['split'] != record['split'] and
               (other['dataset'] != 'synthetic' or record['dataset'] != 'synthetic')
               for other in previous):
            raise ValueError(f'Same source video occurs in multiple splits: {video}')
        previous.append(record)
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    index = []
    identities = set()
    for record in records:
        identity = tuple(str(record[k]) for k in ('dataset','subject','session'))
        if identity in identities:
            raise ValueError(f'Duplicate dataset/subject/session identity: {identity}')
        identities.add(identity)
        # Derived rPPG must never survive a changed alignment or preprocessing.
        source_stats = {}
        for key in ('video', 'video_timestamps', 'resp', 'bvp'):
            if record.get(key):
                source = _path(record[key], base).resolve()
                stat = source.stat()
                source_stats[key] = [str(source), stat.st_size, stat.st_mtime_ns]
        fingerprint = dict(record=record, fs=fs, sources=source_stats, preprocessing_version=4)
        digest = _fingerprint_digest(fingerprint)
        identifier = digest[:16]
        video = _path(record['video'], base)
        vt = _video_timeline(record, base, _frame_count(video))
        signals = {prefix: _read_signal(record, prefix, base) for prefix in ('resp','bvp') if record.get(prefix)}
        start = max([vt[0]]+[t[0] for _, t in signals.values()])
        end = min([vt[-1]]+[t[-1] for _, t in signals.values()])
        if end <= start:
            raise ValueError('No common supported video/label timeline; check offsets')
        target = start + np.arange(int(np.floor((end-start)*fs+1e-7))+1)/fs
        labels = {prefix: resample_signal(v,t,target,record.get(prefix+'_max_gap_s', record.get('max_signal_gap_s')))
                  for prefix,(v,t) in signals.items()}
        directory = output_dir/identifier
        if directory.exists():
            _validate_cache(directory, fingerprint, len(target), fs, identifier)
        else:
            # Never modify a published record: all writes occur in a private
            # sibling directory and only a complete directory becomes visible.
            with tempfile.TemporaryDirectory(prefix='.partial-'+identifier+'-', dir=output_dir) as temporary:
                stage = Path(temporary)
                _write_frames(video, stage, vt, target, record['video_is_face_crop'],
                              record.get('face_scale',1.5),record.get('face_detection_mode','per_frame'))
                np.save(stage/'times.npy', target)
                for prefix, values in labels.items():
                    np.save(stage/(prefix+'.npy'), values.astype(np.float32))
                files = {}
                for name in ['frames.npy','times.npy']+[prefix+'.npy' for prefix in labels]:
                    file = stage/name
                    array = np.load(file, mmap_mode='r', allow_pickle=False)
                    files[name] = dict(shape=list(array.shape), dtype=str(array.dtype), size_bytes=file.stat().st_size)
                    del array
                    # Windows fsync requires a writable file descriptor.
                    with file.open('r+b') as handle:
                        os.fsync(handle.fileno())
                _atomic_json(stage/'complete.json', dict(version=1, source_fingerprint=fingerprint,
                    fingerprint_digest=digest, n_frames=len(target), fs=fs, files=files))
                _validate_cache(stage, fingerprint, len(target), fs, identifier)
                try:
                    stage.rename(directory)
                except FileExistsError:
                    # A concurrent preparer may have published the same record.
                    _validate_cache(directory, fingerprint, len(target), fs, identifier)
        flags = ['research_only', 'nearest_frame_resampling']
        if record.get('sync_confirmed') is False and record.get('sync_assumption') == 'published_frame_index':
            flags.append('unverified_sync_published_frame_index')
        if not record.get('video_timestamps'):
            flags.append('assumed_uniform_video_timing')
        if not record['video_is_face_crop']:
            flags.append('automatic_face_detection_without_tracking')
            if record.get('face_detection_mode')=='static':
                flags.append('static_first_video_frame_face_box')
        for prefix in signals:
            if record.get(prefix+'_time_column') is None:
                flags.append('assumed_uniform_'+prefix+'_timing')
        item = {key: record[key] for key in ('dataset','subject','session','split')}
        for key in ('split_protocol', 'session_group'):
            if key in record:
                item[key] = record[key]
        item.update(id=identifier, cache_dir=str(directory), fs=fs, n_frames=len(target),
                    time_start_s=float(target[0]), time_end_s=float(target[-1]), uncertainty_flags=flags,
                    provenance=record, cache_complete=True, source_fingerprint=digest)
        index.append(item)
    index_path = output_dir/'index.json'
    _atomic_json(index_path, {'records': index, 'fs':fs, 'seed':seed, 'manifest':str(manifest_path)})
    return str(index_path)


def load_index(path):
    path = Path(path).resolve()
    payload = json.loads(path.read_text(encoding='utf-8'))
    records = payload['records'] if isinstance(payload, dict) else payload
    for record in records:
        for key in ('id','dataset','subject','session','split','cache_dir','fs','n_frames'):
            if key not in record:
                raise ValueError(f'Index record requires {key}')
        record['cache_dir'] = str(_path(record['cache_dir'], path.parent))
        _positive(record['fs'], 'fs')
        if int(record['n_frames']) < 2:
            raise ValueError('Index requires at least two frames')
        if record.get('cache_complete') is True:
            if not isinstance(record.get('source_fingerprint'), str):
                raise ValueError('Prepared cache index requires source_fingerprint')
            marker = _validate_cache(Path(record['cache_dir']), n_frames=record['n_frames'], fs=record['fs'],
                                     identifier=record['id'], source_fingerprint=record['source_fingerprint'],
                                     validate_arrays=False)
            stored_record = marker['source_fingerprint']['record']
            if record.get('provenance') != stored_record or any(
                    record.get(key) != stored_record.get(key) for key in
                    ('dataset','subject','session','split','split_protocol','session_group')):
                raise ValueError('Index/cache provenance or identity mismatch')
    validate_splits(records)
    return records


def audit_dataset(root, output_path):
    """Inventory candidates and available metadata; never infer label validity/fs."""
    root = Path(root).resolve()
    if not root.is_dir():
        raise ValueError(f'Audit root must be an existing directory: {root}')
    report = dict(root=str(root), verified_records=0, files=[],
                  warning='Candidates only. Independent RESP identity, sampling rates and synchronization require confirmation.')
    supported = {'.avi','.mp4','.mov','.mkv','.csv','.mat','.npy','.npz'}
    for path in sorted(root.rglob('*')):
        if not path.is_file() or path.suffix.lower() not in supported:
            continue
        item = dict(path=str(path.relative_to(root)), size_bytes=path.stat().st_size, status='unverified_candidate')
        try:
            suffix = path.suffix.lower()
            if suffix == '.npy':
                array = np.load(path, mmap_mode='r', allow_pickle=False)
                item.update(shape=list(array.shape), dtype=str(array.dtype))
            elif suffix == '.mat':
                from scipy.io import whosmat
                item['variables'] = [dict(name=n,shape=list(s),dtype=d) for n,s,d in whosmat(path)]
            elif suffix == '.npz':
                with np.load(path, allow_pickle=False) as archive:
                    item['keys'] = archive.files
            elif suffix == '.csv':
                with path.open(encoding='utf-8-sig', newline='') as handle:
                    item['first_row'] = next(csv.reader(handle), [])
        except Exception as error:
            item['inspection_error'] = str(error)
        report['files'].append(item)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    return report
