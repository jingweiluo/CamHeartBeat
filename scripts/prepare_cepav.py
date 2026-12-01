"""Prepare the three CEPAV S1 static-rest pilot records, without editing sources.

Example (starts must be independently reviewed against source video timing):
  python scripts/prepare_cepav.py --root /data/twjia/data/CEPAV \
      --output /data/cbc/cepav_rest --starts-json starts.json --static-face

starts.json is {"P5": 67, "P6": 300, "P15": 53}. The numbers are an example,
not defaults. Review face_preview.jpg and face_contact_sheet.jpg before training.
DZ is an independent impedance signal with cardiac content; the filtered target
is a respiratory proxy, not a clinical respiratory ground truth. Synchronization
uses a manually derived, second-resolution event anchor, not exact hardware sync.
"""

import argparse
import csv
from datetime import datetime
import json
import math
from pathlib import Path
import re
import tempfile

import numpy as np


def timestamp_ns(value):
    """Parse the source clock exactly; avoid float and pandas epoch inference."""
    value = value.strip()
    if not re.fullmatch(r'\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?', value):
        raise ValueError(f'Expected HH:MM:SS with optional 1-6 fractional digits: {value!r}')
    # Source CSV omits the fractional part at exact seconds and may trim zeros.
    # Pad decimal digits as text so all comparisons still use exact integer ns.
    whole, _, fraction = value.partition('.')
    normalized = whole + '.' + fraction.ljust(6, '0')
    clock = datetime.strptime(normalized, '%H:%M:%S.%f')
    return ((clock.hour * 3600 + clock.minute * 60 + clock.second) * 1000000
            + clock.microsecond) * 1000


def read_rest_dz(path, expected_samples=300000, timestamp_column='timestamp'):
    """Stream all rows, retaining only marker==1 DZ (about 2.4 MB).

    Scan through EOF to reject duplicate/disconnected rest runs, excess rows,
    dropped samples, nonfinite DZ, and incomplete reference recordings.
    """
    values = np.empty(expected_samples, dtype=np.float64)
    count = 0
    first = previous = None
    ended = False
    with Path(path).open('r', newline='', encoding='utf-8-sig') as handle:
        reader = csv.reader(handle)
        headers = next(reader)
        normalized = [name.strip().lower() for name in headers]
        try:
            ti, di, mi = [normalized.index(name.lower()) for name in
                          (timestamp_column, 'DZ', 'marker')]
        except ValueError as exc:
            raise ValueError(f'Missing timestamp/DZ/marker columns: {headers}') from exc
        for line, row in enumerate(reader, 2):
            if not row or all(not field.strip() for field in row):
                continue
            try:
                marker = float(row[mi])
            except (ValueError, IndexError) as exc:
                raise ValueError(f'Invalid marker at CSV line {line}') from exc
            if marker != 1:
                if count:
                    ended = True
                continue
            if ended:
                raise ValueError('marker==1 must be one contiguous rest block')
            if count == expected_samples:
                raise ValueError(f'marker==1 exceeds expected {expected_samples} samples')
            stamp = timestamp_ns(row[ti])
            if previous is not None and stamp - previous != 1000000:
                raise ValueError(f'Rest timestamps must advance exactly 1 ms at line {line}')
            value = float(row[di])
            if not math.isfinite(value):
                raise ValueError(f'DZ must be finite at line {line}')
            if first is None:
                first = stamp
            previous = stamp
            values[count] = value
            count += 1
    if count != expected_samples:
        raise ValueError(f'Rest expected {expected_samples} samples, found {count}')
    return values, dict(n_samples=count, first_timestamp_ns=first,
                        last_timestamp_ns=previous, sample_interval_ns=1000000,
                        selection='marker == 1, one contiguous block', fs=1000)


def rest_frame_bounds(start_seconds, fps, frame_count, duration=300):
    if not math.isfinite(float(start_seconds)) or start_seconds < 0:
        raise ValueError('Rest start must be finite and nonnegative')
    if not math.isfinite(fps) or abs(fps - 30) > .001:
        raise ValueError(f'Expected 30 Hz video; found {fps}')
    position = float(start_seconds) * fps
    if abs(position - round(position)) > .01:
        raise ValueError('Rest start does not align to a video frame')
    start = round(position)
    stop = start + round(duration * 30)
    if stop > frame_count:
        raise ValueError('Insufficient video coverage for 300 s rest')
    return start, stop


def person_tile(width, height):
    return 3 * width // 5, height // 2, width, height


def validate_frame_position(actual, expected):
    if not math.isfinite(actual) or abs(actual - expected) > .1:
        raise ValueError(f'Decoder frame position {actual} differs from requested {expected}')


def scaled_crop(face, tile, scale=1.3):
    """Return full-frame xyxy crop, clamped strictly inside the person tile."""
    tx, ty, right, bottom = tile
    x, y, width, height = map(float, face)
    if width <= 0 or height <= 0 or scale < 1:
        raise ValueError('Invalid face dimensions or scale')
    cx, cy = tx + x + width / 2, ty + y + height / 2
    bbox = (max(tx, math.floor(cx-width*scale/2)),
            max(ty, math.floor(cy-height*scale/2)),
            min(right, math.ceil(cx+width*scale/2)),
            min(bottom, math.ceil(cy+height*scale/2)))
    if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
        raise ValueError('Face crop lies outside person tile')
    return bbox


def union_crop(boxes, tile):
    """Static union of RGB-only face detections, constrained to person tile."""
    if not boxes:
        raise ValueError('No face detections available for static union')
    bbox = (max(tile[0], min(b[0] for b in boxes)),
            max(tile[1], min(b[1] for b in boxes)),
            min(tile[2], max(b[2] for b in boxes)),
            min(tile[3], max(b[3] for b in boxes)))
    if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
        raise ValueError('Face union lies outside person tile')
    return bbox


def prepare_reference(dz):
    from scipy.signal import butter, resample_poly, sosfiltfilt
    dz = np.asarray(dz, dtype=np.float64)
    if dz.shape != (300000,) or not np.isfinite(dz).all():
        raise ValueError('Expected 300000 finite DZ samples')
    # Polyphase FIR anti-aliasing precedes decimation; then isolate respiration
    # before downstream estimate_rr, which otherwise sees cardiac harmonics.
    raw = resample_poly(dz, 3, 100)
    sos = butter(4, [.1, .6], btype='bandpass', fs=30, output='sos')
    resp = sosfiltfilt(sos, raw)
    if not np.isfinite(resp).all() or np.std(resp) < 1e-12:
        raise ValueError('Filtered respiratory proxy is invalid or constant')
    return raw.astype(np.float32), resp.astype(np.float32)


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def source_info(path):
    stat = path.stat()
    return dict(path=str(path.resolve()), size_bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)


def prepare_video(path, folder, start_seconds, face_union=False):
    import cv2
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f'Cannot open video: {path}')
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if (width, height) != (1280, 720):
            raise ValueError(f'Expected full 1280x720 recording, got {width}x{height}')
        start, stop = rest_frame_bounds(start_seconds, fps, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        tile = person_tile(width, height)
        tx, ty, right, bottom = tile
        detector = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        if detector.empty():
            raise ValueError('OpenCV frontal-face Haar cascade unavailable')
        def seek(index):
            if not cap.set(cv2.CAP_PROP_POS_FRAMES, index):
                raise ValueError(f'Decoder refused seek to frame {index}')
            validate_frame_position(cap.get(cv2.CAP_PROP_POS_FRAMES), index)

        detection = None
        detections = []
        search_offsets = list(range(0, 300, 10)) if face_union else list(range(0, 151, 5))
        preview = None
        for offset in search_offsets:
            seek(start + offset * 30)
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f'Video decode failed during face search at {offset}s')
            gray = cv2.cvtColor(frame[ty:bottom, tx:right], cv2.COLOR_BGR2GRAY)
            gray = cv2.equalizeHist(gray)
            faces = detector.detectMultiScale(gray, scaleFactor=1.05, minNeighbors=4, minSize=(30, 30))
            if len(faces):
                face = max(faces, key=lambda f: int(f[2])*int(f[3]))
                bbox = scaled_crop(face, tile)
                found = dict(offset_seconds=offset, face_tile_xywh=list(map(int, face)),
                                 candidates=int(len(faces)), bbox_xyxy=list(bbox))
                detections.append(found)
                if detection is None:
                    detection = found
                    preview = frame[ty:bottom, tx:right].copy()
                if not face_union:
                    break
        if detection is None:
            raise ValueError('No face detected inside person tile at requested search offsets; no background fallback')
        bbox = union_crop([d['bbox_xyxy'] for d in detections], tile) if face_union else tuple(detection['bbox_xyxy'])
        x1, y1, x2, y2 = bbox
        cv2.rectangle(preview, (x1-tx, y1-ty), (x2-tx-1, y2-ty-1), (0, 255, 0), 2)
        if not cv2.imwrite(str(folder/'face_preview.jpg'), preview):
            raise OSError('Failed to save face preview')
        frames = np.lib.format.open_memmap(folder/'frames.npy', mode='w+', dtype=np.uint8,
                                          shape=(9000, 128, 128, 3))
        seek(start)
        contacts = []
        for i in range(stop-start):
            ok, frame = cap.read()
            if not ok or frame.shape[:2] != (720, 1280):
                raise ValueError(f'Video decode failed at rest frame {i}')
            validate_frame_position(cap.get(cv2.CAP_PROP_POS_FRAMES), start + i + 1)
            x1, y1, x2, y2 = bbox
            face_frame = frame[y1:y2, x1:x2]
            frames[i] = cv2.cvtColor(cv2.resize(face_frame, (128, 128), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            if i % 900 == 0:
                annotated = frame[ty:bottom, tx:right].copy()
                cv2.rectangle(annotated, (x1-tx, y1-ty), (x2-tx-1, y2-ty-1), (0, 255, 0), 2)
                thumb = cv2.resize(annotated, (384, 270))
                cv2.putText(thumb, f'rest +{i//30}s; video {start_seconds+i/30:g}s',
                            (8, 24), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 255, 255), 1)
                contacts.append(thumb)
        frames.flush()
        del frames
        sheet = np.concatenate([np.concatenate(contacts[i:i+2], axis=1) for i in range(0, 10, 2)], axis=0)
        if not cv2.imwrite(str(folder/'face_contact_sheet.jpg'), sheet):
            raise OSError('Failed to save contact sheet')
        return dict(fps=fps, source_size=[width, height], frame_range=[start, stop],
                    video_time_assumption='constant 30 Hz frame_index/fps; decoder frame positions checked',
                    person_tile_xyxy=list(tile), method=('static union of Haar faces across rest' if face_union
                        else 'static first Haar face in bottom-right person tile'),
                    scale=1.3, search_offsets_seconds=search_offsets, bbox_xyxy=list(bbox),
                    detection=detection, detections=detections, face_union=face_union,
                    roi_selection='RGB-only Haar face geometry; no respiratory/reference-based selection',
                    preview_review_required=True, color_order='RGB')
    finally:
        cap.release()


def diagnostic(folder, raw, resp):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    t = np.arange(9000)/30
    fig, axes = plt.subplots(2, 1, figsize=(13, 6))
    axes[0].plot(t, raw, label='DZ after anti-alias resampling', linewidth=.6)
    axes[0].plot(t, resp, label='0.1-0.6 Hz zero-phase respiratory proxy', linewidth=.7)
    axes[0].set(xlabel='Rest time (s)', ylabel='Source units')
    axes[0].legend()
    for signal, label in ((raw, 'Resampled DZ'), (resp, 'Filtered proxy')):
        f = np.fft.rfftfreq(len(signal), 1/30)
        power = abs(np.fft.rfft(signal-signal.mean()))**2
        axes[1].semilogy(f, np.maximum(power, 1e-20), label=label)
    axes[1].set(xlim=(0, 3), xlabel='Frequency (Hz)', ylabel='FFT power (arbitrary units)')
    axes[1].legend()
    fig.suptitle('CEPAV independent impedance reference: respiratory proxy, not clinical ground truth')
    fig.tight_layout()
    fig.savefig(folder/'reference_diagnostic.png', dpi=130)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--starts-json', type=Path, required=True)
    parser.add_argument('--static-face', action='store_true', help='Explicitly choose a single detected face box throughout rest')
    parser.add_argument('--face-union', action='store_true', help='Use static union of scaled Haar boxes detected every 10 s over full rest')
    parser.add_argument('--timestamp-column', default='timestamp')
    args = parser.parse_args(argv)
    if not (args.static_face or args.face_union):
        parser.error('--static-face or --face-union is required for this static-crop pilot')
    starts = json.loads(args.starts_json.read_text(encoding='utf-8-sig'))
    subjects = [('P5', 'train'), ('P6', 'val'), ('P15', 'test')]
    for subject, _ in subjects:
        if subject not in starts or isinstance(starts[subject], bool):
            raise ValueError(f'Explicit start seconds required for {subject}')
        start = starts[subject]
        if not isinstance(start, (float, int)) or not math.isfinite(start) or start < 0:
            raise ValueError(f'Invalid start for {subject}: {start}')
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite existing output: {output}')
    output.parent.mkdir(parents=True, exist_ok=True)
    # A failed build never publishes an index or changes source recordings.
    with tempfile.TemporaryDirectory(prefix='.'+output.name+'-', dir=output.parent) as temporary:
        stage = Path(temporary)/'cache'
        stage.mkdir()
        records = []
        for subject, split in subjects:
            identifier = 'cepav_'+subject
            folder = stage/identifier
            folder.mkdir()
            source = args.root/'S1'/subject
            video = source/f'S1_{subject[1:]}.mp4'
            reference = source/f'S1_p{subject[1:]}.csv'
            before_video, before_csv = source_info(video), source_info(reference)
            print(f'{subject}: streaming marker==1 reference', flush=True)
            dz, reference_info = read_rest_dz(reference, timestamp_column=args.timestamp_column)
            raw, resp = prepare_reference(dz)
            np.save(folder/'raw_DZ.npy', dz)
            np.save(folder/'dz_30hz.npy', raw)
            np.save(folder/'resp.npy', resp)
            np.save(folder/'times.npy', np.arange(9000, dtype=np.float64)/30)
            print(f'{subject}: finding tile face and decoding 9000 rest frames', flush=True)
            video_info = prepare_video(video, folder, starts[subject], face_union=args.face_union)
            diagnostic(folder, raw, resp)
            if before_video != source_info(video) or before_csv != source_info(reference):
                raise ValueError('Source file changed during preprocessing')
            provenance = dict(format='cepav_static_rest_pilot_v1', source_video=before_video,
                source_reference=before_csv, reference=reference_info, video=video_info,
                starts_json=source_info(args.starts_json), supplied_video_rest_start_seconds=starts[subject],
                duration_seconds=300, raw_DZ_fs=1000, output_fs=30,
                processing=dict(resampling='scipy.signal.resample_poly(up=3, down=100), FIR anti-alias',
                                respiration='4th-order Butterworth 0.1-0.6 Hz SOS, sosfiltfilt zero phase'),
                reference_identity='independent DZ impedance-derived respiratory proxy; cardiac content removed by bandpass',
                clinical_ground_truth=False,
                synchronization=dict(method='manual event anchor: video rest start aligned to first marker==1 CSV sample',
                    anchor_video_seconds=starts[subject], anchor_csv_timestamp_ns=reference_info['first_timestamp_ns'],
                    resolution_seconds=1, uncertainty='second-resolution manual anchor; actual residual error unmeasured',
                    hardware_sync_verified=False),
                limitation='Three-subject 300 s static-rest pilot; review all face previews before training')
            write_json(folder/'supplemental_provenance.json', provenance)
            records.append(dict(id=identifier, dataset='cepav', subject='cepav:'+subject,
                session='S1_rest', fs=30, n_frames=9000, split=split,
                cache_dir=str(output/identifier), supplemental_cepav_provenance=provenance))
        # Index is written last, then the entire cache is published atomically.
        write_json(stage/'index.json', dict(records=records, pilot=True,
                   warning='Manual second-resolution alignment; filtered DZ proxy; human face review required'))
        stage.rename(output)
    print(str(output/'index.json'), flush=True)


if __name__ == '__main__':
    main()
