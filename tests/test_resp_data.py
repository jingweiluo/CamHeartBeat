import json
from pathlib import Path
import numpy as np
import pytest

from respiration.data import prepare_manifest, load_index, validate_splits, audit_dataset


def test_split_leakage():
    with pytest.raises(ValueError, match='subject'):
        validate_splits([dict(dataset='a', subject='s', split='train'),
                         dict(dataset='b', subject='s', split='test')])


def make_manifest(tmp_path):
    import cv2
    video = tmp_path/'face.avi'
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'MJPG'), 10, (24, 24))
    assert writer.isOpened()
    for i in range(40):
        writer.write(np.full((24, 24, 3), i, np.uint8))
    writer.release()
    np.save(tmp_path/'resp.npy', np.sin(np.arange(100)/10))
    records = [dict(dataset='synthetic', subject=str(i), session='one',
        video='face.avi', video_is_face_crop=True, video_fs=10,
        video_time_assumption='frame_index/fs', resp='resp.npy', resp_fs=20,
        resp_offset_s=.5, sync_confirmed=True, split=split)
        for i, split in enumerate(('train', 'val', 'test'))]
    manifest = tmp_path/'manifest.json'
    manifest.write_text(json.dumps({'records': records}))
    return manifest, records


def test_prepare_memmap_alignment_and_audit(tmp_path):
    manifest, _ = make_manifest(tmp_path)
    index = load_index(prepare_manifest(manifest, tmp_path/'cache', fs=10))
    assert len(index) == 3
    cache = Path(index[0]['cache_dir'])
    frames = np.load(cache/'frames.npy', mmap_mode='r')
    times = np.load(cache/'times.npy')
    assert frames.shape == (35, 128, 128, 3)
    assert frames.dtype == np.uint8
    assert times[0] == .5
    assert times[-1] <= 3.9
    assert len(np.load(cache/'resp.npy')) == len(times)
    report = audit_dataset(tmp_path, tmp_path/'audit.json')
    assert report['verified_records'] == 0
    assert report['files']


@pytest.mark.parametrize('field,value,match', [('sync_confirmed',False,'sync'),
    ('video_time_assumption',None,'assumption'), ('resp_fs',None,'resp_fs')])
def test_prepare_requires_explicit_metadata(tmp_path, field, value, match):
    manifest, records = make_manifest(tmp_path)
    records[0][field] = value
    manifest.write_text(json.dumps({'records': records}))
    with pytest.raises(ValueError, match=match):
        prepare_manifest(manifest, tmp_path/'cache')


def test_timestamp_gap_is_rejected(tmp_path):
    manifest, records = make_manifest(tmp_path)
    timestamps = np.arange(40)/10
    timestamps[20:] += 1
    np.save(tmp_path/'times.npy', timestamps)
    records[0]['video_timestamps'] = 'times.npy'
    manifest.write_text(json.dumps({'records': records}))
    with pytest.raises(ValueError, match='gap'):
        prepare_manifest(manifest, tmp_path/'cache')


@pytest.mark.parametrize('extension', ['csv', 'mat', 'npz'])
def test_explicit_label_formats(tmp_path, extension):
    from scipy.io import savemat
    manifest, records = make_manifest(tmp_path)
    times = np.arange(100)/20
    wave = np.sin(times)
    if extension == 'csv':
        np.savetxt(tmp_path/'label.csv', np.column_stack([times, wave]), delimiter=',',
                   header='seconds,respiration', comments='')
        fields = dict(resp_value_column='respiration', resp_time_column='seconds')
    elif extension == 'mat':
        savemat(tmp_path/'label.mat', dict(wave=wave, seconds=times))
        fields = dict(resp_key='wave', resp_time_column='seconds')
    else:
        np.savez(tmp_path/'label.npz', wave=wave, seconds=times)
        fields = dict(resp_key='wave', resp_time_column='seconds')
    for record in records:
        record.update(resp='label.'+extension, **fields)
    manifest.write_text(json.dumps({'records': records}))
    index = load_index(prepare_manifest(manifest, tmp_path/'cache', fs=10))
    values = np.load(Path(index[0]['cache_dir'])/'resp.npy')
    # Zero-phase anti-alias filtering introduces tiny endpoint roundoff.
    assert values[0] == pytest.approx(0, abs=1e-5)
    assert values[10] == pytest.approx(np.sin(1), abs=1e-6)


def test_auto_split_preserves_all_sessions(tmp_path):
    manifest, records = make_manifest(tmp_path)
    for record in records:
        record.pop('split')
    records.append(dict(records[0], session='two'))
    manifest.write_text(json.dumps({'records': records}))
    index = load_index(prepare_manifest(manifest, tmp_path/'cache', fs=10))
    assert {r['split'] for r in index} == {'train','val','test'}
    assert index[0]['split'] == index[-1]['split']


def test_changed_alignment_never_reuses_rppg_cache(tmp_path):
    manifest, records = make_manifest(tmp_path)
    first = load_index(prepare_manifest(manifest, tmp_path/'cache', fs=10))
    np.save(Path(first[0]['cache_dir'])/'rppg.npy', np.zeros(first[0]['n_frames']))
    records[0]['resp_offset_s'] = .6
    manifest.write_text(json.dumps({'records':records}))
    second = load_index(prepare_manifest(manifest, tmp_path/'cache', fs=10))
    assert first[0]['id'] != second[0]['id']
    assert not (Path(second[0]['cache_dir'])/'rppg.npy').exists()


def test_audit_rejects_missing_root(tmp_path):
    with pytest.raises(ValueError, match='directory'):
        audit_dataset(tmp_path/'missing', tmp_path/'audit.json')


def test_face_crop_enlargement_is_bounded():
    from respiration.data import _crop_face
    image = np.zeros((20, 20, 3), np.uint8)
    assert _crop_face(image, (5,5,10,10), 1.5).shape[:2] == (16,16)
    assert _crop_face(image, (0,0,10,10), 1.5).shape[:2] == (13,13)
    with pytest.raises(ValueError):
        _crop_face(image, (5,5,10,10), 0)


def test_static_face_box_matches_upstream_and_avoids_later_miss(tmp_path, monkeypatch):
    import cv2
    from respiration.data import _write_frames
    manifest, _=make_manifest(tmp_path)
    calls=[]
    class FirstFrameDetector:
        def detectMultiScale(self,*args,**kwargs):
            calls.append(1)
            return np.array([[3,3,18,18]]) if len(calls)==1 else ()
    monkeypatch.setattr(cv2,'CascadeClassifier',lambda *args:FirstFrameDetector())
    target=np.arange(40)/10
    _write_frames(tmp_path/'face.avi',tmp_path,target,target,False,1.5,
                  face_detection_mode='static')
    assert len(calls)==1
    assert np.load(tmp_path/'frames.npy').shape==(40,128,128,3)


def test_static_face_box_never_falls_back_to_background(tmp_path, monkeypatch):
    import cv2
    from respiration.data import _write_frames
    make_manifest(tmp_path)
    class MissingDetector:
        def detectMultiScale(self,*args,**kwargs):return ()
    monkeypatch.setattr(cv2,'CascadeClassifier',lambda *args:MissingDetector())
    target=np.arange(40)/10
    with pytest.raises(ValueError,match='face'):
        _write_frames(tmp_path/'face.avi',tmp_path,target,target,False,1.5,
                      face_detection_mode='static')


def test_published_record_is_reused_without_rewriting(tmp_path, monkeypatch):
    import respiration.data as data
    manifest, _ = make_manifest(tmp_path)
    index_path = prepare_manifest(manifest, tmp_path/'cache', fs=10)
    records = load_index(index_path)
    directory = Path(records[0]['cache_dir'])
    before = (directory/'frames.npy').read_bytes()
    np.save(directory/'rppg.npy', np.arange(records[0]['n_frames']))
    def fail_write(*args, **kwargs):
        raise RuntimeError('injected frame failure')
    monkeypatch.setattr(data, '_write_frames', fail_write)
    assert prepare_manifest(manifest, tmp_path/'cache', fs=10) == index_path
    assert (directory/'frames.npy').read_bytes() == before
    assert (directory/'complete.json').is_file()
    assert (directory/'rppg.npy').is_file()


def test_failed_new_preparation_leaves_old_index_and_frames(tmp_path, monkeypatch):
    import respiration.data as data
    manifest, records = make_manifest(tmp_path)
    index_path = Path(prepare_manifest(manifest, tmp_path/'cache', fs=10))
    before_index = index_path.read_bytes()
    original = load_index(index_path)[0]
    before_frames = (Path(original['cache_dir'])/'frames.npy').read_bytes()
    records[0]['resp_offset_s'] = .6
    manifest.write_text(json.dumps({'records': records}))
    attempted = []
    def fail_write(video, directory, *args, **kwargs):
        attempted.append(directory)
        np.save(directory/'frames.npy', np.zeros((34,128,128,3), np.uint8))
        raise RuntimeError('injected frame failure')
    monkeypatch.setattr(data, '_write_frames', fail_write)
    with pytest.raises(RuntimeError, match='injected'):
        prepare_manifest(manifest, tmp_path/'cache', fs=10)
    assert index_path.read_bytes() == before_index
    assert (Path(original['cache_dir'])/'frames.npy').read_bytes() == before_frames
    assert attempted and '.partial-' in attempted[0].name
    assert not attempted[0].exists()


@pytest.mark.parametrize('corruption', ['missing_marker', 'wrong_shape'])
def test_incomplete_published_cache_is_rejected(tmp_path, corruption):
    manifest, _ = make_manifest(tmp_path)
    index_path = Path(prepare_manifest(manifest, tmp_path/'cache', fs=10))
    directory = Path(load_index(index_path)[0]['cache_dir'])
    if corruption == 'missing_marker':
        (directory/'complete.json').unlink()
    else:
        np.save(directory/'resp.npy', np.zeros(3, np.float32))
    with pytest.raises(ValueError, match='cache'):
        prepare_manifest(manifest, tmp_path/'cache', fs=10)


def test_source_video_alias_across_subjects_is_rejected(tmp_path):
    manifest, records = make_manifest(tmp_path)
    for record in records:
        record['dataset'] = 'real_sensor_data'
    manifest.write_text(json.dumps({'records':records}))
    with pytest.raises(ValueError, match='video'):
        prepare_manifest(manifest, tmp_path/'cache', fs=10)


def test_load_index_rejects_shared_cache_across_splits(tmp_path):
    manifest, _ = make_manifest(tmp_path)
    path = Path(prepare_manifest(manifest, tmp_path/'cache', fs=10))
    payload = json.loads(path.read_text())
    payload['records'][1]['cache_dir'] = payload['records'][0]['cache_dir']
    # Deliberately simulate a legacy unmarked index to exercise alias checking.
    for record in payload['records']:
        record.pop('cache_complete')
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match='cache'):
        load_index(path)


def test_index_write_failure_does_not_replace_published_index(tmp_path, monkeypatch):
    import respiration.data as data
    manifest, _ = make_manifest(tmp_path)
    path = Path(prepare_manifest(manifest, tmp_path/'cache', fs=10))
    before = path.read_bytes()
    replace = data.os.replace
    def fail_index(source, target):
        if Path(target) == path:
            raise OSError('injected index publish failure')
        return replace(source, target)
    monkeypatch.setattr(data.os, 'replace', fail_index)
    with pytest.raises(OSError, match='injected'):
        prepare_manifest(manifest, tmp_path/'cache', fs=10)
    assert path.read_bytes() == before
    assert not list(path.parent.glob('.index.json.*.tmp'))


@pytest.mark.parametrize('corruption', ['marker_fingerprint', 'index_identity', 'index_provenance'])
def test_load_index_binds_prepared_provenance_to_marker(tmp_path, corruption):
    manifest, _ = make_manifest(tmp_path)
    path = Path(prepare_manifest(manifest, tmp_path/'cache', fs=10))
    payload = json.loads(path.read_text())
    record = payload['records'][0]
    if corruption == 'marker_fingerprint':
        marker_path = Path(record['cache_dir'])/'complete.json'
        marker = json.loads(marker_path.read_text())
        marker['fingerprint_digest'] = 'untrusted'
        marker_path.write_text(json.dumps(marker))
    elif corruption == 'index_identity':
        record['subject'] = 'another_subject'
    else:
        record['provenance']['resp_offset_s'] = 99
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match='cache'):
        load_index(path)


def test_load_index_validates_metadata_without_opening_labels(tmp_path, monkeypatch):
    manifest, _ = make_manifest(tmp_path)
    path = Path(prepare_manifest(manifest, tmp_path/'cache', fs=10))
    records = load_index(path)
    test_record = next(record for record in records if record['split'] == 'test')
    (Path(test_record['cache_dir'])/'resp.npy').unlink()
    def forbid_arrays(*args, **kwargs):
        raise AssertionError('Index loading must not open any split label arrays')
    monkeypatch.setattr(np, 'load', forbid_arrays)
    assert len(load_index(path)) == 3
