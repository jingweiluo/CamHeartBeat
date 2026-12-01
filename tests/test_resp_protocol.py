import json
from pathlib import Path

import numpy as np
import pytest

from respiration.data import _assign_splits, load_index, prepare_manifest, validate_splits
from respiration.protocol import group_key, split_protocol


def session_records():
    return [dict(dataset='synthetic', subject='one_person', session=name,
                 session_group=name, split_protocol='session_disjoint', split=split)
            for name, split in [('AS','train'),('AT','train'),('BS','train'),
                                ('BT','train'),('CS','val'),('CT','test')]]


def test_default_protocol_keeps_strict_subject_guard():
    records = session_records()
    for record in records:
        record.pop('split_protocol')
    assert split_protocol(records) == 'subject_disjoint'
    assert group_key(records[0], 'subject_disjoint') == 'one_person'
    with pytest.raises(ValueError, match='subject'):
        validate_splits(records)


def test_explicit_session_protocol_allows_one_person_distinct_sessions():
    records = session_records()
    assert split_protocol(records) == 'session_disjoint'
    assert group_key(records[0], 'session_disjoint') == ('synthetic','one_person','AS')
    assert validate_splits(records)
    _assign_splits(records, seed=42)
    assert [r['split'] for r in records] == ['train']*4 + ['val','test']


@pytest.mark.parametrize('bad', [None, 'unknown', 'subject_disjoint', ['session_disjoint']])
def test_protocol_mixture_or_unknown_fails(bad):
    records = session_records()
    records[0]['split_protocol'] = bad
    with pytest.raises(ValueError, match='protocol'):
        split_protocol(records)
    with pytest.raises(ValueError):
        validate_splits(records)


def test_missing_session_protocol_in_one_record_is_not_opt_in():
    records = session_records()
    records[0].pop('split_protocol')
    with pytest.raises(ValueError, match='protocol'):
        validate_splits(records)


@pytest.mark.parametrize('bad', [None, '', '  '])
def test_session_group_must_be_explicit_nonempty(bad):
    records = session_records()
    records[0]['session_group'] = bad
    with pytest.raises(ValueError, match='session_group'):
        validate_splits(records)


def test_rgb_nir_recordings_in_one_session_group_cannot_cross_splits():
    records = session_records()
    records.append(dict(records[0], session='AS_nir', split='test'))
    with pytest.raises(ValueError, match='session'):
        validate_splits(records)


def test_session_protocol_still_rejects_shared_cache_cross_splits(tmp_path):
    records = session_records()
    for record in records:
        record['cache_dir'] = str(tmp_path/'same_cache')
    with pytest.raises(ValueError, match='cache'):
        validate_splits(records)


@pytest.mark.parametrize('missing', ['all', 'one'])
def test_session_protocol_never_auto_assigns_splits(missing):
    records = session_records()
    for record in records if missing == 'all' else records[:1]:
        record.pop('split')
    with pytest.raises(ValueError, match='explicit'):
        _assign_splits(records, seed=42)


def make_session_manifest(tmp_path):
    import cv2
    video = tmp_path/'face.avi'
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'MJPG'), 10, (24,24))
    assert writer.isOpened()
    for index in range(20):
        writer.write(np.full((24,24,3), index, np.uint8))
    writer.release()
    np.save(tmp_path/'resp.npy', np.sin(np.arange(40)/20))
    records = session_records()
    for record in records:
        record.update(video='face.avi', video_is_face_crop=True, video_fs=10,
                      video_time_assumption='frame_index/fs', resp='resp.npy',
                      resp_fs=20, resp_offset_s=0, sync_confirmed=True)
    path = tmp_path/'manifest.json'
    path.write_text(json.dumps({'records':records}))
    return path


def test_preparation_preserves_protocol_and_group_in_index_and_marker(tmp_path):
    manifest = make_session_manifest(tmp_path)
    records = load_index(prepare_manifest(manifest, tmp_path/'cache', fs=10))
    assert split_protocol(records) == 'session_disjoint'
    assert {r['session_group'] for r in records} == {'AS','AT','BS','BT','CS','CT'}
    assert {r['subject'] for r in records} == {'one_person'}
    marker = json.loads((Path(records[0]['cache_dir'])/'complete.json').read_text())
    assert marker['source_fingerprint']['record']['session_group'] == 'AS'


@pytest.mark.parametrize('field,value', [('split_protocol','subject_disjoint'),
                                       ('session_group','tampered')])
def test_protocol_fields_are_bound_to_completion_provenance(tmp_path, field, value):
    manifest = make_session_manifest(tmp_path)
    path = Path(prepare_manifest(manifest, tmp_path/'cache', fs=10))
    payload = json.loads(path.read_text())
    payload['records'][0][field] = value
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match='provenance|identity'):
        load_index(path)


def test_published_frame_alignment_requires_explicit_unverified_opt_in(tmp_path):
    manifest = make_session_manifest(tmp_path)
    payload = json.loads(manifest.read_text())
    for record in payload['records']:
        record.update(sync_confirmed=False, sync_assumption='published_frame_index')
    manifest.write_text(json.dumps(payload))
    records = load_index(prepare_manifest(manifest, tmp_path/'cache', fs=10))
    for record in records:
        assert record['provenance']['sync_confirmed'] is False
        assert record['provenance']['sync_assumption'] == 'published_frame_index'
        assert 'unverified_sync_published_frame_index' in record['uncertainty_flags']


@pytest.mark.parametrize('confirmation,assumption', [(False,'unknown'), (True,'unknown'),
                                                    (None,'published_frame_index')])
def test_unknown_or_implicit_sync_assumption_does_not_bypass_guard(tmp_path, confirmation, assumption):
    manifest = make_session_manifest(tmp_path)
    payload = json.loads(manifest.read_text())
    payload['records'][0].update(sync_confirmed=confirmation, sync_assumption=assumption)
    manifest.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match='sync'):
        prepare_manifest(manifest, tmp_path/'cache', fs=10)
