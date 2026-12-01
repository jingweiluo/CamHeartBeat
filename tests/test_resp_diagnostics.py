import csv
import json

import numpy as np
import pytest

from respiration.diagnostics import audit_index, reference_diagnostics, modulation_fusion


def test_reference_diagnostics_retains_out_of_band_global_peak():
    fs = 30
    t = np.arange(60*fs)/fs
    result = reference_diagnostics(4*np.sin(2*np.pi*.8*t)+np.sin(2*np.pi*.25*t), fs)
    assert np.isnan(result['reference'])
    assert result['global_peak_bpm'] == pytest.approx(48, abs=.3)
    assert result['inband_peak_bpm'] == pytest.approx(15, abs=.3)
    assert result['reason'] == 'global_peak_outside_band'
    assert len(result['peak_count_sensitivity']) == 3


@pytest.mark.parametrize('mode', ['AM', 'FM', 'BW'])
def test_independent_modulation_known_frequency(mode):
    fs = 30
    t = np.arange(90*fs)/fs
    resp = np.sin(2*np.pi*.25*t)
    x = np.sin(2*np.pi*1.3*t)
    if mode == 'AM':
        x *= 1+.45*resp
    elif mode == 'FM':
        x = np.sin(2*np.pi*1.3*t-1.0*np.cos(2*np.pi*.25*t))
    else:
        x += .5*resp
    result = modulation_fusion(x, fs)
    assert result['components'][mode]['prediction'] == pytest.approx(15, abs=.5)
    assert result['prediction'] == pytest.approx(15, abs=.5)
    assert result['quality']


def test_flat_input_has_explicit_failure():
    result = modulation_fusion(np.ones(960), 30)
    assert not result['quality']
    assert np.isnan(result['prediction'])
    assert result['failure'] == 'nonfinite_flat_or_short_input'


def test_audit_keeps_rejected_and_missing_contact_in_denominator(tmp_path):
    fs = 30
    t = np.arange(64*fs)/fs
    ref = np.r_[np.sin(2*np.pi*.25*t[:960]), np.sin(2*np.pi*.8*t[:960])]
    np.save(tmp_path/'resp.npy', ref)
    np.save(tmp_path/'times.npy', t)
    np.save(tmp_path/'rppg.npy', (1+.4*np.sin(2*np.pi*.25*t))*np.sin(2*np.pi*1.3*t))
    index = tmp_path/'index.json'
    index.write_text(json.dumps({'records': [dict(id='a', dataset='synthetic', subject='1',
        session='s', split='train', cache_dir=str(tmp_path), fs=fs, n_frames=len(t))]}))
    summary = audit_index(index, tmp_path/'audit', window_s=32, stride_s=32)
    assert summary['n_windows'] == 2
    assert summary['n_reference_valid'] == 1
    assert summary['routes']['contact']['n_total'] == 1
    assert summary['routes']['contact']['coverage'] == 0
    assert summary['sync_unverified']
    with (tmp_path/'audit'/'windows.csv').open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    assert all(r['annotation_status'] == 'pending' for r in rows)
    assert rows[0]['reference_id'] != rows[1]['reference_id']
    annotations = list(csv.DictReader((tmp_path/'audit'/'manual_annotations.csv').open()))
    assert all(r['manual_breath_count'] == '' for r in annotations)
    assert list((tmp_path/'audit'/'plots').glob('*.png'))
    assert json.loads((tmp_path/'audit'/'audit_summary.json').read_text())['n_windows'] == 2


def test_original_window_dataset_cohort_and_bad_input_coverage(tmp_path):
    from respiration.experiment import WindowDataset
    fs = 30
    t = np.arange(70*fs)/fs
    np.save(tmp_path/'resp.npy', np.sin(2*np.pi*.25*t))
    np.save(tmp_path/'times.npy', t)
    np.save(tmp_path/'rppg.npy', np.full(len(t), np.nan))
    np.save(tmp_path/'bvp.npy', np.zeros(len(t)-1))
    index = tmp_path/'index.json'
    index.write_text(json.dumps({'records': [dict(id='parity', dataset='synthetic', subject='1',
        session='s', split='train', cache_dir=str(tmp_path), fs=fs, n_frames=len(t))]}))
    original = WindowDataset(index, 'train', 'rppg')
    summary = audit_index(index, tmp_path/'audit', max_plots_per_record=0)
    rows = list(csv.DictReader((tmp_path/'audit'/'windows.csv').open()))
    assert [(r['id'], int(r['start']), int(r['stop'])) for r in rows] == [
        (r['id'], r['start'], r['stop']) for r in original.rows]
    assert np.allclose([float(r['reference']) for r in rows], [r['reference'] for r in original.rows])
    assert summary['routes']['contact']['n_total'] == len(original)
    assert summary['routes']['rppg']['coverage'] == 0
    assert all(r['contact_failure'] == 'input_shape_or_length_mismatch' for r in rows)


def test_audit_provides_whole_record_spectral_evidence(tmp_path):
    fs = 30
    t = np.arange(32*fs)/fs
    np.save(tmp_path/'resp.npy', np.sin(2*np.pi*.25*t))
    np.save(tmp_path/'times.npy', t)
    index = tmp_path/'index.json'
    index.write_text(json.dumps({'records': [dict(id='whole', dataset='synthetic', subject='1',
        session='s', split='train', cache_dir=str(tmp_path), fs=fs, n_frames=len(t))]}))
    summary = audit_index(index, tmp_path/'audit', max_plots_per_record=0)
    whole = summary['records'][0]['whole_record_reference']
    assert whole['global_peak_bpm'] == pytest.approx(15, abs=.3)
    assert whole['inband_peak_bpm'] == pytest.approx(15, abs=.3)


def test_timestamp_mismatch_is_not_silently_aligned(tmp_path):
    np.save(tmp_path/'resp.npy', np.ones(960))
    times = np.arange(960)/30
    times[500:] += 1
    np.save(tmp_path/'times.npy', times)
    index = tmp_path/'index.json'
    index.write_text(json.dumps({'records': [dict(id='bad', dataset='synthetic', subject='1',
        session='s', split='train', cache_dir=str(tmp_path), fs=30, n_frames=len(times))]}))
    with pytest.raises(ValueError, match='uniform timestamps'):
        audit_index(index, tmp_path/'audit', max_plots_per_record=0)
