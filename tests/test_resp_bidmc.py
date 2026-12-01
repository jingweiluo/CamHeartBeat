import numpy as np
import pytest

from respiration.bidmc import (manual_reference, patient_id, subject_splits,
                               resample_ppg, load_record)


def test_manual_interval_mean_and_two_annotators():
    a = np.arange(1., 32., 3.)
    assert manual_reference(a, a + .1, 0, 32) == pytest.approx(20)
    assert np.isnan(manual_reference(a, np.arange(1., 32., 5.), 0, 32))
    assert np.isnan(manual_reference(a[:2], a, 0, 32))
    # Do not import intervals crossing the window boundaries.
    assert manual_reference(np.array([-8, 1, 4, 7, 50]),
                            np.array([-9, 1, 4, 7, 51]), 0, 10) == 20


def test_patient_grouping_is_not_record_number():
    assert patient_id('MIMIC II matched wdb ID: s01182\n') == 's01182'
    with pytest.raises(ValueError, match='patient'):
        patient_id('bidmc_01\nAge: 88')
    records = [dict(id=str(i), subject=f's{i // 2:05d}') for i in range(40)]
    splits = subject_splits(records, seed=42)
    assert splits == subject_splits(list(reversed(records)), seed=42)
    assert len({r['subject'] for r in records if splits[r['subject']] == 'train'}) == 14
    for subject in {r['subject'] for r in records}:
        assert splits[subject] in ('train', 'val', 'test')


def test_resampling_removes_above_nyquist_signal():
    t = np.arange(125 * 32) / 125
    out = resample_ppg(np.sin(2*np.pi*40*t))
    assert len(out) == 960
    assert np.std(out[30:-30]) < .01
    low = resample_ppg(np.sin(2*np.pi*1.2*t))
    assert np.std(low[30:-30]) > .65
    with pytest.raises(ValueError):
        resample_ppg(np.array([1, np.nan]))


def write_record(root, signals, breaths):
    (root/'bidmc_01_Fix.txt').write_text('MIMIC II matched wdb ID: s01182\nSignals sampling frequency: 125 Hz\n')
    (root/'bidmc_01_Signals.csv').write_text(signals)
    (root/'bidmc_01_Breaths.csv').write_text(breaths)


def test_read_csv_annotation_samples_not_seconds(tmp_path):
    signals = 'Time [s], RESP, PLETH\n' + '\n'.join(f'{i/125},0,{np.sin(i/10)}' for i in range(1000))
    write_record(tmp_path, signals,
                 'breaths ann1 [signal sample no], breaths ann2 [signal sample no]\n126,127\n501,502\n876,877\n')
    record = load_record(tmp_path, '01')
    assert record['subject'] == 's01182'
    np.testing.assert_allclose(record['breaths'][0], [1, 4, 7])
    assert len(record['ppg']) == 240


def test_official_five_significant_digit_timestamps_use_declared_sample_grid(tmp_path):
    signals='Time [s], PLETH\n'+'\n'.join(f'{i/125:.5g},{np.sin(i/10)}' for i in range(16000))
    write_record(tmp_path,signals,
        'breaths ann1 [signal sample no], breaths ann2 [signal sample no]\n126,127\n501,502\n876,877\n')
    record=load_record(tmp_path,'01')
    assert len(record['ppg'])==3840
    assert record['timestamp_basis']=='declared_125Hz_sample_index_quantized_csv'
    (tmp_path/'bidmc_01_Fix.txt').write_text('MIMIC II matched wdb ID: s01182\nSignals sampling frequency: 124 Hz\n')
    with pytest.raises(ValueError,match='125'):load_record(tmp_path,'01')


def test_reject_malformed_and_missing_manual_annotations(tmp_path):
    write_record(tmp_path, 'Time [s], PLETH\n0,1\n.02,2\n',
                 'breaths ann1 [signal sample no], breaths ann2 [signal sample no]\n1,2\n3,4\n5,6\n')
    with pytest.raises(ValueError, match='125'):
        load_record(tmp_path, '01')
    write_record(tmp_path, 'Time [s], PLETH\n0,1\n.008,2\n', 'RR\n20\n')
    with pytest.raises(ValueError, match='manual'):
        load_record(tmp_path, '01')


def test_duplicate_annotation_is_rejected():
    with pytest.raises(ValueError):
        manual_reference([1, 1, 4], [1, 2, 4], 0, 32)


def test_bad_manual_annotation_record_is_reported_and_excluded(tmp_path,monkeypatch):
    import respiration.bidmc as b
    assert hasattr(b,'ManualAnnotationError'), 'missing auditable annotation-quality exclusion'
    records=[dict(id='bad',session='01',subject='s1',split='train'),
             dict(id='good',session='02',subject='s2',split='train')]
    def load(root,session):
        if session=='01':raise b.ManualAnnotationError('duplicate manual breath')
        t=np.arange(1920)/30
        return dict(subject='s2',ppg=np.sin(2*np.pi*1.1*t),breaths=[np.arange(1,64,3),np.arange(1.1,64,3)])
    monkeypatch.setattr(b,'load_record',load)
    x,y,rows,excluded=b.build_windows(tmp_path,records,'train')
    assert len(x)>0 and all(r['id']=='good' for r in rows)
    assert excluded[0]['id']=='bad' and excluded[0]['reason']=='invalid_manual_annotation_record'


def test_official_archive_download_preserves_checksum_verification(tmp_path, monkeypatch):
    import hashlib
    import io
    import respiration.bidmc as bidmc
    base = 'https://archive.physionet.org/physiobank/database/bidmc/'
    files = ['LICENSE', 'README'] + [f'bidmc_csv/bidmc_{i:02d}{suffix}'
             for i in range(1, 54) for suffix in ('_Fix.txt', '_Signals.csv', '_Breaths.csv')]
    contents = {name: b'official test bytes' for name in files}
    sums = ''.join(f'{hashlib.sha256(value).hexdigest()} {name}\n' for name,value in contents.items())
    # Supply a previously obtained published manifest if mirror lacks one.
    (tmp_path/'SHA256SUMS.txt').write_text(sums)
    seen = []
    def fetch(url, timeout):
        assert url.startswith(base)
        seen.append(url)
        return io.BytesIO(contents[url[len(base):]])
    monkeypatch.setattr(bidmc, 'urlopen', fetch)
    bidmc.download_csv(tmp_path, base_url=base, retries=1)
    assert len(seen) == 161
    (tmp_path/'bidmc_csv'/'bidmc_01_Signals.csv').write_bytes(b'corruption')
    contents['bidmc_csv/bidmc_01_Signals.csv'] = b'wrong server bytes'
    with pytest.raises(ValueError, match='SHA256 mismatch'):
        bidmc.download_csv(tmp_path, base_url=base, retries=1)


def test_standalone_training_checkpoint_and_test_order(tmp_path, monkeypatch):
    import importlib.util
    from pathlib import Path
    import torch
    # The genuine frontend imports upstream's unrelated top-level `scripts`.
    # Load this entry point by path so test order cannot select that namespace.
    path = Path(__file__).resolve().parents[1]/'scripts'/'pretrain_bidmc.py'
    spec = importlib.util.spec_from_file_location('bidmc_pretraining_entrypoint', path)
    trainer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trainer)
    records = [dict(id=str(i), dataset='bidmc', subject=f's{i:05d}', session=str(i)) for i in range(20)]
    monkeypatch.setattr(trainer, 'discover_records', lambda p: (tmp_path, records))
    calls = []
    def windows(root, declarations, split, **kwargs):
        if split == 'test':
            assert (tmp_path/'run'/'best.pt').exists()
        calls.append(split)
        y = np.array([10., 12., 14., 16.]) if split == 'train' else np.array([25., 26., 27., 28.])
        rows = [dict(id=str(i), dataset='bidmc', subject='s1', session='1',
                     start=i, stop=i+32, time_s=float(i), reference=float(v)) for i,v in enumerate(y)]
        return np.ones((4, 32), np.float32), y.astype(np.float32), rows, []
    monkeypatch.setattr(trainer, 'build_windows', windows)
    monkeypatch.setattr(trainer, 'RRWaveNet', lambda: torch.nn.Sequential(torch.nn.Linear(32, 1), torch.nn.Flatten(0)))
    args = trainer.parser().parse_args(['--data-root', str(tmp_path), '--output', str(tmp_path/'run'),
                                       '--device', 'cpu', '--epochs', '1', '--batch-size', '2'])
    trainer.run(args)
    payload = torch.load(tmp_path/'run'/'best.pt', weights_only=True)
    assert payload['config']['target_transform']['mean'] == 13
    assert payload['config']['input_signal'] == 'bvp'
    assert payload['config']['split_protocol'] == 'subject_disjoint'
    assert payload['route'] == 'rppg'
    assert calls == ['train', 'val', 'test']
    assert (tmp_path/'run'/'test'/'predictions.csv').is_file()
