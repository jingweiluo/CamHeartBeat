import json
import numpy as np
import pytest

from respiration.experiment import WindowDataset, run_training, run_evaluation


def synthetic_index(tmp_path, fs=2, seconds=32):
    records = []
    t = np.arange(int(fs * seconds)) / fs
    for i, split in enumerate(('train', 'val', 'test')):
        folder = tmp_path / split
        folder.mkdir()
        resp = np.sin(2 * np.pi * .25 * t).astype('float32')
        np.save(folder / 'resp.npy', resp)
        np.save(folder / 'times.npy', t)
        np.save(folder / 'rppg.npy', (1+.2*resp)*np.sin(2*np.pi*.75*t))
        # Synthetic-only integration test: colored crop, not a real measurement.
        frames = np.tile((110+10*resp)[:,None,None,None], (1,128,128,3)).astype('uint8')
        np.save(folder / 'frames.npy', frames)
        records.append(dict(id=str(i), dataset='synthetic', subject=str(i),
            session='one', split=split, cache_dir=str(folder), fs=fs, n_frames=len(t)))
    path = tmp_path / 'index.json'
    path.write_text(json.dumps(dict(records=records)))
    return path


def test_training_never_reads_test_labels(tmp_path):
    path = synthetic_index(tmp_path)
    (tmp_path/'test'/'resp.npy').unlink()
    dataset = WindowDataset(path, 'train', route='rppg', window_s=32, stride_s=5)
    assert len(dataset) == 1
    assert abs(dataset.rows[0]['reference'] - 15) < .5


def test_missing_rppg_is_not_substituted_with_reference(tmp_path):
    path = synthetic_index(tmp_path)
    (tmp_path/'train'/'rppg.npy').unlink()
    with pytest.raises(ValueError, match='rppg'):
        WindowDataset(path, 'train', route='rppg', window_s=32, stride_s=5)


def test_contact_input_requires_bvp_and_never_uses_resp(tmp_path):
    path=synthetic_index(tmp_path)
    with pytest.raises(ValueError,match='bvp'):
        WindowDataset(path,'train','rppg',input_signal='bvp')
    contact=np.cos(np.arange(64)*.33)
    np.save(tmp_path/'train'/'bvp.npy',contact)
    ds=WindowDataset(path,'train','rppg',input_signal='bvp')
    from respiration.signals import standardize
    np.testing.assert_allclose(ds[0]['x'],standardize(contact),atol=1e-6)
    assert not ds.frontend_hashes


def test_normalized_training_uses_training_stats_only(tmp_path):
    import torch
    torch.set_num_threads(1)
    path=synthetic_index(tmp_path)
    t=np.arange(64)/2
    np.save(tmp_path/'val'/'resp.npy',np.sin(2*np.pi*.4*t))
    # A poisoned test reference must never be inspected by training.
    (tmp_path/'test'/'resp.npy').unlink()
    config=dict(route='rppg',index=str(path),output=str(tmp_path/'normalized'),
        normalize_rr=True,epochs=1,batch_size=1,device='cpu',lr=.001)
    best=run_training(config)
    saved=torch.load(best,map_location='cpu',weights_only=True)
    stats=saved['config']['target_transform']
    assert abs(stats['mean']-15)<.5 and stats['scale']==1.
    assert saved['config']['input_signal']=='rppg'


def test_cross_dataset_pretraining_preserves_split_guards(tmp_path):
    import torch
    from respiration.models import RRWaveNet
    torch.set_num_threads(1)
    path=synthetic_index(tmp_path)
    current=json.loads(path.read_text())
    for r in current['records']:
        r.update(split_protocol='session_disjoint',session_group=r['split'])
    path.write_text(json.dumps(current))
    initial=tmp_path/'public.pt'
    payload=dict(route='rppg',state_dict=RRWaveNet().state_dict(),
        config=dict(split_protocol='subject_disjoint',input_signal='bvp',
                    target_transform=dict(mean=16.,scale=3.)),
        splits=[dict(dataset='bidmc',subject='bidmc:s01',split='train')])
    torch.save(payload,initial)
    cfg=dict(route='rppg',index=str(path),output=str(tmp_path/'transfer'),init=str(initial),
        allow_cross_dataset_init=True,normalize_rr=True,epochs=1,batch_size=1,device='cpu')
    best=run_training(cfg)
    saved=torch.load(best,map_location='cpu',weights_only=True)
    assert saved['config']['pretraining_splits']==payload['splits']
    assert run_evaluation(best,path,tmp_path/'transfer_eval',device='cpu')['n_total']==1
    payload['splits'][0]['dataset']='synthetic'
    torch.save(payload,initial)
    cfg['output']=str(tmp_path/'forbidden')
    with pytest.raises(ValueError,match='dataset'):
        run_training(cfg)


def test_nested_pretraining_lineage_cannot_hide_current_dataset(tmp_path):
    import torch
    from respiration.models import RRWaveNet
    path=synthetic_index(tmp_path)
    initial=tmp_path/'nested.pt'
    torch.save(dict(route='rppg',state_dict=RRWaveNet().state_dict(),
        config=dict(pretraining_splits=[dict(dataset='synthetic',subject='2',split='train')]),
        splits=[dict(dataset='other',subject='else',split='train')]),initial)
    cfg=dict(route='rppg',index=str(path),output=str(tmp_path/'nested'),init=str(initial),
        allow_cross_dataset_init=True,epochs=1,device='cpu')
    with pytest.raises(ValueError,match='dataset|lineage'):
        run_training(cfg)


def test_rrwavenet_training_roundtrip(tmp_path):
    import torch
    torch.set_num_threads(1)
    path = synthetic_index(tmp_path)
    output = tmp_path / 'run'
    config = dict(route='rppg', index=str(path), output=str(output), window_s=32,
        stride_s=5, epochs=1, batch_size=1, patience=2, seed=42, lr=.001,
        device='cpu', low_bpm=6, high_bpm=36, num_workers=0)
    best = run_training(config)
    assert best.exists()
    result = run_evaluation(best, path, output/'evaluation', device='cpu')
    assert result['n_total'] == 1
    assert (output/'evaluation'/'predictions.csv').exists()


def test_window_rejects_mismatched_extraction_provenance(tmp_path):
    path = synthetic_index(tmp_path)
    np.save(tmp_path/'train'/'rppg.npy', np.ones(4))
    with pytest.raises(ValueError, match='length'):
        WindowDataset(path, 'train', route='rppg', window_s=32, stride_s=5)


def test_video_training_roundtrip(tmp_path):
    import torch
    torch.set_num_threads(1)
    path = synthetic_index(tmp_path, fs=1.25)
    output = tmp_path / 'video_run'
    config = dict(route='video', index=str(path), output=str(output), window_s=32,
        stride_s=5, epochs=1, batch_size=1, patience=2, seed=42, lr=.0001,
        device='cpu', low_bpm=6, high_bpm=36, num_workers=0)
    best = run_training(config)
    result = run_evaluation(best, path, output/'evaluation', device='cpu')
    assert result['n_total'] == 1


def test_evaluation_rejects_relabelled_training_subject(tmp_path):
    import torch
    torch.set_num_threads(1)
    path=synthetic_index(tmp_path)
    config=dict(route='rppg',index=str(path),output=str(tmp_path/'run'),
                window_s=32,stride_s=5,epochs=1,device='cpu',batch_size=1)
    best=run_training(config)
    payload=json.loads(path.read_text())
    payload['records'][0]['split']='test'
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError,match='overlap'):
        run_evaluation(best,path,tmp_path/'bad_evaluation',device='cpu')


def test_finetuning_rejects_validation_seen_in_initial_training(tmp_path):
    import torch
    from respiration.models import RRWaveNet
    path=synthetic_index(tmp_path)
    initial=tmp_path/'initial.pt'
    torch.save(dict(route='rppg',state_dict=RRWaveNet().state_dict(),
                    splits=[dict(subject='1',split='train')]),initial)
    config=dict(route='rppg',index=str(path),output=str(tmp_path/'finetune'),
                init=str(initial),window_s=32,stride_s=5,epochs=1,device='cpu')
    with pytest.raises(ValueError,match='validation'):
        run_training(config)


def test_physdrive_draft_does_not_claim_sync(tmp_path):
    from respiration.discovery import physdrive_manifest
    folder=tmp_path/'AMH1'/'AS'
    (folder/'Label').mkdir(parents=True)
    (folder/'RGB.mp4').touch()
    (folder/'Label'/'RESP.mat').touch()
    output=tmp_path/'manifest.json'
    assert physdrive_manifest(tmp_path,output,100,'resp')==1
    record=json.loads(output.read_text())['records'][0]
    assert record['subject']=='physdrive:AMH1'
    assert record['sync_confirmed'] is False


def test_derivative_reconstruction_preserves_time_alignment():
    from respiration.experiment import integrate_differences
    wave=np.array([3.,4.,2.,5.])
    difference=np.append(np.diff(wave),1000.)
    # Last difference is padding and must not influence any reconstructed sample.
    np.testing.assert_allclose(integrate_differences(difference),wave-wave[0])


def test_explicit_session_disjoint_training_and_evaluation(tmp_path):
    import torch
    torch.set_num_threads(1)
    path=synthetic_index(tmp_path)
    payload=json.loads(path.read_text())
    for row,group in zip(payload['records'],['AS','CS','CT']):
        row.update(subject='same_person',session=group,session_group=group,
                   split_protocol='session_disjoint')
    path.write_text(json.dumps(payload))
    output=tmp_path/'session_run'
    config=dict(route='rppg',index=str(path),output=str(output),window_s=32,stride_s=5,
                epochs=1,batch_size=1,device='cpu',selection_metric='rr_penalized_mae')
    best=run_training(config)
    history=json.loads((output/'history.json').read_text())
    assert 'val_rr_penalized_mae' in history[0]
    result=run_evaluation(best,path,output/'test',device='cpu')
    assert result['n_total']==1
    saved=torch.load(best,map_location='cpu',weights_only=True)
    assert saved['config']['split_protocol']=='session_disjoint'
    assert saved['val_score']==history[0]['val_rr_penalized_mae']
    # Renaming the test recording to a fitted session must still be rejected.
    payload['records'][2]['session_group']='AS'
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError,match='split|overlap'):
        run_evaluation(best,path,output/'bad_test',device='cpu')
