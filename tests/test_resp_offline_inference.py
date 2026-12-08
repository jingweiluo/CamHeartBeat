import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
pytest.importorskip("torch")
import torch

from respiration.models import RRWaveNet
from respiration.visual_rr import VisualRRHead
from respiration.inference import RRHead,predict_windows,extract_representations,infer_video,infer_rppg


@pytest.fixture(scope='module')
def heads(tmp_path_factory):
    folder=tmp_path_factory.mktemp('offline_heads')
    torch.set_num_threads(1)
    r=RRWaveNet()
    with torch.no_grad():r.head[-1].weight.zero_();r.head[-1].bias.zero_()
    rp=folder/'rppg.pt'
    torch.save(dict(state_dict=r.state_dict(),config=dict(kind='rppg',target=dict(mean=20.,scale=2.))),rp)
    v=VisualRRHead()
    with torch.no_grad():
        for p in v.parameters():p.zero_()
    vp=folder/'visual.pt'
    torch.save(dict(state_dict=v.state_dict(),config=dict(kind='visual_short',target=dict(mean=18.,scale=2.),
        visual_stats=dict(mean=[0.]*64,scale=[1.]*64))),vp)
    return rp,vp


def test_label_free_rppg_windows_and_invalid_input_are_retained(heads,tmp_path):
    head=RRHead(heads[0],'cpu')
    signal=np.sin(np.arange(1260)/5).astype('float32')
    rows=predict_windows(head,signal,30,5)
    assert [r['start'] for r in rows]==[0,150,300]
    assert all(r['rr_bpm']==20 and r['valid'] for r in rows)
    bad=predict_windows(head,np.zeros(960),30)
    assert len(bad)==1 and bad[0]['rr_bpm'] is None and not bad[0]['valid']
    with pytest.raises(ValueError,match='30Hz'):predict_windows(head,signal,25)
    with pytest.raises(ValueError,match='At least'):predict_windows(head,signal[:959])
    path=tmp_path/'rppg.npy';np.save(path,signal)
    result=infer_rppg(SimpleNamespace(checkpoint=heads[0],device='cpu',input=path,fs=30,stride_s=5,output=tmp_path/'result'))
    assert result['n_windows']==3
    saved=json.loads((tmp_path/'result/predictions.json').read_text(encoding='utf-8'))
    assert saved['provenance']['route']=='rppg_to_RR'
    assert not any('reference' in r for r in saved['rows'])


def test_visual_head_uses_training_stats_and_rejects_wrong_checkpoints(heads,tmp_path):
    head=RRHead(heads[1],'cpu')
    row=head.predict_window(np.ones((960,64),dtype='float32'))
    assert row['rr_bpm']==18 and row['valid']
    with pytest.raises(ValueError,match='Expected'):head.predict_window(np.ones(960))
    path=tmp_path/'contact.pt'
    torch.save(dict(config=dict(kind='bvp'),state_dict={}),path)
    with pytest.raises(ValueError,match='contact-BVP'):RRHead(path,'cpu')
    with pytest.raises(FileNotFoundError):RRHead(tmp_path/'missing.pt','cpu')


def test_explicit_short_window_uses_weights_without_altering_trained_length(heads):
    windows = (np.sin(np.arange(160) / 5), np.ones((160, 64)))
    for checkpoint, window, estimate in zip(heads, windows, (20, 18)):
        head = RRHead(checkpoint, 'cpu')
        with pytest.raises(ValueError, match='Expected'):
            head.predict_window(window)
        prediction = head.predict_window(window, window_frames=160)
        assert prediction['rr_bpm'] == estimate and prediction['valid']
        assert head.window_s == 32


def test_shared_extraction_keeps_scalar_wave_out_of_visual_features():
    class Extractor:
        def __init__(self):self.model=SimpleNamespace(ConvBlockLast=torch.nn.Identity());self.calls=0
        def predict(self,frames):
            self.calls+=1
            self.model.ConvBlockLast(torch.ones(1,64,640))
            self.model.ConvBlockLast(torch.full((1,64,640),3.))
            return np.full(len(frames),999.,dtype='float32')
    ext=Extractor()
    wave,features=extract_representations(ext,np.empty((960,1)))
    assert ext.calls==1 and not ext.model.ConvBlockLast._forward_pre_hooks
    np.testing.assert_allclose(wave,999)
    np.testing.assert_allclose(features[:320],1)
    np.testing.assert_allclose(features[320:640],2)
    np.testing.assert_allclose(features[640:],3)


def test_video_cli_uses_local_checkpoints_and_laptop_safe_default():
    from respiration.__main__ import parser
    from respiration.inference_paths import DEFAULT_FRONTEND, DEFAULT_RPPG, DEFAULT_VISUAL

    args=parser().parse_args(['infer-video','--video','v.mp4','--output','out','--assume-uniform-time'])
    assert args.device=='cpu' and args.route=='both'
    assert Path(args.frontend) == DEFAULT_FRONTEND
    assert Path(args.rppg_checkpoint) == DEFAULT_RPPG
    assert Path(args.visual_checkpoint) == DEFAULT_VISUAL
    assert all(path.is_file() for path in (DEFAULT_FRONTEND, DEFAULT_RPPG, DEFAULT_VISUAL))
    args=parser().parse_args(['infer-rppg','--input','rppg.npy','--fs','30','--output','out'])
    assert Path(args.checkpoint) == DEFAULT_RPPG


def test_frontend_context_requires_training_provenance_or_explicit_settings():
    from respiration.inference import resolve_frontend_context
    unknown = SimpleNamespace(config={})
    known = SimpleNamespace(config=dict(chunk_frames=160, stride_frames=80))
    with pytest.raises(ValueError, match='provenance'):
        resolve_frontend_context([unknown])
    assert resolve_frontend_context([unknown], 640, 320) == (640, 320)
    assert resolve_frontend_context([known]) == (160, 80)
    with pytest.raises(ValueError, match='mismatch'):
        resolve_frontend_context([known], 640, 320)
    with pytest.raises(ValueError, match='provenance'):
        resolve_frontend_context([known, unknown])
    with pytest.raises(ValueError, match='separately'):
        resolve_frontend_context([known, SimpleNamespace(config=dict(chunk_frames=640, stride_frames=320))])
    conflicting = SimpleNamespace(config=dict(chunk_frames=160, stride_frames=80,
        feature_provenance=dict(chunk_frames=640, stride_frames=320)))
    with pytest.raises(ValueError, match='mismatch'):
        resolve_frontend_context([conflicting])


def test_frontend_hash_uses_checkpoint_provenance_or_explicit_value():
    from respiration.inference import resolve_frontend_signature
    first, second = 'a' * 64, 'b' * 64
    visual = SimpleNamespace(config=dict(feature_provenance=dict(checkpoint_sha256=first)))
    unknown = SimpleNamespace(config={})
    assert resolve_frontend_signature([visual]) == first
    with pytest.raises(ValueError, match='provenance'):
        resolve_frontend_signature([unknown])
    assert resolve_frontend_signature([unknown], second) == second
    with pytest.raises(ValueError, match='mismatch'):
        resolve_frontend_signature([visual], second)
    conflicting = SimpleNamespace(config=dict(frontend_hashes=[first],
        feature_provenance=dict(checkpoint_sha256=second)))
    with pytest.raises(ValueError, match='mismatch'):
        resolve_frontend_signature([conflicting])


def test_utf8_json_provenance_and_control_reader(tmp_path,monkeypatch,capsys):
    from scripts.run_physdrive_controls import read_json
    config=tmp_path/'config.json'
    config.write_text(json.dumps({'checkpoint':'中文权重.pth'},ensure_ascii=False),encoding='utf-8')
    assert read_json(config)['checkpoint']=='中文权重.pth'
    import respiration.__main__ as cli
    import respiration.data as data
    import respiration.models as models
    import respiration.experiment as experiment
    np.save(tmp_path/'rppg.npy',np.arange(20))
    (tmp_path/'rppg_provenance.json').write_text(json.dumps(
        dict(checkpoint_sha256='known',checkpoint='中文权重.pth'),ensure_ascii=False),encoding='utf-8')
    monkeypatch.setattr(data,'load_index',lambda path:[dict(fs=30,cache_dir=str(tmp_path),id='existing')])
    monkeypatch.setattr(models,'RhythmFormerExtractor',lambda *args:object())
    monkeypatch.setattr(experiment,'sha256',lambda path:'known')
    monkeypatch.setattr('sys.argv',['respiration','extract','--index','unused','--checkpoint','unused','--device','cpu'])
    cli.main()
    assert 'Keeping existing' in capsys.readouterr().out


def test_both_routes_run_on_unlabelled_video_and_cleanup_mmap(heads,tmp_path,monkeypatch):
    import cv2
    import respiration.inference as inference
    path=tmp_path/'face.avi'
    writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'MJPG'),30,(128,128))
    assert writer.isOpened()
    for i in range(960):writer.write(np.full((128,128,3),i%200,dtype=np.uint8))
    writer.release()
    front=tmp_path/'frontend.pth';front.write_bytes(b'fake frontend for plumbing test')
    monkeypatch.setattr(inference,'OFFICIAL_FRONTEND_SHA256',hashlib.sha256(front.read_bytes()).hexdigest())
    monkeypatch.setattr(inference,'RhythmFormerExtractor',lambda *args: object())
    def features(extractor,frames,chunk,stride):
        assert frames.shape==(960,128,128,3) and frames.dtype==np.uint8
        assert (chunk, stride) == (640, 320)
        return np.sin(np.arange(960)/5).astype('float32'),np.ones((960,64),dtype='float32')
    monkeypatch.setattr(inference,'extract_representations',features)
    args=SimpleNamespace(assume_uniform_time=True,output=tmp_path/'out',route='both',
        rppg_checkpoint=heads[0],visual_checkpoint=heads[1],frontend=front,video=path,
        device='cpu',face_crop=True,fps=None,stride_s=5,frontend_chunk=640,frontend_stride=320,
        frontend_sha256=hashlib.sha256(front.read_bytes()).hexdigest())
    result=infer_video(args)
    assert result['n_windows']==1
    saved=json.loads((tmp_path/'out/predictions.json').read_text(encoding='utf-8'))
    assert saved['rows'][0]['rppg_rr_bpm']==20 and saved['rows'][0]['visual_rr_bpm']==18
    assert saved['provenance']['shared_forward']
    assert not saved['provenance']['visual_head_receives_scalar_rppg']
    with pytest.raises(FileExistsError):infer_video(args)
