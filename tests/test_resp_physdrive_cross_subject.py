from collections import Counter
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.run_physdrive_cross_subject import make_folds, prepare_record, diagnostics


def test_subject_folds_keep_exposed_subject_training_and_test_each_other_person_once():
    subjects = ['AFH1'] + [f'person_{i:02d}' for i in range(47)]
    plans = make_folds(subjects)
    assert plans == make_folds(list(reversed(subjects)))
    assert Counter(s for f in plans for s in f['test']) == Counter(subjects[1:])
    for fold in plans:
        assert 'AFH1' in fold['train']
        sets = [set(fold[k]) for k in ('train','val','test')]
        assert set.union(*sets) == set(subjects)
        assert not (sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2])
        assert len(fold['test']) >= 9 and len(fold['val']) >= 9


def test_aligned_preparation_preserves_rgb_label_indices_and_shared_forward(tmp_path):
    import cv2
    from scipy.io import savemat
    raw=tmp_path/'release';source=raw/'aligned/S_A1'
    (source/'Align').mkdir(parents=True);(source/'gt').mkdir()
    meta=dict(frames=961,label_lengths={'RESP':960},fps=30,color_space='RGB')
    (source/'metadata.json').write_text(json.dumps(meta))
    image=np.full((128,128,3),[11,22,33],dtype=np.uint8)
    ok,data=cv2.imencode('.png',image);assert ok
    for i in range(961):(source/'Align'/f'{10000+i}.png').write_bytes(data.tobytes())
    savemat(source/'gt/RESP.mat',{'RESP':np.arange(960,dtype=float)[None]})
    class Extractor:
        def __init__(self):self.model=SimpleNamespace(ConvBlockLast=torch.nn.Identity());self.calls=0
        def predict(self,frames):
            self.calls+=1
            assert len(frames)==960
            for _ in range(2):self.model.ConvBlockLast(torch.ones(1,64,640))
            return np.arange(960,dtype='float32')
    ext=Extractor()
    row=dict(record_id='S_A1',aligned_prefix='aligned/S_A1',subject_id='S',session_id='A1',night=False)
    record=prepare_record(raw,row,tmp_path/'experiment',ext,'checkpoint-hash')
    folder=tmp_path/'experiment/cache/S_A1'
    assert record['n_frames']==960 and record['provenance']['discarded_frame_tail']==1
    np.testing.assert_array_equal(np.load(folder/'frames.npy',mmap_mode='r')[0,0,0],[33,22,11])
    np.testing.assert_array_equal(np.load(folder/'resp.npy'),np.arange(960))
    np.testing.assert_allclose(np.load(folder/'visual_features.npy'),1.)
    np.testing.assert_array_equal(np.load(folder/'rppg.npy'),np.arange(960))
    assert prepare_record(raw,row,tmp_path/'experiment',ext,'checkpoint-hash')==record
    assert ext.calls==1
    with pytest.raises(ValueError,match='provenance'):
        prepare_record(raw,row,tmp_path/'experiment',ext,'different-checkpoint')


def test_diagnostic_distinguishes_constant_predictions_from_reference_variation():
    rows=[dict(subject='s',prediction=20.,reference=y) for y in [10.,20.,30.]]
    d=diagnostics(rows)[0]
    assert d['near_constant'] and d['prediction_std']==0
    assert d['reference_std']>0 and d['pearson'] is None
