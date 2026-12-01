from pathlib import Path
import numpy as np
import pytest
import torch

from respiration.control_study import (synthetic_ppg,ControlDataset,common_training_rows,
    LongVisualHead,initialize_bidmc,make_model)
from respiration.signals import estimate_rr


def row(folder):
    return dict(id='record',dataset='synthetic',subject='person',session='s',
                start=0,stop=960,reference=18.,cache_dir=str(folder))


def test_synthetic_known_modulation_and_split_independence():
    a,y=synthetic_ppg(101,16);b,z=synthetic_ppg(202,16)
    assert a.shape==(16,960) and np.isfinite(a).all()
    assert not np.array_equal(a,b) and not np.array_equal(y,z)
    np.testing.assert_allclose(a.mean(1),0,atol=1e-6)
    for x,rr in zip(a,y):
        from scipy.signal import butter,sosfiltfilt
        slow=sosfiltfilt(butter(3,[.1,.6],btype='bandpass',fs=30,output='sos'),x)
        # Strong BW signal is an explicit positive control, not hidden RR labels.
        assert abs(estimate_rr(slow,30)-rr)<1.5


def test_invalid_contact_input_does_not_disappear_from_test(tmp_path):
    np.save(tmp_path/'rppg.npy',np.sin(np.arange(960)))
    np.save(tmp_path/'bvp.npy',np.zeros(960))
    records=[row(tmp_path)]
    with pytest.raises(ValueError,match='No common'):
        common_training_rows(records)
    data=ControlDataset(records,'bvp',dict(mean=20,scale=2))
    assert len(data)==1 and not data[0]['valid']
    assert data[0]['x'].shape==(960,) and data[0]['y']==-1
    np.save(tmp_path/'bvp.npy',np.sin(np.arange(900)))
    assert not data[0]['valid'] # no padding/extrapolation of observed signal


def test_visual_downsampling_and_ablation_keep_reference_and_shape(tmp_path):
    x=np.sin(2*np.pi*.25*np.arange(960)/30)
    np.save(tmp_path/'visual_features.npy',np.repeat(x[:,None],64,1))
    stats=dict(mean=[0]*64,scale=[1]*64)
    data=ControlDataset([row(tmp_path)],'visual_long',dict(mean=20,scale=2),stats)
    item=data[0];assert item['x'].shape==(64,64) and item['valid']
    zero=ControlDataset(data.rows,'visual_long',data.target,stats,'zero')[0]
    assert torch.count_nonzero(zero['x'])==0 and zero['y']==item['y']
    perm=ControlDataset(data.rows,'visual_long',data.target,stats,'time_permuted')[0]
    np.testing.assert_allclose(np.sort(item['x'][0]),np.sort(perm['x'][0]))


def test_long_head_finite_backward_and_foreign_initialization_rejected(tmp_path):
    model=LongVisualHead();x=torch.randn(3,64,64)
    y=model(x);assert y.shape==(3,) and torch.isfinite(y).all()
    y.sum().backward();assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    path=tmp_path/'bad.pt'
    torch.save(dict(route='rppg',splits=[dict(dataset='physdrive')]),path)
    with pytest.raises(ValueError,match='dataset-disjoint'):
        initialize_bidmc(make_model('rppg'),path,dict(mean=20,scale=2))
