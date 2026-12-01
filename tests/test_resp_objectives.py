import numpy as np
import pytest
import torch


def test_train_target_transform_roundtrip_and_constant_floor():
    import respiration.objectives as o
    assert callable(getattr(o,'fit_target_transform',None)), 'missing train-only RR transform'
    stats=o.fit_target_transform([10.,20.,30.])
    x=torch.tensor([10.,20.,30.])
    np.testing.assert_allclose(o.decode_rr(o.encode_rr(x,stats),stats),x)
    assert stats['mean']==20.
    assert o.fit_target_transform([12.,12.])['scale']==1.
    with pytest.raises(ValueError):o.fit_target_transform([float('nan')])


def test_waveform_spectral_loss_prefers_correct_frequency_with_gradients():
    import respiration.objectives as o
    assert callable(getattr(o,'respiratory_objective',None)), 'missing waveform/spectral objective'
    t=torch.arange(960)/30
    y=torch.sin(2*torch.pi*.25*t)[None]
    target=torch.cat([y[:,1:]-y[:,:-1],torch.zeros(1,1)],dim=1)
    wrong=torch.sin(2*torch.pi*.45*t)[None]
    wrong=torch.cat([wrong[:,1:]-wrong[:,:-1],torch.zeros(1,1)],dim=1).requires_grad_()
    right=o.respiratory_objective(target,target,fs=30,correlation_weight=1,spectral_weight=1)
    bad=o.respiratory_objective(wrong,target,fs=30,correlation_weight=1,spectral_weight=1)
    assert float(bad)>float(right)+.1
    bad.backward()
    assert torch.isfinite(wrong.grad).all() and wrong.grad.abs().sum()>0
    terminal=target.clone();terminal[:,-1]=1e6
    assert torch.allclose(right,o.respiratory_objective(terminal,target,fs=30,correlation_weight=1,spectral_weight=1))


def test_flat_output_objective_has_nonzero_finite_gradient():
    from respiration.objectives import respiratory_objective
    t=torch.arange(960)/30
    y=torch.sin(2*torch.pi*.2*t)[None]
    d=torch.cat([torch.diff(y,dim=1),torch.zeros(1,1)],dim=1)
    pred=torch.zeros_like(d,requires_grad=True)
    loss=respiratory_objective(pred,d,fs=30,correlation_weight=1,spectral_weight=1)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(pred.grad).all()
    assert pred.grad.abs().sum()>0


def test_rebase_head_preserves_physical_rate():
    import respiration.objectives as o
    assert callable(getattr(o,'rebase_rr_head',None))
    layer=torch.nn.Linear(3,1)
    x=torch.randn(4,3)
    before=o.decode_rr(layer(x),dict(mean=15.,scale=4.))
    o.rebase_rr_head(layer,dict(mean=15.,scale=4.),dict(mean=30.,scale=2.))
    torch.testing.assert_close(o.decode_rr(layer(x),dict(mean=30.,scale=2.)),before)
