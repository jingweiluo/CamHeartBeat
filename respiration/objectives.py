"""Optional research objectives; legacy training remains the default."""
import numpy as np
import torch
from torch.nn import functional as F


def fit_target_transform(training_references):
    values=np.asarray(training_references,dtype=float)
    if values.ndim!=1 or not values.size or not np.isfinite(values).all():
        raise ValueError('Finite nonempty training references required')
    return dict(mean=float(values.mean()),scale=float(max(1.,values.std())),
                fitted_on='train_only',n=len(values))


def encode_rr(values,stats):
    return (values-stats['mean'])/stats['scale']


def decode_rr(values,stats):
    return values*stats['scale']+stats['mean']


@torch.no_grad()
def rebase_rr_head(layer,old_stats,new_stats):
    old_stats=old_stats or dict(mean=0.,scale=1.)
    new_stats=new_stats or dict(mean=0.,scale=1.)
    factor=old_stats['scale']/new_stats['scale']
    layer.weight.mul_(factor)
    layer.bias.mul_(factor).add_((old_stats['mean']-new_stats['mean'])/new_stats['scale'])


def reconstruct(differences):
    # Terminal difference is padding, never an observed transition.
    return torch.cat([torch.zeros_like(differences[:,:1]),
                      torch.cumsum(differences[:,:-1],dim=1)],dim=1)


def respiratory_objective(prediction,target,fs=30,correlation_weight=0.,
                          spectral_weight=0.,low_bpm=6,high_bpm=36):
    loss=F.mse_loss(prediction[:,:-1],target[:,:-1])
    if not (correlation_weight or spectral_weight):
        return loss
    pred,truth=reconstruct(prediction),reconstruct(target)
    # Remove integration drift using a fixed least-squares linear detrend.
    t=torch.linspace(-1,1,pred.shape[1],device=pred.device,dtype=pred.dtype)
    def detrend(x):
        x=x-x.mean(dim=1,keepdim=True)
        return x-(x*t).sum(dim=1,keepdim=True)/t.square().sum()*t
    pred,truth=detrend(pred),detrend(truth)
    if correlation_weight:
        corr=(pred*truth).sum(dim=1)/(pred.square().sum(dim=1).add(1e-6).sqrt()
                                            *truth.square().sum(dim=1).add(1e-6).sqrt())
        loss=loss+float(correlation_weight)*(1-corr).mean()
    if spectral_weight:
        nfft=max(1024,2**int(np.ceil(np.log2(pred.shape[1]))))
        freq=torch.fft.rfftfreq(nfft,d=1/float(fs),device=pred.device)*60
        mask=(freq>=low_bpm)&(freq<=high_bpm)
        if int(mask.sum())<2:
            raise ValueError('Too few in-band spectral bins')
        window=torch.hann_window(pred.shape[1],device=pred.device,dtype=pred.dtype)
        def distribution(x):
            power=torch.fft.rfft(x*window,n=nfft).abs().square()[:,mask]+1e-8
            return power/power.sum(dim=1,keepdim=True)
        p,q=distribution(pred),distribution(truth)
        divergence=(q*(q.log()-p.log())).sum(dim=1).mean()
        loss=loss+float(spectral_weight)*divergence
    return loss
