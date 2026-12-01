"""Controlled diagnostics; original RESP labels stay immutable and unvalidated.

Common training-input eligibility is computed on train/val only. Every original
reference-valid test window is retained, with missing/flat input scored as an
invalid prediction rather than silently removing the window.
"""
from pathlib import Path
import json
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset
from scipy.signal import resample_poly

from .models import RRWaveNet, load_checkpoint_strict
from .visual_rr import VisualRRHead
from .objectives import fit_target_transform, rebase_rr_head
from .scoring import comparison_metrics


VARIANTS = {
    'bvp_scratch': ('bvp',False), 'bvp_bidmc': ('bvp',True),
    'rppg_scratch': ('rppg',False), 'rppg_bidmc': ('rppg',True),
    'visual_short': ('visual_short',False), 'visual_long': ('visual_long',False)}


def usable(x):
    x=np.asarray(x)
    return bool(x.size and np.isfinite(x).all() and np.std(x)>1e-8)


def signal_window(row, signal):
    path=Path(row['cache_dir'])/(signal+'.npy')
    if not path.is_file():return None
    x=np.load(path,mmap_mode='r',allow_pickle=False)
    if row['stop']>len(x):return None
    return np.asarray(x[row['start']:row['stop']],dtype=np.float32)


def common_training_rows(rows):
    kept,rejected=[],[]
    for row in rows:
        failures=[]
        for signal in ('bvp','rppg'):
            x=signal_window(row,signal)
            if x is None or not usable(x):failures.append(signal)
        if failures:rejected.append(dict(row,reason='missing_or_flat_common_training_input',signals=failures))
        else:kept.append(row)
    if not kept:raise ValueError('No common usable training/validation windows')
    return kept,rejected


def fit_visual_stats(rows):
    total,squared,count=np.zeros(64),np.zeros(64),0
    for row in rows:
        x=signal_window(row,'visual_features')
        if x is None or x.shape!=(row['stop']-row['start'],64) or not np.isfinite(x).all():
            raise ValueError('Invalid training visual features')
        x=x.astype(np.float64);total+=x.sum(0);squared+=(x*x).sum(0);count+=len(x)
    mean=total/count;scale=np.sqrt(np.maximum(0,squared/count-mean*mean))
    return dict(mean=mean.tolist(),scale=np.where(scale>1e-8,scale,1.).tolist(),
                fitted_on='train_only',n_frames=count)


class ControlDataset(Dataset):
    def __init__(self,rows,kind,target,visual_stats=None,ablation=None):
        if ablation not in (None,'zero','time_permuted'):raise ValueError('Unknown ablation')
        self.rows,self.kind,self.target,self.stats,self.ablation=rows,kind,target,visual_stats,ablation

    def __len__(self):return len(self.rows)

    def __getitem__(self,i):
        row=self.rows[i];n=row['stop']-row['start']
        if self.kind.startswith('visual'):
            x=signal_window(row,'visual_features')
            valid=x is not None and x.shape==(n,64) and np.isfinite(x).all()
            if not valid:x=np.zeros((n,64),dtype=np.float32)
            x=(x-np.asarray(self.stats['mean'],dtype=np.float32))/np.asarray(self.stats['scale'],dtype=np.float32)
            if self.kind=='visual_long':
                x=resample_poly(x,1,15,axis=0).astype(np.float32) # anti-alias -> 2 Hz
            x=x.T.copy()
            axis=1
        else:
            x=signal_window(row,self.kind);valid=x is not None and usable(x)
            x=(x-x.mean())/x.std() if valid else np.zeros(n,dtype=np.float32)
            axis=0
        if self.ablation=='zero':x=np.zeros_like(x)
        elif self.ablation=='time_permuted':
            x=np.take(x,np.random.default_rng(42+i).permutation(x.shape[axis]),axis=axis)
        y=(row['reference']-self.target['mean'])/self.target['scale']
        return dict(x=torch.from_numpy(np.asarray(x,dtype=np.float32).copy()),
                    y=torch.tensor(y,dtype=torch.float32),valid=bool(valid),index=i)


class LongVisualHead(nn.Module):
    """2-Hz latent sequence, receptive field 125 samples (62.5s); 32s input."""
    def __init__(self):
        super().__init__()
        self.project=nn.Conv1d(64,32,1)
        self.blocks=nn.ModuleList([nn.Sequential(nn.Conv1d(32,32,5,padding=2*d,dilation=d),
                   nn.GroupNorm(4,32),nn.GELU()) for d in (1,2,4,8,16)])
        self.output=nn.Sequential(nn.Linear(64,32),nn.GELU(),nn.Linear(32,1))

    def forward(self,x):
        x=self.project(x)
        for block in self.blocks:x=x+block(x)
        return self.output(torch.cat((x.mean(-1),x.std(-1,correction=0)),1)).squeeze(-1)


def make_model(kind):
    if kind in ('rppg','bvp'):return RRWaveNet()
    if kind=='visual_short':return VisualRRHead()
    if kind=='visual_long':return LongVisualHead()
    raise ValueError('Unknown model kind')


def initialize_bidmc(model,path,target):
    payload=torch.load(path,map_location='cpu',weights_only=True)
    lineage=payload.get('splits',[])+payload.get('config',{}).get('pretraining_splits',[])
    if payload.get('route')!='rppg' or not lineage or any(r.get('dataset')!='bidmc' for r in lineage):
        raise ValueError('Initialization must have explicit dataset-disjoint BIDMC lineage')
    load_checkpoint_strict(model,payload['state_dict'])
    rebase_rr_head(model.head[-1],payload['config'].get('target_transform'),target)


@torch.inference_mode()
def predict(model,dataset,device,batch_size=32):
    from torch.utils.data import DataLoader
    model.eval();rows=[]
    for batch in DataLoader(dataset,batch_size=batch_size,shuffle=False,num_workers=0):
        values=(model(batch['x'].to(device))*dataset.target['scale']+dataset.target['mean']).cpu().numpy()
        for i,value,valid in zip(batch['index'],values,batch['valid']):
            value=float(value) if bool(valid) else float('nan')
            rows.append(dict(dataset.rows[int(i)],prediction=value,quality=bool(np.isfinite(value) and 6<=value<=36)))
    return rows


def diagnostics(rows):
    out=[]
    for subject in sorted({r['subject'] for r in rows}):
        rs=[r for r in rows if r['subject']==subject and np.isfinite(r['prediction'])]
        p,y=(np.asarray([r[k] for r in rs]) for k in ('prediction','reference'))
        out.append(dict(subject=subject,n_finite=len(rs),prediction_mean=float(p.mean()) if len(p) else None,
            prediction_std=float(p.std()) if len(p) else None,reference_std=float(y.std()) if len(y) else None,
            near_constant=bool(p.std()<.1) if len(p) else None,
            pearson=float(np.corrcoef(p,y)[0,1]) if len(p)>1 and p.std()>1e-10 and y.std()>1e-10 else None))
    return out


def synthetic_ppg(seed,count):
    """Independent HR/RR/phase/noise, strong known BW+AM+FM positive control."""
    rng=np.random.default_rng(seed);t=np.arange(960)/30
    rates=rng.uniform(8,34,count);signals=[]
    for rr in rates:
        phase=rng.uniform(0,2*np.pi);resp=np.sin(2*np.pi*(rr/60)*t+phase)
        hr=rng.uniform(55,105)/60
        heart_phase=2*np.pi*hr*t+.18*(hr/(rr/60))*np.sin(2*np.pi*(rr/60)*t+phase)+rng.uniform(0,2*np.pi)
        pulse=np.sin(heart_phase)+.2*np.sin(2*heart_phase+.3)
        x=(1+.4*resp)*pulse+.45*resp+rng.normal(0,.025,len(t))
        signals.append((x-x.mean())/x.std())
    return np.asarray(signals,dtype=np.float32),rates.astype(np.float32)
