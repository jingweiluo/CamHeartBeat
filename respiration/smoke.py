"""Small synthetic functional checks; these are not physiological benchmarks."""
from pathlib import Path

import numpy as np
import torch

from .experiment import run_training,run_evaluation,write_json


def run_smoke(output,device='cpu'):
    output=Path(output).resolve()
    if output.exists():
        raise ValueError('Use a new smoke directory to avoid overwriting prior results')
    output.mkdir(parents=True)
    torch.set_num_threads(1)
    # Deliberately tiny test rate permits cheap 32s waveform and full gradient tests.
    # Real preprocessing/extraction is 30Hz and is tested separately.
    fs=1.25
    t=np.arange(40)/fs
    records=[]
    for i,split in enumerate(('train','val','test')):
        folder=output/'cache'/split
        folder.mkdir(parents=True)
        resp=np.sin(2*np.pi*.25*t+.1*i).astype('float32')
        frames=np.tile((120+10*resp)[:,None,None,None],(1,128,128,3)).astype('uint8')
        np.save(folder/'frames.npy',frames)
        np.save(folder/'resp.npy',resp)
        np.save(folder/'rppg.npy',(1+.2*resp)*np.sin(2*np.pi*.4*t))
        np.save(folder/'times.npy',t)
        records.append(dict(id=str(i),dataset='synthetic',subject=str(i),session='functional',
            split=split,cache_dir=str(folder),fs=fs,n_frames=len(t)))
    index=output/'index.json'
    write_json(index,dict(records=records,synthetic_only=True))
    results={}
    for route in ('rppg','video'):
        config=dict(route=route,index=str(index),output=str(output/route),window_s=32,stride_s=5,
            epochs=1,batch_size=1,lr=.001 if route=='rppg' else .0001,
            seed=42,device=device,num_workers=0,frame_depth=20,low_bpm=6,high_bpm=36)
        checkpoint=run_training(config)
        result=run_evaluation(checkpoint,index,output/route/'evaluation',device=device)
        results[route]=dict(checkpoint_written=checkpoint.exists(),reloaded_evaluated=True,
            n_windows=result['n_total'],synthetic_only=True)
    write_json(output/'functional_summary.json',dict(synthetic_only=True,results=results,
        note='No real accuracy conclusion. Synthetic 1.25Hz inputs test interfaces/gradients/checkpoints only.'))
    return results
