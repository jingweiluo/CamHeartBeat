"""Untrained modulation baselines, distinct from the full RRest toolbox."""
import numpy as np
from scipy.signal import butter, find_peaks, hilbert, sosfiltfilt

from .signals import estimate_rr


def modulation_rr(wave,fs,method='am',low_bpm=6,high_bpm=36):
    wave=np.asarray(wave,dtype=float)
    if fs <= 7 or not np.isfinite(wave).all() or wave.std()<1e-10:
        return float('nan')
    pulse=sosfiltfilt(butter(3,[.7,3.],btype='bandpass',fs=fs,output='sos'),wave)
    if method=='am':
        respiratory=np.abs(hilbert(pulse))
    elif method=='fm':
        peaks,_=find_peaks(pulse,distance=fs/3,prominence=.3*pulse.std())
        if len(peaks)<5:
            return float('nan')
        midpoint=(peaks[1:]+peaks[:-1])/(2*fs)
        # Restrict to observed beat interval support; do not extrapolate edges.
        target=np.arange(np.ceil(midpoint[0]*fs),np.floor(midpoint[-1]*fs)+1)/fs
        respiratory=np.interp(target,midpoint,1/(np.diff(peaks)/fs))
    else:
        raise ValueError('Expected am or fm')
    return estimate_rr(respiratory,fs,low_bpm,high_bpm)


def run_baseline(index,output,method='median',split='test',window_s=32,stride_s=5,
                 low_bpm=6,high_bpm=36,datasets=None):
    from .experiment import WindowDataset, write_results
    dataset=WindowDataset(index,split,'rppg',window_s,stride_s,low_bpm,high_bpm,datasets)
    if method=='median':
        train=WindowDataset(index,'train','rppg',window_s,stride_s,low_bpm,high_bpm,datasets)
        constant=float(np.median([r['reference'] for r in train.rows]))
    rows=[]
    for row in dataset.rows:
        if method=='median':
            prediction=constant
        else:
            from pathlib import Path
            wave=np.load(Path(row['cache_dir'])/'rppg.npy',mmap_mode='r')[row['start']:row['stop']]
            prediction=modulation_rr(wave,row['fs'],method,low_bpm,high_bpm)
        rows.append(dict(row,prediction=prediction,quality=bool(np.isfinite(prediction))))
    return write_results(output,rows,dataset.rejected)
