"""Read-only diagnostics of a completed RR run; never relabel or train models."""
import argparse
import csv
import json
from pathlib import Path
import sys
from collections import Counter
from datetime import datetime

import numpy as np
from scipy.signal import detrend, periodogram, butter, sosfiltfilt, correlate
from scipy.io import loadmat

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from respiration.signals import estimate_rr
from respiration.experiment import write_json


def summarize(values):
    x=np.asarray(values,dtype=float);x=x[np.isfinite(x)]
    return dict(n=len(x),mean=float(np.mean(x)),std=float(np.std(x)),
                quantiles=np.percentile(x,[0,5,25,50,75,95,100]).tolist()) if len(x) else dict(n=0)


def window_diagnostics(wave,fs=30):
    x=np.asarray(wave,dtype=float)
    if not np.isfinite(x).all():return dict(reason='nonfinite')
    if np.std(x)<1e-10:return dict(reason='flat')
    x=detrend(x)
    if np.std(x)<1e-10:return dict(reason='linear_only')
    f,p=periodogram(x,fs,window='hann',nfft=max(4096,4*len(x)))
    peak=float(f[1:][np.argmax(p[1:])]*60)
    band=(f>=.1)&(f<=.6)
    candidate=float(f[band][np.argmax(p[band])]*60)
    ratio=float(p[band].sum()/p[1:].sum())
    filtered=sosfiltfilt(butter(3,[.1,.6],btype='bandpass',fs=fs,output='sos'),x)
    ff,pp=periodogram(filtered,fs,window='hann',nfft=4096)
    keep=(ff>=.1)&(ff<=.6)
    band_after=float(ff[keep][np.argmax(pp[keep])]*60)
    old=estimate_rr(wave,fs,6,36)
    reason='accepted' if np.isfinite(old) else 'dominant_below_6' if peak<6 else 'dominant_above_36' if peak>36 else 'other'
    return dict(reason=reason,raw_peak_bpm=peak,band_peak_before_filter_bpm=candidate,
                band_peak_after_filter_bpm=band_after,respiratory_band_power_fraction=ratio,
                original_reference=float(old) if np.isfinite(old) else None)


def write_csv(path,rows):
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',newline='',encoding='utf-8') as h:
        w=csv.DictWriter(h,fieldnames=fields);w.writeheader();w.writerows(rows)


def inspect_csv_timing(csvpath,original):
    with csvpath.open(encoding='utf-8-sig',newline='') as h:
        rows=list(csv.DictReader(h))
    times=[datetime.fromisoformat(r['StorageTime']) for r in rows]
    vals=np.asarray([float(r['RESP']) for r in rows])
    dt=np.array([(b-a).total_seconds() for a,b in zip(times,times[1:])])
    duration=(times[-1]-times[0]).total_seconds()
    m=min(len(vals),len(original))
    return dict(csv=csvpath.name,rows=len(vals),inferred_hz=1/np.median(dt[dt>0]),
                duration_s=duration,effective_hz=(len(vals)-1)/duration,
                duplicated_or_backwards_steps=int(np.sum(dt<=0)),
                source_duration_nominal_s=(len(original)-1)/30,
                source_csv_prefix_correlation=float(np.corrcoef(vals[:m],original[:m])[0,1]),
                first_timestamp=times[0].isoformat(),last_timestamp=times[-1].isoformat())


def main(args):
    raw,run,out=Path(args.data_root),Path(args.run),Path(args.output)
    out.mkdir(parents=True,exist_ok=False)
    records=json.loads((run/'prepared_index.json').read_text(encoding='utf-8'))['records']
    source_rows=json.loads((raw/'metadata/records.json').read_text(encoding='utf-8'))
    source_by_id={r['record_id']:r for r in source_rows}
    summary=dict(diagnostic_only=True,changes_to_original_run=False,
        alternative_band_peak_is_not_validated_ground_truth=True,
        plot_examples_training_only_subject='AFH1',rules='Existing 6-36 bpm, 32s, 5s windows; no threshold fitting')
    windows=[];inventory=[];sync=[]
    examples={}
    for i,r in enumerate(records):
        source=source_by_id[r['id']];a=raw/source['aligned_prefix']
        x=np.load(Path(r['cache_dir'])/'resp.npy',mmap_mode='r')
        src=raw/source['source_prefix']
        aligned=np.asarray(loadmat(a/'gt/RESP.mat')['RESP']).reshape(-1)
        original=np.asarray(loadmat(src/'Label/RESP.mat')['RESP']).reshape(-1)
        n=min(len(aligned),len(original))
        inv=dict(id=r['id'],subject=r['subject'],night=source['night'],n_samples=len(x),
            source_label_n=len(original),aligned_label_n=len(aligned),
            source_aligned_prefix_max_error=float(np.max(abs(aligned[:n]-original[:n]))),
            label_std=float(np.std(x)),cache_matches_aligned=bool(np.allclose(x,aligned[:len(x)],rtol=1e-6,atol=1e-7)))
        local=[]
        for start in range(0,len(x)-960+1,150):
            d=window_diagnostics(x[start:start+960])
            row=dict(id=r['id'],subject=r['subject'],night=source['night'],start=start,stop=start+960,**d)
            windows.append(row);local.append(row)
            if r['subject']=='physdrive:AFH1' and d['reason'] not in examples:
                examples[d['reason']]=dict(id=r['id'],start=start,wave=np.asarray(x[start:start+960]).tolist())
        inv.update(n_windows=len(local),accepted=sum(v['reason']=='accepted' for v in local))
        inventory.append(inv)
        # Use the previously exposed training subject for timing and input diagnostics.
        if r['subject']=='physdrive:AFH1':
            for csvpath in sorted(src.glob('*.csv')):
                try:
                    sync.append(dict(id=r['id'],**inspect_csv_timing(csvpath,original)))
                except Exception as e:sync.append(dict(id=r['id'],error=repr(e)))
        if (i+1)%30==0:print('audited',i+1,'records',flush=True)
    write_csv(out/'window_diagnostics.csv',windows)
    write_csv(out/'record_inventory.csv',inventory)
    write_json(out/'training_subject_timing.json',sync)
    summary['all_records_reason_counts']=dict(Counter(r['reason'] for r in windows))
    held=[r for r in windows if r['subject']!='physdrive:AFH1']
    summary['independent_test_reason_counts']=dict(Counter(r['reason'] for r in held))
    summary['label_identity']=dict(records=len(inventory),cache_all_matches_aligned=all(x['cache_matches_aligned'] for x in inventory),
        source_aligned_exact_records=sum(x['source_aligned_prefix_max_error']==0 for x in inventory),
        max_source_aligned_error=max(x['source_aligned_prefix_max_error'] for x in inventory))
    for group in sorted({r['reason'] for r in windows}):
        rs=[r for r in windows if r['reason']==group]
        summary[group]=dict(raw_peak=summarize([r.get('raw_peak_bpm',np.nan) for r in rs]),
            band_peak=summarize([r.get('band_peak_after_filter_bpm',np.nan) for r in rs]),
            band_power_fraction=summarize([r.get('respiratory_band_power_fraction',np.nan) for r in rs]))
    accepted=[r['original_reference'] for r in held if r['reason']=='accepted']
    summary['accepted_reference_distribution']=summarize(accepted)
    summary['accepted_fraction_at_least_30_bpm']=float(np.mean(np.array(accepted)>=30))
    summary['training_only_timing']=sync
    histories=[]
    for folder in sorted(run.glob('fold_*')):
        for route in ['route1','route2']:
            h=json.loads((folder/route/'history.json').read_text(encoding='utf-8'))
            score='selection_score' if route=='route1' else 'val_penalized_mae'
            best=min(h,key=lambda r:r[score])
            histories.append(dict(fold=folder.name,route=route,epochs=len(h),best_epoch=best['epoch'],best_score=best[score],
                                  first_train_loss=h[0].get('train',h[0].get('train_loss')),
                                  last_train_loss=h[-1].get('train',h[-1].get('train_loss'))))
    summary['histories']=histories
    write_json(out/'summary.json',summary)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    peaks=[r.get('raw_peak_bpm',np.nan) for r in held]
    axes[0].hist([p for p in peaks if np.isfinite(p)],bins=np.arange(0,181,2))
    axes[0].axvspan(6,36,color='green',alpha=.15);axes[0].set(xlabel='Dominant unfiltered RESP frequency (bpm)',ylabel='Windows',xlim=(0,180))
    axes[1].hist(accepted,bins=np.arange(6,37,1),color='steelblue');axes[1].set(xlabel='Retained reference rate (bpm)',ylabel='Windows')
    fig.suptitle('PhysDrive reference-selection diagnostics (47 subjects)');fig.tight_layout();fig.savefig(out/'reference_selection.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(len(examples),2,figsize=(12,3.1*len(examples)),squeeze=False)
    for i,(reason,example) in enumerate(examples.items()):
        x=np.array(example['wave']);t=np.arange(len(x))/30
        axes[i,0].plot(t,x);axes[i,0].set(title=example['id']+' / '+reason,xlabel='Time (s)',ylabel='RESP')
        f,p=periodogram(detrend(x),30,window='hann',nfft=4096)
        axes[i,1].plot(f*60,p);axes[i,1].axvspan(6,36,color='green',alpha=.15)
        axes[i,1].set(xlim=(0,180),xlabel='Frequency (bpm)',ylabel='PSD')
    fig.suptitle('Training-only examples; alternative peaks are not verified labels')
    fig.tight_layout();fig.savefig(out/'training_RESP_examples.png',dpi=160);plt.close(fig)
    print(json.dumps(summary),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',default='/data/dongfeng_datasets/PhysDrive-multimodal-v1.0')
    p.add_argument('--run',default='/data/cbc/experiments/physdrive_cross_subject_20261126_01')
    p.add_argument('--output',required=True)
    main(p.parse_args())
