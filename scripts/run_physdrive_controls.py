"""Synthetic functionality gate and frozen-label five-fold development controls.

Never changes the completed experiment, its references, or its cached arrays.
This is development replication on previously inspected people, not a fresh
clinical validation. Independent breath annotation remains pending.
"""
import argparse
import csv
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT))


def read_json(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def write_stage(root,name,**kwargs):
    from respiration.experiment import write_json
    data=dict(stage=name,updated_utc=datetime.now(timezone.utc).isoformat(),**kwargs)
    write_json(Path(root)/'status.json',data);print(json.dumps(data),flush=True)


def configure(gpu):
    os.environ.update(CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',
                      OPENBLAS_NUM_THREADS='4',PYTHONUNBUFFERED='1')
    import torch
    torch.set_num_threads(4)
    if not torch.cuda.is_available():raise RuntimeError('Selected GPU unavailable')
    torch.cuda.set_per_process_memory_fraction(.25)
    return torch.device('cuda:0')


def fit(train,val,kind,target,output,device,init=None,epochs=60,patience=12,lr=.0003,extra=None):
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from respiration.experiment import _seed,write_json,sha256
    from respiration.control_study import make_model,initialize_bidmc,predict
    from respiration.scoring import comparison_metrics
    _seed(42);output=Path(output);output.mkdir(parents=True,exist_ok=False)
    model=make_model(kind).to(device)
    if init:initialize_bidmc(model,init,target)
    config=dict(kind=kind,target=target,epochs=epochs,patience=patience,lr=lr,batch_size=32,
                seed=42,weight_decay=.0001,loss='normalized_RR_MSE',
                selection='validation_penalized_window_MAE',n_train=len(train),n_val=len(val),
                init=str(init) if init else None,init_sha256=sha256(init) if init else None,**(extra or {}))
    write_json(output/'config.json',config)
    optimizer=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.0001)
    loader=DataLoader(train,batch_size=32,shuffle=True,num_workers=0,
                      generator=torch.Generator().manual_seed(42))
    history=[];best=float('inf');stale=0
    for epoch in range(1,epochs+1):
        model.train();total=0.;n=0
        for batch in loader:
            if not bool(batch['valid'].all()):raise ValueError('Invalid training input escaped eligibility')
            optimizer.zero_grad(set_to_none=True)
            loss=torch.nn.functional.mse_loss(model(batch['x'].to(device)),batch['y'].to(device))
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite training loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
            total+=float(loss.detach())*len(batch['y']);n+=len(batch['y'])
        metrics=comparison_metrics(predict(model,val,device))
        score=metrics['penalized_mae']
        row=dict(epoch=epoch,train_normalized_mse=total/n,val_penalized_mae=score,
                 val_pearson=metrics['pearson'])
        history.append(row);write_json(output/'history.json',history)
        write_stage(output,'training',**row)
        if score<best:
            best=score;stale=0
            torch.save(dict(state_dict=model.state_dict(),config=config,epoch=epoch,
                            val_penalized_mae=score),output/'best.pt')
        else:stale+=1
        if stale>=patience:break
    payload=torch.load(output/'best.pt',map_location=device,weights_only=True)
    model.load_state_dict(payload['state_dict'])
    best_rows=predict(model,val,device)
    from respiration.experiment import write_results
    write_results(output/'val',best_rows)
    write_json(output/'fixed_checkpoint.json',dict(sha256=sha256(output/'best.pt'),
               best_epoch=payload['epoch'],test_opened=False))
    write_stage(output,'trained',best_epoch=payload['epoch'],epochs=len(history))
    return model,best_rows


def synthetic(args,device):
    import numpy as np
    import torch
    from torch.utils.data import Dataset
    from respiration.control_study import synthetic_ppg,predict
    from respiration.objectives import fit_target_transform
    from respiration.experiment import write_json,write_results,sha256
    from respiration.scoring import comparison_metrics
    out=Path(args.output)
    x,y=synthetic_ppg(101,768);vx,vy=synthetic_ppg(202,192)
    target=fit_target_transform(y)
    class Data(Dataset):
        def __init__(self,x,y,split):
            self.x,self.y,self.target=x,y,target
            self.rows=[dict(id=f'{split}_{i}',dataset='synthetic',subject=split,session=str(i),
                       start=0,stop=960,time_s=0.,reference=float(rr)) for i,rr in enumerate(y)]
        def __len__(self):return len(self.y)
        def __getitem__(self,i):return dict(x=torch.from_numpy(self.x[i]),
            y=torch.tensor((self.y[i]-target['mean'])/target['scale'],dtype=torch.float32),valid=True,index=i)
    train,val=Data(x,y,'train'),Data(vx,vy,'val')
    protocol=dict(seed_train=101,seed_val=202,seed_test=303,n_train=768,n_val=192,n_test=192,
        fs=30,window_s=32,rr_uniform=[8,34],hr_uniform=[55,105],
        modulations='strong known BW+AM+FM; independent HR and RR',
        gate='validation MAE < 0.6*training-median MAE AND Pearson > 0.6 AND coverage >= 0.95',
        gate_uses_test=False,clinical_evidence=False)
    write_json(out/'synthetic_protocol.json',protocol)
    model,rows=fit(train,val,'rppg',target,out/'synthetic',device,epochs=80,patience=15)
    metrics=comparison_metrics(rows);median=float(np.median(y))
    baseline=comparison_metrics([dict(r,prediction=median,quality=True) for r in val.rows])
    passed=bool(metrics['penalized_mae']<.6*baseline['penalized_mae'] and metrics['pearson']>.6 and metrics['coverage']>=.95)
    fixed_hash=sha256(out/'synthetic/best.pt')
    tx,ty=synthetic_ppg(303,192);test=Data(tx,ty,'test')
    test_metrics=write_results(out/'synthetic/test',predict(model,test,device))
    test_baseline=write_results(out/'synthetic/test_median',
        [dict(r,prediction=median,quality=True) for r in test.rows])
    assert sha256(out/'synthetic/best.pt')==fixed_hash
    write_json(out/'synthetic_gate.json',dict(passed=passed,validation=metrics,
        validation_median=baseline,test=test_metrics,test_median=test_baseline,criterion=protocol['gate'],
        checkpoints_fixed_before_test=True))
    return passed


def prepare(args):
    import numpy as np
    from scipy.io import loadmat
    from respiration.experiment import write_json,sha256
    old,out,raw=Path(args.previous),Path(args.output),Path(args.data_root)
    records=read_json(old/'prepared_index.json')['records']
    release={r['record_id']:r for r in read_json(raw/'metadata/records.json')}
    new=[];audit=[]
    for row in records:
        source=Path(row['cache_dir']);folder=out/'cache'/row['id'];folder.mkdir(parents=True)
        ready=read_json(source/'ready.json')
        for name in ('resp.npy','rppg.npy','visual_features.npy','times.npy'):
            if sha256(source/name)!=ready['array_hashes'][name]:raise ValueError('Original cache changed: '+row['id'])
        for p in source.iterdir():
            if p.is_file() and p.name!='bvp.npy':(folder/p.name).symlink_to(p.resolve())
        path=raw/release[row['id']]['aligned_prefix']/'gt/BVP.mat'
        if not path.is_file():raise FileNotFoundError('No contact BVP source: '+str(path))
        bvp=np.asarray(loadmat(path)['BVP']).reshape(-1).astype(np.float32)
        np.save(folder/'bvp.npy',bvp)
        write_json(folder/'bvp_provenance.json',dict(source=str(path),sha256=sha256(path),
                   fs=30,n_samples=len(bvp),filtered=False,quality_policy='input usability only, no trial BVP mask'))
        new.append(dict(row,cache_dir=str(folder),original_cache_dir=str(source)))
        audit.append(dict(id=row['id'],n_resp=row['n_frames'],n_bvp=len(bvp),
                          finite_bvp=bool(np.isfinite(bvp).all()),bvp_std=float(np.nanstd(bvp))))
    write_json(out/'prepared_index.json',dict(records=new));write_json(out/'input_inventory.json',audit)
    return new


def fit_variant(args,device):
    from respiration.control_study import VARIANTS,ControlDataset
    folder=Path(args.output)/f'fold_{args.fold}'
    cohort=read_json(folder/'training_cohort.json');stats=read_json(folder/'stats.json')
    kind,init=VARIANTS[args.variant]
    tr=ControlDataset(cohort['train'],kind,stats['target'],stats['visual'])
    va=ControlDataset(cohort['val'],kind,stats['target'],stats['visual'])
    fit(tr,va,kind,stats['target'],folder/args.variant,device,args.init if init else None,
        extra=dict(visual_stats=stats['visual'],fold=args.fold,variant=args.variant,
                   protocol_sha256=cohort['protocol_sha256'],training_cohort_sha256=cohort['sha256'],
                   reference_status='original frozen labels, independent annotation pending',
                   study='development_replication_not_fresh_validation'))


def evaluate_fold(args,device):
    import numpy as np
    import torch
    from respiration.experiment import WindowDataset,sha256,write_json,write_results
    from respiration.control_study import VARIANTS,ControlDataset,make_model,predict,diagnostics
    from respiration.scoring import paired_comparison
    folder=Path(args.output)/f'fold_{args.fold}'
    fixed=read_json(folder/'fixed_checkpoints.json')['sha256']
    test=WindowDataset(folder/'index.json','test','rppg',32,5,6,36)
    write_json(folder/'test_cohort.json',dict(rows=test.rows,rejected=test.rejected))
    stats=read_json(folder/'stats.json');cohort=read_json(folder/'training_cohort.json')
    median=float(np.median([r['reference'] for r in cohort['train']]))
    baseline=[dict(r,prediction=median,quality=True) for r in test.rows]
    write_results(folder/'baseline/test',baseline,test.rejected)
    for name,(kind,_) in VARIANTS.items():
        if sha256(folder/name/'best.pt')!=fixed[name]:raise ValueError('Checkpoint changed')
        payload=torch.load(folder/name/'best.pt',map_location='cpu',weights_only=True)
        model=make_model(kind).to(device);model.load_state_dict(payload['state_dict'])
        for mode in (None,'zero','time_permuted'):
            data=ControlDataset(test.rows,kind,stats['target'],stats['visual'],mode)
            rows=predict(model,data,device)
            paired_comparison(baseline,rows)
            dest=folder/name/('test' if mode is None else mode)
            write_results(dest,rows,test.rejected);write_json(dest/'prediction_diagnostics.json',diagnostics(rows))
        del model;torch.cuda.empty_cache()
        if sha256(folder/name/'best.pt')!=fixed[name]:raise ValueError('Checkpoint changed after test')
    write_stage(folder,'complete',test_windows=len(test.rows),test_subjects=len({r['subject'] for r in test.rows}))


def read_predictions(path):
    with Path(path).open(encoding='utf-8') as h:rows=list(csv.DictReader(h))
    for r in rows:
        for k in ('reference','prediction','time_s'):r[k]=float(r[k])
        for k in ('start','stop'):r[k]=int(r[k])
        r['quality']=r['quality']=='True'
    return rows


def schedule_fit(args,fold):
    from respiration.control_study import VARIANTS
    queue=list(VARIANTS);active=[]
    while queue or active:
        used={gpu for p,gpu,h in active}
        for gpu in (0,1):
            if queue and gpu not in used:
                name=queue.pop(0);folder=Path(args.output)/f'fold_{fold}'
                h=(folder/(name+'.log')).open('w')
                cmd=[sys.executable,str(Path(__file__).resolve()),'--mode','fit','--output',args.output,
                     '--fold',str(fold),'--variant',name,'--gpu',str(gpu),'--init',args.init]
                p=subprocess.Popen(cmd,cwd=PROJECT,stdout=h,stderr=subprocess.STDOUT)
                active.append((p,gpu,h))
        for item in active[:]:
            p,gpu,h=item
            if p.poll() is not None:
                h.close();active.remove(item)
                if p.returncode:
                    for other,_,handle in active:
                        other.terminate();other.wait();handle.close()
                    raise RuntimeError('Training worker failed; inspect fold model logs')
        if active:time.sleep(3)


def run(args):
    import numpy as np
    from respiration.experiment import write_json,sha256,WindowDataset,write_results
    from respiration.control_study import VARIANTS,common_training_rows,fit_visual_stats,diagnostics
    from respiration.objectives import fit_target_transform
    from scripts.run_visual_rr import digest_rows
    out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=False)
    old=Path(args.previous).resolve();old_protocol=read_json(old/'protocol.json')
    protocol=dict(study='physdrive_frozen_label_input_and_initialization_controls',date='2026-11-29',
        previous=str(old),previous_protocol_sha256=sha256(old/'protocol.json'),folds=old_protocol['folds'],
        reference='unchanged original 6-36 bpm spectral references; not independently validated',
        label_validation_status='pending_independent_breath_annotation',relabel_original=False,
        window_s=32,stride_s=5,seed=42,variants=VARIANTS,
        visual_long='anti-alias latent to 2Hz; residual dilated TCN receptive field 62.5s',
        paired_training='all variants share train/val windows with finite nonflat BVP and rPPG',
        test='all original reference-valid windows; invalid input kept as failed predictions, 30 bpm penalty',
        epochs=60,patience=12,batch_size=32,lr=.0003,weight_decay=.0001,
        selection='validation penalized window MAE; test not used',
        source_files={str(p.relative_to(PROJECT)):sha256(p) for p in
                      [Path(__file__).resolve(),PROJECT/'respiration/control_study.py',
                       *sorted((PROJECT/'respiration').glob('*.py'))]},
        gate='synthetic validation MAE < 0.6*median baseline AND Pearson >0.6 AND coverage >=0.95',
        independent_test_subjects=47,clinical_acceptance=False,
        data_exposure='same 47 people inspected previously; development replication, not new validation')
    write_json(out/'protocol.json',protocol);protocol_hash=sha256(out/'protocol.json')
    try:
        write_stage(out,'synthetic_functionality_training')
        result=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--mode','synthetic',
            '--output',str(out),'--gpu','0'],cwd=PROJECT,
            stdout=(out/'synthetic.log').open('w'),stderr=subprocess.STDOUT)
        if result.returncode or not read_json(out/'synthetic_gate.json')['passed']:
            write_stage(out,'blocked_by_synthetic_functionality_gate');return
        write_stage(out,'preparing_contact_inputs_and_shared_indices')
        records=prepare(args)
        for fold in protocol['folds']:
            if sha256(out/'protocol.json')!=protocol_hash:raise ValueError('Protocol changed')
            folder=out/f"fold_{fold['fold']}";folder.mkdir()
            assignment={'physdrive:'+s:split for split in ('train','val','test') for s in fold[split]}
            rotated=[dict(r,split=assignment[r['subject']]) for r in records]
            write_json(folder/'index.json',dict(records=rotated))
            tr=WindowDataset(folder/'index.json','train','rppg',32,5,6,36)
            va=WindowDataset(folder/'index.json','val','rppg',32,5,6,36)
            train,tx=common_training_rows(tr.rows);val,vx=common_training_rows(va.rows)
            signature=digest_rows(train)+':'+digest_rows(val)
            write_json(folder/'training_cohort.json',dict(train=train,val=val,sha256=signature,
                rejected_train=tx,rejected_val=vx,invalid_train_references=tr.rejected,
                invalid_val_references=va.rejected,protocol_sha256=protocol_hash))
            write_json(folder/'stats.json',dict(target=fit_target_transform([r['reference'] for r in train]),
                                              visual=fit_visual_stats(train)))
            write_stage(out,'training_six_variants',fold=fold['fold'],train_windows=len(train),val_windows=len(val))
            schedule_fit(args,fold['fold'])
            fixed={name:sha256(folder/name/'best.pt') for name in VARIANTS}
            write_json(folder/'fixed_checkpoints.json',dict(sha256=fixed,test_opened=False))
            write_stage(out,'evaluating_frozen_fold',fold=fold['fold'])
            with (folder/'evaluation.log').open('w') as h:
                subprocess.run([sys.executable,str(Path(__file__).resolve()),'--mode','evaluate',
                    '--output',str(out),'--fold',str(fold['fold']),'--gpu','1'],
                    cwd=PROJECT,stdout=h,stderr=subprocess.STDOUT,check=True)
        summary={}
        for name in [*VARIANTS,'baseline']:
            modes=('test',) if name=='baseline' else ('test','zero','time_permuted')
            for mode in modes:
                pooled=[];excluded=[]
                for f in protocol['folds']:
                    folder=out/f"fold_{f['fold']}"
                    pooled.extend(read_predictions(folder/name/mode/'predictions.csv'))
                    excluded.extend(read_json(folder/'test_cohort.json')['rejected'])
                original=read_predictions(old/'pooled/route1/predictions.csv')
                from respiration.scoring import paired_comparison
                paired_comparison(original,pooled)
                metrics=write_results(out/'pooled'/name/mode,pooled,excluded)
                write_json(out/'pooled'/name/mode/'prediction_diagnostics.json',diagnostics(pooled))
                summary[name+'/'+mode]=metrics
        write_json(out/'comparison.json',summary)
        write_stage(out,'complete',comparison=str(out/'comparison.json'))
    except BaseException as e:
        write_stage(out,'failed',error=repr(e));raise


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['run','synthetic','fit','evaluate'],default='run')
    p.add_argument('--previous',default='/data/cbc/experiments/physdrive_cross_subject_20261126_01')
    p.add_argument('--data-root',default='/data/dongfeng_datasets/PhysDrive-multimodal-v1.0')
    p.add_argument('--output',required=True)
    p.add_argument('--init',default='/data/cbc/experiments/resp_transfer_20261124_01/bidmc_pretraining/best.pt')
    p.add_argument('--fold',type=int,default=1);p.add_argument('--variant',default='bvp_scratch')
    p.add_argument('--gpu',default='0');return p


if __name__=='__main__':
    args=parser().parse_args()
    if args.mode=='run':run(args)
    else:
        device=configure(args.gpu)
        if args.mode=='synthetic':synthetic(args,device)
        elif args.mode=='fit':fit_variant(args,device)
        else:evaluate_fold(args,device)
