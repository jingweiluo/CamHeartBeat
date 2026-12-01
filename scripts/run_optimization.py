"""Predeclared ablations on the already exposed, single-person development set."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--source-index',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--gpu',default='1')
    p.add_argument('--prepare-only',action='store_true')
    p.add_argument('--pretrain')
    a=p.parse_args()
    os.environ.update(CUDA_VISIBLE_DEVICES=a.gpu,OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',
                      OPENBLAS_NUM_THREADS='4',PYTHONUNBUFFERED='1')
    import numpy as np
    import torch
    import cv2
    torch.set_num_threads(4);cv2.setNumThreads(1)
    from scipy.io import loadmat
    from respiration.data import load_index
    from respiration.signals import resample_signal
    from respiration.experiment import WindowDataset,sha256,write_json,make_model,_loss,_seed
    from respiration.scoring import paired_comparison
    out=Path(a.output).resolve()
    out.mkdir(parents=True,exist_ok=True)
    started=time.perf_counter()
    def stage(name,**extra):
        write_json(out/'status.json',dict(stage=name,**extra))
        print(name,extra,flush=True)
    def execute(command,log):
        with (out/log).open('w') as f:
            subprocess.run([sys.executable,*command],cwd=PROJECT,env=dict(os.environ),
                           stdout=f,stderr=subprocess.STDOUT,check=True)
    index=out/'cache/index.json'
    try:
        if not index.exists():
            records=[]
            for record in load_index(a.source_index):
                original=Path(record['cache_dir'])
                cache=out/'cache'/record['id'];cache.mkdir(parents=True,exist_ok=False)
                for file in original.iterdir():
                    if file.is_file() and file.name!='bvp.npy':
                        (cache/file.name).symlink_to(file.resolve())
                source=Path(record['provenance']['resp']).with_name('BVP.mat')
                bvp=loadmat(source)['BVP'].reshape(-1)
                target=np.load(original/'times.npy')
                aligned=resample_signal(bvp,np.arange(len(bvp))/30,target)
                np.save(cache/'bvp.npy',aligned.astype('float32'))
                provenance=dict(source=str(source),sha256=sha256(source),source_fs=30,
                    key='BVP',sync_confirmed=False,alignment='published_frame_index',
                    original_cache=str(original),note='Supplemental contact control, not deployment input.')
                provenance['aligned_sha256']=sha256(cache/'bvp.npy')
                write_json(cache/'bvp_provenance.json',provenance)
                records.append(dict(record,cache_dir=str(cache),supplemental_bvp_provenance=provenance))
            write_json(index,dict(records=records,source_index=str(Path(a.source_index).resolve()),
                                  source_index_sha256=sha256(a.source_index)))
        for r in load_index(index):
            provenance=r['supplemental_bvp_provenance']
            if sha256(Path(r['cache_dir'])/'bvp.npy')!=provenance['aligned_sha256'] or sha256(provenance['source'])!=provenance['sha256']:
                raise ValueError('Supplemental BVP source/cache hash mismatch')
        counts={}
        for split in ('train','val','test'):
            datasets=[WindowDataset(index,split,'rppg',input_signal=x) for x in ('rppg','bvp')]
            video=WindowDataset(index,split,'video')
            rows=[[dict(r,prediction=0.,quality=False) for r in ds.rows] for ds in [*datasets,video]]
            paired_comparison(rows[0],rows[1]);paired_comparison(rows[0],rows[2])
            counts[split]=dict(valid=len(rows[0]),excluded=len(datasets[0].rejected))
            write_json(out/('windows_'+split+'.json'),datasets[0].rows)
        common=dict(index=str(index),window_s=32,stride_s=5,low_bpm=6,high_bpm=36,
            seed=42,device='cuda:0',num_workers=0,gpu_memory_fraction=.1,
            selection_metric='rr_penalized_mae',invalid_penalty=30.)
        configurations={}
        for name,signal,norm in [('rppg_long','rppg',False),('rppg_normalized','rppg',True),
                                 ('contact_normalized','bvp',True)]:
            configurations[name]=dict(common,route='rppg',input_signal=signal,normalize_rr=norm,
                epochs=100,patience=15,batch_size=8,lr=.001,output=str(out/name))
        for name,corr,spec in [('video_multitask',0.,0.),('video_wave_spectral',1.,.1)]:
            configurations[name]=dict(common,route='video',epochs=50,patience=10,
                batch_size=1,lr=.0001,bvp_weight=.1,correlation_weight=corr,spectral_weight=spec,
                frame_depth=20,output=str(out/name))
        if a.pretrain:
            configurations['rppg_transfer']=dict(configurations['rppg_normalized'],
                output=str(out/'rppg_transfer'),init=str(Path(a.pretrain).resolve()),
                allow_cross_dataset_init=True,lr=.0001,initial_checkpoint_sha256=sha256(a.pretrain))
        protocol=dict(study='exposed_single_subject_development_ablations',cohort=counts,
            source_index_sha256=sha256(a.source_index),index_sha256=sha256(index),
            synchronization_independently_verified=False,manual_annotation_status='pending',
            configurations=configurations,gpu_physical_index=a.gpu,
            note='CT was already exposed; no independent acceptance or cross-person claim.')
        protocol['gpu_name']=torch.cuda.get_device_name(0)
        # Existing run declarations must never silently change on resume.
        declared=out/'protocol.json'
        if declared.exists() and json.loads(declared.read_text(encoding='utf-8'))!=protocol:
            raise ValueError('Resume protocol differs from frozen declaration')
        write_json(declared,protocol)
        hashes={str(f.relative_to(PROJECT)):sha256(f)
            for folder in ('respiration','scripts') for f in (PROJECT/folder).glob('*.py')}
        frozen=out/'source_hashes.json'
        if frozen.exists() and json.loads(frozen.read_text(encoding='utf-8'))!=hashes:
            raise ValueError('Source code changed since experiment was declared; use a new output directory')
        write_json(frozen,hashes)
        stage('prepared',cohort=counts)
        if a.prepare_only:return
        if not (out/'audit/audit_summary.json').exists():
            stage('reference_and_modulation_audit')
            execute(['scripts/audit_respiration.py','--index',str(index),'--output',str(out/'audit')],'audit.log')
        if not (out/'preflight.json').exists():
            stage('small_training_batch_diagnostics')
            from torch.utils.data import DataLoader
            from respiration.objectives import fit_target_transform
            diagnostics={}
            for route,steps in [('rppg',100),('video',30)]:
                _seed(42)
                ds=WindowDataset(index,'train',route)
                batch=next(iter(DataLoader(ds,batch_size=8 if route=='rppg' else 1)))
                cfg=dict(configurations['rppg_normalized' if route=='rppg' else 'video_wave_spectral'])
                if route=='rppg':cfg['target_transform']=fit_target_transform([r['reference'] for r in ds.rows])
                model=make_model(route).to('cuda:0').train()
                optimizer=torch.optim.AdamW(model.parameters(),lr=.001)
                history=[];norms=[]
                for step in range(steps):
                    optimizer.zero_grad(set_to_none=True)
                    loss=_loss(model,batch,route,torch.device('cuda:0'),cfg.get('bvp_weight',0),config=cfg)
                    loss.backward()
                    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                    if not torch.isfinite(loss) or not torch.isfinite(norm):raise ValueError('Nonfinite preflight')
                    optimizer.step();history.append(float(loss.detach()));norms.append(float(norm))
                diagnostics[route]=dict(steps=steps,losses=history,gradient_norms=norms,
                    train_samples=len(batch['rr']),no_validation_or_test_used=True)
                del model,optimizer,batch
                torch.cuda.empty_cache()
            write_json(out/'preflight.json',diagnostics)
        for name,config in configurations.items():
            if not (out/name/'training_summary.json').exists():
                stage('training',variant=name)
                cfg=out/(name+'_config.json');write_json(cfg,config)
                execute(['-m','respiration','train','--config',str(cfg)],name+'_train.log')
        # All variant checkpoints are fixed before inspecting any new CT scores.
        stage('evaluating_fixed_variants')
        results={};rows={}
        if not (out/'baseline_median/metrics.json').exists():
            execute(['-m','respiration','baseline','--index',str(index),'--method','median',
                     '--output',str(out/'baseline_median')],'baseline_median.log')
        for name in configurations:
            if not (out/name/'test/metrics.json').exists():
                execute(['-m','respiration','evaluate','--checkpoint',str(out/name/'best.pt'),
                    '--index',str(index),'--output',str(out/name/'test'),'--device','cuda:0'],name+'_test.log')
            results[name]=json.loads((out/name/'test/metrics.json').read_text(encoding='utf-8'))
            with (out/name/'test/predictions.csv').open(encoding='utf-8') as f: data=list(csv.DictReader(f))
            for r in data:
                for k in ('reference','prediction'):r[k]=float(r[k])
                for k in ('start','stop'):r[k]=int(r[k])
                r['quality']=r['quality']=='True'
            rows[name]=data
            finite=np.asarray([r['prediction'] for r in data if np.isfinite(r['prediction'])])
            results[name]['prediction_distribution']=dict(n=len(finite),
                min=float(finite.min()) if len(finite) else None,
                max=float(finite.max()) if len(finite) else None,
                std=float(finite.std()) if len(finite) else None)
        pairs={name:paired_comparison(rows['rppg_normalized'],r) for name,r in rows.items()}
        write_json(out/'comparison.json',dict(protocol=protocol,results=results,
            baseline_median=json.loads((out/'baseline_median/metrics.json').read_text(encoding='utf-8')),
            paired_to_normalized_rppg=pairs,elapsed_s=time.perf_counter()-started))
        stage('complete',results=results,elapsed_s=time.perf_counter()-started)
    except BaseException as e:
        stage('failed',error=repr(e));raise


if __name__=='__main__':main()
