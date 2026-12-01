"""Frozen, explicitly acknowledged single-person cross-session pilot."""
import argparse
import csv
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',required=True)
    parser.add_argument('--data-root',default='/data/bp_estimation/PhysDrive')
    parser.add_argument('--subject',default='AFH1')
    parser.add_argument('--gpu',default='1')
    parser.add_argument('--epochs',type=int,default=20)
    parser.add_argument('--patience',type=int,default=5)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--acknowledge-single-subject',action='store_true',required=True)
    args=parser.parse_args()
    os.environ.update(CUDA_VISIBLE_DEVICES=args.gpu,OMP_NUM_THREADS='4',
                      MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',PYTHONUNBUFFERED='1')
    import cv2
    import numpy as np
    import torch
    from respiration.data import prepare_manifest,load_index
    from respiration.experiment import WindowDataset,write_json,sha256
    from respiration.scoring import paired_comparison
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    output=Path(args.output).resolve()
    output.mkdir(parents=True,exist_ok=False)
    started=time.perf_counter()
    def stage(name,**extra):
        payload=dict(stage=name,updated_utc=datetime.now(timezone.utc).isoformat(),**extra)
        write_json(output/'status.json',payload)
        print(json.dumps(payload),flush=True)
    def execute(command,log):
        with (output/log).open('w') as handle:
            subprocess.run([sys.executable]+command,cwd=PROJECT,env=dict(os.environ),
                           stdout=handle,stderr=subprocess.STDOUT,check=True)
    def read_rows(path):
        with Path(path).open(encoding='utf-8') as handle:rows=list(csv.DictReader(handle))
        for row in rows:
            for key in ('start','stop'):row[key]=int(row[key])
            for key in ('reference','prediction','time_s'):row[key]=float(row[key])
            row['quality']=row['quality']=='True'
        return rows
    try:
        if not torch.cuda.is_available():
            raise RuntimeError('Selected GPU unavailable')
        split={'AS':'train','AT':'train','BS':'train','BT':'train','CS':'val','CT':'test'}
        raw=Path(args.data_root)
        candidates=[p for p in raw.iterdir() if p.is_dir() and 'RGB' in p.name]
        if len(candidates)!=1:raise ValueError('Expected one explicit RGB/NIR sample container')
        subject_root=candidates[0]/args.subject
        records=[]
        for session,assignment in split.items():
            folder=subject_root/session
            video=folder/'RGB.mp4'
            label=folder/'Label/RESP.mat'
            if not video.is_file() or not label.is_file():raise FileNotFoundError(folder)
            records.append(dict(dataset='physdrive',subject='physdrive:'+args.subject,
                session=session+'_RGB',session_group=session,split=assignment,
                split_protocol='session_disjoint',video=str(video),video_fs=30,
                video_time_assumption='frame_index/fs',video_is_face_crop=False,
                face_scale=1.5,face_detection_mode='static',resp=str(label),resp_fs=30,
                resp_key='RESP',resp_offset_s=0,sync_confirmed=False,
                sync_assumption='published_frame_index'))
        protocol=dict(study='single_subject_cross_session_pilot',subject=args.subject,
            split=split,seed=args.seed,window_s=32,stride_s=5,fs=30,
            low_bpm=6,high_bpm=36,selection_metric='rr_penalized_mae',invalid_penalty=30,
            max_epochs=args.epochs,patience=args.patience,
            gpu_physical_index=args.gpu,gpu_name=torch.cuda.get_device_name(0),
            synchronization_independently_verified=False,
            alignment='Published frame-index/30Hz assumption; truncate to common support.',
            note='One person only. No claim of cross-subject generalization or clinical accuracy.')
        write_json(output/'protocol.json',protocol)
        manifest=output/'manifest.json'
        write_json(manifest,dict(records=records,protocol=protocol))
        stage('tests',protocol=protocol)
        testfiles=sorted(str(p.relative_to(PROJECT)) for p in (PROJECT/'tests').glob('test_resp_*.py'))
        os.environ['RUN_RHYTHMFORMER_SMOKE']='1'
        execute(['-m','pytest',*testfiles,'-q','--junitxml='+str(output/'tests.xml')],'tests.log')
        stage('preparing_common_cache')
        index=prepare_manifest(manifest,output/'cache',fs=30,seed=args.seed)
        stage('extracting_fixed_rhythmformer')
        execute(['-m','respiration','extract','--index',index,'--device','cuda:0'], 'extract.log')
        stage('freezing_common_windows')
        counts={}
        for assignment in ('train','val','test'):
            datasets=[WindowDataset(index,assignment,r,32,5) for r in ('rppg','video')]
            left=[dict(row,prediction=0.,quality=False) for row in datasets[0].rows]
            right=[dict(row,prediction=0.,quality=False) for row in datasets[1].rows]
            paired_comparison(left,right)
            fields=('id','dataset','subject','session','start','stop','time_s','reference')
            windows=[{key:row[key] for key in fields} for row in datasets[0].rows]
            write_json(output/('windows_'+assignment+'.json'),windows)
            counts[assignment]=dict(valid_windows=len(windows),
                excluded_reference_windows=len(datasets[0].rejected),
                sha256=hashlib.sha256(json.dumps(windows,sort_keys=True).encode()).hexdigest())
        write_json(output/'window_cohort.json',counts)
        sources={str(p.relative_to(PROJECT)):sha256(p) for p in (PROJECT/'respiration').glob('*.py')}
        write_json(output/'source_hashes.json',sources)
        protocol.update(index_sha256=sha256(index),windows=counts,
                        frontend_sha256=sha256(PROJECT/'PreTrainedModels/UBFC_cross_RhythmFormer.pth'))
        write_json(output/'protocol.json',protocol)
        for route in ('rppg','video'):
            config=dict(route=route,index=str(index),output=str(output/route),window_s=32,
                stride_s=5,low_bpm=6,high_bpm=36,epochs=args.epochs,patience=args.patience,
                batch_size=8 if route=='rppg' else 1,lr=.001 if route=='rppg' else .0001,
                bvp_weight=0.,frame_depth=20,seed=args.seed,device='cuda:0',num_workers=0,
                gpu_memory_fraction=.10,selection_metric='rr_penalized_mae',invalid_penalty=30.)
            path=output/(route+'_config.json');write_json(path,config)
            stage('training_'+route,windows=counts)
            execute(['-m','respiration','train','--config',str(path)],route+'_train.log')
        stage('evaluating_frozen_test')
        rows={}
        for route in ('rppg','video'):
            execute(['-m','respiration','evaluate','--checkpoint',str(output/route/'best.pt'),
                '--index',index,'--output',str(output/route/'test'),'--device','cuda:0'],route+'_test.log')
            rows[route]=read_rows(output/route/'test/predictions.csv')
        paired=paired_comparison(rows['rppg'],rows['video'])
        baselines={}
        for method in ('median','am','fm'):
            execute(['-m','respiration','baseline','--index',index,'--method',method,
                     '--output',str(output/('baseline_'+method))],'baseline_'+method+'.log')
            baseline_rows=read_rows(output/('baseline_'+method)/'predictions.csv')
            paired_comparison(rows['rppg'],baseline_rows)
            baselines[method]=json.loads((output/('baseline_'+method)/'metrics.json').read_text(encoding='utf-8'))
        summary=dict(protocol=protocol,paired=paired,baselines=baselines,
                     elapsed_s=time.perf_counter()-started)
        write_json(output/'comparison.json',summary)
        stage('complete',comparison=str(output/'comparison.json'),elapsed_s=summary['elapsed_s'])
    except BaseException as error:
        stage('failed',error=repr(error))
        raise


if __name__=='__main__':
    main()
