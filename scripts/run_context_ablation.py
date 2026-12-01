"""Predeclared 640-frame frontend and 32/64-second development ablations.

Preserves the original frame/reference caches and session split declarations.
CT is an already exposed single-person development set, not clinical acceptance.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT))


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--index',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--gpu',default='1')
    p.add_argument('--pretrain')
    p.add_argument('--checkpoint',default=str(PROJECT/'PreTrainedModels/UBFC_cross_RhythmFormer.pth'))
    p.add_argument('--contact64',action='store_true')
    p.add_argument('--baseline-root',help='Prior optimization output containing rppg_normalized/test; defaults to source index grandparent')
    p.add_argument('--prepare-only',action='store_true')
    return p


def link_file(source,destination):
    Path(destination).symlink_to(Path(source).resolve())


def snapshot(index):
    from respiration.data import load_index
    from respiration.experiment import sha256
    result={'index_sha256':sha256(index),'records':[]}
    for row in load_index(index):
        folder=Path(row['cache_dir'])
        files={f.name:dict(size=f.stat().st_size,mtime_ns=f.stat().st_mtime_ns,
                         sha256=sha256(f) if f.suffix=='.json' else None)
               for f in sorted(folder.iterdir()) if f.is_file()}
        result['records'].append(dict(id=row['id'],cache_dir=str(folder),files=files))
    return result


def clone_context(index,output,checkpoint,extractor):
    import numpy as np
    from respiration.data import load_index
    from respiration.experiment import sha256,write_json
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=True)
    signature=sha256(checkpoint)
    source=snapshot(index)
    declaration=dict(source=source,checkpoint_sha256=signature,chunk_frames=640,stride_frames=320)
    declaration_path=output/'extraction_declaration.json'
    if declaration_path.exists() and json.loads(declaration_path.read_text(encoding='utf-8'))!=declaration:
        raise ValueError('Original source metadata or checkpoint changed since extraction declaration')
    write_json(declaration_path,declaration)
    extractor.chunk_length,extractor.stride=640,320
    rows=[]
    for row in load_index(index):
        if not np.isclose(row['fs'],30):
            raise ValueError('640-frame official frontend requires 30Hz cache')
        original=Path(row['cache_dir']);folder=output/row['id']
        folder.mkdir(parents=True,exist_ok=True)
        for file in original.iterdir():
            if file.is_file() and file.name not in ('rppg.npy','rppg_provenance.json'):
                destination=folder/file.name
                if not destination.exists():link_file(file,destination)
        meta=folder/'rppg_provenance.json';wave_path=folder/'rppg.npy'
        if meta.exists() and wave_path.exists():
            saved=json.loads(meta.read_text(encoding='utf-8'))
            if (saved.get('checkpoint_sha256')!=signature or saved.get('chunk_frames')!=640
                    or saved.get('stride_frames')!=320 or saved.get('rppg_sha256')!=sha256(wave_path)):
                raise ValueError('Long-context rppg provenance/hash mismatch')
        else:
            frames=np.load(original/'frames.npy',mmap_mode='r',allow_pickle=False)
            wave=np.asarray(extractor.predict(frames),dtype=np.float32)
            if wave.shape!=(row['n_frames'],) or not np.isfinite(wave).all():
                raise ValueError('Invalid long-context extractor output shape/values')
            temporary=folder/'rppg.partial.npy';np.save(temporary,wave);temporary.replace(wave_path)
            write_json(meta,dict(checkpoint_sha256=signature,checkpoint=str(Path(checkpoint).resolve()),
                chunk_frames=640,stride_frames=320,fs=30,normalization='whole-record Standardized',
                rppg_sha256=sha256(wave_path),original_cache=str(original),
                source_index_sha256=source['index_sha256'],
                warning='Supplemental frozen frontend extraction; synchronization remains unverified.'))
        rows.append(dict(row,cache_dir=str(folder),supplemental_context_extraction=declaration))
    if snapshot(index)!=source:raise ValueError('Original source changed during extraction')
    target=output/'index.json'
    write_json(target,dict(records=rows,source_index=str(Path(index).resolve()),
                           source_index_sha256=source['index_sha256']))
    # Re-read through unchanged cache identity/provenance validation.
    load_index(target)
    return target


def configurations(args,index):
    from respiration.experiment import sha256
    out=Path(args.output).resolve()
    common=dict(index=str(index),stride_s=5,low_bpm=6,high_bpm=36,seed=42,
                device='cuda:0',gpu_memory_fraction=.1,num_workers=0,
                selection_metric='rr_penalized_mae',invalid_penalty=30.)
    configs={}
    for seconds in (32,64):
        name=f'rppg_context640_{seconds}'
        cfg=dict(common,route='rppg',input_signal='rppg',window_s=seconds,
                 normalize_rr=True,epochs=100,patience=15,batch_size=8,lr=.001,
                 output=str(out/name))
        if args.pretrain:
            cfg.update(init=str(Path(args.pretrain).resolve()),allow_cross_dataset_init=True,
                       initial_checkpoint_sha256=sha256(args.pretrain),lr=.0001)
        configs[name]=cfg
    for name,corr,spec in [('video64_multitask',0.,0.),('video64_wave_spectral',1.,.1)]:
        configs[name]=dict(common,route='video',window_s=64,epochs=30,patience=10,
            batch_size=1,frame_depth=20,lr=.0001,bvp_weight=.1,
            correlation_weight=corr,spectral_weight=spec,output=str(out/name))
    if args.contact64:
        configs['contact64']=dict(configs['rppg_context640_64'],input_signal='bvp',lr=.001,
                                 output=str(out/'contact64'))
        for key in ('init','allow_cross_dataset_init','initial_checkpoint_sha256'):
            configs['contact64'].pop(key,None)
    return configs


def median_rows(train_rows,test_rows):
    import numpy as np
    value=float(np.median([r['reference'] for r in train_rows]))
    if not np.isfinite(value):raise ValueError('Nonfinite training median')
    return [dict(r,prediction=value,quality=True) for r in test_rows]


def read_predictions(path):
    with Path(path).open(newline='') as handle:rows=list(csv.DictReader(handle))
    for row in rows:
        for key in ('reference','prediction'):row[key]=float(row[key])
        for key in ('start','stop'):row[key]=int(row[key])
        row['quality']=row['quality']=='True'
    return rows


def main():
    args=parser().parse_args()
    os.environ.update(CUDA_VISIBLE_DEVICES=args.gpu,OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',
                      OPENBLAS_NUM_THREADS='4',PYTHONUNBUFFERED='1')
    import torch
    from respiration.models import RhythmFormerExtractor
    from respiration.data import load_index
    from respiration.experiment import WindowDataset,sha256,write_json,write_results
    from respiration.scoring import paired_comparison
    torch.set_num_threads(4)
    out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=True)
    started=time.perf_counter()
    def stage(name,**extra):
        payload=dict(stage=name,elapsed_s=time.perf_counter()-started,**extra)
        write_json(out/'status.json',payload)
        with (out/'stages.jsonl').open('a') as handle:handle.write(json.dumps(payload)+'\n')
        print(json.dumps(payload),flush=True)
    def freeze(path,payload):
        if path.exists() and json.loads(path.read_text(encoding='utf-8'))!=payload:
            raise ValueError(f'Frozen declaration changed: {path}')
        write_json(path,payload)
    def execute(command,log):
        with (out/log).open('w') as handle:
            subprocess.run([sys.executable,*command],cwd=PROJECT,env=dict(os.environ),
                           stdout=handle,stderr=subprocess.STDOUT,check=True)
    try:
        hashes={str(p.relative_to(PROJECT)):sha256(p) for p in (PROJECT/'respiration').glob('*.py')}
        hashes[str(Path(__file__).resolve().relative_to(PROJECT))]=sha256(__file__)
        freeze(out/'source_hashes.json',hashes)
        index=out/'cache/index.json';configs=configurations(args,index)
        records=load_index(args.index)
        declared=dict(source_index_sha256=sha256(args.index),source=snapshot(args.index),
            checkpoint_sha256=sha256(args.checkpoint),configurations=configs,
            split_records=[{k:r[k] for k in ('id','dataset','subject','session','split','split_protocol','session_group') if k in r} for r in records],
            context_frames=640,context_stride=320,baseline64='train_reference_median',
            baseline32_root=str(Path(args.baseline_root).resolve() if args.baseline_root else Path(args.index).resolve().parent.parent),
            study='exposed_single_person_session_development',manual_annotation_status='pending',
            synchronization_independently_verified=False,gpu_physical_index=args.gpu)
        freeze(out/'protocol.json',declared)
        stage('extracting_context640')
        torch.cuda.set_per_process_memory_fraction(.1,torch.device('cuda:0'))
        extractor=RhythmFormerExtractor(args.checkpoint,'cuda:0')
        index=clone_context(args.index,out/'cache',args.checkpoint,extractor)
        del extractor;torch.cuda.empty_cache()
        def cohort(seconds,split):
            ds=WindowDataset(index,split,'rppg',window_s=seconds,stride_s=5,low_bpm=6,high_bpm=36)
            other=WindowDataset(index,split,'video',window_s=seconds,stride_s=5,low_bpm=6,high_bpm=36)
            wrap=lambda rows:[dict(r,prediction=0.,quality=False) for r in rows]
            paired_comparison(wrap(ds.rows),wrap(other.rows))
            if seconds==32:
                old=WindowDataset(args.index,split,'rppg',window_s=32,stride_s=5,low_bpm=6,high_bpm=36)
                paired_comparison(wrap(old.rows),wrap(ds.rows))
            write_json(out/f'windows_{seconds}_{split}.json',dict(rows=ds.rows,rejected=ds.rejected))
            return ds
        # Test reference arrays are not opened until every checkpoint is fixed.
        for seconds in (32,64):
            for split in ('train','val'):cohort(seconds,split)
        stage('prepared')
        if args.prepare_only:return
        for name,cfg in configs.items():
            if not (out/name/'training_summary.json').exists():
                stage('training',variant=name)
                config_path=out/(name+'_config.json');write_json(config_path,cfg)
                execute(['-m','respiration','train','--config',str(config_path)],name+'_train.log')
        # Preserve the hashes proving selection preceded held-out evaluation.
        fixed={name:sha256(out/name/'best.pt') for name in configs}
        freeze(out/'fixed_checkpoints.json',fixed)
        stage('evaluating_fixed_variants')
        cohorts={seconds:cohort(seconds,'test') for seconds in (32,64)}
        results={};predictions={}
        for name,cfg in configs.items():
            if not (out/name/'test/metrics.json').exists():
                execute(['-m','respiration','evaluate','--checkpoint',str(out/name/'best.pt'),
                    '--index',str(index),'--output',str(out/name/'test'),'--device','cuda:0'],name+'_test.log')
            results[name]=json.loads((out/name/'test/metrics.json').read_text(encoding='utf-8'))
            predictions[name]=read_predictions(out/name/'test/predictions.csv')
        train64=cohort(64,'train')
        median=median_rows(train64.rows,cohorts[64].rows)
        baseline=write_results(out/'median64',median,cohorts[64].rejected)
        pairs={name:paired_comparison(predictions['rppg_context640_64'],rows)
               for name,rows in predictions.items() if configs[name]['window_s']==64}
        pairs['median64']=paired_comparison(predictions['rppg_context640_64'],median)
        prior=Path(declared['baseline32_root'])/'rppg_normalized/test/predictions.csv'
        paired32=(paired_comparison(read_predictions(prior),predictions['rppg_context640_32'])
                  if prior.is_file() else None)
        write_json(out/'comparison.json',dict(protocol=declared,results=results,median64=baseline,
            paired64=pairs,paired32_to_original_context160=paired32,
            original32_predictions=str(prior) if prior.is_file() else None,
            fixed_checkpoint_sha256=fixed,elapsed_s=time.perf_counter()-started,
            caveat='32s and 64s references define different cohorts; no direct paired cross-length accuracy claim.'))
        stage('complete',results=results)
    except BaseException as error:
        stage('failed',error=repr(error));raise


if __name__=='__main__':main()
