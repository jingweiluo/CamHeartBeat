"""Predeclared five-fold PhysDrive RR comparison; all sessions grouped by person.

Uses supplied aligned RGB and RESP on the nominal 30-Hz index clock. AFH1 was
used in earlier development and is permanently training-only. No BVP quality
mask is treated as a respiratory label mask. Raw release files stay read-only.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))


def make_folds(subjects, seed=42, exposed=('AFH1',)):
    subjects = sorted(set(subjects))
    held = [s for s in subjects if s not in exposed]
    random.Random(seed).shuffle(held)
    groups = [held[i::5] for i in range(5)]
    if any(not g for g in groups):
        raise ValueError('Five nonempty independent subject groups required')
    plans = []
    for i in range(5):
        test, val = sorted(groups[i]), sorted(groups[(i + 1) % 5])
        train = sorted(set(subjects) - set(test) - set(val))
        assert not (set(train) & set(test) or set(train) & set(val) or set(test) & set(val))
        plans.append(dict(fold=i + 1, train=train, val=val, test=test))
    assert sorted(s for f in plans for s in f['test']) == sorted(held)
    return plans


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def prepare_record(raw, row, output, extractor, checkpoint_hash):
    import cv2
    import numpy as np
    from scipy.io import loadmat
    from respiration.experiment import sha256, write_json
    rid = row['record_id']
    source = raw / row['aligned_prefix']
    target = output / 'cache' / rid
    meta = read_json(source / 'metadata.json')
    expected = dict(record_id=rid, checkpoint_sha256=checkpoint_hash,
                    metadata_sha256=sha256(source / 'metadata.json'),
                    resp_sha256=sha256(source / 'gt/RESP.mat'),
                    preparation_version=1, chunk_frames=640, stride_frames=320)
    marker = target / 'ready.json'
    if marker.exists():
        saved = read_json(marker)
        if saved['identity'] != expected:
            raise ValueError('Prepared record provenance changed: ' + rid)
        for name, digest in saved['array_hashes'].items():
            if sha256(target / name) != digest:
                raise ValueError('Prepared array changed: ' + rid + '/' + name)
        return saved['record']
    target.mkdir(parents=True, exist_ok=True)
    resp = np.asarray(loadmat(source / 'gt/RESP.mat')['RESP']).reshape(-1)
    names = sorted((source / 'Align').glob('*.png'), key=lambda p: int(p.stem))
    if len(names) != meta['frames'] or any(int(p.stem) != 10000+i for i,p in enumerate(names)):
        raise ValueError('Missing or reordered aligned frames: ' + rid)
    if len(resp) != meta['label_lengths']['RESP'] or not np.isfinite(resp).all():
        raise ValueError('Nonfinite RESP or inconsistent length: ' + rid)
    if meta['fps'] != 30 or meta['color_space'] != 'RGB':
        raise ValueError('Unexpected aligned image convention: ' + rid)
    n = min(len(names), len(resp))
    if n < 960:
        raise ValueError('Record shorter than a 32-second window: ' + rid)
    frames = np.lib.format.open_memmap(target / 'frames.partial.npy', mode='w+',
                                      dtype=np.uint8, shape=(n,128,128,3))
    for i, path in enumerate(names[:n]):
        frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if frame is None or frame.shape != (128,128,3):
            raise ValueError('Unreadable aligned RGB frame: ' + str(path))
        frames[i] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frames.flush()
    del frames
    (target / 'frames.partial.npy').replace(target / 'frames.npy')
    np.save(target / 'resp.npy', resp[:n].astype('float32'))
    np.save(target / 'times.npy', np.arange(n, dtype='float64') / 30)
    frames = np.load(target / 'frames.npy', mmap_mode='r', allow_pickle=False)
    blocks = []
    def capture(module, inputs):
        feature = inputs[0].detach().cpu().numpy()
        if feature.shape != (1,64,640) or not np.isfinite(feature).all():
            raise ValueError('Invalid RGB latent: ' + rid)
        blocks.append(feature[0].T.copy())
    extractor.chunk_length, extractor.stride = 640, 320
    hook = extractor.model.ConvBlockLast.register_forward_pre_hook(capture)
    try:
        wave = extractor.predict(frames)
    finally:
        hook.remove()
    starts = list(range(0, max(1, n-640+1), 320))
    if starts[-1] != n-640:
        starts.append(n-640)
    if len(starts) != len(blocks):
        raise ValueError('Feature chunk identity mismatch')
    features, counts = np.zeros((n,64), dtype='float64'), np.zeros((n,1))
    for start, block in zip(starts, blocks):
        features[start:start+640] += block
        counts[start:start+640] += 1
    if not np.all(counts > 0):
        raise ValueError('Uncovered feature samples')
    np.save(target / 'rppg.npy', wave)
    np.save(target / 'visual_features.npy', (features/counts).astype('float32'))
    write_json(target / 'rppg_provenance.json', dict(checkpoint_sha256=checkpoint_hash,
               fs=30, chunk_frames=640, stride_frames=320, normalization='whole-record Standardized',
               shared_forward_with_visual_features=True))
    record = dict(id=rid, dataset='physdrive', subject='physdrive:'+row['subject_id'],
        session=row['session_id'], fs=30, n_frames=n, cache_dir=str(target.resolve()),
        night=bool(row['night']), split='train', split_protocol='subject_disjoint',
        time_start_s=0., time_end_s=(n-1)/30, cache_complete=False,
        provenance=dict(source=str(source), alignment='published nominal frame-index/30Hz',
                        synchronization_independently_verified=False, common_support_samples=n,
                        discarded_frame_tail=len(names)-n, discarded_resp_tail=len(resp)-n,
                        release_rotation_already_applied=meta.get('release_orientation_correction_degrees',0)))
    write_json(marker, dict(identity=expected, record=record,
               array_hashes={name:sha256(target/name) for name in
                            ('frames.npy','resp.npy','times.npy','rppg.npy','visual_features.npy')}))
    return record


def worker(args):
    os.environ.update(CUDA_VISIBLE_DEVICES=args.gpu, OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
                      OPENBLAS_NUM_THREADS='4')
    import cv2
    import torch
    from respiration.models import RhythmFormerExtractor
    from respiration.experiment import sha256, write_json
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(.35)
    out, raw = Path(args.output).resolve(), Path(args.data_root).resolve()
    rows = read_json(out/'protocol.json')['records'][args.shard::2]
    extractor = RhythmFormerExtractor(args.checkpoint, 'cuda:0')
    signature = sha256(args.checkpoint)
    results = []
    for i,row in enumerate(rows):
        write_json(out/f'prepare_worker_{args.shard}.json', dict(stage='preparing_record',
                   current=row['record_id'], completed=i, total=len(rows), gpu=args.gpu))
        results.append(prepare_record(raw,row,out,extractor,signature))
        print(json.dumps(dict(record=row['record_id'], completed=i+1, total=len(rows))),flush=True)
    write_json(out/f'prepared_shard_{args.shard}.json',results)
    write_json(out/f'prepare_worker_{args.shard}.json',dict(stage='complete',completed=len(rows)))


def diagnostics(rows):
    import numpy as np
    result = []
    for subject in sorted({r['subject'] for r in rows}):
        rs = [r for r in rows if r['subject']==subject]
        p,y = (np.asarray([r[k] for r in rs], dtype=float) for k in ('prediction','reference'))
        result.append(dict(subject=subject, n=len(rs), prediction_mean=np.mean(p),
            prediction_std=np.std(p), reference_std=np.std(y), prediction_min=np.min(p),
            prediction_max=np.max(p), pearson=np.corrcoef(p,y)[0,1] if np.std(p)>1e-10 and np.std(y)>1e-10 else None,
            mae=np.mean(abs(p-y)), near_constant=bool(np.std(p)<.1)))
    return result


def run(args):
    os.environ.update(CUDA_VISIBLE_DEVICES='0,1', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
                      OPENBLAS_NUM_THREADS='4', PYTHONUNBUFFERED='1')
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from respiration.data import load_index, validate_splits
    from respiration.experiment import WindowDataset, make_model, _prediction_rows, sha256, write_json, write_results
    from respiration.scoring import paired_comparison, comparison_metrics
    from respiration.visual_rr import VisualWindowDataset
    from scripts.run_cepav_pilot import train_visual
    from scripts.run_visual_rr import digest_rows
    out, raw = Path(args.output).resolve(), Path(args.data_root).resolve()
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    def stage(name, **kw):
        payload=dict(stage=name, updated_utc=datetime.now(timezone.utc).isoformat(),
                     elapsed_s=time.perf_counter()-started, **kw)
        write_json(out/'status.json',payload)
        print(json.dumps(payload),flush=True)
    try:
        if (out/'protocol.json').exists():
            raise ValueError('Use a fresh output directory; frozen experiment cannot be overwritten')
        rows = read_json(raw/'metadata/records.json')
        selected = [r for r in rows if r['aligned_rgb_available']]
        subjects = sorted({r['subject_id'] for r in selected})
        if len(subjects)<10 or not any(s=='AFH1' for s in subjects):
            raise ValueError('Unexpected release subject inventory')
        if torch.cuda.device_count()<2:
            raise RuntimeError('This declared launcher requires both GPU 0 and GPU 1')
        from scipy.io import loadmat
        for row in selected:
            source=raw/row['aligned_prefix']
            resp=np.asarray(loadmat(source/'gt/RESP.mat')['RESP']).reshape(-1)
            if not np.isfinite(resp).all():
                raise ValueError('RESP integrity issue; inspect before starting: '+row['record_id'])
        folds = make_folds(subjects)
        hashes = {str(p.relative_to(PROJECT)):sha256(p) for p in
                  [*sorted((PROJECT/'respiration').glob('*.py')), Path(__file__).resolve(),
                   PROJECT/'scripts/run_cepav_pilot.py',PROJECT/'scripts/run_visual_rr.py',
                   PROJECT/'neural_methods/model/RhythmFormer.py']}
        protocol = dict(study='physdrive_full_aligned_five_fold_subject_disjoint',seed=42,
            data_root=str(raw), records=selected, n_subjects=len(subjects), n_records=len(selected),
            excluded_records=[dict(id=r['record_id'],reason='no_supplied_aligned_RGB_derivative')
                              for r in rows if not r['aligned_rgb_available']],
            folds=folds, permanently_training_only=['AFH1'], reason='previously_exposed_development_subject',
            n_independent_oof_subjects=len(subjects)-1, window_s=32, stride_s=5, low_bpm=6,high_bpm=36,
            route1='frozen RhythmFormer scalar rPPG -> BIDMC-initialized RRWaveNet',
            route2='frozen RhythmFormer 64-channel RGB latent -> temporal CNN direct RR',
            chunk_frames=640,stride_frames=320, shared_extractor_forward=True,
            route1_epochs=60, route1_patience=10, route1_batch_size=32,route1_lr=.0001,
            route2_epochs=100,route2_patience=15,route2_batch_size=8,route2_lr=.0003,
            primary_selection='validation missing-prediction-penalized window MAE; penalty 30 bpm',
            primary_evaluation='independent-subject macro MAE; also report window MAE, coverage, RMSE, Pearson',
            night_included=True, bvp_quality_mask_applied=False, video_quality_mask_applied=False,
            cohort='all supplied aligned RGB, common image/RESP support; invalid reference windows logged',
            reference='RESP belt waveform, dominant frequency 6-36 bpm; not manually verified breath counts',
            synchronization_independently_verified=False, timing='provided nominal 30Hz frame-index clocks',
            test_used_for_selection=False,preprocessing_stats='training windows only, unlabeled per-record image normalization',
            checkpoint=str(Path(args.checkpoint).resolve()),checkpoint_sha256=sha256(args.checkpoint),
            init=str(Path(args.init).resolve()),init_sha256=sha256(args.init),source_hashes=hashes,
            diagnostics=['training median constant baseline','zero input','time-permuted input',
                         'per-subject prediction std and correlation','day/night breakdown'],
            interpretation='A mean MAE below 5 alone does not establish clinical acceptance or breathing tracking.')
        write_json(out/'protocol.json',protocol)
        protocol_hash=sha256(out/'protocol.json')
        handles=[]
        stage('preparing_and_extracting_two_gpus',records=len(selected),subjects=len(subjects))
        for shard in range(2):
            log=(out/f'prepare_gpu{shard}.log').open('w')
            proc=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'--worker',
                '--shard',str(shard),'--gpu',str(shard),'--data-root',str(raw),'--output',str(out),
                '--checkpoint',args.checkpoint],stdout=log,stderr=subprocess.STDOUT,cwd=PROJECT)
            handles.append((proc,log))
        while any(p.poll() is None for p,_ in handles):
            for p,_ in handles:
                if p.poll() not in (None,0):
                    for other,_ in handles:
                        if other.poll() is None:other.terminate()
                    raise RuntimeError('Preparation worker failed; see per-GPU log')
            time.sleep(5)
        for p,log in handles:
            log.close()
            if p.returncode:raise RuntimeError('Preparation worker failed')
        records=sorted(sum([read_json(out/f'prepared_shard_{i}.json') for i in range(2)],[]),key=lambda r:r['id'])
        write_json(out/'prepared_index.json',dict(records=records))
        torch.set_num_threads(4)
        device=torch.device('cuda:1')
        torch.cuda.set_per_process_memory_fraction(.35,device)
        pooled={k:[] for k in ('route1','route2','baseline','route1_zero','route1_time_permuted',
                              'route2_zero','route2_time_permuted')}
        excluded=[]
        for fold in folds:
            if sha256(out/'protocol.json')!=protocol_hash:raise ValueError('Protocol changed')
            folder=out/f"fold_{fold['fold']}";folder.mkdir()
            mapping={'physdrive:'+s:split for split in ('train','val','test') for s in fold[split]}
            rotated=[dict(r,split=mapping[r['subject']]) for r in records]
            validate_splits(rotated)
            index=folder/'index.json';write_json(index,dict(records=rotated))
            cfg=dict(route='rppg', index=str(index), output=str(folder/'route1'),window_s=32,
                stride_s=5,low_bpm=6,high_bpm=36,seed=42,epochs=60,patience=10,batch_size=32,
                lr=.0001,normalize_rr=True,init=args.init,allow_cross_dataset_init=True,
                device='cuda:0',num_workers=0,gpu_memory_fraction=.35,
                selection_metric='rr_penalized_mae',invalid_penalty=30.)
            write_json(folder/'route1_protocol.json',cfg)
            stage('training_both_routes',fold=fold['fold'])
            log=(folder/'route1_train.log').open('w')
            env=dict(os.environ,CUDA_VISIBLE_DEVICES='0')
            process=subprocess.Popen([sys.executable,'-m','respiration','train','--config',
                str(folder/'route1_protocol.json')],cwd=PROJECT,env=env,stdout=log,stderr=subprocess.STDOUT)
            vcfg=dict(route='video_latent_rr',index=str(index),output=str(folder/'route2'),
                split_protocol='subject_disjoint',seed=42,window_s=32,stride_s=5,low_bpm=6,high_bpm=36,
                frozen_backbone=True,feature_source='shared 640-frame RhythmFormer RGB latent')
            try:
                visual=train_visual(index,out/'cache',folder/'route2',vcfg,device,stage)
            except BaseException:
                process.terminate();process.wait();log.close();raise
            rc=process.wait();log.close()
            if rc:raise RuntimeError('Route1 training failed; see fold log')
            fixed={name:sha256(folder/name/'best.pt') for name in ('route1','route2')}
            write_json(folder/'fixed_checkpoints.json',dict(sha256=fixed,test_opened=False))
            stage('evaluating_frozen_test',fold=fold['fold'])
            test=WindowDataset(index,'test','rppg',32,5,6,36)
            write_json(folder/'windows_test.json',dict(rows=test.rows,rejected=test.rejected,
                       cohort_sha256=digest_rows(test.rows)))
            predictions={}
            model=make_model('rppg').to(device)
            payload=torch.load(folder/'route1/best.pt',map_location='cpu',weights_only=True)
            model.load_state_dict(payload['state_dict']);model.eval()
            with torch.inference_mode():
                for mode in ('original','zero','time_permuted'):
                    rr=[]
                    for batch in DataLoader(test,batch_size=32,shuffle=False,num_workers=0):
                        x=batch['x'].clone()
                        if mode=='zero':x.zero_()
                        elif mode=='time_permuted':
                            for j,i in enumerate(batch['index']):
                                x[j]=x[j,torch.from_numpy(np.random.default_rng(42+int(i)).permutation(x.shape[1]))]
                        rr.extend(_prediction_rows(model(x.to(device)),test,batch['index'],payload['config']))
                    predictions['route1' if mode=='original' else 'route1_'+mode]=rr
            for mode in (None,'zero','time_permuted'):
                predictions['route2' if mode is None else 'route2_'+mode]=visual['predict'](
                    VisualWindowDataset(test.rows,out/'cache',visual['stats'],mode))
            median=float(np.median([r['reference'] for r in visual['train'].rows]))
            predictions['baseline']=[dict(r,prediction=median,quality=True) for r in test.rows]
            for name,rs in predictions.items():
                paired_comparison(predictions['route1'],rs)
                write_results(folder/name/'test',rs,test.rejected)
                write_json(folder/name/'test/prediction_diagnostics.json',diagnostics(rs))
                pooled[name].extend(rs)
            excluded.extend(test.rejected)
            write_json(folder/'comparison.json',{k:comparison_metrics(v) for k,v in predictions.items()})
            if any(sha256(folder/k/'best.pt')!=v for k,v in fixed.items()):raise ValueError('Checkpoint changed after test')
            del visual, model, payload
            torch.cuda.empty_cache()
        night={r['id']:r['night'] for r in records}
        summary={}
        for name,rs in pooled.items():
            summary[name]=write_results(out/'pooled'/name,rs,excluded)
            ds=diagnostics(rs)
            write_json(out/'pooled'/name/'prediction_diagnostics.json',ds)
            maes=np.array([r['mae'] for r in ds]);rng=np.random.default_rng(42)
            ci=np.percentile([np.mean(rng.choice(maes,len(maes),replace=True)) for _ in range(2000)],[2.5,97.5])
            summary[name]['equal_subject_finite_mae_bootstrap_ci95']=ci.tolist()
            summary[name]['day_night']={str(flag):comparison_metrics([r for r in rs if night[r['id']]==flag]) for flag in (False,True)}
        write_json(out/'comparison.json',summary)
        if sha256(out/'protocol.json')!=protocol_hash:raise ValueError('Protocol changed')
        stage('complete',comparison=str(out/'comparison.json'))
    except BaseException as error:
        stage('failed',error=repr(error))
        raise


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',default='/data/dongfeng_datasets/PhysDrive-multimodal-v1.0')
    p.add_argument('--output',required=True)
    p.add_argument('--checkpoint',default=str(PROJECT/'PreTrainedModels/UBFC_cross_RhythmFormer.pth'))
    p.add_argument('--init',default='/data/cbc/experiments/resp_transfer_20261124_01/bidmc_pretraining/best.pt')
    p.add_argument('--worker',action='store_true')
    p.add_argument('--shard',type=int,choices=(0,1),default=0)
    p.add_argument('--gpu',default='0')
    return p


if __name__=='__main__':
    args=parser().parse_args()
    worker(args) if args.worker else run(args)
