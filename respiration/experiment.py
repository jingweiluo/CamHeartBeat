"""Subject-disjoint training and held-out evaluation for two respiratory routes."""
import csv
import hashlib
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .data import load_index
from .models import RRWaveNet, VideoRespNet, load_checkpoint_strict
from .signals import estimate_rr, metrics, standardize
from .protocol import split_protocol,group_key
from .scoring import comparison_metrics,selection_score
from .objectives import fit_target_transform,encode_rr,decode_rr,respiratory_objective,rebase_rr_head


def write_json(path, payload):
    """Strict JSON, representing undefined metrics as null rather than NaN."""
    def clean(x):
        if isinstance(x, dict):
            return {str(k): clean(v) for k, v in x.items()}
        if isinstance(x, (tuple, list)):
            return [clean(v) for v in x]
        if isinstance(x, (float, np.floating)):
            return float(x) if math.isfinite(x) else None
        if isinstance(x, np.integer):
            return int(x)
        return x
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(payload), indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


class InvalidInputSignal(ValueError):
    """A valid-reference window for which the rPPG model has no usable signal."""


def integrate_differences(difference):
    """Invert d[t]=s[t+1]-s[t]; discard the unsupervised terminal padding."""
    difference=np.asarray(difference)
    return np.concatenate([np.zeros(1,dtype=difference.dtype),np.cumsum(difference[:-1])])


class WindowDataset(Dataset):
    """Only read labels belonging to the requested split, never adjacent sessions."""
    def __init__(self, index, split, route, window_s=32, stride_s=5,
                 low_bpm=6, high_bpm=36, datasets=None, frame_depth=20,input_signal='rppg'):
        if route not in ('rppg', 'video') or split not in ('train', 'val', 'test'):
            raise ValueError('Unknown route/split')
        if window_s <= 0 or stride_s <= 0:
            raise ValueError('Window and stride must be positive')
        self.route, self.rows, self.rejected = route, [], []
        if input_signal not in ('rppg','bvp') or (route=='video' and input_signal!='rppg'):
            raise ValueError('input_signal must be rppg, or bvp for contact-only controls')
        self.input_signal=input_signal
        self.frontend_hashes=set()
        self.window_s, self.low_bpm, self.high_bpm = window_s, low_bpm, high_bpm
        records = load_index(index)
        for record in records:
            if record['split'] != split or (datasets and record['dataset'] not in datasets):
                continue
            cache, fs = Path(record['cache_dir']), float(record['fs'])
            length, stride = round(window_s*fs), max(1, round(stride_s*fs))
            if not np.isclose(length, window_s*fs) or length < 20:
                raise ValueError('Window must contain an integer number of at least 20 samples')
            if route == 'video' and length % frame_depth:
                raise ValueError('Video window samples must be divisible by frame_depth')
            resp = np.load(cache/'resp.npy', mmap_mode='r', allow_pickle=False)
            times = np.load(cache/'times.npy', mmap_mode='r', allow_pickle=False)
            if len(resp) != record['n_frames'] or len(times) != len(resp):
                raise ValueError('RESP/time cache length mismatch')
            if not np.allclose(np.diff(times), 1/fs, atol=1e-6, rtol=1e-4):
                raise ValueError('Cache requires uniform timestamps consistent with fs')
            source = cache/(input_signal+'.npy' if route == 'rppg' else 'frames.npy')
            if not source.exists():
                raise ValueError(f'Missing {source.name}; extract rppg before training route one')
            inputs = np.load(source, mmap_mode='r', allow_pickle=False)
            if len(inputs) != len(resp):
                raise ValueError('Input/label cache length mismatch')
            if route == 'video' and (inputs.dtype != np.uint8 or inputs.shape[1:] != (128,128,3)):
                raise ValueError('Expected uint8 face cache (T,128,128,3)')
            if route == 'rppg' and inputs.ndim != 1:
                raise ValueError('Expected scalar raw rppg per frame')
            if route=='rppg' and input_signal=='rppg' and record['dataset']!='synthetic':
                provenance_path=cache/'rppg_provenance.json'
                if not provenance_path.exists():
                    raise ValueError('Missing rppg provenance; use the extract command')
                provenance=json.loads(provenance_path.read_text(encoding='utf-8'))
                self.frontend_hashes.add(provenance['checkpoint_sha256'])
            if len(resp) < length:
                self.rejected.append(dict(id=record['id'], reason='record_shorter_than_window'))
            for start in range(0, len(resp)-length+1, stride):
                row = {k: record[k] for k in ('id','dataset','subject','session')}
                rr = estimate_rr(resp[start:start+length], fs, low_bpm, high_bpm)
                row.update(start=start, stop=start+length, fs=fs, cache_dir=str(cache),
                           time_s=float(times[start]), reference=rr)
                if not np.isfinite(rr):
                    self.rejected.append(dict(row, reason='invalid_reference'))
                else:
                    self.rows.append(row)
        if not self.rows:
            raise ValueError(f'No valid {split} windows: check independent RESP, duration and datasets')

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        cache, start, stop = Path(row['cache_dir']), row['start'], row['stop']
        resp = np.load(cache/'resp.npy', mmap_mode='r')[start:stop]
        normalized = standardize(resp).astype('float32')
        diff = np.append(np.diff(normalized), 0).astype('float32')
        if self.route == 'rppg':
            x = np.load(cache/(self.input_signal+'.npy'), mmap_mode='r')[start:stop]
            if not np.isfinite(x).all() or np.std(x) < 1e-10:
                raise InvalidInputSignal(f'Invalid/flat rppg in {row["id"]}')
            # One affine window normalization preserves intra-window AM/FM.
            x = standardize(x).astype('float32')
        else:
            import cv2
            frames = np.load(cache/'frames.npy', mmap_mode='r')[start:stop]
            x = np.stack([cv2.resize(frame, (36,36), interpolation=cv2.INTER_AREA) for frame in frames])
            x = x.transpose(0,3,1,2).astype('float32')
        item = dict(x=torch.from_numpy(x.copy()), resp_diff=torch.from_numpy(diff),
                    rr=torch.tensor(row['reference'], dtype=torch.float32), index=i,fs=row['fs'])
        bvp_path = cache/'bvp.npy'
        if bvp_path.exists():
            bvp = standardize(np.load(bvp_path, mmap_mode='r')[start:stop])
            bvp_diff = np.append(np.diff(bvp), 0).astype('float32')
            item.update(bvp_diff=torch.from_numpy(bvp_diff), has_bvp=True)
        else:
            item.update(bvp_diff=torch.zeros_like(item['resp_diff']), has_bvp=False)
        return item


def make_model(route, frame_depth=20):
    return RRWaveNet() if route == 'rppg' else VideoRespNet(frame_depth=frame_depth)


def resolve_device(value='auto'):
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu') if value == 'auto' else torch.device(value)


def _loss(model, batch, route, device, bvp_weight=0, return_output=False,config=None):
    config=config or {}
    output = model(batch['x'].to(device))
    if route == 'rppg':
        target=batch['rr'].to(device)
        if config.get('target_transform'):
            target=encode_rr(target,config['target_transform'])
        loss=nn.functional.mse_loss(output, target)
        return (loss,output) if return_output else loss
    # Do not include the appended zero diff in the supervised signal loss.
    fs=float(batch.get('fs',torch.tensor([30.]))[0])
    loss=respiratory_objective(output['resp_diff'],batch['resp_diff'].to(device),fs,
        config.get('correlation_weight',0),config.get('spectral_weight',0),
        config.get('low_bpm',6),config.get('high_bpm',36))
    if bvp_weight:
        keep = batch['has_bvp'].to(device)
        if not keep.all():
            raise ValueError('bvp_weight > 0 requires independent BVP for every training/validation window')
        loss = loss + bvp_weight * nn.functional.mse_loss(
            output['bvp_diff'][:,:-1], batch['bvp_diff'].to(device)[:,:-1])
    return (loss,output) if return_output else loss


def _prediction_rows(output,dataset,indices,config):
    rows=[]
    for j,i in enumerate(indices):
        row=dict(dataset.rows[int(i)])
        if config['route']=='rppg':
            decoded=decode_rr(output[j],config['target_transform']) if config.get('target_transform') else output[j]
            prediction=float(decoded.detach().cpu())
            quality=np.isfinite(prediction) and config.get('low_bpm',6)<=prediction<=config.get('high_bpm',36)
        else:
            wave=integrate_differences(output['resp_diff'][j].detach().cpu().numpy())
            prediction=estimate_rr(wave,row['fs'],config.get('low_bpm',6),config.get('high_bpm',36))
            quality=np.isfinite(prediction)
        rows.append(dict(row,prediction=prediction,quality=bool(quality)))
    return rows


def _seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def _dataset(config, split):
    return WindowDataset(config['index'], split, config['route'], config.get('window_s',32),
        config.get('stride_s',5), config.get('low_bpm',6), config.get('high_bpm',36),
        config.get('train_datasets') if split in ('train','val') else config.get('eval_datasets'),
        config.get('frame_depth',20),config.get('input_signal','rppg'))


def run_training(config):
    config = dict(config)
    config.setdefault('input_signal','rppg')
    if any(not math.isfinite(float(config.get(k,0))) or float(config.get(k,0))<0
           for k in ('bvp_weight','correlation_weight','spectral_weight')):
        raise ValueError('Objective weights must be finite and nonnegative')
    output = Path(config['output']).resolve()
    if (output/'best.pt').exists():
        raise ValueError('Output already contains a trained model; choose a new output directory')
    output.mkdir(parents=True, exist_ok=True)
    _seed(int(config.get('seed',42)))
    device = resolve_device(config.get('device','auto'))
    if device.type=='cuda' and config.get('gpu_memory_fraction') is not None:
        fraction=float(config['gpu_memory_fraction'])
        if not 0<fraction<=1:
            raise ValueError('gpu_memory_fraction must be in (0,1]')
        torch.cuda.set_per_process_memory_fraction(fraction,device)
    route = config['route']
    records=load_index(config['index'])
    protocol=split_protocol(records)
    config['split_protocol']=protocol
    train, val = _dataset(config,'train'), _dataset(config,'val')
    if config.get('normalize_rr') and route=='rppg':
        config['target_transform']=fit_target_transform([r['reference'] for r in train.rows])
    elif config.get('target_transform'):
        raise ValueError('target_transform is fitted by training; use normalize_rr')
    frontend_hashes=train.frontend_hashes | val.frontend_hashes
    if len(frontend_hashes)>1:
        raise ValueError('Train/validation rppg were generated with different frontend weights')
    config['frontend_hashes']=sorted(frontend_hashes)
    model = make_model(route, config.get('frame_depth',20)).to(device)
    external_init=False
    if config.get('init'):
        initial = torch.load(config['init'], map_location='cpu', weights_only=True)
        if initial.get('route') != route:
            raise ValueError('Initialization route mismatch')
        previous_protocol=initial.get('config',{}).get('split_protocol','subject_disjoint')
        lineage=initial.get('config',{}).get('pretraining_splits',[])
        if lineage:
            if any(not r.get('dataset') for r in lineage) or {r['dataset'] for r in lineage} & {r['dataset'] for r in records}:
                raise ValueError('Pretraining lineage overlaps current dataset or lacks dataset identity')
            config['pretraining_splits']=lineage
        if config.get('allow_cross_dataset_init'):
            previous=initial.get('splits',[])+lineage
            external_init=bool(previous) and all(r.get('dataset') for r in previous)
            known_datasets={r['dataset'] for r in previous} if external_init else set()
            if not external_init or known_datasets & {r['dataset'] for r in records}:
                raise ValueError('Cross-dataset initialization requires documented disjoint datasets')
            config['pretraining_splits']=previous
            config['initial_checkpoint_sha256']=sha256(config['init'])
        elif previous_protocol!=protocol:
            raise ValueError('Initialization split protocol mismatch')
        current_test={group_key(r,protocol) for r in records if r['split']=='test'}
        inherited={group_key(r,protocol) for r in initial.get('splits',[]) if r['split'] in ('train','val')} if not external_init else set()
        if current_test & inherited:
            raise ValueError('Initialization model already saw current test subjects')
        current_val={group_key(r,protocol) for r in records if r['split']=='val'}
        inherited_train={group_key(r,protocol) for r in initial.get('splits',[]) if r['split']=='train'} if not external_init else set()
        if current_val & inherited_train:
            raise ValueError('Current validation subjects were training subjects of initialization model')
        load_checkpoint_strict(model, initial['state_dict'])
        if route=='rppg':
            rebase_rr_head(model.head[-1],initial.get('config',{}).get('target_transform'),config.get('target_transform'))
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(config.get('lr',1e-4)))
    batch_size = int(config.get('batch_size',1))
    workers = int(config.get('num_workers',0))
    loaders = {name: DataLoader(ds, batch_size=batch_size, shuffle=name=='train', num_workers=workers)
               for name, ds in [('train',train),('val',val)]}
    # A stable split declaration is included in every checkpoint and result.
    split_signature = [{k:r[k] for k in ('id','dataset','subject','session','split','split_protocol','session_group') if k in r} for r in records]
    if config.get('init') and not external_init:
        # Carry forward every person used to fit/select the initialization model.
        inherited_splits=[r for r in initial.get('splits',[]) if r['split'] in ('train','val')]
        for previous in inherited_splits:
            if previous not in split_signature:
                split_signature.append(previous)
    config['index_sha256'] = sha256(config['index'])
    config['device_used'] = str(device)
    config['torch_version'] = str(torch.__version__)
    config['n_train_windows'], config['n_val_windows'] = len(train),len(val)
    write_json(output/'config.json', config)
    write_json(output/'splits.json', split_signature)
    write_json(output/'excluded_windows.json', {'train':train.rejected, 'val':val.rejected})
    history, best, stale = [], float('inf'), 0
    if device.type=='cuda':torch.cuda.reset_peak_memory_stats(device)
    start_time = time.perf_counter()
    for epoch in range(int(config.get('epochs',30))):
        losses = {}
        validation_rows=[]
        for name in ('train','val'):
            model.train(name=='train')
            total, samples = 0., 0
            with torch.set_grad_enabled(name=='train'):
                for batch in loaders[name]:
                    if name=='train':
                        optimizer.zero_grad(set_to_none=True)
                    loss,result = _loss(model,batch,route,device,float(config.get('bvp_weight',0)),return_output=True,config=config)
                    if not torch.isfinite(loss):
                        raise RuntimeError(f'Nonfinite {name} loss; check signals and learning rate')
                    if name=='train':
                        loss.backward()
                        nn.utils.clip_grad_norm_(model.parameters(),1.)
                        optimizer.step()
                    else:
                        validation_rows.extend(_prediction_rows(result,val,batch['index'],config))
                    n = len(batch['rr'])
                    total += float(loss.detach())*n
                    samples += n
            losses[name] = total/samples
        val_score=selection_score(validation_rows,float(config.get('invalid_penalty',30)))
        if config.get('selection_metric','val_loss') not in ('val_loss','rr_penalized_mae'):
            raise ValueError('selection_metric must be val_loss or rr_penalized_mae')
        score=val_score if config.get('selection_metric')=='rr_penalized_mae' else losses['val']
        history.append(dict(epoch=epoch+1, **losses,val_rr_penalized_mae=val_score,
                            val_rr_coverage=metrics(validation_rows)['coverage'],selection_score=score))
        print(json.dumps(history[-1]), flush=True)
        write_json(output/'history.json',history)
        if score < best:
            best, stale = score, 0
            payload = dict(state_dict=model.state_dict(), route=route, config=config,
                           epoch=epoch+1, val_loss=losses['val'],val_score=val_score,
                           selection_score=score,splits=split_signature)
            torch.save(payload, output/'best.pt')
        else:
            stale += 1
        if stale >= int(config.get('patience',8)):
            break
    if not (output/'best.pt').exists():
        raise ValueError('epochs must be at least 1')
    write_json(output/'training_summary.json',dict(best_selection_score=best,
        selection_metric=config.get('selection_metric','val_loss'),epochs=len(history),
        elapsed_s=time.perf_counter()-start_time, real_data_performance_evaluated=False,
        peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type=='cuda' else 0))
    return output/'best.pt'


def write_results(output, rows, excluded=None):
    output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    summary=comparison_metrics(rows)
    fields=['id','dataset','subject','session','start','stop','time_s','reference','prediction','quality']
    with (output/'predictions.csv').open('w',newline='',encoding='utf-8') as handle:
        writer=csv.DictWriter(handle,fieldnames=fields,extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    write_json(output/'metrics.json',summary)
    write_json(output/'excluded_reference_windows.json',excluded or [])
    return summary


def run_evaluation(checkpoint,index,output,device='auto',split='test',datasets=None):
    device=resolve_device(device)
    payload=torch.load(checkpoint,map_location='cpu',weights_only=True)
    config=dict(payload['config'],index=str(index),eval_datasets=datasets)
    current_records=load_index(index)
    lineage=config.get('pretraining_splits',[])
    if lineage and (any(not r.get('dataset') for r in lineage)
                   or {r['dataset'] for r in lineage} & {r['dataset'] for r in current_records}):
        raise ValueError('Evaluation dataset overlaps documented pretraining lineage')
    protocol=split_protocol(current_records)
    if protocol!=config.get('split_protocol','subject_disjoint'):
        raise ValueError('Evaluation split protocol differs from checkpoint')
    # Never silently evaluate a model against its own training/validation people.
    if split=='test':
        known={group_key(r,protocol) for r in payload['splits'] if r['split'] in ('train','val')}
        requested={group_key(r,protocol) for r in current_records
                   if r['split']=='test' and (not datasets or r['dataset'] in datasets)}
        if known & requested:
            raise ValueError(f'Test subjects overlap checkpoint training/validation: {sorted(known & requested)}')
    dataset=_dataset(config,split)
    if sorted(dataset.frontend_hashes)!=config.get('frontend_hashes',[]):
        raise ValueError('Evaluation rppg frontend differs from the training frontend')
    model=make_model(payload['route'],config.get('frame_depth',20)).to(device)
    load_checkpoint_strict(model,payload['state_dict'])
    model.eval()
    rows=[]
    with torch.inference_mode():
        for i in range(len(dataset)):
            try:
                batch=dataset[i]
            except InvalidInputSignal:
                rows.append(dict(dataset.rows[i],prediction=float('nan'),quality=False))
                continue
            result=model(batch['x'][None].to(device))
            rows.extend(_prediction_rows(result,dataset,[i],config))
    summary=write_results(output,rows,dataset.rejected)
    write_json(Path(output)/'evaluation_provenance.json',dict(checkpoint=str(Path(checkpoint).resolve()),
        checkpoint_sha256=sha256(checkpoint),index_sha256=sha256(index),split=split,datasets=datasets,
        config=config,synthetic_only=all(r['dataset']=='synthetic' for r in rows)))
    return summary
