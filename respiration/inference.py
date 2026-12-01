"""Label-free offline RR inference for the two existing experimental routes.

No reference waveform or server is needed. `valid` only checks usable input and
the configured numeric range; it is not an accuracy/confidence certificate.
"""
import csv
import json
import re
from pathlib import Path
import tempfile

import numpy as np
import torch
from scipy.signal import resample_poly

from .models import RRWaveNet, RhythmFormerExtractor, load_checkpoint_strict
from .visual_rr import VisualRRHead
from .control_study import LongVisualHead
from .experiment import resolve_device, sha256, write_json

PROJECT=Path(__file__).resolve().parents[1]
OFFICIAL_FRONTEND_SHA256='82221b2f574d94c94b2ddd9f80e725242b9e2ce1aa875a06c7afea964f94b656'
DEFAULT_FRONTEND=PROJECT/'PreTrainedModels/UBFC_cross_RhythmFormer.pth'
DEFAULT_RPPG=PROJECT/'checkpoints/respiration/rppg_bidmc_fold1.pt'
DEFAULT_VISUAL=PROJECT/'checkpoints/respiration/visual_short_fold1.pt'


class RRHead:
    def __init__(self,checkpoint,device='auto'):
        self.path=Path(checkpoint).resolve()
        if not self.path.is_file():
            raise FileNotFoundError(f'RR checkpoint not found: {self.path}. See RESPIRATION_INTEGRATION.md.')
        self.device=resolve_device(device)
        payload=torch.load(self.path,map_location='cpu',weights_only=True)
        cfg=payload.get('config',{})
        kind=cfg.get('kind')
        if kind is None:
            kind={'rppg':'rppg','video_latent_rr':'visual_short'}.get(cfg.get('route'))
        if kind not in ('rppg','visual_short','visual_long') or cfg.get('input_signal')=='bvp':
            raise ValueError('Use a camera-rPPG RRWaveNet or visual TCN checkpoint; contact-BVP/MTTS-CAN heads are not supported here')
        self.kind=kind;self.config=cfg
        self.window_s=float(cfg.get('window_s',32));self.fs=30.
        self.low_bpm=float(cfg.get('low_bpm',6));self.high_bpm=float(cfg.get('high_bpm',36))
        if not np.isfinite(self.window_s) or self.window_s<=0 or not np.isclose(self.window_s*30,round(self.window_s*30)):
            raise ValueError('Checkpoint has an invalid window duration')
        self.target=cfg.get('target') or cfg.get('target_transform')
        self.visual_stats=None
        if kind.startswith('visual'):
            old=cfg.get('stats',{})
            self.target=self.target or old.get('target')
            stats=cfg.get('visual_stats')
            if stats is None:stats=dict(mean=old.get('feature_mean'),scale=old.get('feature_scale'))
            self.visual_stats={k:np.asarray(stats.get(k),dtype=np.float32) for k in ('mean','scale')}
            if any(x.shape!=(64,) or not np.isfinite(x).all() for x in self.visual_stats.values()) or np.any(self.visual_stats['scale']<=0):
                raise ValueError('Visual checkpoint requires finite training-only 64-channel mean/scale')
        elif self.target is None and cfg.get('kind') is None:
            self.target=dict(mean=0.,scale=1.) # legacy RRWaveNet predicted bpm directly
        if (not isinstance(self.target,dict) or not np.isfinite(self.target.get('mean',np.nan))
                or not np.isfinite(self.target.get('scale',np.nan)) or self.target['scale']<=0):
            raise ValueError('Checkpoint is missing its target normalization')
        self.model=(RRWaveNet() if kind=='rppg' else VisualRRHead() if kind=='visual_short' else LongVisualHead())
        load_checkpoint_strict(self.model,payload['state_dict'])
        self.model.to(self.device).eval().requires_grad_(False)

    @torch.inference_mode()
    def predict_window(self,values):
        x=np.asarray(values,dtype=np.float32)
        length=round(self.window_s*self.fs)
        expected=(length,) if self.kind=='rppg' else (length,64)
        if x.shape!=expected:raise ValueError(f'Expected {expected}, got {x.shape}')
        if not np.isfinite(x).all():return dict(rr_bpm=None,valid=False,reason='nonfinite_input')
        if self.kind=='rppg':
            if x.std()<1e-8:return dict(rr_bpm=None,valid=False,reason='flat_input')
            x=(x-x.mean())/x.std()
        else:
            x=(x-self.visual_stats['mean'])/self.visual_stats['scale']
            if self.kind=='visual_long':x=resample_poly(x,1,15,axis=0).astype(np.float32)
            x=x.T
        value=float(self.model(torch.from_numpy(x.copy())[None].to(self.device))[0].cpu())
        value=value*self.target['scale']+self.target['mean']
        if not np.isfinite(value):return dict(rr_bpm=None,valid=False,reason='nonfinite_prediction')
        valid=bool(self.low_bpm<=value<=self.high_bpm)
        return dict(rr_bpm=value,valid=valid,reason='numeric_range_only' if valid else 'outside_training_range')


def predict_windows(head,values,fs=30,stride_s=5):
    if not np.isfinite(fs) or not np.isclose(fs,head.fs):
        raise ValueError('Current checkpoints require an explicitly sampled 30Hz input')
    if not np.isfinite(stride_s) or stride_s<=0 or not np.isclose(stride_s*fs,round(stride_s*fs)):
        raise ValueError('stride_s must be a positive integer number of samples')
    x=np.asarray(values)
    length=round(head.window_s*fs);stride=round(stride_s*fs)
    if len(x)<length:raise ValueError(f'At least {length} samples ({head.window_s:g}s at 30Hz) are required')
    return [dict(start=i,stop=i+length,start_s=i/fs,end_s=(i+length)/fs,
                 **head.predict_window(x[i:i+length])) for i in range(0,len(x)-length+1,stride)]


def resolve_frontend_context(heads,chunk=None,stride=None):
    if (chunk is None) != (stride is None):
        raise ValueError('Specify both frontend chunk and stride')
    explicit = None if chunk is None else (chunk, stride)
    contexts = set()
    for head in heads:
        cfg = head.config
        provenance = cfg.get('feature_provenance') or {}
        known = (cfg.get('chunk_frames'), cfg.get('stride_frames'))
        feature_context = (provenance.get('chunk_frames'), provenance.get('stride_frames'))
        if known != (None, None) and feature_context != (None, None) and known != feature_context:
            raise ValueError('Frontend context mismatch in checkpoint provenance')
        if known == (None, None):
            known = feature_context
        if known == (None, None):
            if explicit is None:
                raise ValueError('Missing frontend context provenance; specify chunk and stride explicitly')
            known = explicit
        elif None in known:
            raise ValueError('Incomplete frontend context provenance')
        elif explicit is not None and known != explicit:
            raise ValueError('Frontend context mismatch with checkpoint provenance')
        if not all(isinstance(x, int) and not isinstance(x, bool) for x in known) or not 1 <= known[1] <= known[0]:
            raise ValueError('Invalid frontend chunk or stride')
        contexts.add(known)
    if len(contexts) != 1:
        raise ValueError('Different frontend contexts: run the routes separately')
    return contexts.pop()


def resolve_frontend_signature(heads,explicit=None):
    if explicit is not None and not re.fullmatch(r'[0-9a-fA-F]{64}',explicit):
        raise ValueError('Frontend SHA256 must contain 64 hexadecimal characters')
    explicit = explicit.lower() if explicit is not None else None
    signatures = set()
    for head in heads:
        cfg = head.config
        provenance = cfg.get('feature_provenance') or {}
        hashes = cfg.get('frontend_hashes') or []
        if len(hashes) > 1:
            raise ValueError('Multiple training frontend hashes cannot be inferred together')
        known = hashes[0] if hashes else provenance.get('checkpoint_sha256')
        feature_hash = provenance.get('checkpoint_sha256')
        if known and feature_hash and known != feature_hash:
            raise ValueError('Frontend hash mismatch in checkpoint provenance')
        if known is None:
            if explicit is None:
                raise ValueError('Missing frontend hash provenance; specify the training SHA256 explicitly')
            known = explicit
        elif not re.fullmatch(r'[0-9a-fA-F]{64}', known):
            raise ValueError('Invalid frontend hash provenance')
        known = known.lower()
        if explicit is not None and known != explicit:
            raise ValueError('Frontend hash mismatch with checkpoint provenance')
        signatures.add(known)
    if len(signatures) != 1:
        raise ValueError('Different frontend weights: run the routes separately')
    return signatures.pop()


def extract_representations(extractor,frames,chunk=640,stride=320):
    """Both representations come from the same frozen RGB forward passes."""
    blocks=[]
    def capture(module,inputs):
        x=inputs[0].detach().cpu().numpy()
        if x.shape!=(1,64,chunk) or not np.isfinite(x).all():raise ValueError('Invalid visual latent shape')
        blocks.append(x[0].T.copy())
    extractor.chunk_length,extractor.stride=chunk,stride
    hook=extractor.model.ConvBlockLast.register_forward_pre_hook(capture)
    try:wave=extractor.predict(frames)
    finally:hook.remove()
    n=len(frames);starts=list(range(0,max(1,n-chunk+1),stride))
    if n>chunk and starts[-1]!=n-chunk:starts.append(n-chunk)
    if len(starts)!=len(blocks):raise ValueError('Chunk/latent identity mismatch')
    total,count=np.zeros((n,64)),np.zeros((n,1))
    for start,block in zip(starts,blocks):
        length=min(chunk,n-start);total[start:start+length]+=block[:length];count[start:start+length]+=1
    if not np.all(count>0):raise ValueError('Uncovered video samples')
    return wave,(total/count).astype(np.float32)


def prepare_video(video,output,face_crop=False,source_fps=None):
    """Nominal uniform video timing, with explicit caller acknowledgement in CLI."""
    import cv2
    from .data import _frame_count,_write_frames
    video=Path(video).resolve()
    if not video.is_file():raise FileNotFoundError(video)
    capture=cv2.VideoCapture(str(video))
    try:reported=float(capture.get(cv2.CAP_PROP_FPS))
    finally:capture.release()
    fps=float(source_fps if source_fps is not None else reported)
    if not np.isfinite(fps) or fps<=0:raise ValueError('Video FPS unavailable; specify --fps explicitly')
    count=_frame_count(video)
    source=np.arange(count,dtype=float)/fps
    target=np.arange(int(np.floor(source[-1]*30+1e-7))+1)/30
    if len(target)<960:raise ValueError('Video must contain at least a 32-second window')
    _write_frames(video,Path(output),source,target,face_crop,face_scale=1.5,face_detection_mode='static')
    return np.load(Path(output)/'frames.npy',mmap_mode='r',allow_pickle=False),dict(
        video=str(video),reported_fps=reported,used_source_fps=fps,decoded_source_frames=count,
        target_fs=30,n_frames=len(target),timing='explicit nominal frame_index/fps assumption',
        face_crop=bool(face_crop),face_mode='provided crop' if face_crop else 'static first-frame Haar, 1.5x expansion',
        sampling='nearest frame resampling',synchronization_verified=False)


def save_predictions(output,rows,provenance):
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=False)
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with (output/'predictions.csv').open('w',newline='',encoding='utf-8') as h:
        w=csv.DictWriter(h,fieldnames=fields);w.writeheader();w.writerows(rows)
    write_json(output/'predictions.json',dict(rows=rows,provenance=provenance))
    return dict(output=str(output),n_windows=len(rows),research_only=True)


def infer_rppg(args):
    head=RRHead(args.checkpoint,args.device)
    if head.kind!='rppg':raise ValueError('infer-rppg requires an RRWaveNet rPPG checkpoint')
    x=np.load(args.input,allow_pickle=False)
    if x.ndim!=1:raise ValueError('--input must be a one-dimensional rPPG .npy array')
    rows=predict_windows(head,x,args.fs,args.stride_s)
    provenance=dict(route='rppg_to_RR',input=str(Path(args.input).resolve()),fs=args.fs,
        rr_checkpoint_sha256=sha256(head.path),window_s=head.window_s,
        validation_status='experimental; not shown to outperform a constant baseline',
        valid_definition='finite nonflat input and prediction within configured range only')
    return save_predictions(args.output,rows,provenance)


def infer_video(args):
    if not args.assume_uniform_time:raise ValueError('Acknowledge nominal video timing with --assume-uniform-time')
    if Path(args.output).exists():raise FileExistsError('Choose a new output directory')
    heads={}
    if args.route in ('both','rppg'):heads['rppg']=RRHead(args.rppg_checkpoint,args.device)
    if args.route in ('both','visual'):heads['visual']=RRHead(args.visual_checkpoint,args.device)
    if 'rppg' in heads and heads['rppg'].kind!='rppg':raise ValueError('Wrong rPPG head checkpoint')
    if 'visual' in heads and not heads['visual'].kind.startswith('visual'):raise ValueError('Wrong visual head checkpoint')
    selected_heads=list(heads.values())
    chunk,stride=resolve_frontend_context(selected_heads,getattr(args,'frontend_chunk',None),getattr(args,'frontend_stride',None))
    expected=resolve_frontend_signature(selected_heads,getattr(args,'frontend_sha256',None))
    signature=sha256(args.frontend)
    if expected!=signature:raise ValueError('Frontend weights do not match the RR head provenance')
    with tempfile.TemporaryDirectory(prefix='camheartbeat-rr-') as temporary:
        frames,provenance=prepare_video(args.video,temporary,args.face_crop,args.fps)
        try:
            extractor=RhythmFormerExtractor(args.frontend,resolve_device(args.device))
            wave,features=extract_representations(extractor,frames,chunk=chunk,stride=stride)
            rows=[]
            for name,head in heads.items():
                values=wave if name=='rppg' else features
                predicted=predict_windows(head,values,30,args.stride_s)
                if not rows:rows=[{k:r[k] for k in ('start','stop','start_s','end_s')} for r in predicted]
                if len(predicted)!=len(rows):raise ValueError('Two heads have different inference windows')
                for row,result in zip(rows,predicted):
                    if (row['start'],row['stop'])!=(result['start'],result['stop']):raise ValueError('Window identity mismatch')
                    row.update({name+'_rr_bpm':result['rr_bpm'],name+'_valid':result['valid'],name+'_reason':result['reason']})
            del extractor
        finally:
            # Windows cannot remove the temporary NPY while its mapping is open.
            if getattr(frames,'_mmap',None) is not None:frames._mmap.close()
            del frames
    provenance.update(route=args.route,frontend_sha256=signature,chunk_frames=chunk,stride_frames=stride,
        head_sha256={name:sha256(h.path) for name,h in heads.items()},
        shared_forward=True,visual_head_receives_scalar_rppg=False,
        validation_status='experimental; not shown to outperform a constant baseline',
        valid_definition='input usability and numeric range only, not measured accuracy')
    return save_predictions(args.output,rows,provenance)
