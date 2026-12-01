"""python -m respiration --help"""
import argparse
import json
from pathlib import Path


def parser():
    p=argparse.ArgumentParser(description='Offline respiratory experiments; no server connection')
    sub=p.add_subparsers(dest='command',required=True)
    audit=sub.add_parser('audit',help='Inventory candidates without assuming valid RESP labels')
    audit.add_argument('--root',default='/data/bp_estimation')
    audit.add_argument('--output',default='runs/respiration/audit.json')
    discover=sub.add_parser('manifest-physdrive',help='Draft manifest for Subject/Session/RGB.mp4 + Label/RESP.mat')
    discover.add_argument('--root',default='/data/bp_estimation')
    discover.add_argument('--output',required=True)
    discover.add_argument('--resp-fs',type=float,required=True)
    discover.add_argument('--resp-key',required=True)
    discover.add_argument('--video-fs',type=float,default=30)
    discover.add_argument('--modality',choices=['rgb','nir','both'],default='rgb')
    discover.add_argument('--subject-parent',type=int,default=2)
    discover.add_argument('--confirm-sync',action='store_true')
    prepare=sub.add_parser('prepare',help='Validate explicit manifest and cache aligned faces/RESP')
    prepare.add_argument('--manifest',required=True)
    prepare.add_argument('--output',default='runs/respiration/cache')
    prepare.add_argument('--fs',type=float,default=30)
    prepare.add_argument('--seed',type=int,default=42)
    extract=sub.add_parser('extract',help='Frozen official RhythmFormer -> raw rPPG caches')
    extract.add_argument('--index',required=True)
    extract.add_argument('--checkpoint',default='PreTrainedModels/UBFC_cross_RhythmFormer.pth')
    extract.add_argument('--device',default='auto')
    extract.add_argument('--overwrite',action='store_true')
    train=sub.add_parser('train',help='Train only on train split; early stop on validation split')
    train.add_argument('--config',required=True)
    for name in ('index','output','device','init'):
        train.add_argument('--'+name)
    train.add_argument('--epochs',type=int)
    train.add_argument('--train-datasets',nargs='+')
    evaluate=sub.add_parser('evaluate',help='Evaluate a saved checkpoint on held-out subjects')
    evaluate.add_argument('--checkpoint',required=True)
    evaluate.add_argument('--index',required=True)
    evaluate.add_argument('--output',required=True)
    evaluate.add_argument('--device',default='auto')
    evaluate.add_argument('--datasets',nargs='+')
    baseline=sub.add_parser('baseline',help='Training median or simple AM/FM modulation baseline')
    baseline.add_argument('--index',required=True)
    baseline.add_argument('--output',required=True)
    baseline.add_argument('--method',choices=['median','am','fm'],default='median')
    baseline.add_argument('--window-s',type=float,default=32)
    baseline.add_argument('--stride-s',type=float,default=5)
    baseline.add_argument('--datasets',nargs='+')
    from .inference_paths import DEFAULT_FRONTEND,DEFAULT_RPPG,DEFAULT_VISUAL
    infer=sub.add_parser('infer-rppg',help='Label-free offline rPPG NPY -> RR (experimental)')
    infer.add_argument('--input',required=True)
    infer.add_argument('--fs',required=True,type=float)
    infer.add_argument('--checkpoint',default=str(DEFAULT_RPPG))
    infer.add_argument('--output',required=True)
    infer.add_argument('--device',default='auto')
    infer.add_argument('--stride-s',type=float,default=5.)
    video=sub.add_parser('infer-video',help='Offline video -> RR through either/both experimental routes')
    video.add_argument('--video',required=True)
    video.add_argument('--route',choices=['both','rppg','visual'],default='both')
    video.add_argument('--frontend',default=str(DEFAULT_FRONTEND))
    video.add_argument('--rppg-checkpoint',default=str(DEFAULT_RPPG))
    video.add_argument('--visual-checkpoint',default=str(DEFAULT_VISUAL))
    video.add_argument('--output',required=True)
    video.add_argument('--device',default='cpu',help='Default CPU for laptop VRAM; use cuda:0 explicitly if sufficient memory')
    video.add_argument('--stride-s',type=float,default=5.)
    video.add_argument('--fps',type=float)
    video.add_argument('--frontend-chunk',type=int,help='Training frontend chunk length in frames')
    video.add_argument('--frontend-stride',type=int,help='Training frontend stride in frames')
    video.add_argument('--frontend-sha256',help='Expected training frontend SHA256 if checkpoint lacks provenance')
    video.add_argument('--face-crop',action='store_true')
    video.add_argument('--assume-uniform-time',action='store_true')
    smoke=sub.add_parser('smoke',help='Synthetic-only train/save/reload for both routes')
    smoke.add_argument('--output',required=True)
    smoke.add_argument('--device',default='cpu')
    return p


def main():
    args=parser().parse_args()
    if args.command=='audit':
        from .data import audit_dataset
        result=audit_dataset(args.root,args.output)
        print(f'Inventoried {len(result["files"])} candidates; verified_records=0. See {args.output}')
    elif args.command=='manifest-physdrive':
        from .discovery import physdrive_manifest
        print('Candidate records:',physdrive_manifest(args.root,args.output,args.resp_fs,args.resp_key,
            args.modality,args.confirm_sync,args.video_fs,args.subject_parent))
    elif args.command=='prepare':
        from .data import prepare_manifest
        print(prepare_manifest(args.manifest,args.output,args.fs,args.seed))
    elif args.command=='extract':
        import numpy as np
        from .data import load_index
        from .models import RhythmFormerExtractor
        from .experiment import resolve_device,sha256,write_json
        extractor=RhythmFormerExtractor(args.checkpoint,resolve_device(args.device))
        signature=sha256(args.checkpoint)
        for record in load_index(args.index):
            if not np.isclose(float(record['fs']),30):
                raise ValueError('Official UBFC frontend requires cache fs=30; prepare with --fs 30')
            folder=Path(record['cache_dir'])
            meta=folder/'rppg_provenance.json'
            if (folder/'rppg.npy').exists() and not args.overwrite:
                if not meta.exists() or json.loads(meta.read_text(encoding='utf-8'))['checkpoint_sha256']!=signature:
                    raise ValueError('Existing rppg lacks matching checkpoint provenance; choose --overwrite')
                print('Keeping',record['id'])
                continue
            frames=np.load(folder/'frames.npy',mmap_mode='r',allow_pickle=False)
            wave=extractor.predict(frames)
            # Invalidate old identity before publishing a different signal.
            # An interrupted overwrite must fail provenance checks, never reuse an old hash.
            if meta.exists():
                meta.unlink()
            temporary=folder/'rppg.partial.npy'
            np.save(temporary,wave)
            temporary.replace(folder/'rppg.npy')
            write_json(meta,dict(checkpoint_sha256=signature,checkpoint=str(Path(args.checkpoint).resolve()),
                fs=30,normalization='whole-record Standardized',chunk_frames=160,stride_frames=80,
                warning='Chunk context/stitching may affect respiratory modulation; raw output is not RESP.'))
            print('Extracted',record['id'],len(wave),flush=True)
    elif args.command=='train':
        from .experiment import run_training
        config=json.loads(Path(args.config).read_text(encoding='utf-8'))
        for name in ('index','output','device','init','epochs','train_datasets'):
            if getattr(args,name) is not None:
                config[name]=getattr(args,name)
        print('Saved',run_training(config))
    elif args.command=='evaluate':
        from .experiment import run_evaluation
        print(run_evaluation(args.checkpoint,args.index,args.output,args.device,datasets=args.datasets))
    elif args.command=='baseline':
        from .baselines import run_baseline
        print(run_baseline(args.index,args.output,args.method,window_s=args.window_s,
                           stride_s=args.stride_s,datasets=args.datasets))
    elif args.command in ('infer-rppg','infer-video'):
        from .inference import infer_rppg,infer_video
        print(json.dumps(infer_rppg(args) if args.command=='infer-rppg' else infer_video(args),ensure_ascii=False))
    else:
        from .smoke import run_smoke
        print(run_smoke(args.output,args.device))


if __name__=='__main__':
    main()
