"""BIDMC contact PPG -> RR pretraining without any video/frame-cache index.

Example: python scripts/pretrain_bidmc.py --data-root /data/bidmc --download
    --output /experiments/bidmc_seed42 --device cuda:0 --epochs 40
This public contact-PPG benchmark does not validate transfer to camera rPPG.
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from respiration.bidmc import (build_windows, discover_records, download_csv,
                               file_sha256, subject_splits, SOURCE)
from respiration.experiment import write_json, write_results
from respiration.models import RRWaveNet
from respiration.objectives import fit_target_transform, encode_rr, decode_rr


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--download', action='store_true')
    p.add_argument('--download-base', default=SOURCE,
                   help='Official BIDMC base URL; archive mirror requires published SHA256SUMS.txt in data-root if unavailable there')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--epochs', type=int, default=40)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--gpu-memory-fraction', type=float, default=.1)
    p.add_argument('--patience', type=int, default=10)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--window-s', type=float, default=32.)
    p.add_argument('--stride-s', type=float, default=16.)
    p.add_argument('--disagreement-bpm', type=float, default=2.)
    return p


@torch.inference_mode()
def predict(model, data, stats, device, batch_size):
    model.eval()
    output = []
    for start in range(0, len(data[0]), batch_size):
        x = torch.from_numpy(data[0][start:start+batch_size]).to(device)
        values = decode_rr(model(x), stats).cpu().numpy()
        if not np.isfinite(values).all():
            raise RuntimeError('Nonfinite predictions')
        for row, value in zip(data[2][start:start+batch_size], values):
            output.append(dict(row, prediction=float(value), quality=True))
    return output


def run(args):
    if min(args.epochs, args.batch_size, args.patience, args.threads) < 1:
        raise ValueError('epochs, batch size, patience and threads must be positive')
    if not 0 < args.gpu_memory_fraction <= 1 or args.lr <= 0:
        raise ValueError('Invalid memory fraction or learning rate')
    output = Path(args.output).resolve()
    if (output/'best.pt').exists():
        raise ValueError('Choose a new output directory; best.pt already exists')
    output.mkdir(parents=True, exist_ok=True)
    if args.download:
        download_csv(args.data_root, base_url=args.download_base)
    csv_root, declarations = discover_records(args.data_root)
    assignment = subject_splits(declarations, args.seed)
    records = [dict(r, split=assignment[r['subject']]) for r in declarations]
    write_json(output/'splits.json', records)
    # Fix files are read for grouping, but held-out signal/reference values are
    # not loaded until training/validation selection is finished.
    kwargs = dict(window_s=args.window_s, stride_s=args.stride_s,
                  disagreement_bpm=args.disagreement_bpm)
    train = build_windows(csv_root, records, 'train', **kwargs)
    val = build_windows(csv_root, records, 'val', **kwargs)
    stats = fit_target_transform(train[1])
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device(args.device)
    if device.type == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA requested but unavailable; use --device cpu for CPU')
        torch.cuda.manual_seed_all(args.seed)
        torch.cuda.set_per_process_memory_fraction(args.gpu_memory_fraction, device)
    model = RRWaveNet().to(device)
    config = dict(vars(args), route='rppg', input_signal='bvp', fs=30,
                  split_protocol='subject_disjoint', target_transform=stats,
                  source=SOURCE, reference='two_annotator_manual_interval_mean',
                  sample_index_origin=1, selection_metric='val_mae_bpm',
                  contact_ppg_not_camera_rppg=True, csv_root=str(csv_root),
                  n_train_windows=len(train[1]), n_val_windows=len(val[1]),
                  model_parameters=sum(p.numel() for p in model.parameters()),
                  torch_version=str(torch.__version__))
    write_json(output/'config.json', config)
    write_json(output/'excluded_windows.json', dict(train=train[3], val=val[3]))
    train_data = TensorDataset(torch.from_numpy(train[0]),
                               torch.from_numpy(encode_rr(train[1], stats)))
    loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True,
                        num_workers=0, generator=torch.Generator().manual_seed(args.seed))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    best, stale, history = float('inf'), 0, []
    started = time.perf_counter()
    for epoch in range(1, args.epochs+1):
        model.train()
        total = 0.
        for x, y in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.mse_loss(model(x.to(device)), y.to(device))
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite training loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            total += float(loss.detach())*len(x)
        rows = predict(model, val, stats, device, args.batch_size)
        score = float(np.mean([abs(r['prediction']-r['reference']) for r in rows]))
        history.append(dict(epoch=epoch, train_normalized_mse=total/len(train_data),
                            val_mae_bpm=score, elapsed_s=time.perf_counter()-started))
        print(json.dumps(history[-1]), flush=True)
        write_json(output/'history.json', history)
        if score < best:
            best, stale = score, 0
            torch.save(dict(state_dict=model.state_dict(), route='rppg', config=config,
                            splits=records, epoch=epoch, val_mae_bpm=score), output/'best.pt')
        else:
            stale += 1
        if stale >= args.patience:
            break
    checkpoint = torch.load(output/'best.pt', map_location='cpu', weights_only=True)
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    best_hash = file_sha256(output/'best.pt')
    # This is the first read of held-out test signal and reference values.
    test = build_windows(csv_root, records, 'test', **kwargs)
    test_rows = predict(model, test, stats, device, args.batch_size)
    test_metrics = write_results(output/'test', test_rows, test[3])
    write_results(output/'val', predict(model, val, stats, device, args.batch_size), val[3])
    train_median = float(np.median(train[1]))
    baseline = [dict(r, prediction=train_median, quality=True) for r in test[2]]
    baseline_metrics = write_results(output/'test_train_median', baseline, test[3])
    summary = dict(best_epoch=checkpoint['epoch'], best_val_mae_bpm=best,
                   epochs=len(history), elapsed_s=time.perf_counter()-started,
                   checkpoint_sha256=best_hash, test=test_metrics,
                   test_train_median=baseline_metrics, n_patients=len(assignment),
                   n_test_windows=len(test[1]), test_loaded_after_selection=True,
                   caveat='Contact PPG benchmark; camera rPPG transfer not established.')
    write_json(output/'training_summary.json', summary)
    print(json.dumps(summary), flush=True)
    return output/'best.pt'


if __name__ == '__main__':
    run(parser().parse_args())
