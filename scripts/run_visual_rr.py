"""Supplemental direct RGB-latent RR candidate, fixed session development protocol."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--index', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--gpu', default='1')
    p.add_argument('--checkpoint', default=str(PROJECT / 'PreTrainedModels/UBFC_cross_RhythmFormer.pth'))
    p.add_argument('--prepare-only', action='store_true')
    return p


def digest_rows(rows):
    keys = ('id', 'dataset', 'subject', 'session', 'start', 'stop', 'reference')
    canonical = [{k: r[k] for k in keys} for r in rows]
    return hashlib.sha256(json.dumps(canonical, sort_keys=True).encode()).hexdigest()


def prepare_features(index, root, checkpoint, extractor):
    import numpy as np
    from respiration.data import load_index
    from respiration.experiment import sha256, write_json
    from respiration.visual_rr import extract_visual_features
    root = Path(root); root.mkdir(parents=True, exist_ok=True)
    weights_hash, index_hash = sha256(checkpoint), sha256(index)
    declaration = dict(index=str(Path(index).resolve()), index_sha256=index_hash,
                       checkpoint=str(Path(checkpoint).resolve()), checkpoint_sha256=weights_hash,
                       chunk_frames=640, stride_frames=320,
                       normalization='original extractor whole-record Standardized before chunking',
                       feature='ConvBlockLast forward pre-input (1,64,T)',
                       pretrained_supervision='official cardiac rPPG / HR',
                       scalar_rppg_used_by_head=False)
    if (root / 'declaration.json').exists():
        if json.loads((root / 'declaration.json').read_text(encoding='utf-8')) != declaration:
            raise ValueError('Feature extraction declaration mismatch')
    write_json(root / 'declaration.json', declaration)
    records = load_index(index)
    for row in records:
        if not np.isclose(row['fs'], 30):
            raise ValueError('Official 640-frame frontend requires 30Hz cache')
        source = Path(row['cache_dir']).resolve()
        folder = root / row['id']; folder.mkdir(exist_ok=True)
        # Original arrays and metadata remain untouched, and identities stay unchanged.
        for original in source.iterdir():
            if original.is_file():
                target = folder / original.name
                if target.name in ('visual_features.npy', 'visual_provenance.json'):
                    raise ValueError('Source already contains visual features; use original source')
                if not target.exists():
                    target.symlink_to(original.resolve())
        path, meta = folder / 'visual_features.npy', folder / 'visual_provenance.json'
        expected = dict(declaration, original_cache=str(source), id=row['id'], n_frames=row['n_frames'],
                        source_frames_size=(source/'frames.npy').stat().st_size,
                        source_frames_mtime_ns=(source/'frames.npy').stat().st_mtime_ns)
        if path.exists() and meta.exists():
            saved = json.loads(meta.read_text(encoding='utf-8'))
            if any(saved.get(k) != v for k, v in expected.items()) or saved['feature_sha256'] != sha256(path):
                raise ValueError('Cached visual feature provenance mismatch')
        else:
            frames = np.load(source / 'frames.npy', mmap_mode='r', allow_pickle=False)
            features = extract_visual_features(extractor, frames)
            if features.shape != (row['n_frames'], 64) or not np.isfinite(features).all():
                raise ValueError('Invalid extracted visual features')
            temporary = folder / 'visual_features.partial.npy'
            np.save(temporary, features); temporary.replace(path)
            write_json(meta, dict(expected, feature_sha256=sha256(path)))
        print(json.dumps(dict(stage='features_ready', id=row['id'])), flush=True)
    write_json(root / 'index.json', dict(records=[dict(r, cache_dir=str(root/r['id']),
               original_cache_dir=r['cache_dir']) for r in records], source_index=declaration))
    return declaration


def main():
    args = parser().parse_args()
    os.environ.update(CUDA_VISIBLE_DEVICES=args.gpu, OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
                      OPENBLAS_NUM_THREADS='4', PYTHONUNBUFFERED='1')
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from respiration.data import load_index
    from respiration.models import RhythmFormerExtractor
    from respiration.experiment import WindowDataset, sha256, write_json, write_results, _seed
    from respiration.scoring import selection_score, paired_comparison
    from respiration.visual_rr import (VisualRRHead, VisualWindowDataset, fit_training_stats, decode_prediction)
    torch.set_num_threads(4)
    out = Path(args.output).resolve(); out.mkdir(parents=True, exist_ok=True)
    if (out/'best.pt').exists():
        raise ValueError('Output already contains a trained checkpoint; use a new output')
    started = time.perf_counter()
    def stage(name, **kwargs):
        data = dict(stage=name, elapsed_s=time.perf_counter()-started, **kwargs)
        write_json(out/'status.json', data)
        print(json.dumps(data), flush=True)
    try:
        _seed(42)
        device = torch.device('cuda:0')
        torch.cuda.set_per_process_memory_fraction(.1, device)
        source_paths = [*sorted((PROJECT/'respiration').glob('*.py')), Path(__file__).resolve(),
                        PROJECT/'neural_methods/model/RhythmFormer.py']
        hashes = {str(p.relative_to(PROJECT)): sha256(p) for p in source_paths}
        write_json(out/'source_hashes.json', hashes)
        records = load_index(args.index)
        config = dict(index=str(Path(args.index).resolve()), output=str(out), route='video_latent_rr',
            window_s=32, stride_s=5, low_bpm=6, high_bpm=36, seed=42,
            epochs=100, patience=15, batch_size=8, lr=.0003, optimizer='AdamW', weight_decay=.01,
            selection_metric='rr_penalized_mae', invalid_penalty=30., chunk_frames=640, stride_frames=320,
            architecture='Conv1d64->32 k9; Conv1d32->32 k9 dilation4; mean/std pool; Linear64->32->1',
            frozen_backbone=True, pretrained_supervision='official cardiac rPPG / HR',
            head_inputs='64-channel pre-scalar-projection RGB latent only',
            synchronization_independently_verified=False, study='exposed_single_person_session_development',
            gpu_physical_index=args.gpu, index_sha256=sha256(args.index),
            source_hashes=hashes, split_records=records,
            diagnostic_ablations=['zero normalized features', 'time permutation seed42 + window_index'],
            ablations_used_for_selection=False)
        write_json(out/'protocol.json', config)
        stage('extracting_features')
        extractor = RhythmFormerExtractor(args.checkpoint, device)
        provenance = prepare_features(args.index, out/'cache', args.checkpoint, extractor)
        del extractor; torch.cuda.empty_cache()
        def cohort(split):
            # Original rPPG route chooses the identical reference-valid cohort only.
            # __getitem__ is never invoked: neither rPPG nor RESP enters the RR head.
            ds = WindowDataset(args.index, split, 'rppg', window_s=32, stride_s=5, low_bpm=6, high_bpm=36)
            write_json(out/f'windows_{split}.json', dict(rows=ds.rows, rejected=ds.rejected,
                       cohort_sha256=digest_rows(ds.rows)))
            return ds
        train, val = cohort('train'), cohort('val')
        stats = fit_training_stats(train.rows, out/'cache')
        config.update(stats=stats, feature_provenance=provenance,
                      cohort_hashes=dict(train=digest_rows(train.rows), val=digest_rows(val.rows)))
        write_json(out/'config.json', config)
        if args.prepare_only:
            stage('prepared'); return
        train_data = VisualWindowDataset(train.rows, out/'cache', stats)
        val_data = VisualWindowDataset(val.rows, out/'cache', stats)
        model = VisualRRHead().to(device)
        config['trainable_parameters'] = sum(p.numel() for p in model.parameters())
        write_json(out/'config.json', config)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.0003, weight_decay=.01)
        loader = DataLoader(train_data, batch_size=8, shuffle=True, num_workers=0,
                            generator=torch.Generator().manual_seed(42))
        @torch.inference_mode()
        def predict(dataset):
            model.eval(); rows = []
            for batch in DataLoader(dataset, batch_size=8, shuffle=False, num_workers=0):
                values = decode_prediction(model(batch['x'].to(device)), stats).cpu().numpy()
                for i, value in zip(batch['index'], values):
                    rows.append(dict(dataset.rows[int(i)], prediction=float(value),
                                     quality=bool(np.isfinite(value) and 6 <= value <= 36)))
            return rows
        best, stale, history = float('inf'), 0, []
        stage('training')
        for epoch in range(1, 101):
            model.train(); losses = []
            for batch in loader:
                optimizer.zero_grad(set_to_none=True)
                loss = torch.nn.functional.mse_loss(model(batch['x'].to(device)), batch['rr'].to(device))
                if not torch.isfinite(loss):
                    raise ValueError('Nonfinite training loss')
                loss.backward(); optimizer.step(); losses.append(float(loss.detach().cpu()))
            score = selection_score(predict(val_data), 30.)
            if not np.isfinite(score):
                raise ValueError('Nonfinite validation selection score')
            history.append(dict(epoch=epoch, train_loss=float(np.mean(losses)), val_penalized_mae=score))
            write_json(out/'history.json', history)
            if score < best:
                best, stale = score, 0
                torch.save(dict(state_dict=model.state_dict(), config=config, epoch=epoch,
                                validation_penalized_mae=score), out/'best.pt')
            else:
                stale += 1
            stage('training', epoch=epoch, val_penalized_mae=score, best=best)
            if stale >= 15:
                break
        checkpoint = torch.load(out/'best.pt', map_location=device, weights_only=True)
        model.load_state_dict(checkpoint['state_dict'], strict=True)
        fixed_hash = sha256(out/'best.pt')
        write_json(out/'fixed_checkpoint.json', dict(sha256=fixed_hash, epoch=checkpoint['epoch'],
                   validation_penalized_mae=best, test_opened=False))
        # No test RESP/reference is opened until validation has fixed the checkpoint.
        test = cohort('test')
        predictions = predict(VisualWindowDataset(test.rows, out/'cache', stats))
        results = dict(test=write_results(out/'test', predictions, test.rejected))
        for ablation in ('zero', 'time_permuted'):
            rows = predict(VisualWindowDataset(test.rows, out/'cache', stats, ablation))
            results[ablation] = write_results(out/ablation, rows, test.rejected)
            results[ablation+'_paired'] = paired_comparison(predictions, rows)
        median = float(np.median([r['reference'] for r in train.rows]))
        baseline = [dict(r, prediction=median, quality=bool(6 <= median <= 36)) for r in test.rows]
        results['train_median'] = write_results(out/'train_median', baseline, test.rejected)
        results['train_median_paired'] = paired_comparison(predictions, baseline)
        results.update(train_median_value=median, cohort_counts=dict(train=len(train), val=len(val), test=len(test)),
            cohort_hashes=dict(config['cohort_hashes'], test=digest_rows(test.rows)),
            fixed_checkpoint_sha256=fixed_hash, trainable_parameters=config['trainable_parameters'],
            best_epoch=checkpoint['epoch'], best_val_penalized_mae=best,
            elapsed_s=time.perf_counter()-started,
            caveat='Supplemental exposed single-person session development; synchronization unverified. '
                   'Frozen RGB backbone pretrained for cardiac rPPG/HR; head never consumes scalar rPPG or RESP. '
                   'Zero/permuted inputs are diagnostics only; all results retained even if worse than median.')
        if sha256(out/'best.pt') != fixed_hash:
            raise ValueError('Checkpoint changed after test opened')
        write_json(out/'comparison.json', results)
        stage('complete', results=results)
    except BaseException as error:
        stage('failed', error=repr(error)); raise


if __name__ == '__main__':
    main()
