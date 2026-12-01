"""Predeclared three-person CEPAV static-rest, two-route rotating-fold pilot.

Uses only the prepared 300-second independent-DZ cache; never connects to a
server. Frozen RhythmFormer scalar rPPG and visual latents are extracted once.
The RR models, feature normalization, and checkpoint selection use each fold's
train/validation people only. Test labels are opened after both checkpoints are
fixed. This is a small exploratory pilot with an impedance respiratory proxy,
not a clinical validation or a statistically powered generalization estimate.
"""
import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

FOLDS = (('P5', 'P6', 'P15'), ('P6', 'P15', 'P5'), ('P15', 'P5', 'P6'))
DEFAULT_INIT = '/data/cbc/experiments/resp_transfer_20261124_01/bidmc_pretraining/best.pt'


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--index', required=True, help='Original prepare_cepav.py index')
    p.add_argument('--output', required=True, help='New output directory; no resume or overwrite')
    p.add_argument('--gpu', default='1')
    p.add_argument('--checkpoint', default=str(PROJECT / 'PreTrainedModels/UBFC_cross_RhythmFormer.pth'))
    p.add_argument('--init', default=DEFAULT_INIT, help='Documented dataset-disjoint BIDMC RRWaveNet checkpoint')
    return p


def fold_records(records, subjects):
    """Change only the assignment, retaining the prepared subject identities."""
    assignments = {'cepav:' + subject: split for subject, split in zip(subjects, ('train', 'val', 'test'))}
    if len(assignments) != 3:
        raise ValueError('A fold must contain three distinct subjects')
    result = []
    for record in records:
        if record.get('cache_complete'):
            raise ValueError('This runner requires custom CEPAV cache records, not split-bound generic caches')
        result.append(dict(record, split=assignments[record['subject']], split_protocol='subject_disjoint'))
    return result


def read_rows(path):
    with Path(path).open(encoding='utf-8', newline='') as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for key in ('start', 'stop'):
            row[key] = int(row[key])
        for key in ('reference', 'prediction', 'time_s'):
            row[key] = float(row[key])
        if row['quality'] not in ('True', 'False'):
            raise ValueError('Unexpected prediction quality value')
        row['quality'] = row['quality'] == 'True'
    return rows


def train_visual(index, cache, output, frozen_config, device, stage):
    """Identical head/optimizer/selection loop to run_visual_rr.py, shared cache."""
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from respiration.experiment import WindowDataset, write_json, sha256, _seed
    from respiration.scoring import selection_score
    from respiration.visual_rr import VisualRRHead, VisualWindowDataset, fit_training_stats, decode_prediction
    from scripts.run_visual_rr import digest_rows

    _seed(42)
    output.mkdir(parents=True, exist_ok=False)
    config = dict(frozen_config)
    train = WindowDataset(index, 'train', 'rppg', 32, 5, 6, 36)
    val = WindowDataset(index, 'val', 'rppg', 32, 5, 6, 36)
    for split, dataset in (('train', train), ('val', val)):
        write_json(output / f'windows_{split}.json', dict(rows=dataset.rows, rejected=dataset.rejected,
                   cohort_sha256=digest_rows(dataset.rows)))
    stats = fit_training_stats(train.rows, cache)
    train_data = VisualWindowDataset(train.rows, cache, stats)
    val_data = VisualWindowDataset(val.rows, cache, stats)
    model = VisualRRHead().to(device)
    config.update(stats=stats, trainable_parameters=sum(p.numel() for p in model.parameters()),
                  cohort_hashes=dict(train=digest_rows(train.rows), val=digest_rows(val.rows)))
    write_json(output / 'config.json', config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0003, weight_decay=.01)
    loader = DataLoader(train_data, batch_size=8, shuffle=True, num_workers=0,
                        generator=torch.Generator().manual_seed(42))

    @torch.inference_mode()
    def predict(dataset):
        model.eval()
        rows = []
        for batch in DataLoader(dataset, batch_size=8, shuffle=False, num_workers=0):
            values = decode_prediction(model(batch['x'].to(device)), stats).cpu().numpy()
            for i, value in zip(batch['index'], values):
                rows.append(dict(dataset.rows[int(i)], prediction=float(value),
                                 quality=bool(np.isfinite(value) and 6 <= value <= 36)))
        return rows

    best, stale, history = float('inf'), 0, []
    for epoch in range(1, 101):
        model.train()
        losses = []
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.mse_loss(model(batch['x'].to(device)), batch['rr'].to(device))
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite visual training loss')
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        score = selection_score(predict(val_data), 30.)
        if not np.isfinite(score):
            raise ValueError('Nonfinite visual validation selection score')
        history.append(dict(epoch=epoch, train_loss=float(np.mean(losses)), val_penalized_mae=score))
        write_json(output / 'history.json', history)
        if score < best:
            best, stale = score, 0
            torch.save(dict(state_dict=model.state_dict(), config=config, epoch=epoch,
                            validation_penalized_mae=score), output / 'best.pt')
        else:
            stale += 1
        stage('training_visual', fold=output.parent.name, epoch=epoch, val_penalized_mae=score, best=best)
        if stale >= 15:
            break
    checkpoint = torch.load(output / 'best.pt', map_location=device, weights_only=True)
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    signature = sha256(output / 'best.pt')
    write_json(output / 'fixed_checkpoint.json', dict(sha256=signature, epoch=checkpoint['epoch'],
               validation_penalized_mae=best, test_opened=False))
    return dict(predict=predict, stats=stats, train=train, val=val, checkpoint_sha256=signature,
                best_epoch=checkpoint['epoch'], best_val_penalized_mae=best)


def main():
    args = parser().parse_args()
    os.environ.update(CUDA_VISIBLE_DEVICES=args.gpu, OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
                      OPENBLAS_NUM_THREADS='4', PYTHONUNBUFFERED='1')
    import numpy as np
    import torch
    from respiration.data import load_index, validate_splits
    from respiration.experiment import WindowDataset, write_json, write_results, sha256
    from respiration.models import RhythmFormerExtractor
    from respiration.scoring import paired_comparison, comparison_metrics
    from respiration.visual_rr import VisualWindowDataset
    from scripts.run_visual_rr import prepare_features, digest_rows

    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()

    def stage(name, **extra):
        payload = dict(stage=name, updated_utc=datetime.now(timezone.utc).isoformat(),
                       elapsed_s=time.perf_counter() - started, **extra)
        write_json(out / 'status.json', payload)
        print(json.dumps(payload), flush=True)

    def execute(command, log):
        with Path(log).open('w', encoding='utf-8') as handle:
            subprocess.run([sys.executable, *map(str, command)], cwd=PROJECT, env=dict(os.environ),
                           stdout=handle, stderr=subprocess.STDOUT, check=True)

    try:
        if not torch.cuda.is_available():
            raise RuntimeError('Selected CUDA GPU unavailable')
        torch.set_num_threads(4)
        device = torch.device('cuda:0')
        torch.cuda.set_per_process_memory_fraction(.1, device)
        source_index = Path(args.index).resolve()
        checkpoint, initial = Path(args.checkpoint).resolve(), Path(args.init).resolve()
        records = load_index(source_index)
        expected = {'cepav:' + p for p in ('P5', 'P6', 'P15')}
        if len(records) != 3 or {r['subject'] for r in records} != expected:
            raise ValueError('Expected exactly one CEPAV record for each of P5, P6, P15')
        for r in records:
            if (r['dataset'] != 'cepav' or r['id'] != 'cepav_' + r['subject'].split(':')[1]
                    or not np.isclose(float(r['fs']), 30) or int(r['n_frames']) != 9000):
                raise ValueError('Expected CEPAV 30Hz, 300-second prepared record identity')
        sources = [*sorted((PROJECT / 'respiration').glob('*.py')), Path(__file__).resolve(),
                   PROJECT / 'scripts/run_visual_rr.py', PROJECT / 'neural_methods/model/RhythmFormer.py']
        hashes = {str(p.relative_to(PROJECT)): sha256(p) for p in sources}
        protocol = dict(study='cepav_three_subject_static_rest_rotating_pilot', folds=[
            dict(train=a, val=b, test=c) for a, b, c in FOLDS], split_protocol='subject_disjoint',
            window_s=32, stride_s=5, low_bpm=6, high_bpm=36, fs=30, duration_s=300,
            seed=42, selection_metric='rr_penalized_mae', invalid_penalty=30.,
            route1='frozen scalar RhythmFormer rPPG -> BIDMC-initialized RRWaveNet',
            route2='frozen RGB visual latent -> VisualRRHead temporal CNN',
            baseline='each fold training-person window-reference median',
            test_used_for_selection=False, preprocessing_stats='train_windows_only',
            extractor_normalization='unlabeled whole-record Standardized',
            feature_cache_shared_across_folds=True, gpu_physical_index=args.gpu,
            gpu_name=torch.cuda.get_device_name(0), source_index=str(source_index),
            source_index_sha256=sha256(source_index), source_hashes=hashes,
            checkpoint=str(checkpoint), checkpoint_sha256=sha256(checkpoint),
            route1_init=str(initial), route1_init_sha256=sha256(initial),
            synchronization_independently_verified=False,
            reference='Independent DZ impedance, respiratory-band filtered proxy; not clinical ground truth',
            caveat='Only three people and one static-rest recording per person; overlapping windows are '
                   'not independent samples. Second-resolution event alignment remains approximate. '
                   'No clinical accuracy or statistical significance claim.')
        write_json(out / 'source_hashes.json', hashes)
        write_json(out / 'protocol.json', protocol)
        frozen = {out / 'protocol.json': sha256(out / 'protocol.json')}
        plans = []
        for number, subjects in enumerate(FOLDS, 1):
            folder = out / f'fold_{number}'
            folder.mkdir()
            index = folder / 'index.json'
            rotated = fold_records(records, subjects)
            validate_splits(rotated)
            write_json(index, dict(records=rotated, source_index=str(source_index),
                       source_index_sha256=protocol['source_index_sha256']))
            route1 = dict(route='rppg', index=str(index), output=str(folder / 'route1'),
                window_s=32, stride_s=5, low_bpm=6, high_bpm=36, seed=42, epochs=60,
                patience=10, batch_size=8, lr=.0001, normalize_rr=True,
                init=str(initial), allow_cross_dataset_init=True, device='cuda:0',
                num_workers=0, gpu_memory_fraction=.1, selection_metric='rr_penalized_mae',
                invalid_penalty=30., source_hashes=hashes)
            route2 = dict(route='video_latent_rr', index=str(index), output=str(folder / 'route2'),
                window_s=32, stride_s=5, low_bpm=6, high_bpm=36, seed=42, epochs=100,
                patience=15, batch_size=8, lr=.0003, optimizer='AdamW', weight_decay=.01,
                architecture='Conv1d64->32 k9; Conv1d32->32 k9 dilation4; mean/std pool; Linear64->32->1',
                selection_metric='rr_penalized_mae', invalid_penalty=30., frozen_backbone=True,
                head_inputs='64-channel pre-scalar-projection RGB latent only',
                chunk_frames=640, stride_frames=320, stats_fitted_on='train_windows_only',
                diagnostic_ablations=['zero', 'time_permuted'], ablations_used_for_selection=False,
                source_hashes=hashes, index_sha256=sha256(index))
            for name, config in (('route1', route1), ('route2', route2)):
                path = folder / f'{name}_protocol.json'
                write_json(path, config)
                frozen[path] = sha256(path)
            frozen[index] = sha256(index)
            plans.append((folder, index, route2))
        write_json(out / 'frozen_files.json', {str(p.relative_to(out)): h for p, h in frozen.items()})

        def check_frozen():
            for path, signature in frozen.items():
                if sha256(path) != signature:
                    raise ValueError(f'Predeclared file changed: {path}')
            if sha256(source_index) != protocol['source_index_sha256']:
                raise ValueError('Source index changed')
            for relative, signature in hashes.items():
                if sha256(PROJECT / relative) != signature:
                    raise ValueError(f'Source changed during pilot: {relative}')

        stage('extracting_scalar_rppg')
        execute(['-m', 'respiration', 'extract', '--index', source_index,
                 '--checkpoint', checkpoint, '--device', 'cuda:0'], out / 'extract_rppg.log')
        stage('extracting_visual_features')
        extractor = RhythmFormerExtractor(checkpoint, device)
        provenance = prepare_features(source_index, out / 'visual_cache', checkpoint, extractor)
        write_json(out / 'visual_feature_provenance.json', provenance)
        del extractor
        torch.cuda.empty_cache()
        pooled = {key: [] for key in ('route1', 'route2', 'baseline', 'zero', 'time_permuted')}
        excluded, results = [], []
        for folder, index, visual_config in plans:
            check_frozen()
            stage('training_route1', fold=folder.name)
            execute(['-m', 'respiration', 'train', '--config', folder / 'route1_protocol.json'],
                    folder / 'route1_train.log')
            r1_hash = sha256(folder / 'route1/best.pt')
            visual = train_visual(index, out / 'visual_cache', folder / 'route2', visual_config, device, stage)
            # Both validation-selected checkpoints exist before this fold's test RESP is opened.
            fixed = dict(route1=r1_hash, route2=visual['checkpoint_sha256'], test_opened=False)
            write_json(folder / 'fixed_checkpoints.json', fixed)
            check_frozen()
            stage('evaluating_frozen_test', fold=folder.name)
            test = WindowDataset(index, 'test', 'rppg', 32, 5, 6, 36)
            write_json(folder / 'windows_test.json', dict(rows=test.rows, rejected=test.rejected,
                       cohort_sha256=digest_rows(test.rows)))
            execute(['-m', 'respiration', 'evaluate', '--checkpoint', folder / 'route1/best.pt',
                     '--index', index, '--output', folder / 'route1/test', '--device', 'cuda:0'],
                    folder / 'route1_test.log')
            rows = dict(route1=read_rows(folder / 'route1/test/predictions.csv'))
            rows['route2'] = visual['predict'](VisualWindowDataset(test.rows, out / 'visual_cache', visual['stats']))
            median = float(np.median([r['reference'] for r in visual['train'].rows]))
            rows['baseline'] = [dict(r, prediction=median, quality=bool(6 <= median <= 36)) for r in test.rows]
            for ablation in ('zero', 'time_permuted'):
                rows[ablation] = visual['predict'](VisualWindowDataset(test.rows, out / 'visual_cache',
                                                                      visual['stats'], ablation))
            metrics = {}
            for name, predictions in rows.items():
                paired_comparison(rows['route1'], predictions)
                destination = folder / ('route2/test' if name == 'route2' else name)
                if name != 'route1':
                    write_results(destination, predictions, test.rejected)
                metrics[name] = comparison_metrics(predictions)
                pooled[name].extend(predictions)
            excluded.extend(test.rejected)
            result = dict(fold=folder.name, train=visual['train'].rows[0]['subject'],
                val=visual['val'].rows[0]['subject'], test=test.rows[0]['subject'],
                metrics=metrics, paired=paired_comparison(rows['route1'], rows['route2']),
                baseline_paired=paired_comparison(rows['route1'], rows['baseline']),
                zero_paired=paired_comparison(rows['route2'], rows['zero']),
                time_permuted_paired=paired_comparison(rows['route2'], rows['time_permuted']),
                train_median_value=median, fixed_checkpoints=fixed,
                cohort_counts=dict(train=len(visual['train']), val=len(visual['val']), test=len(test)),
                test_cohort_sha256=digest_rows(test.rows), best_visual_epoch=visual['best_epoch'],
                best_visual_val_penalized_mae=visual['best_val_penalized_mae'])
            if sha256(folder / 'route1/best.pt') != r1_hash or sha256(folder / 'route2/best.pt') != visual['checkpoint_sha256']:
                raise ValueError('Checkpoint changed after test opened')
            write_json(folder / 'comparison.json', result)
            results.append(result)
            del visual
            torch.cuda.empty_cache()
        check_frozen()
        pooled_metrics = {name: write_results(out / 'pooled' / name, rows, excluded)
                          for name, rows in pooled.items()}
        subject_table = []
        for subject in sorted(expected):
            for name, rows in pooled.items():
                summary = comparison_metrics([r for r in rows if r['subject'] == subject])
                subject_table.append(dict(subject=subject, route=name, **summary))
        macro = {}
        for name in pooled:
            subset = [r for r in subject_table if r['route'] == name]
            macro[name] = {key: float(np.mean([r[key] for r in subset])) for key in
                           ('window_mae', 'finite_prediction_mae', 'penalized_mae', 'coverage')}
        write_json(out / 'subject_table.json', subject_table)
        fields = ['subject', 'route', 'window_mae', 'finite_prediction_mae', 'penalized_mae', 'coverage', 'n_reference']
        with (out / 'subject_table.csv').open('w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(subject_table)
        summary = dict(protocol=protocol, folds=results, pooled=pooled_metrics, subject_macro=macro,
            paired=paired_comparison(pooled['route1'], pooled['route2']),
            baseline_paired=paired_comparison(pooled['route1'], pooled['baseline']),
            route2_baseline_paired=paired_comparison(pooled['route2'], pooled['baseline']),
            zero_paired=paired_comparison(pooled['route2'], pooled['zero']),
            time_permuted_paired=paired_comparison(pooled['route2'], pooled['time_permuted']),
            elapsed_s=time.perf_counter() - started)
        write_json(out / 'comparison.json', summary)
        stage('complete', comparison=str(out / 'comparison.json'))
    except BaseException as error:
        stage('failed', error=repr(error))
        raise


if __name__ == '__main__':
    main()
