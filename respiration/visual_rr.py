"""Frozen HR-pretrained visual latent -> supervised RR; no scalar rPPG input.

Supplemental session-development candidate. The frozen visual backbone was
supervised for cardiac rPPG, not respiration. No synchronization or cross-person
generalization is established by this experiment.
"""
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset

from .objectives import fit_target_transform, decode_rr


def extract_visual_features(extractor, frames, chunk_length=640, stride=320):
    """Reuse predict's exact preprocessing and starts; capture pre-projection RGB latent."""
    if chunk_length < 1 or not 1 <= stride <= chunk_length:
        raise ValueError('Invalid chunk length/stride')
    extractor.chunk_length, extractor.stride = chunk_length, stride
    extractor.model.eval().requires_grad_(False)
    blocks = []

    def capture(module, inputs):
        x = inputs[0].detach().cpu().numpy()
        if x.shape != (1, 64, chunk_length) or not np.isfinite(x).all():
            raise ValueError(f'Expected finite latent (1,64,{chunk_length}), got {x.shape}')
        blocks.append(x[0].T.copy())

    hook = extractor.model.ConvBlockLast.register_forward_pre_hook(capture)
    try:
        # Returned scalar rPPG is deliberately discarded, never cached as head input.
        extractor.predict(frames)
    finally:
        hook.remove()
    n = len(frames)
    starts = list(range(0, max(1, n - chunk_length + 1), stride))
    if n > chunk_length and starts[-1] != n - chunk_length:
        starts.append(n - chunk_length)
    if len(blocks) != len(starts):
        raise ValueError('Hook/chunk count mismatch')
    total = np.zeros((n, 64), dtype=np.float64)
    count = np.zeros((n, 1), dtype=np.float64)
    for start, block in zip(starts, blocks):
        length = min(chunk_length, n - start)
        total[start:start + length] += block[:length]
        count[start:start + length] += 1
    if not np.all(count > 0):
        raise ValueError('Uncovered visual frames')
    return (total / count).astype(np.float32)


def load_feature_window(row, root):
    x = np.load(Path(root) / row['id'] / 'visual_features.npy', mmap_mode='r', allow_pickle=False)
    if x.ndim != 2 or x.shape[1] != 64 or row['stop'] > len(x):
        raise ValueError('Expected visual features (T,64) covering full window')
    x = np.asarray(x[row['start']:row['stop']], dtype=np.float32)
    if len(x) != row['stop'] - row['start'] or not np.isfinite(x).all():
        raise ValueError('Invalid visual feature window')
    return x


def fit_training_stats(training_rows, root):
    """Fit on selected training windows only (overlapping samples count per window)."""
    total, squared, count = np.zeros(64), np.zeros(64), 0
    for row in training_rows:
        x = load_feature_window(row, root).astype(np.float64)
        total += x.sum(0)
        squared += np.square(x).sum(0)
        count += len(x)
    if not count:
        raise ValueError('No training samples')
    mean = total / count
    scale = np.sqrt(np.maximum(0, squared / count - mean ** 2))
    scale = np.where(scale > 1e-8, scale, 1.)
    return dict(feature_mean=mean.tolist(), feature_scale=scale.tolist(),
                target=fit_target_transform([r['reference'] for r in training_rows]),
                fitted_on='train_windows_only', sample_count=count)


def decode_prediction(prediction, stats):
    return decode_rr(prediction, stats['target'])


class VisualWindowDataset(Dataset):
    """Head receives RGB-derived features and scalar RR labels; never RESP arrays."""
    def __init__(self, rows, root, stats, ablation=None):
        if ablation not in (None, 'zero', 'time_permuted'):
            raise ValueError('Unknown ablation')
        self.rows, self.root, self.stats, self.ablation = rows, root, stats, ablation

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        x = load_feature_window(row, self.root)
        x = (x - np.asarray(self.stats['feature_mean'], dtype=np.float32)) / np.asarray(
            self.stats['feature_scale'], dtype=np.float32)
        if self.ablation == 'zero':
            x = np.zeros_like(x)
        elif self.ablation == 'time_permuted':
            x = x[np.random.default_rng(42 + i).permutation(len(x))]
        y = (row['reference'] - self.stats['target']['mean']) / self.stats['target']['scale']
        return dict(x=torch.from_numpy(x.T.copy()), rr=torch.tensor(y, dtype=torch.float32), index=i)


class VisualRRHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.temporal = nn.Sequential(nn.Conv1d(64, 32, 9, padding=4), nn.ReLU(),
                                      nn.Conv1d(32, 32, 9, padding=16, dilation=4), nn.ReLU())
        self.regressor = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        if x.ndim != 3 or x.shape[1] != 64 or x.shape[-1] < 2:
            raise ValueError('Expected (B,64,T), T >= 2')
        x = self.temporal(x)
        return self.regressor(torch.cat((x.mean(-1), x.std(-1, correction=0)), dim=1)).squeeze(-1)
