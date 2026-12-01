import numpy as np
import pytest
pytest.importorskip("torch")
import torch
from torch import nn

from respiration.models import RhythmFormerExtractor
from respiration.visual_rr import (extract_visual_features, fit_training_stats,
                                   VisualRRHead, VisualWindowDataset,
                                   decode_prediction, load_feature_window)


class FakeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.ConvBlockLast = nn.Conv1d(64, 1, 1)

    def forward(self, x):
        latent = x.mean((2, 3, 4))[:, None].repeat(1, 64, 1)
        return self.ConvBlockLast(latent).squeeze(1)


def test_hook_stitches_global_standardized_features_and_short_padding():
    ext = object.__new__(RhythmFormerExtractor)
    ext.model, ext.device = FakeModel(), torch.device('cpu')
    for n in (3, 13):
        frames = np.broadcast_to(np.arange(n, dtype=np.uint8)[:, None, None, None],
                                 (n, 128, 128, 3)).copy()
        with pytest.warns(RuntimeWarning):
            features = extract_visual_features(ext, frames, chunk_length=8, stride=4)
        expected = (np.arange(n) - np.arange(n).mean()) / np.arange(n).std()
        np.testing.assert_allclose(features, np.repeat(expected[:, None], 64, 1), atol=1e-6)
        assert not ext.model.ConvBlockLast._forward_pre_hooks


def test_fit_statistics_only_opens_training_windows(tmp_path):
    folder = tmp_path / 'train'; folder.mkdir()
    x = np.repeat(np.arange(6, dtype=np.float32)[:, None], 64, 1)
    np.save(folder / 'visual_features.npy', x)
    rows = [dict(id='train', start=0, stop=4, reference=12.),
            dict(id='train', start=2, stop=6, reference=16.)]
    stats = fit_training_stats(rows, tmp_path)
    np.testing.assert_allclose(stats['feature_mean'], [2.5] * 64)
    assert stats['target']['mean'] == 14.
    assert stats['target']['scale'] == 2.
    assert stats['fitted_on'] == 'train_windows_only'
    heldout = tmp_path / 'heldout'; heldout.mkdir()
    np.save(heldout / 'visual_features.npy', np.full((6, 64), 1.e8))
    assert fit_training_stats(rows, tmp_path) == stats
    np.save(folder / 'visual_features.npy', np.zeros((6, 1)))
    with pytest.raises(ValueError, match='64'):
        load_feature_window(rows[0], tmp_path)


def test_zero_standardized_prediction_decodes_to_train_mean():
    stats = dict(target=dict(mean=19., scale=3.))
    assert decode_prediction(torch.tensor(0.), stats).item() == 19.


def test_head_shape_and_bad_input():
    model = VisualRRHead()
    assert model(torch.randn(2, 64, 40)).shape == (2,)
    with pytest.raises(ValueError, match='64'):
        model(torch.randn(2, 1, 40))


def test_diagnostics_read_only_visual_features_and_keep_labels(tmp_path):
    folder = tmp_path / 'record'; folder.mkdir()
    np.save(folder/'visual_features.npy', np.repeat(np.arange(20, dtype=np.float32)[:, None], 64, 1))
    rows = [dict(id='record', start=0, stop=20, reference=18.)]
    stats = fit_training_stats(rows, tmp_path)
    normal = VisualWindowDataset(rows, tmp_path, stats)[0]
    zero = VisualWindowDataset(rows, tmp_path, stats, 'zero')[0]
    permuted = VisualWindowDataset(rows, tmp_path, stats, 'time_permuted')[0]
    assert zero['x'].count_nonzero() == 0
    assert zero['rr'] == normal['rr'] == permuted['rr']
    assert not torch.equal(normal['x'], permuted['x'])
    torch.testing.assert_close(normal['x'].sort(-1).values, permuted['x'].sort(-1).values)
    torch.testing.assert_close(permuted['x'], VisualWindowDataset(rows, tmp_path, stats, 'time_permuted')[0]['x'])
    # Neither frames, rPPG nor RESP exists here; features alone suffice for optimization.
    model = VisualRRHead()
    loss = (model(normal['x'][None]) - normal['rr']).square().mean()
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
