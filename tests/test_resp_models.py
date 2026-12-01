import pytest
pytest.importorskip("torch")

import unittest
import os
import warnings
import tempfile
import tracemalloc
from pathlib import Path
import numpy as np
import torch

torch.set_num_threads(1)

from respiration.models import RRWaveNet, VideoRespNet, RhythmFormerExtractor, load_checkpoint_strict, standardize_video
import respiration.models as models


class ModelTests(unittest.TestCase):
    def test_rrwavenet_outputs_and_gradients(self):
        model = RRWaveNet()
        x = torch.randn(2, 960, requires_grad=True)
        y = model(x)
        self.assertEqual(y.shape, (2,))
        y.square().mean().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertGreater(x.grad.abs().sum().item(), 0)
        self.assertEqual(model.blocks[-1].conv1.in_channels, 1411)

    def test_checkpoint_prefix_and_strict_rejection(self):
        model = torch.nn.Linear(3, 2)
        state = {"module." + k: v.clone() for k, v in model.state_dict().items()}
        clone = torch.nn.Linear(3, 2)
        load_checkpoint_strict(clone, {"state_dict": state})
        self.assertTrue(torch.equal(model.weight, clone.weight))
        with self.assertRaises(RuntimeError):
            load_checkpoint_strict(clone, {"weight": torch.zeros(2, 4)})

    def test_standardization_is_whole_record(self):
        x = np.arange(4 * 2 * 2 * 3, dtype=np.uint8).reshape(4, 2, 2, 3)
        np.testing.assert_allclose(standardize_video(x), (x - x.mean()) / x.std(), atol=1e-6)
        self.assertTrue(np.isfinite(standardize_video(np.zeros_like(x))).all())

    def test_video_moments_are_exact_and_only_read_bounded_blocks(self):
        moments = getattr(models, 'blockwise_video_moments', None)
        self.assertTrue(callable(moments), 'missing bounded-memory recording statistics')
        x = np.random.default_rng(11).integers(0, 256, (53, 9, 8, 3), dtype=np.uint8)

        class BlockOnly:
            def __len__(self):
                return len(x)

            def __array__(self, *args, **kwargs):
                raise AssertionError('must not materialize the entire recording')

            def __getitem__(self, key):
                self_test.assertIsInstance(key, slice)
                self_test.assertLessEqual(key.stop - key.start, 7)
                return x[key]

        self_test = self
        mean, std = moments(BlockOnly(), block_frames=7)
        self.assertAlmostEqual(mean, float(x.mean()), places=12)
        self.assertAlmostEqual(std, float(x.std()), places=12)
        self.assertEqual(moments(np.full_like(x, 127), block_frames=7), (127., 0.))

    def test_mtts_outputs_gradients_and_sample_isolation(self):
        net = VideoRespNet(frame_depth=4).eval()
        x = torch.rand(2, 8, 3, 36, 36) * 255
        together = net(x)
        for key in ('resp_diff', 'bvp_diff'):
            self.assertEqual(together[key].shape, (2, 8))
            separate = torch.cat([net(x[i:i + 1])[key] for i in range(2)])
            torch.testing.assert_close(together[key], separate, atol=2e-6, rtol=2e-5)
        sum(v.square().mean() for v in together.values()).backward()
        self.assertGreater(net.model.motion_conv1.weight.grad.abs().sum().item(), 0)
        with self.assertRaises(ValueError):
            net(torch.rand(2, 7, 3, 36, 36))

    def test_mtts_preprocessing_matches_upstream(self):
        net = VideoRespNet(frame_depth=4)
        x = torch.arange(8 * 3 * 36 * 36, dtype=torch.float32).reshape(1, 8, 3, 36, 36) % 255
        prepared = net.preprocess(x)
        diff = (x[:, 1:] - x[:, :-1]) / (x[:, 1:] + x[:, :-1] + 1e-7)
        diff = diff / diff.std(correction=0)
        torch.testing.assert_close(prepared[0, :-1, :3], diff[0])
        self.assertEqual(prepared[0, -1, :3].abs().sum().item(), 0)
        torch.testing.assert_close(prepared[0, :, 3:], (x[0] - x.mean()) / x.std(correction=0))

    def test_extractor_stitches_every_sample_and_preserves_raw_amplitude(self):
        # A transparent stand-in isolates stitching from the costly transformer.
        class PixelModel(torch.nn.Module):
            def forward(self, x):
                return x[:, :, 0, 0, 0] * 7 + 3
        extractor = RhythmFormerExtractor.__new__(RhythmFormerExtractor)
        extractor.model, extractor.device = PixelModel(), torch.device('cpu')
        for n in (3, 160, 161, 321, 401):
            values = (np.arange(n) % 255).astype(np.uint8)
            frames = np.broadcast_to(values[:, None, None, None], (n, 128, 128, 3)).copy()
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                actual = extractor.predict(frames)
            expected = ((values - frames.mean()) / frames.std()) * 7 + 3
            np.testing.assert_allclose(actual, expected, atol=3e-6)

    def test_memmap_extraction_does_not_allocate_recording_sized_float_video(self):
        class PixelModel(torch.nn.Module):
            def forward(self, x):
                return x[:, :, 0, 0, 0]

        extractor = RhythmFormerExtractor.__new__(RhythmFormerExtractor)
        extractor.model, extractor.device = PixelModel(), torch.device('cpu')
        with tempfile.TemporaryDirectory() as directory:
            frames = np.lib.format.open_memmap(Path(directory) / 'video.npy', mode='w+',
                                               dtype=np.uint8, shape=(1025, 128, 128, 3))
            frames[:] = 0
            frames[:, 0, 0, 0] = np.arange(1025) % 255
            frames.flush()
            tracemalloc.start()
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore', RuntimeWarning)
                    result = extractor.predict(frames)
                _, peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
                frames._mmap.close()
            self.assertEqual(result.shape, (1025,))
            self.assertTrue(np.isfinite(result).all())
            # Full uint8-video std needs a ~384 MiB float64 deviation array;
            # bounded moments plus 160-frame float32 inference stays below this.
            self.assertLess(peak, 160 * 1024 ** 2)

    @unittest.skipUnless(os.environ.get('RUN_RHYTHMFORMER_SMOKE') == '1', 'opt-in actual pretrained CPU inference')
    def test_official_pretrained_inference(self):
        checkpoint = Path(__file__).resolve().parents[1] / 'PreTrainedModels' / 'UBFC_cross_RhythmFormer.pth'
        extractor = RhythmFormerExtractor(checkpoint, 'cpu')
        frames = np.random.default_rng(7).integers(0, 256, (160, 128, 128, 3), dtype=np.uint8)
        result = extractor.predict(frames)
        self.assertEqual(result.shape, (160,))
        self.assertTrue(np.isfinite(result).all())
        self.assertGreater(float(result.std()), 0)
        self.assertFalse(any(p.requires_grad for p in extractor.model.parameters()))


if __name__ == '__main__':
    unittest.main()
