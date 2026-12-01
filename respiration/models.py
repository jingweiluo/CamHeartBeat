"""Respiration adapters; upstream cardiac models remain unchanged.

RRWaveNet is a PyTorch architecture reimplementation (not a conversion of
TensorFlow weights); see THIRD_PARTY_NOTICES.txt. Training optimizer choices are
owned by the trainer and are not part of the architecture.
"""
from collections.abc import Mapping
import math
import warnings

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def load_checkpoint_strict(model, checkpoint):
    """Load all tensors, stripping a single DataParallel prefix, or fail closed.

    Validate before copying so an incompatible checkpoint cannot partially
    modify a model. Only trusted, tensor-only checkpoint files are supported.
    """
    if not isinstance(checkpoint, Mapping):
        checkpoint = torch.load(checkpoint, map_location='cpu', weights_only=True)
    state = checkpoint.get('state_dict', checkpoint.get('model_state_dict', checkpoint))
    if not isinstance(state, Mapping):
        raise RuntimeError('Checkpoint must contain a state dictionary')
    clean = {}
    for key, value in state.items():
        name = key[7:] if key.startswith('module.') else key
        if name in clean:
            raise RuntimeError(f'Duplicate checkpoint key: {name}')
        clean[name] = value
    expected = model.state_dict()
    missing = set(expected) - set(clean)
    unexpected = set(clean) - set(expected)
    bad = [k for k in set(expected) & set(clean)
           if not isinstance(clean[k], torch.Tensor) or clean[k].shape != expected[k].shape]
    if missing or unexpected or bad:
        raise RuntimeError(f'Strict checkpoint mismatch: missing={sorted(missing)}, '
                           f'unexpected={sorted(unexpected)}, wrong_shape={sorted(bad)}')
    model.load_state_dict(clean, strict=True)


def standardize_video(frames):
    """BaseLoader.standardized_data convention: one mean/std over the record."""
    x = np.asarray(frames, dtype=np.float32)
    x = x - np.mean(x, dtype=np.float64)
    std = np.std(x, dtype=np.float64)
    return x / std if std > 0 else np.zeros_like(x)


def blockwise_video_moments(frames, block_frames=32):
    """One global population mean/std with memory bounded by a frame block.

    Merge float64 block moments using the parallel Welford formula. In
    particular, never call std on the full uint8 memmap: NumPy would allocate
    a float64 deviation array for the entire recording. The only floating
    video allocation here is at most block_frames frames (12 MiB at 128px
    with the default block size), independent of recording duration.
    """
    if block_frames < 1 or len(frames) < 1:
        raise ValueError('Nonempty video and positive block_frames required')
    count, mean, m2 = 0, 0., 0.
    for start in range(0, len(frames), block_frames):
        block = np.array(frames[start:start + block_frames], dtype=np.float64, copy=True)
        block_count = block.size
        block_mean = float(block.mean())
        block -= block_mean
        block_m2 = float(np.einsum('...,...->', block, block, optimize=True))
        del block
        combined_count = count + block_count
        delta = block_mean - mean
        mean += delta * block_count / combined_count
        m2 += block_m2 + delta * delta * count * block_count / combined_count
        count = combined_count
    return mean, math.sqrt(max(0., m2 / count))


class _SameConv(nn.Conv1d):
    """TensorFlow SAME padding, including asymmetric stride > 1 cases."""
    def forward(self, x):
        needed = max(0, (math.ceil(x.shape[-1] / self.stride[0]) - 1)
                     * self.stride[0] + self.kernel_size[0] - x.shape[-1])
        x = F.pad(x, (needed // 2, needed - needed // 2))
        return super().forward(x)


class _MultiConv(nn.Module):
    def __init__(self, kernel):
        super().__init__()
        self.conv = _SameConv(1, 1, kernel, stride=5)
        self.bn = nn.BatchNorm1d(1, eps=1e-3, momentum=.01)

    def forward(self, x):
        x = F.relu(self.bn(self.conv(x)))
        needed = max(0, (math.ceil(x.shape[-1] / 2) - 1) * 2 + 3 - x.shape[-1])
        return F.max_pool1d(F.pad(x, (needed // 2, needed - needed // 2), value=-math.inf), 3, 2)


class _DenseResidual(nn.Module):
    def __init__(self, incoming, channels):
        super().__init__()
        self.conv1 = nn.Conv1d(incoming, channels, 3, padding=1)
        self.bn1 = nn.BatchNorm1d(channels, eps=1e-3, momentum=.01)
        self.conv2 = nn.Conv1d(channels, channels, 3, padding=1)
        self.bn2 = nn.BatchNorm1d(channels, eps=1e-3, momentum=.01)

    def forward(self, x):
        y = self.bn2(self.conv2(F.relu(self.bn1(self.conv1(x)))))
        return torch.cat((x, y), dim=1)


class RRWaveNet(nn.Module):
    """Official RRWaveNet multiscale and concatenative residual topology.

    Input is a sampled PPG window (B,T), output is respiration rate (B,) in
    the label units (the trainer uses breaths/minute). No output clamping.
    """
    def __init__(self):
        super().__init__()
        self.branches = nn.ModuleList([_MultiConv(k) for k in (16, 32, 64)])
        incoming = 3
        blocks = []
        for channels in (64, 64, 128, 128, 256, 256, 512, 512):
            blocks.append(_DenseResidual(incoming, channels))
            incoming += channels
        self.blocks = nn.Sequential(*blocks)
        self.head = nn.Sequential(nn.ReLU(), nn.Linear(incoming, 128), nn.ReLU(),
                                  nn.Linear(128, 64), nn.Tanh(), nn.Linear(64, 1))
        for layer in self.modules():
            if isinstance(layer, nn.Conv1d):
                nn.init.kaiming_normal_(layer.weight, mode='fan_in', nonlinearity='relu')
                nn.init.zeros_(layer.bias)
            elif isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, x):
        if x.ndim != 2 or x.shape[1] < 20:
            raise ValueError('RRWaveNet requires (B,T) with T >= 20')
        x = torch.cat([branch(x[:, None]) for branch in self.branches], dim=1)
        return self.head(self.blocks(x).mean(dim=-1)).squeeze(-1)


class VideoRespNet(nn.Module):
    """Local MTTS_CAN with its two dense input dimensions adapted to 36px.

    Input is raw nonnegative RGB intensity, (B,T,3,36,36), typically 0..255.
    Preprocessing follows the repository TSCAN config's DiffNormalized and
    Standardized branches. Statistics and terminal differences stay inside each
    sample. T must be a multiple of frame_depth so TSM never crosses subjects.
    Outputs are normalized signal differences; integrate before RR estimation.
    """
    def __init__(self, frame_depth=20):
        super().__init__()
        if frame_depth < 1:
            raise ValueError('frame_depth must be positive')
        from neural_methods.model.TS_CAN import MTTS_CAN
        self.frame_depth = frame_depth
        self.model = MTTS_CAN(frame_depth=frame_depth)
        # Upstream MTTS_CAN hardcodes 72px (16384); 36px gives 64*7*7.
        self.model.final_dense_1_y = nn.Linear(3136, self.model.nb_dense)
        self.model.final_dense_1_r = nn.Linear(3136, self.model.nb_dense)

    def preprocess(self, x):
        x = x.float()
        dims = tuple(range(1, x.ndim))
        appearance = x - x.mean(dim=dims, keepdim=True)
        std = appearance.std(dim=dims, correction=0, keepdim=True)
        appearance = appearance / torch.where(std > 0, std, torch.ones_like(std))
        diff = (x[:, 1:] - x[:, :-1]) / (x[:, 1:] + x[:, :-1] + 1e-7)
        std = diff.std(dim=dims, correction=0, keepdim=True)
        diff = diff / torch.where(std > 0, std, torch.ones_like(std))
        diff = torch.cat([diff, torch.zeros_like(x[:, :1])], dim=1)
        return torch.cat([diff, appearance], dim=2)

    def forward(self, x):
        if (x.ndim != 5 or tuple(x.shape[2:]) != (3, 36, 36)
                or x.shape[1] < 2 or x.shape[1] % self.frame_depth):
            raise ValueError('Expected (B,T,3,36,36), T >= 2 and divisible by frame_depth')
        if not torch.isfinite(x).all() or (x < 0).any():
            raise ValueError('VideoRespNet requires finite nonnegative raw RGB intensities')
        b, t = x.shape[:2]
        prepared = self.preprocess(x).reshape(b * t, 6, 36, 36)
        bvp, resp = self.model(prepared)
        return {'resp_diff': resp.reshape(b, t), 'bvp_diff': bvp.reshape(b, t)}


class RhythmFormerExtractor:
    """Frozen official 160-frame/128px RhythmFormer, returning raw rPPG.

    Standardize the complete record before chunking. Overlapping 160-frame
    windows at stride 80 are averaged, including an end-aligned final window.
    This covers every sample but cannot recreate full-record attention; chunk
    context/boundaries may affect respiration modulation. Short records use edge
    padding after standardization. No HR bandpass or envelope normalization.
    """
    chunk_length = 160
    stride = 80

    def __init__(self, checkpoint, device='cpu'):
        from neural_methods.model.RhythmFormer import RhythmFormer
        self.device = torch.device(device)
        self.model = RhythmFormer()
        load_checkpoint_strict(self.model, checkpoint)
        self.model.to(self.device).eval().requires_grad_(False)

    @torch.inference_mode()
    def predict(self, frames):
        frames = np.asarray(frames)
        if frames.dtype != np.uint8 or frames.ndim != 4 or frames.shape[1:] != (128, 128, 3) or not len(frames):
            raise ValueError('Expected nonempty uint8 RGB frames (T,128,128,3)')
        n = len(frames)
        if n != self.chunk_length:
            warnings.warn(f'{self.chunk_length}-frame overlapping/edge-padded inference has limited temporal '
                          'context; stitching can affect respiratory modulation.', RuntimeWarning, stacklevel=2)
        mean, std = blockwise_video_moments(frames)
        starts = list(range(0, max(1, n - self.chunk_length + 1), self.stride))
        if n > self.chunk_length and starts[-1] != n - self.chunk_length:
            starts.append(n - self.chunk_length)
        total, count = np.zeros(n, dtype=np.float64), np.zeros(n, dtype=np.float64)
        for start in starts:
            chunk = frames[start:start + self.chunk_length].astype(np.float32)
            chunk = (chunk - mean) / std if std > 0 else np.zeros_like(chunk)
            length = len(chunk)
            if length < self.chunk_length:
                chunk = np.pad(chunk, ((0, self.chunk_length - length), (0, 0), (0, 0), (0, 0)), mode='edge')
            x = torch.from_numpy(chunk).permute(0, 3, 1, 2)[None].to(self.device, dtype=torch.float32)
            y = self.model(x).detach().cpu().numpy()
            if y.shape != (1, self.chunk_length) or not np.isfinite(y).all():
                raise RuntimeError(f'Invalid RhythmFormer output: {y.shape}')
            total[start:start + length] += y[0, :length]
            count[start:start + length] += 1
        if not np.all(count > 0):
            raise RuntimeError('Internal stitching error: uncovered frames')
        return (total / count).astype(np.float32)
