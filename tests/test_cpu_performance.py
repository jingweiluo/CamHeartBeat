import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Data_collection"))


def test_mean_rgb_from_rects_matches_mask_implementation():
    import base_rppg as br

    rng = np.random.default_rng(7)
    frame = rng.integers(0, 256, size=(480, 640, 3), dtype=np.uint8)
    for face in (
        (200, 120, 160, 210),
        (0, 0, 120, 140),
        (560, 380, 120, 140),
        (10, 10, 8, 8),
        None,
    ):
        mask, rects = br.roi_mask_for_face(frame.shape, face)
        expected = br.mean_rgb(frame, mask)
        actual = br.mean_rgb_from_rects(frame, br.roi_rects_for_face(frame.shape, face))
        if expected is None:
            assert actual is None
        else:
            np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)


def test_visual_face_detector_tracked_reuses_stable_roi_and_redetects_on_change(monkeypatch):
    from webapp import pipeline

    monkeypatch.setattr(pipeline, "_load_detector_safe", lambda *_: {"kind": "yunet"})
    calls = []

    def fake_detect(frame, _detector):
        calls.append(int(frame[0, 0, 0]))
        return (40, 25, 60, 80) if frame[0, 0, 0] < 100 else None

    monkeypatch.setattr(pipeline.br, "detect_face", fake_detect)
    detector = pipeline.VisualFaceDetector(detect_interval=0.15, change_threshold=12.0)

    face_frame = np.full((480, 640, 3), 20, dtype=np.uint8)
    slightly_shifted = np.full((480, 640, 3), 23, dtype=np.uint8)
    occluded = np.full((480, 640, 3), 220, dtype=np.uint8)

    # First frame runs detector.
    assert detector.detect_tracked(face_frame, 1.00) == (80, 50, 120, 160)
    assert len(calls) == 1

    # Stable frames within 0.15s reuse cached box without calling YuNet.
    assert detector.detect_tracked(slightly_shifted, 1.04) == (80, 50, 120, 160)
    assert detector.detect_tracked(slightly_shifted, 1.08) == (80, 50, 120, 160)
    assert len(calls) == 1

    # Sudden appearance change / occlusion immediately re-runs YuNet even within 0.15s.
    assert detector.detect_tracked(occluded, 1.10) is None
    assert len(calls) == 2

    # When face returns immediately, full-frame thumbnail change triggers immediate re-detection.
    assert detector.detect_tracked(face_frame, 1.12) == (80, 50, 120, 160)
    assert len(calls) == 3

    # After detect_interval elapses, periodic refresh runs YuNet even for stable frame.
    assert detector.detect_tracked(face_frame, 1.30) == (80, 50, 120, 160)
    assert len(calls) == 4


def test_camera_worker_accepts_larger_buffer_frames():
    from webapp import camera

    default_worker = camera.CameraWorker()
    assert default_worker._recent_frames.maxlen == 64

    buffered_worker = camera.CameraWorker(buffer_frames=180)
    assert buffered_worker._recent_frames.maxlen == 180


def test_runtime_cpu_guard_and_thread_policy():
    from webapp import runtime

    assert 1 <= runtime.recommended_torch_cpu_threads() <= 6
    assert runtime.recommended_torch_cpu_threads(2) == 2
    assert runtime.cpu_inference_guard(SimpleNamespace(type="cpu")) is runtime.CPU_INFERENCE_LOCK
    assert runtime.cpu_inference_guard(SimpleNamespace(type="cuda")) is not runtime.CPU_INFERENCE_LOCK


def test_live_predictors_default_to_cpu_and_support_auto_gpu(monkeypatch):
    import os
    import torch
    import run_platform
    from neural_methods.model import RhythmFormer as rf_mod
    from respiration import experiment, inference, models
    from respiration.inference_paths import (
        DEFAULT_FRONTEND,
        DEFAULT_RPPG,
        DEFAULT_RPPG_SHA256,
        DEFAULT_VISUAL,
        DEFAULT_VISUAL_SHA256,
    )
    from webapp import respiration, rhythmformer, runtime

    assert os.environ.get("CUDA_VISIBLE_DEVICES") != "-1"
    monkeypatch.delenv(runtime.TORCH_DEVICE_ENV, raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    class DummyModel:
        def __init__(self):
            self.moved_to = None

        def to(self, device):
            self.moved_to = device
            return self

        def eval(self):
            return self

        def requires_grad_(self, _flag):
            return self

    monkeypatch.setattr(rf_mod, "RhythmFormer", DummyModel)
    monkeypatch.setattr(models, "load_checkpoint_strict", lambda *_args, **_kwargs: None)

    seen_head_devices = []
    seen_frontend_devices = []
    hashes = {
        DEFAULT_FRONTEND: inference.OFFICIAL_FRONTEND_SHA256,
        DEFAULT_RPPG: DEFAULT_RPPG_SHA256,
        DEFAULT_VISUAL: DEFAULT_VISUAL_SHA256,
    }

    class DummyHead:
        def __init__(self, path, device):
            seen_head_devices.append(device)
            self.kind = "rppg" if path == DEFAULT_RPPG else "visual_long"
            self.device = torch.device(device)
            self.config = {"chunk_frames": 640, "stride_frames": 320}

    monkeypatch.setattr(experiment, "sha256", lambda path: hashes[path])
    monkeypatch.setattr(inference, "RRHead", DummyHead)
    monkeypatch.setattr(
        models,
        "RhythmFormerExtractor",
        lambda _path, device: seen_frontend_devices.append(device) or object(),
    )

    # Default stays CPU even when CUDA is available.
    hp_default = rhythmformer.HeartPredictor()
    assert hp_default.device == torch.device("cpu")
    assert hp_default.model.moved_to == torch.device("cpu")
    respiration._load_visual_predictor()
    respiration._load_head_only_predictor()
    assert seen_head_devices == ["cpu", "cpu", "cpu", "cpu"]
    assert seen_frontend_devices == [torch.device("cpu")]

    # Opting into auto via env var uses CUDA when available.
    seen_head_devices.clear()
    seen_frontend_devices.clear()
    monkeypatch.setenv(runtime.TORCH_DEVICE_ENV, "auto")
    hp_auto = rhythmformer.HeartPredictor()
    assert hp_auto.device == torch.device("cuda")
    assert hp_auto.model.moved_to == torch.device("cuda")
    respiration._load_visual_predictor()
    respiration._load_head_only_predictor()
    assert seen_head_devices == ["cuda", "cuda", "cuda", "cuda"]
    assert seen_frontend_devices == [torch.device("cuda")]

    # Explicit device argument overrides env var, and auto falls back to CPU without CUDA.
    hp_forced_cpu = rhythmformer.HeartPredictor(device="cpu")
    assert hp_forced_cpu.device == torch.device("cpu")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    hp_fallback = rhythmformer.HeartPredictor(device="auto")
    assert hp_fallback.device == torch.device("cpu")
    assert runtime.configured_torch_device(None) == "auto"

    # CLI defaults to cpu and accepts --device auto / gpu without touching CUDA_VISIBLE_DEVICES.
    seen_runs = []
    monkeypatch.setattr(run_platform, "run", lambda **kw: seen_runs.append((os.environ.get(runtime.TORCH_DEVICE_ENV), kw)))
    monkeypatch.delenv(runtime.TORCH_DEVICE_ENV, raising=False)
    monkeypatch.setattr(sys, "argv", ["run_platform.py"])
    run_platform.main()
    monkeypatch.setattr(sys, "argv", ["run_platform.py", "--device", "auto"])
    run_platform.main()
    monkeypatch.setattr(sys, "argv", ["run_platform.py", "--device", "gpu"])
    run_platform.main()
    assert [entry[0] for entry in seen_runs] == ["cpu", "auto", "cuda"]
    assert os.environ.get("CUDA_VISIBLE_DEVICES") != "-1"


def test_shared_frontend_runs_rhythmformer_once_for_heart_and_respiration():
    import time
    from webapp import respiration, rhythmformer

    frontend_calls = []
    head_calls = []
    t = np.arange(160) / 30.0
    wave = np.sin(2 * np.pi * 1.25 * t).astype(np.float64)
    feats = np.ones((160, 64), dtype=np.float32)

    class SharedPredictor:
        def predict_clip(self, frames, current=None):
            return self.predict_clip_with_features(frames, current)[0]

        def predict_clip_with_features(self, frames, current=None):
            frontend_calls.append(frames.shape)
            return wave.copy(), feats.copy()

    def head_only(w, f):
        head_calls.append((w.shape, f.shape))
        return {
            "visual": {"rr_bpm": 15.0, "valid": True},
            "rppg": {"rr_bpm": 15.4, "valid": True},
        }

    standalone_calls = []
    clock = [0.0]
    visual = respiration.VisualRespirationEstimator(
        predictor_factory=lambda: (lambda _v: standalone_calls.append(1) or {}),
        clock=lambda: clock[0],
        shared_head_factory=lambda: head_only,
        shared_active=lambda: True,
    )
    heart = rhythmformer.RhythmFormerHeartEstimator(
        predictor_factory=SharedPredictor,
        on_clip_representations=visual.consume_shared_representations,
    )

    frame = np.full((24, 24, 3), (10, 20, 30), dtype=np.uint8)
    for i in range(170):
        frame[:, :, 0] = 10 + (i % 7)
        ts = i / 30.0
        clock[0] = ts
        visual.update(frame, (4, 4, 12, 12), ts, enabled=True)
        heart.update(frame, (4, 4, 12, 12), ts, enabled=True)

    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        h_snap = heart.snapshot(now=clock[0])
        v_snap, r_snap = visual.snapshot_both(now=clock[0])
        if h_snap["heart_rate"] is not None and v_snap["rate"] is not None and r_snap["rate"] is not None:
            break
        time.sleep(0.02)

    h_snap = heart.snapshot(now=clock[0])
    v_snap, r_snap = visual.snapshot_both(now=clock[0])
    assert h_snap["heart_rate"] is not None and 70.0 <= h_snap["heart_rate"] <= 80.0
    assert v_snap["rate"] is not None and r_snap["rate"] is not None
    assert len(frontend_calls) == 1
    assert len(head_calls) == 1
    assert head_calls[0] == ((160,), (160, 64))
    assert standalone_calls == []
    assert rhythmformer.CLIP + 3 * rhythmformer.MAX_STREAM_STRIDE >= 600
