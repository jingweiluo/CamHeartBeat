import hashlib
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
CHECKPOINTS = ROOT / "checkpoints" / "respiration"
EXPECTED_HASHES = {
    "rrwavenet_pearson_author_fallback_fold4_v1.pt": "f938331223e5241dd99573fb80070549450c24346243dc8b9f9cf853e2ad9c7b",
    "visual_long_author_fallback_fold4_v1.pt": "28abe0f8b1863da759de15fbdc60c329289fbd6ec05fe2b5b1ebb499a364adb0",
}


@pytest.mark.parametrize("name", EXPECTED_HASHES)
def test_bundled_checkpoint_matches_expected_hash(name):
    path = CHECKPOINTS / name
    assert path.is_file(), f"Missing bundled checkpoint: {path}"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == EXPECTED_HASHES[name]


def test_bundled_heads_load_and_run_on_synthetic_inputs():
    torch = pytest.importorskip("torch")
    from respiration.inference import RRHead
    from respiration.inference_paths import DEFAULT_RPPG, DEFAULT_VISUAL

    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        rppg = RRHead(DEFAULT_RPPG, "cpu")
        visual = RRHead(DEFAULT_VISUAL, "cpu")
        assert (rppg.kind, visual.kind) == ("rppg", "visual_long")
        t = np.arange(960, dtype=np.float32) / 30
        pulse = (1 + 0.4 * np.sin(2 * np.pi * 0.25 * t)) * np.sin(2 * np.pi * 1.2 * t)
        visual_features = visual.visual_stats["mean"] + (
            0.1 * np.sin(2 * np.pi * 0.25 * t)[:, None] * visual.visual_stats["scale"]
        )
        for result in (rppg.predict_window(pulse), visual.predict_window(visual_features)):
            assert result["rr_bpm"] is not None
            assert np.isfinite(result["rr_bpm"])
    finally:
        torch.set_num_threads(previous_threads)


def test_default_heads_bind_the_same_frozen_frontend():
    pytest.importorskip("torch")
    from respiration.inference import RRHead, resolve_frontend_context, resolve_frontend_signature
    from respiration.inference_paths import (
        DEFAULT_FRONTEND,
        DEFAULT_RPPG,
        DEFAULT_RPPG_SHA256,
        DEFAULT_VISUAL,
        DEFAULT_VISUAL_SHA256,
    )

    assert DEFAULT_RPPG_SHA256 == EXPECTED_HASHES[DEFAULT_RPPG.name]
    assert DEFAULT_VISUAL_SHA256 == EXPECTED_HASHES[DEFAULT_VISUAL.name]
    rppg = RRHead(DEFAULT_RPPG, "cpu")
    visual = RRHead(DEFAULT_VISUAL, "cpu")
    assert rppg.target == {"mean": 0.0, "scale": 1.0}
    assert visual.target["mean"] == pytest.approx(14.685002826547413)
    assert visual.target["scale"] == pytest.approx(1.27051488303251)
    assert rppg.fs == visual.fs == 30
    assert rppg.window_s == visual.window_s == 32
    assert rppg.config["reference_method"] == visual.config["reference_method"] == "author_fallback"
    assert resolve_frontend_context([rppg, visual]) == (640, 320)
    assert resolve_frontend_signature([rppg, visual]) == hashlib.sha256(DEFAULT_FRONTEND.read_bytes()).hexdigest()
