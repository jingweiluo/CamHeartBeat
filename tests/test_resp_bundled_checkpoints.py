import hashlib
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
CHECKPOINTS = ROOT / "checkpoints" / "respiration"
EXPECTED_HASHES = {
    "rppg_bidmc_fold1.pt": "a8cb51b8728637fd942a7d3fcc388105804e373b3542431cc5dbb95799bc89cd",
    "visual_short_fold1.pt": "484d98c4a4f7b583e6af4ac3cd0d4a9bababa9ef16e709fc9b9f7368e403c12d",
}


@pytest.mark.parametrize("name", EXPECTED_HASHES)
def test_bundled_checkpoint_matches_expected_hash(name):
    path = CHECKPOINTS / name
    assert path.is_file(), f"Missing bundled checkpoint: {path}"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == EXPECTED_HASHES[name]


def test_bundled_heads_load_and_run_on_synthetic_inputs():
    torch = pytest.importorskip("torch")
    from respiration.inference import RRHead

    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        rppg = RRHead(CHECKPOINTS / "rppg_bidmc_fold1.pt", "cpu")
        visual = RRHead(CHECKPOINTS / "visual_short_fold1.pt", "cpu")
        assert (rppg.kind, visual.kind) == ("rppg", "visual_short")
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
