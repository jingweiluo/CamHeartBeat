import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Data_collection"))

from webapp.hrv import _time_domain, calculate_hrv


def test_rejected_intervals_are_not_joined_for_rmssd():
    intervals = np.array([800, 1000, 2000, 900, 1100.0])
    mask = np.array([True, True, False, True, True])
    sdnn, rmssd, pairs = _time_domain(intervals, mask)
    assert sdnn == pytest.approx(np.std([800, 1000, 900, 1100], ddof=1))
    assert rmssd == pytest.approx(200)
    assert pairs == 2


def test_hrv_reports_insufficient_and_flat_signal_without_numbers():
    assert calculate_hrv(np.zeros(30 * 16))["status"] == "insufficient_data"
    result = calculate_hrv(np.ones(30 * 60))
    assert result["status"] == "unusable_signal"
    assert result["sdnn_ms"] is None and result["rmssd_ms"] is None


def test_hrv_estimates_known_pulse_intervals_at_30_hz():
    pytest.importorskip("neurokit2")
    beats = np.cumsum(.86 + .035 * np.sin(np.arange(150) * .29))
    beats = beats[beats < 115] + .20
    times = np.arange(120 * 30) / 30
    waveform = .03 * np.sin(2 * np.pi * .2 * times)
    for peak in beats:
        waveform += np.exp(-.5 * ((times - peak) / .10) ** 2)
    result = calculate_hrv(waveform, return_details=True)
    expected = np.diff(beats[(beats >= 1) & (beats < 119)]) * 1000
    assert result["status"] == "ok", result
    assert result["sdnn_ms"] == pytest.approx(np.std(expected, ddof=1), abs=3)
    assert result["rmssd_ms"] == pytest.approx(np.sqrt(np.mean(np.diff(expected) ** 2)), abs=3)


def test_hrv_supports_20s_cold_start_and_harmonic_suppression():
    pytest.importorskip("neurokit2")
    beats = np.cumsum(.84 + .030 * np.sin(np.arange(40) * .45))
    beats = beats[beats < 19.5] + .20
    times = np.arange(20 * 30) / 30
    waveform = .03 * np.sin(2 * np.pi * .2 * times)
    for peak in beats:
        waveform += np.exp(-.5 * ((times - peak) / .09) ** 2)
    # Add strong 2nd-harmonic interference near 2.4 Hz (~143 BPM).
    noisy = waveform + 0.35 * np.sin(2 * np.pi * 2.38 * times)
    result = calculate_hrv(noisy, min_duration_s=20.0, max_rejected_fraction=0.35,
                           expected_hr_bpm=71.5, return_details=True)
    expected = np.diff(beats[(beats >= 1) & (beats < 19)]) * 1000
    assert result["status"] == "ok", result
    assert result["sdnn_ms"] == pytest.approx(np.std(expected, ddof=1), abs=6)
    assert result["rmssd_ms"] == pytest.approx(np.sqrt(np.mean(np.diff(expected) ** 2)), abs=8)


def test_short_window_falls_back_to_mad_without_joining_rejected_intervals(monkeypatch):
    nk = pytest.importorskip("neurokit2")
    peaks = np.array([t * 300 for t in range(1, 19) if t != 8])
    monkeypatch.setattr(nk, "ppg_findpeaks", lambda *a, **kw: {"PPG_Peaks": peaks})

    def short_sequence(*args, **kwargs):
        raise ValueError("Insufficient intervals for Kubios")

    monkeypatch.setattr(nk, "signal_fixpeaks", short_sequence)
    result = calculate_hrv(np.sin(np.arange(600) * .2), min_duration_s=20, return_details=True)
    assert result["status"] == "ok"
    assert "kubios_fallback_mad_filter" in result["warnings"]
    assert result["accepted_interval_mask"][6] is False
    assert result["accepted_interval_count"] == 15
    assert result["successive_pair_count"] == 13
