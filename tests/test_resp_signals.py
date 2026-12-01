import numpy as np
import pytest

from respiration.signals import estimate_rr, standardize, resample_signal, metrics


def test_rr_known_frequency_and_invalid():
    fs = 30
    t = np.arange(60 * fs) / fs
    assert estimate_rr(np.sin(2*np.pi*.25*t), fs) == pytest.approx(15, abs=.15)
    assert np.isnan(estimate_rr(np.zeros_like(t), fs))
    assert np.isnan(estimate_rr(np.full_like(t, np.nan), fs))
    assert np.isnan(estimate_rr(np.sin(2*np.pi*1.2*t), fs))


def test_standardize_and_resample_no_extrapolation_or_gap():
    assert np.allclose(standardize([1, 2, 3]).mean(), 0)
    assert np.allclose(standardize([2, 2]), 0)
    assert np.allclose(resample_signal([0, 2], [0, 1], [.25, .5]), [.5, 1])
    with pytest.raises(ValueError, match='extrapolat'):
        resample_signal([0, 2], [0, 1], [-.1])
    with pytest.raises(ValueError):
        resample_signal([0, 2, 3], [0, 1, 1], [.5])
    with pytest.raises(ValueError, match='gap'):
        resample_signal([0, 1, 2, 3], [0, .1, .2, 5], [1])


def test_metrics_subject_macro_and_coverage():
    rows = [dict(dataset='d', subject='a', reference=10, prediction=11),
            dict(dataset='d', subject='a', reference=20, prediction=21),
            dict(dataset='d', subject='b', reference=10, prediction=14),
            dict(dataset='d', subject='b', reference=10, prediction=float('nan'))]
    result = metrics(rows)
    assert result['window_mae'] == 2
    assert result['subject_macro_mae'] == 2.5
    assert result['coverage'] == .75
    assert result['n_valid'] == 3


def test_downsampling_suppresses_above_nyquist_alias():
    fs = 100
    times = np.arange(1000)/fs
    target = np.arange(1, 9, 1/10)
    wave = np.sin(2*np.pi*.3*times) + np.sin(2*np.pi*9.7*times)
    result = resample_signal(wave, times, target)
    expected = np.sin(2*np.pi*.3*target)
    assert np.sqrt(np.mean((result-expected)**2)) < .03
