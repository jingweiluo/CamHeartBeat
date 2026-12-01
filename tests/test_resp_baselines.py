import numpy as np
from respiration.baselines import modulation_rr


def test_am_baseline_recovers_known_breathing_modulation():
    fs=30
    t=np.arange(64*fs)/fs
    pulse=(1+.3*np.sin(2*np.pi*.25*t))*np.sin(2*np.pi*1.2*t)
    assert abs(modulation_rr(pulse,fs,'am')-15)<1


def test_fm_baseline_recovers_known_breathing_modulation():
    fs=30
    t=np.arange(64*fs)/fs
    pulse=np.sin(2*np.pi*1.2*t+.6*np.sin(2*np.pi*.25*t))
    assert abs(modulation_rr(pulse,fs,'fm')-15)<1.5


def test_baseline_rejects_flat_signal():
    assert np.isnan(modulation_rr(np.ones(1920),30,'am'))
