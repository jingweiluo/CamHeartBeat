import numpy as np

from scripts.audit_physdrive_rr import window_diagnostics, inspect_csv_timing


def test_pre_filter_rejection_can_discard_a_clear_breathing_component():
    t=np.arange(960)/30
    wave=4*np.sin(2*np.pi*.04*t)+np.sin(2*np.pi*.25*t)
    result=window_diagnostics(wave)
    assert result['reason']=='dominant_below_6'
    assert result['original_reference'] is None
    assert abs(result['band_peak_after_filter_bpm']-15)<1


def test_out_of_band_rate_is_diagnostic_not_silently_relabelled():
    t=np.arange(960)/30
    result=window_diagnostics(np.sin(2*np.pi*.8*t))
    assert result['reason']=='dominant_above_36'
    assert result['original_reference'] is None


def test_flat_and_in_band_controls():
    assert window_diagnostics(np.ones(960))['reason']=='flat'
    result=window_diagnostics(np.sin(2*np.pi*.3*np.arange(960)/30))
    assert result['reason']=='accepted'
    assert abs(result['original_reference']-18)<1


def test_timing_inspection_does_not_require_pandas(tmp_path):
    p=tmp_path/'physiology.csv'
    p.write_text('StorageTime,RESP\n2025-04-04 09:00:00.000,0\n2025-04-04 09:00:00.033,1\n2025-04-04 09:00:00.067,2\n2025-04-04 09:00:00.100,3\n')
    d=inspect_csv_timing(p,np.arange(4))
    assert d['effective_hz']==30
    assert d['duplicated_or_backwards_steps']==0
    assert abs(d['source_csv_prefix_correlation']-1)<1e-12
