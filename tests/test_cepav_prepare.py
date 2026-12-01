import csv
import importlib.util
from pathlib import Path

import numpy as np
import pytest


def module():
    path = Path(__file__).resolve().parents[1] / 'scripts' / 'prepare_cepav.py'
    spec = importlib.util.spec_from_file_location('cepav_prepare', path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def write_csv(path, times, values=None, markers=None):
    values = values if values is not None else range(len(times))
    markers = markers if markers is not None else [1] * len(times)
    with path.open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['Timestamp', 'DZ', 'marker', 'ECG'])
        writer.writerows(zip(times, values, markers, [0] * len(times)))


def test_timestamp_preserves_microseconds_as_integer_ns():
    m = module()
    assert m.timestamp_ns('12:34:56.123456') == 45296123456000
    assert m.timestamp_ns('00:00:00.001000') - m.timestamp_ns('00:00:00.000000') == 1000000
    with pytest.raises(ValueError):
        m.timestamp_ns('25:00:00.000000')


def test_timestamp_accepts_source_omitted_zero_and_short_fraction():
    m = module()
    assert m.timestamp_ns('09:38:37') == m.timestamp_ns('09:38:37.000000')
    assert m.timestamp_ns('09:38:37.1') == m.timestamp_ns('09:38:37.100000')
    assert m.timestamp_ns('09:38:37.001') - m.timestamp_ns('09:38:37') == 1000000
    for invalid in ['09:38:37.1234567', '09:38:37.', '09:60:37', 'garbage']:
        with pytest.raises(ValueError):
            m.timestamp_ns(invalid)


def test_streaming_marker_selects_only_consecutive_rest(tmp_path):
    path = tmp_path / 'rest.csv'
    write_csv(path, ['00:00:00.000000', '00:00:01.000000', '00:00:01.001000',
                     '00:00:01.002000', '00:00:02.000000'], markers=[0, 1, 1, 1, 0])
    values, info = module().read_rest_dz(path, expected_samples=3)
    np.testing.assert_array_equal(values, [1, 2, 3])
    assert info['first_timestamp_ns'] == 1000000000
    assert info['n_samples'] == 3


@pytest.mark.parametrize('times,values,markers,match', [
    (['00:00:00.000000', '00:00:00.002000'], [1, 2], [1, 1], '1 ms'),
    (['00:00:00.000000', '00:00:00.001000'], [1, 'nan'], [1, 1], 'finite'),
    (['00:00:00.000000', '00:00:00.001000', '00:00:00.002000'], [1, 2, 3], [1, 0, 1], 'contiguous'),
    (['00:00:00.000000'], [1], [1], 'expected'),
])
def test_invalid_reference_rejected(tmp_path, times, values, markers, match):
    path = tmp_path / 'rest.csv'
    write_csv(path, times, values, markers)
    with pytest.raises(ValueError, match=match):
        module().read_rest_dz(path, expected_samples=2)


def test_frame_alignment_and_clamped_crop():
    m = module()
    assert m.rest_frame_bounds(67, 30, 12000) == (2010, 11010)
    with pytest.raises(ValueError, match='coverage'):
        m.rest_frame_bounds(300, 30, 10000)
    with pytest.raises(ValueError, match='30'):
        m.rest_frame_bounds(67, 25, 20000)
    tile = m.person_tile(1280, 720)
    assert tile == (768, 360, 1280, 720)
    bbox = m.scaled_crop((0, 0, 80, 100), tile, scale=1.3)
    assert bbox == (768, 360, 860, 475)
    assert m.scaled_crop((490, 330, 22, 30), tile)[2:] == (1280, 720)


def test_face_union_contains_all_detections_and_stays_in_person_tile():
    m = module()
    tile = (768, 360, 1280, 720)
    assert m.union_crop([(780, 370, 900, 490), (770, 410, 920, 570)], tile) == (770, 370, 920, 570)
    assert m.union_crop([(700, 300, 1400, 900)], tile) == tile
    with pytest.raises(ValueError, match='No face'):
        m.union_crop([], tile)


def test_fractional_or_invalid_video_start_is_rejected():
    m = module()
    for start in [float('nan'), float('inf'), -1, .01]:
        with pytest.raises(ValueError):
            m.rest_frame_bounds(start, 30, 20000)


def test_failed_video_seek_cannot_silently_misalign_reference():
    m = module()
    m.validate_frame_position(2010, 2010)
    for position in [0, float('nan'), 2009]:
        with pytest.raises(ValueError, match='position'):
            m.validate_frame_position(position, 2010)


def test_cli_requires_explicit_starts_and_static_crop(tmp_path):
    m = module()
    with pytest.raises(SystemExit):
        m.main(['--root', str(tmp_path), '--output', str(tmp_path/'cache'),
                '--starts-json', str(tmp_path/'missing.json')])
    starts = tmp_path/'starts.json'
    starts.write_text('{"P5": 67, "P6": 300}')
    with pytest.raises(ValueError, match='P15'):
        m.main(['--root', str(tmp_path), '--output', str(tmp_path/'cache'),
                '--starts-json', str(starts), '--static-face'])
    assert not (tmp_path/'cache').exists()


def test_respiratory_filter_rejects_cardiac_component():
    m = module()
    t = np.arange(300000) / 1000
    raw, resp = m.prepare_reference(np.sin(2*np.pi*.25*t) + np.sin(2*np.pi*1.2*t))
    assert raw.shape == resp.shape == (9000,)
    steady = resp[900:-900]
    ts = np.arange(900, 8100) / 30
    amplitude = lambda f: abs(np.sum(steady * np.exp(-2j*np.pi*f*ts)))
    assert amplitude(.25) > 30 * amplitude(1.2)
