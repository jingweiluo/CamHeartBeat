"""Regression cases for the 2026-09-30 Dongfeng stable-box preprocessing."""
from hashlib import sha256
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'Data_collection'))


def test_weights_download_once_and_reject_wrong_content(tmp_path, monkeypatch):
    import stable_face as sf

    source = tmp_path / "source.h5"
    target = tmp_path / "weights" / "retinaface.h5"
    source.write_bytes(b"model")
    monkeypatch.setattr(sf, "WEIGHTS", target)
    monkeypatch.setattr(sf, "WEIGHTS_URL", source.as_uri())
    monkeypatch.setattr(sf, "WEIGHTS_SHA256", sha256(b"model").hexdigest())

    sf._check_weights()
    assert target.read_bytes() == b"model"
    source.write_bytes(b"wrong")
    sf._check_weights()
    target.unlink()
    with pytest.raises(RuntimeError, match="invalid hash"):
        sf._check_weights()
    assert not target.exists()
    target.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="RetinaFace"):
        sf._check_weights()


def test_lower_left_driver_beats_larger_passenger_and_works_above_midline():
    import stable_face as sf
    faces = {
        'right': dict(facial_area=[570, 60, 770, 270], score=.999),
        'rear': dict(facial_area=[50, 5, 150, 85], score=.99),
        'driver': dict(facial_area=[120, 155, 200, 235], score=.91),
    }
    assert sf.expanded_face(faces, (400, 800, 3)) == (100, 135, 120, 120)
    assert sf.expanded_face(dict(reversed(list(faces.items()))), (400, 800, 3)) == (100, 135, 120, 120)
    assert sf.expanded_face({'only': faces['right']}, (400, 800, 3)) == (520, 8, 280, 315)


def test_tied_position_prefers_area_then_confidence_and_clips_like_baseloader():
    import stable_face as sf
    faces = {
        'small': dict(facial_area=[8, 8, 16, 20], score=0.999),
        'large': dict(facial_area=[1, 4, 23, 24], score=0.91),
        'tie': dict(facial_area=[2, 3, 22, 25], score=0.92),
    }
    assert sf.expanded_face(faces, (90, 120, 3)) == (0, 0, 30, 33)
    assert sf.expanded_face({'edge': dict(facial_area=[95, 78, 115, 90])}, (90, 120, 3)) == (90, 75, 30, 15)
    assert sf.expanded_face({'big': dict(facial_area=[0, 0, 95, 88])}, (90, 120, 3)) is None
    assert sf.expanded_face({}, (90, 120, 3)) is None


def test_largest_iou_cluster_median_and_first_tie():
    import stable_face as sf
    boxes = [(201, 80, 56, 60), (10, 20, 40, 50), (13, 23, 40, 50), (9, 21, 40, 50)]
    assert sf.stable_box(boxes) == (10, 21, 40, 50)
    assert sf.stable_box(boxes[:2]) == boxes[0]
    assert sf.stable_box([(0, 1, 13, 20), (7, 1, 13, 20)]) == (3, 1, 13, 20)
    with pytest.raises(ValueError, match='No face'):
        sf.stable_box([])


def test_video_samples_source_frames_in_rgb_before_time_alignment(tmp_path, monkeypatch):
    import stable_face as sf
    path = tmp_path / 'source.avi'
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'FFV1'), 20, (100, 80))
    assert writer.isOpened()
    for i in range(325):
        writer.write(np.full((80, 100, 3), (i % 256, i // 256, 9), np.uint8))
    writer.release()
    seen = []

    def detect(rgb):
        red, green, blue = map(int, rgb[0, 0])
        seen.append((red, green * 256 + blue))
        return {'one': dict(facial_area=[20, 20, 40, 40])}

    monkeypatch.setattr(sf, 'detect_rgb', detect)
    assert sf.video_box(path) == (15, 15, 30, 30)
    assert seen == [(9, i) for i in range(0, 300, 30)]
    seen.clear()
    assert sf.video_box(path, 61) == (15, 15, 30, 30)
    assert seen == [(9, 0), (9, 30), (9, 60)]


def test_offline_respiration_shares_stable_pixels(tmp_path, monkeypatch):
    from Data_collection import stable_face as sf
    from respiration.data import _write_frames
    path = tmp_path / 'resp.avi'
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'FFV1'), 30, (100, 80))
    assert writer.isOpened()
    frame = np.zeros((80, 100, 3), np.uint8)
    frame[15:45, 15:45] = (10, 30, 70)
    for _ in range(40):
        writer.write(frame)
    writer.release()
    monkeypatch.setattr(sf, 'detect_rgb', lambda rgb: {'face': dict(facial_area=[20,20,40,40])})
    _write_frames(path, tmp_path, np.arange(40)/30, np.arange(30)/30, False)
    assert np.all(np.load(tmp_path/'frames.npy') == (70, 30, 10))


def test_dfcamera_receives_same_roi():
    from Data_collection_dfcamera.webapp import pipeline, vitals
    frame = np.full((120, 180, 3), (12, 42, 89), np.uint8)
    p = pipeline.RppgProcessor()
    p.update(frame, 10, face=(20, 20, 60, 60))
    assert p.overlay_geometry()[0] == (20, 20, 60, 60)
    estimator = vitals.VitalsEstimator()
    estimator.update(frame, 10, face=p.overlay_geometry()[0])
    assert np.all(estimator._b[-1] == (89, 42, 12))


def test_live_detection_skips_upscaling_and_restores_source_pixels(monkeypatch):
    import stable_face as sf
    calls = []

    def detect(bgr):
        calls.append((bgr.shape, bgr[0, 0].tolist()))
        return {"face": dict(facial_area=[40, 60, 120, 160])}

    monkeypatch.setattr(sf, "_live_faces", detect)
    frame = np.full((480, 640, 3), (9, 47, 134), np.uint8)
    assert sf.live_candidate(frame) == (40, 70, 240, 300)
    assert calls == [((240, 320, 3), [9, 47, 134])]


def test_live_model_outputs_use_retinaface_threshold_and_stride_anchors(monkeypatch):
    import stable_face as sf

    def run(bgr):
        assert bgr.shape == (240, 320, 3)
        assert bgr[0, 0].tolist() == [9, 47, 134]
        result = []
        for stride in (32, 16, 8):
            scores = np.zeros((1, 240 // stride, 320 // stride, 4), np.float32)
            scores[0, 5, 5, 2:] = [.89, .95] if stride == 16 else [.87, .88]
            result.extend([scores, np.zeros((*scores.shape[:3], 8), np.float32)])
        return result

    monkeypatch.setattr(sf, "_live_model", lambda: SimpleNamespace(predict=run))
    faces = sf._live_faces(np.full((240, 320, 3), (9, 47, 134), np.uint8))
    assert len(faces) == 1
    face = next(iter(faces.values()))
    assert list(face["facial_area"]) == [56, 56, 119, 119]
    assert face["score"] == pytest.approx(.95)


def _tick_detector(monkeypatch):
    import stable_face as sf
    now = [0.]
    seen = []
    monkeypatch.setattr(sf, "monotonic", lambda: now[0])
    texture = np.random.default_rng(42).integers(0, 255, (80, 60, 3), np.uint8)

    def sample(frame):
        x = int(frame[0, 0, 0])
        seen.append(x)
        return (x, 10, 60, 80) if x else None

    monkeypatch.setattr(sf, "live_candidate", sample)
    detector = sf.StableFaceDetector()

    def tick(t, x, exposure=0):
        now[0] = t
        frame = np.zeros((120, 200, 3), np.uint8)
        frame[0, 0, 0] = x
        if x:
            frame[10:90,x:x+60] = cv2.convertScaleAbs(texture, beta=exposure)
        out = detector.detect(frame)
        if detector.pending is not None:
            detector.pending.result(timeout=2)
        return out

    return detector, seen, tick


def test_live_30_frames_then_only_probe_each_30_seconds(monkeypatch):
    detector, seen, tick = _tick_detector(monkeypatch)
    for n in range(30):
        assert tick(n/30, 11) is None
    roi = tick(1., 11)
    assert roi == (11, 10, 60, 80)
    assert detector.pending is None
    for t in [1.1, 3, 12, 22, 30.99]:
        assert tick(t, 110) == roi
    assert seen == [11, 11]
    assert tick(31., 18) == tick(31.05, 18) == roi
    assert tick(61., 110) == roi
    assert seen == [11, 11, 18]
    for n in range(30):
        assert tick(61.1 + n/30, 100) == roi
    assert tick(62.1, 100) == (100, 10, 60, 80)
    assert tick(92., 11) == (100, 10, 60, 80)
    assert seen == [11, 11, 18, 100, 100]


@pytest.mark.parametrize("x,exposure", [(19, 0), (11, 80)])
def test_live_unstable_frame_breaks_confirmation(monkeypatch, x, exposure):
    detector, seen, tick = _tick_detector(monkeypatch)
    for n in range(20):
        assert tick(n/30, 11) is None
    assert tick(20/30, x, exposure) is None
    assert detector.count < 2
    for n in range(21, 43):
        assert tick(n/30, 11) is None
    for n in range(43, 65):
        result = tick(n/30, 11)
    assert result == (11, 10, 60, 80)


def test_live_loss_and_reacquisition(monkeypatch):
    detector, seen, tick = _tick_detector(monkeypatch)
    for n in range(31):
        roi = tick(n/30, 11)
    assert roi == (11, 10, 60, 80)
    assert tick(31, 0) == tick(31.1, 0) == roi
    assert tick(31.6, 11) == tick(31.7, 11) == roi
    assert tick(62, 0) == tick(62.1, 0) == roi
    assert tick(62.6, 0) == roi
    assert tick(62.7, 0) is None
    for n in range(31):
        result = tick(63.2+n/30, 100)
    assert result == (100, 10, 60, 80)
    assert detector.state == "locked"


def test_live_slow_worker_keeps_one_inflight_request(monkeypatch):
    from concurrent.futures import Future
    import stable_face as sf
    requests = []

    def submit(func, frame):
        requests.append(Future())
        return requests[-1]

    monkeypatch.setattr(sf, "_worker", SimpleNamespace(submit=submit))
    detector = sf.StableFaceDetector()
    frame = np.zeros((100, 120, 3), np.uint8)
    for _ in range(300):
        assert detector.detect(frame) is None
    assert len(requests) == 1
    detector.reset()
    assert requests[0].cancelled()


def test_live_shared_box_never_reexpands_and_all_branches_follow_motion():
    import stable_face as sf
    from Data_collection.webapp import pipeline, rhythmformer, respiration, vitals

    frame = np.zeros((120, 180, 3), np.uint8)
    frame[15:45, 15:45] = (9, 47, 134)
    roi = sf.StableBox(15, 15, 30, 30)
    heart = rhythmformer.RhythmFormerHeartEstimator()
    rr = respiration.VisualRespirationEstimator(shared=True)
    bp = vitals.VitalsEstimator()
    pos = pipeline.RppgProcessor()

    def update(face, stamp):
        heart.update(frame, face, stamp)
        rr.update(frame, face, stamp)
        bp.update(frame, stamp, face=face)
        pos.update(frame, stamp, face=face)
        assert pos.overlay_geometry()[0] == face
        assert heart._box == rr._box == bp._box == face.bounds

    update(roi, 10)
    assert np.all(heart._frames[-1] == (134, 47, 9))
    assert np.all(bp._b[-1] == (134, 47, 9))
    # A smaller face may be entirely inside the previous crop.
    update(sf.StableBox(20, 20, 20, 20), 10.05)
    assert len(heart._times) == len(rr._times) == len(bp._t) == len(pos.rgb_history) == 1
    assert rr._session_start == 10.05
    update(sf.StableBox(90, 10, 30, 30), 10.10)
    assert len(heart._times) == len(rr._times) == len(bp._t) == len(pos.rgb_history) == 1
