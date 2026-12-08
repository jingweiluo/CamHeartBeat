import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Data_collection"))


def test_visual_face_detector_checks_each_frame_and_restores_coordinates(monkeypatch):
    from webapp import pipeline

    monkeypatch.setattr(pipeline, "_load_detector_safe", lambda *_: {"kind": "yunet"})
    seen = []

    def detect(frame, _detector):
        seen.append(frame.shape[:2])
        return (40, 25, 60, 80) if frame[0, 0, 0] < 20 else None

    monkeypatch.setattr(pipeline.br, "detect_face", detect)
    processor = pipeline.RppgProcessor(frame_size=(640, 480))
    assert hasattr(processor, "detect_visual_face"), "Visual respiration must check each input frame"
    face = processor.detect_visual_face(np.full((480, 640, 3), 10, dtype=np.uint8))
    missing = processor.detect_visual_face(np.full((480, 640, 3), 250, dtype=np.uint8))
    assert face == (80, 50, 120, 160)
    assert missing is None
    assert seen == [(240, 320), (240, 320)]


def test_repeated_losses_between_heart_detection_checks_do_not_feed_background(monkeypatch):
    from webapp import pipeline, respiration

    monkeypatch.setattr(pipeline, "_load_detector_safe", lambda *_: {"kind": "yunet"})
    monkeypatch.setattr(pipeline.br, "detect_face", lambda frame, _detector:
                        (4, 4, 12, 12) if frame[0, 0, 0] < 20 else None)
    processor = pipeline.RppgProcessor(frame_size=(24, 24))
    assert hasattr(processor, "detect_visual_face"), "Visual respiration must check each input frame"
    submitted = threading.Event()
    blue_max = []
    timestamp = 1000.0

    def predict(video):
        blue_max.append(video[..., 2].max())
        submitted.set()
        return {"rr_bpm": 15.2, "valid": True}

    estimator = respiration.VisualRespirationEstimator(predictor_factory=lambda: predict, clock=lambda: timestamp)
    accepted = 0
    for i in range(260):
        absent = 1 <= i % 110 <= 20
        frame = np.full((24, 24, 3), (250 if absent else 10, i % 256, i // 256), dtype=np.uint8)
        timestamp = 1000 + i / 30
        estimator.update(frame, processor.detect_visual_face(frame), timestamp)
        accepted += not absent
        if accepted == respiration.NEURAL_WINDOW_FRAMES + 1:
            break
    assert submitted.wait(3)
    assert blue_max == [10]


def test_engine_sends_per_frame_face_status_to_visual_estimator():
    from webapp import server

    engine = server.Engine()
    seen = []
    present = (4, 4, 12, 12)
    processor = SimpleNamespace(
        update=lambda *_args, **_kwargs: np.array([100, 100, 100]),
        respiration_face_detected=True,
        overlay_geometry=lambda: (present, None),
        detect_visual_face=lambda frame: None if frame[0, 0, 0] > 200 else present,
    )
    frames = [(np.full((24, 24, 3), 250, dtype=np.uint8), 1.0, 1.0, 1),
              (np.full((24, 24, 3), 10, dtype=np.uint8), 2.0, 2.0, 2)]
    engine.processor = processor
    engine.camera = SimpleNamespace(read_since=lambda last_id: [x for x in frames if x[3] > last_id])
    engine._remember_frame_rgb = lambda *_: None
    engine._encode_preview = lambda *_: None

    def update(_frame, face, _timestamp, enabled=True):
        seen.append(face)
        if len(seen) == 2:
            engine._running = False

    engine.respiration_visual = SimpleNamespace(update=update, fail=lambda exc: (_ for _ in ()).throw(exc))
    engine._running = True
    engine._measurement_loop(engine.camera, SimpleNamespace(detect=processor.detect_visual_face))
    assert seen == [None, present]
