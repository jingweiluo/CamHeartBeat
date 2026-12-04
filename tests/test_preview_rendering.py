import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Data_collection"))


def test_mjpeg_keeps_geometry_but_numbers_are_only_rendered_by_the_page(monkeypatch):
    from webapp import server

    engine = server.Engine.__new__(server.Engine)
    engine.processor = SimpleNamespace(
        overlay_geometry=lambda: ((10, 10, 30, 30), [(15, 15, 10, 10)]),
        snapshot=lambda: {"results": {"pos": {"bpm": 90}}},
    )
    engine.display_method = "pos"
    engine.oximeter = engine.ble = engine.vitals = None
    engine.recorder = None
    engine._preview_lock = threading.Lock()
    engine._preview_jpeg = None
    labels, rectangles = [], []
    monkeypatch.setattr(server.cv2, "putText", lambda _frame, text, *_args: labels.append(text))
    monkeypatch.setattr(server.cv2, "rectangle", lambda _frame, *args: rectangles.append(args))
    engine._encode_preview(np.zeros((100, 120, 3), dtype=np.uint8))
    assert labels == []
    assert rectangles[0][:2] == ((80, 10), (110, 40))
    assert rectangles[1][:2] == ((95, 15), (105, 25))
    assert engine._preview_jpeg.startswith(b"\xff\xd8")

    engine.recorder = object()
    engine._encode_preview(np.zeros((100, 120, 3), dtype=np.uint8))
    assert labels == ["REC"]
