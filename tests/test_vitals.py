import csv
import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Data_collection"))
from webapp import server


def test_status_includes_video_vitals_before_camera_starts():
    status = server.app.test_client().get("/api/status").get_json()
    assert "vitals" in status
    assert status["vitals"]["subject"] is None


def test_page_keeps_bcg_and_loads_video_vitals_controls():
    page = server.app.test_client().get("/").get_data(as_text=True)
    assert 'id="bcgPort"' in page and 'id="bpVal"' in page and 'id="vSpo2Val"' in page
    assert page.index('/static/vitals.js') < page.index('/static/app.js')


def test_vitals_routes_require_json_and_validate_cuff():
    client = server.app.test_client()
    assert client.post("/api/vitals/subject", data="{}", content_type="text/plain").status_code == 415
    assert client.post("/api/vitals/calibrate", json={"subject": "test", "sbp": 80, "dbp": 120}).status_code == 400
    assert client.post("/api/vitals/calibrate", json={"subject": "", "sbp": 120, "dbp": 80}).status_code == 400


def test_recording_rejects_subject_or_calibration_changes(monkeypatch):
    engine = server.Engine()
    engine.vitals_subject = "subject_a"
    engine.recorder = object()
    monkeypatch.setattr(server, "engine", engine)
    client = server.app.test_client()
    assert client.post("/api/vitals/subject", json={"subject": "subject_b"}).status_code == 400
    assert engine.vitals_subject == "subject_a"
    assert client.post("/api/vitals/calibrate", json={"subject": "subject_a", "sbp": 120, "dbp": 80}).status_code == 400
    assert client.post("/api/vitals/calibration/clear", json={"subject": "subject_a"}).status_code == 400


def test_vitals_frontend_displays_and_clears_values():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required for the frontend behavior test")
    result = subprocess.run(
        [node, str(ROOT / "tests" / "vitals_ui_check.js"), str(ROOT / "Data_collection" / "webapp" / "static" / "vitals.js")],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=10,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_camera_scan_does_not_interrupt_running_capture():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required for the frontend behavior test")
    result = subprocess.run(
        [node, str(ROOT / "tests" / "camera_ui_check.js"), str(ROOT / "Data_collection" / "webapp" / "static" / "app.js")],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=10,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_ported_models_match_source_outputs():
    from webapp import vitals

    source_path = ROOT / "Data_collection_dfcamera" / "webapp" / "vitals.py"
    spec = importlib.util.spec_from_file_location("source_vitals", source_path)
    source = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(source)
    blocks = np.random.default_rng(42).uniform(20, 230, size=(160, 16, 3))
    for name, transform in (("BP_raw", "stmap_raw"), ("SpO2_relative", "stmap_relative")):
        expected = source.StmapCNN(name)(getattr(source, transform)(blocks)[None])
        actual = vitals.StmapCNN(name)(getattr(vitals, transform)(blocks)[None])
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)


def test_face_detector_loads_from_unicode_environment():
    from webapp import vitals

    vitals._HAAR = None
    assert vitals.face_box_haar(np.zeros((128, 128, 3), dtype=np.uint8)) is None
    assert not vitals._HAAR.empty()


def test_signal_loss_and_new_subject_clear_live_values_but_keep_session_windows(tmp_path, monkeypatch):
    from webapp import vitals

    clock = [100.0]
    monkeypatch.setattr(vitals.time, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(vitals, "face_box_haar", lambda frame: (0, 0, 128, 128))
    store = vitals.CalibrationStore(path=str(tmp_path / "calibration.json"))
    estimator = vitals.VitalsEstimator(calibration=store)
    estimator.set_subject("subject_a")
    frame = np.full((128, 128, 3), 100, dtype=np.uint8)
    for i in range(240):
        clock[0] = 100.0 + i / 30.0
        estimator.update(frame, clock[0], ref_spo2=98)
    before = estimator.snapshot()
    assert before["spo2"] is not None
    assert before["model_sbp"] is not None
    assert before["display"]["sbp"] == before["model_sbp"]
    assert not before["display"]["held"] and not before["display"]["calibrated"]
    assert estimator.windows_between(100.0, clock[0])

    monkeypatch.setattr(vitals, "face_box_haar", lambda frame: None)
    clock[0] += 2.0
    estimator.update(frame, clock[0])
    after = estimator.snapshot()
    assert after["model_sbp"] is None and after["spo2"] is None
    assert after["display"]["held"] and after["display"]["age_seconds"] >= 2
    assert after["display"]["sbp"] == before["model_sbp"]
    assert after["display"]["spo2"] == before["spo2"]
    monkeypatch.setattr(vitals, "EVAL_LOG", str(tmp_path / "reference.csv"))
    monkeypatch.setattr(vitals, "DATA_DIR", str(tmp_path))
    row = estimator.log_reference("subject_a", 119, 77)
    assert row["model_sbp"] is None and row["est_spo2"] is None
    assert estimator.windows_between(100.0, clock[0])

    estimator.set_subject("subject_b")
    assert estimator.snapshot()["display"] is None
    calibration = estimator.calibrate("subject_b", 120, 80)
    assert calibration["model_sbp"] is None
    result = estimator.write_session_csv(str(tmp_path), 100.0, clock[0])
    with (tmp_path / result["file"]).open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert rows and rows[0]["spo2_oximeter"] == "98.0"


def test_calibration_uses_subjects_own_windows(tmp_path, monkeypatch):
    from webapp import vitals

    clock = [100.0]
    monkeypatch.setattr(vitals.time, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(vitals, "face_box_haar", lambda frame: (0, 0, 128, 128))
    estimator = vitals.VitalsEstimator(calibration=vitals.CalibrationStore(path=str(tmp_path / "cal.json")))
    estimator.set_subject("subject_a")
    frame = np.full((128, 128, 3), 110, dtype=np.uint8)
    for i in range(360):
        clock[0] = 100.0 + i / 30.0
        estimator.update(frame, clock[0])
    assert estimator.model_bp()[2] >= 5
    entry = estimator.calibrate("subject_a", 120, 80)
    assert entry["model_sbp"] is not None
    snap = estimator.snapshot()
    assert snap["sbp"] == 120.0 and snap["dbp"] == 80.0

    estimator.set_subject("subject_b")
    assert estimator.model_bp() is None
    pending = estimator.calibrate("subject_b", 130, 85)
    assert pending["model_sbp"] is None


def test_calibration_and_reference_api_with_real_estimator(tmp_path, monkeypatch):
    from webapp import vitals

    clock = [100.0]
    monkeypatch.setattr(vitals.time, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(vitals, "face_box_haar", lambda frame: (0, 0, 128, 128))
    monkeypatch.setattr(vitals, "DATA_DIR", str(tmp_path))
    monkeypatch.setattr(vitals, "EVAL_LOG", str(tmp_path / "vitals_reference_log.csv"))
    engine = server.Engine()
    engine.vitals_calibration = vitals.CalibrationStore(path=str(tmp_path / "calibration.json"))
    engine.vitals = vitals.VitalsEstimator(calibration=engine.vitals_calibration)
    engine.oximeter = SimpleNamespace(
        reading=lambda: {"finger": True, "spo2": 98}, is_running=lambda: True, info=lambda: {}
    )
    monkeypatch.setattr(server, "engine", engine)
    client = server.app.test_client()
    assert client.post("/api/vitals/subject", json={"subject": "subject_a"}).status_code == 200
    frame = np.full((128, 128, 3), 110, dtype=np.uint8)
    for i in range(360):
        clock[0] = 100.0 + i / 30.0
        engine.vitals.update(frame, clock[0], ref_spo2=98)
    result = client.post("/api/vitals/calibrate", json={"subject": "subject_a", "sbp": 120, "dbp": 80})
    assert result.status_code == 200 and result.get_json()["calibration"]["model_sbp"] is not None
    snap = client.get("/api/status").get_json()["vitals"]
    assert (snap["sbp"], snap["dbp"]) == (120.0, 80.0)
    assert snap["display"]["calibrated"] and snap["display"]["sbp"] == 120
    result = client.post("/api/vitals/reference", json={"subject": "subject_a", "sbp": 122, "dbp": 81})
    assert result.status_code == 200 and result.get_json()["row"]["ref_spo2"] == 98
    with (tmp_path / "vitals_reference_log.csv").open(encoding="utf-8", newline="") as f:
        assert next(csv.DictReader(f))["ref_spo2"] == "98"
    assert client.post("/api/vitals/calibration/clear", json={"subject": "subject_a"}).status_code == 200
    assert not client.get("/api/status").get_json()["vitals"]["calibrated"]
    assert not client.get("/api/status").get_json()["vitals"]["display"]["calibrated"]
    assert client.post("/api/reset", json={}).status_code == 200
    assert client.get("/api/status").get_json()["vitals"]["display"] is None
