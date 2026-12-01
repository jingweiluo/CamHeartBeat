import os
import shutil
import subprocess
import sys
from pathlib import Path

import cv2


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Data_collection"))
import base_rppg


def test_yunet_loads_from_unicode_project_path(tmp_path):
    model_dir = tmp_path / "中文项目"
    model_dir.mkdir()
    source = ROOT / "Data_collection" / "models" / "face_detection_yunet_2023mar.onnx"
    model = model_dir / "face_detection_yunet_2023mar.onnx"
    shutil.copyfile(source, model)
    detector = base_rppg.load_yunet_detector(model, (640, 480), 0.85)
    assert detector["kind"] == "yunet"


def test_haar_loads_from_unicode_python_path(tmp_path, monkeypatch):
    model_dir = tmp_path / "中文环境"
    model_dir.mkdir()
    source = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    shutil.copyfile(source, model_dir / source.name)
    monkeypatch.setattr(cv2.data, "haarcascades", str(model_dir) + os.sep)
    detector = base_rppg.load_haar_detector()
    assert detector["kind"] == "haar" and not detector["model"].empty()


def test_project_bytecode_is_not_tracked():
    if not shutil.which("git"):
        return
    result = subprocess.run(
        ["git", "-c", f"safe.directory={ROOT.as_posix()}", "ls-files", "--",
         "Data_collection/__pycache__/*", "Data_collection/webapp/__pycache__/*"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    )
    assert not result.stdout.strip()
