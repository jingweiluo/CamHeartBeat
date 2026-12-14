"""在线 rPPG 推理管线。

复用 base_rppg 的人脸检测 / ROI / POS / CHROM / 频谱估计函数，维护滑动窗口，
按固定间隔估计心率。设计为可插拔：默认 POS/CHROM（纯 CPU，无需训练），
后续可接入 DeepPhys / FacePhys 等深度模型（见 README）。
"""
import os
import sys
import threading
import time
from collections import deque

import cv2
import numpy as np

# 允许从父目录导入既有 base_rppg
_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PARENT not in sys.path:
    sys.path.insert(0, _PARENT)

import base_rppg as br  # noqa: E402

# OpenCV 4.11 无法加载 2022mar 版 YuNet，默认改用 2023mar（README 已注明）
_MODELS_DIR = os.path.join(_PARENT, "models")
DEFAULT_YUNET = os.path.join(_MODELS_DIR, "face_detection_yunet_2023mar.onnx")


def _load_detector_safe(detector_kind, yunet_model, frame_size, face_confidence):
    """加载人脸检测器；YuNet 因 OpenCV 版本等原因失败时兜底到 Haar。"""
    if detector_kind == "haar":
        return br.load_haar_detector()
    try:
        return br.load_yunet_detector(yunet_model, frame_size, face_confidence)
    except Exception as exc:  # noqa: BLE001  (cv2.error 不是 RuntimeError)
        print(f"[pipeline] YuNet 加载失败({exc})，回退到 Haar。")
        return br.load_haar_detector()


class VisualFaceDetector:
    """Own a detector for one measurement thread, with optional fast ROI tracking."""

    def __init__(self, detector_kind="yunet", yunet_model=None, face_confidence=0.68,
                 detect_interval=0.15, change_threshold=12.0):
        if yunet_model is None:
            yunet_model = DEFAULT_YUNET if os.path.exists(DEFAULT_YUNET) else str(br.DEFAULT_YUNET_MODEL)
        self._config = (detector_kind, yunet_model, face_confidence)
        self._detector = None
        self._detect_interval = float(detect_interval)
        self._change_threshold = float(change_threshold)
        self._last_face = None
        self._last_patch = None
        self._last_detect_ts = None
        self._last_shape = None

    @staticmethod
    def _thumbnail(frame_bgr, face=None):
        if face is not None:
            x, y, w, h = face
            fh, fw = frame_bgr.shape[:2]
            x1, y1 = max(0, x), max(0, y)
            x2, y2 = min(fw, x + w), min(fh, y + h)
            if x2 <= x1 or y2 <= y1:
                return None
            region = frame_bgr[y1:y2, x1:x2]
        else:
            region = frame_bgr
        small = cv2.resize(region, (16, 16), interpolation=cv2.INTER_AREA)
        if small.ndim == 3:
            small = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        return small.astype(np.float32)

    def detect(self, frame_bgr):
        height, width = frame_bgr.shape[:2]
        scale = min(1.0, 320.0 / max(width, height))
        small_width, small_height = max(1, round(width * scale)), max(1, round(height * scale))
        small = cv2.resize(frame_bgr, (small_width, small_height), interpolation=cv2.INTER_AREA)
        if self._detector is None:
            kind, model, confidence = self._config
            self._detector = _load_detector_safe(kind, model, (small_width, small_height), confidence)
        if self._detector["kind"] == "haar":
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            minimum = max(16, round(90 * scale))
            faces = self._detector["model"].detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(minimum, minimum))
            face = br.choose_face(faces, gray.shape)
        else:
            face = br.detect_face(small, self._detector)
        if face is None:
            return None
        x, y, w, h = face
        return (round(x * width / small_width), round(y * height / small_height),
                round(w * width / small_width), round(h * height / small_height))

    def detect_tracked(self, frame_bgr, timestamp=None):
        """Reuse the recent face box between periodic detections unless appearance shifts."""
        if timestamp is None or not np.isfinite(timestamp) or self._detect_interval <= 0:
            return self.detect(frame_bgr)
        shape = frame_bgr.shape[:2]
        if (self._last_detect_ts is not None
                and self._last_shape == shape
                and 0.0 <= timestamp - self._last_detect_ts < self._detect_interval
                and self._last_patch is not None):
            patch = self._thumbnail(frame_bgr, self._last_face)
            if patch is not None:
                threshold = self._change_threshold if self._last_face is not None else min(8.0, self._change_threshold)
                if float(np.mean(np.abs(patch - self._last_patch))) < threshold:
                    return self._last_face
        face = self.detect(frame_bgr)
        self._last_face = face
        self._last_detect_ts = float(timestamp)
        self._last_shape = shape
        self._last_patch = self._thumbnail(frame_bgr, face)
        return face


class RppgProcessor:
    """维护滑动窗口并在线估计心率（POS + CHROM）。"""

    def __init__(self, detector_kind="yunet", yunet_model=None, frame_size=(640, 480),
                 face_confidence=0.68, window_seconds=12.0,
                 estimate_interval=br.ESTIMATE_INTERVAL_S,
                 detection_interval=br.DETECTION_INTERVAL_S):
        if yunet_model is None:
            yunet_model = DEFAULT_YUNET if os.path.exists(DEFAULT_YUNET) else str(br.DEFAULT_YUNET_MODEL)
        w, h = frame_size
        det_scale = min(1.0, 320.0 / max(1, w, h))
        det_size = (max(1, round(w * det_scale)), max(1, round(h * det_scale)))
        self.detector = _load_detector_safe(detector_kind, yunet_model, det_size, face_confidence)
        self._visual_detector = VisualFaceDetector(detector_kind, yunet_model, face_confidence)
        self.window_seconds = float(window_seconds)
        self.estimate_interval = float(estimate_interval)
        self.detection_interval = float(detection_interval)

        self._lock = threading.Lock()
        self.rgb_history = deque()
        self.time_history = deque()
        self.display_results = br.empty_display_results()
        self.signal_results = br.empty_signal_results()

        self._previous_face = None
        self._displayed_face = None
        self._roi_rects = None
        self._last_detection = 0.0
        self._last_face_seen = 0.0
        self._last_estimate = 0.0
        self._last_mean_rgb = None
        self.respiration_face_detected = False

    def _detect_scaled(self, frame_bgr):
        height, width = frame_bgr.shape[:2]
        scale = min(1.0, 320.0 / max(1, width, height))
        if scale >= 1.0:
            return br.detect_face(frame_bgr, self.detector)
        small_w, small_h = max(1, round(width * scale)), max(1, round(height * scale))
        small = cv2.resize(frame_bgr, (small_w, small_h), interpolation=cv2.INTER_AREA)
        face = br.detect_face(small, self.detector)
        if face is None:
            return None
        x, y, w, h = face
        return (round(x * width / small_w), round(y * height / small_h),
                round(w * width / small_w), round(h * height / small_h))

    def reset(self):
        with self._lock:
            self.display_results, self.signal_results = br.clear_signal_state(
                self.rgb_history, self.time_history)
            self._previous_face = None
            self._displayed_face = None
            self._roi_rects = None
            self._last_mean_rgb = None
            self.respiration_face_detected = False

    def update(self, frame_bgr, ts_mono, estimate=True):
        """处理一帧。返回 (mean_rgb 或 None)，供录制端写真值。"""
        now = ts_mono
        # 人脸检测（限频）
        if now - self._last_detection > self.detection_interval:
            detected = self._detect_scaled(frame_bgr)
            self.respiration_face_detected = detected is not None
            if detected is not None:
                self._previous_face = detected
                self._last_face_seen = now
            self._last_detection = now

        # 人脸丢失清空
        if self._previous_face is not None and now - self._last_face_seen > br.FACE_LOST_CLEAR_SECONDS:
            self._previous_face = None
            self._displayed_face = None
            with self._lock:
                self.display_results, self.signal_results = br.clear_signal_state(
                    self.rgb_history, self.time_history)
            self._last_estimate = now

        self._displayed_face = br.smooth_face_box(self._displayed_face, self._previous_face)
        roi_rects = br.roi_rects_for_face(frame_bgr.shape, self._displayed_face)
        self._roi_rects = roi_rects
        mean_rgb = br.mean_rgb_from_rects(frame_bgr, roi_rects)

        if mean_rgb is not None:
            self.rgb_history.append(mean_rgb)
            self.time_history.append(now)
            self._last_mean_rgb = mean_rgb
        else:
            self._last_mean_rgb = None

        while self.time_history and now - self.time_history[0] > self.window_seconds:
            self.time_history.popleft()
            self.rgb_history.popleft()

        if (estimate and len(self.rgb_history) >= br.MIN_ESTIMATE_SAMPLES
                and now - self._last_estimate >= self.estimate_interval):
            times = np.array(self.time_history)
            rgbs = np.array(self.rgb_history)
            samples, fs = br.uniform_resample(times, rgbs, target_fs=br.TARGET_FS)
            with self._lock:
                for method in br.RPPG_METHODS:
                    signal, freqs, spec, bpm, conf = br.estimate_hr_from_samples(samples, fs, method)
                    self.signal_results[method] = {"signal": signal, "freqs": freqs, "spec": spec}
                    br.update_display_result(self.display_results, method, bpm, conf, now)
            self._last_estimate = now

        return mean_rgb

    # ---- 供 UI / 叠加使用的快照 ----
    def detect_visual_face(self, frame_bgr):
        """Check every model input frame at a smaller size to limit camera load."""
        return self._visual_detector.detect(frame_bgr)

    def overlay_geometry(self):
        return self._displayed_face, self._roi_rects

    def snapshot(self):
        """线程安全地取当前 BPM / 波形快照。"""
        with self._lock:
            out = {}
            for method in br.RPPG_METHODS:
                r = self.display_results[method]
                out[method] = {
                    "bpm": None if r["bpm"] is None else round(r["bpm"], 1),
                    "confidence": None if r["confidence"] is None else round(r["confidence"], 3),
                    "raw_bpm": None if r["raw_bpm"] is None else round(r["raw_bpm"], 1),
                    "raw_confidence": None if r["raw_confidence"] is None else round(r["raw_confidence"], 3),
                }
            return {
                "results": out,
                "samples": len(self.rgb_history),
                "window_seconds": self.window_seconds,
                "face": self._displayed_face,
            }

    def waveform(self, method="pos", n=256):
        """返回最近 rPPG 波形与频谱（用于前端绘图）。"""
        with self._lock:
            sig = self.signal_results.get(method, {})
            signal = sig.get("signal")
            freqs = sig.get("freqs")
            spec = sig.get("spec")
        wave = []
        if signal is not None:
            arr = np.asarray(signal, dtype=np.float64)
            arr = arr[np.isfinite(arr)]
            if len(arr) > n:
                arr = arr[-n:]
            if len(arr) > 1:
                lo, hi = np.percentile(arr, [2, 98])
                if hi - lo > 1e-8:
                    arr = np.clip((arr - lo) / (hi - lo), 0, 1)
                wave = arr.round(4).tolist()
        spectrum = []
        peak_hz = None
        if freqs is not None and spec is not None:
            freqs = np.asarray(freqs)
            spec = np.asarray(spec)
            m = (freqs >= br.HR_MIN_HZ) & (freqs <= br.HR_MAX_HZ)
            if np.any(m):
                band = spec[m]
                bf = freqs[m]
                if band.max() > 1e-12:
                    spectrum = (band / band.max()).round(4).tolist()
                    peak_hz = float(bf[int(np.argmax(band))])
        return {
            "method": method,
            "waveform": wave,
            "spectrum": spectrum,
            "peak_bpm": None if peak_hz is None else round(peak_hz * 60.0, 1),
            "hr_min_bpm": br.HR_MIN_BPM,
            "hr_max_bpm": br.HR_MAX_BPM,
        }
