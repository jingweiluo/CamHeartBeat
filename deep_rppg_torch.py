import argparse
import queue
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.signal import butter, filtfilt, find_peaks, welch
from scipy.sparse import diags, eye
from scipy.sparse.linalg import spsolve

try:
    import onnxruntime as ort
except ImportError:
    ort = None

from convert_facephys_weights import DEFAULT_OUTPUT, convert_weights
from facephys_torch import FacePhysTorch
from base_rppg import (
    DISPLAY_HOLD_SECONDS,
    HR_MAX_HZ,
    HR_MIN_HZ,
    TARGET_FS,
    detect_face,
    load_face_detector,
    clamp_face_box,
    choose_face,
    smooth_face_box,
    uniform_resample,
)


DEFAULT_YUNET_MODEL = Path(__file__).resolve().parent / "models" / "face_detection_yunet_2022mar.onnx"
DEFAULT_BLAZE_MODEL = Path(__file__).resolve().parent / "models" / "blaze_face.onnx"
MIN_SIGNAL_SECONDS = 4.0
MIN_ESTIMATE_SECONDS = 3.0
ESTIMATE_INTERVAL_SECONDS = 1.0
DETECT_PER_N = 5
INFERENCE_QUEUE_SIZE = 2
MIN_DISPLAY_SQI = 0.20
FACE_LOST_CLEAR_SECONDS = 3.0


def parse_args():
    parser = argparse.ArgumentParser(description="Realtime PyTorch FacePhys rPPG demo.")
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index.")
    parser.add_argument("--checkpoint", default=str(DEFAULT_OUTPUT), help="PyTorch FacePhys checkpoint.")
    parser.add_argument("--width", type=int, default=640, help="Camera capture width.")
    parser.add_argument("--height", type=int, default=480, help="Camera capture height.")
    parser.add_argument("--fps", type=int, default=30, help="Requested camera FPS.")
    parser.add_argument("--hr-window", type=float, default=10.0, help="Seconds of model signal used for HR.")
    parser.add_argument("--warmup", type=float, default=MIN_SIGNAL_SECONDS, help="Seconds before BPM display.")
    parser.add_argument("--min-sqi", "--min-confidence", dest="min_sqi", type=float, default=MIN_DISPLAY_SQI, help="Minimum SQI to update displayed BPM.")
    parser.add_argument("--hold", type=float, default=DISPLAY_HOLD_SECONDS, help="Seconds to hold last reliable BPM.")
    parser.add_argument("--detector", choices=["blaze", "yunet"], default="blaze", help="Face detector backend.")
    parser.add_argument("--detect-per-n", type=int, default=DETECT_PER_N, help="Run face detection every N captured frames.")
    parser.add_argument("--device", choices=["auto", "cpu", "mps"], default="auto", help="Torch device.")
    parser.add_argument("--blaze-model", default=str(DEFAULT_BLAZE_MODEL), help="Path to BlazeFace ONNX model.")
    parser.add_argument("--yunet-model", default=str(DEFAULT_YUNET_MODEL), help="Path to YuNet ONNX model.")
    parser.add_argument("--face-confidence", type=float, default=0.50, help="Minimum face detection confidence.")
    parser.add_argument("--no-auto-convert", action="store_true", help="Do not auto-convert open-rppg weights if checkpoint is missing.")
    return parser.parse_args()


def resolve_device(name):
    if name == "auto":
        return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    return torch.device(name)


def ensure_checkpoint(path, no_auto_convert):
    path = Path(path)
    if path.exists():
        return path
    if no_auto_convert:
        raise RuntimeError(f"Checkpoint not found: {path}")
    print(f"Checkpoint not found: {path}")
    print("Converting installed open-rppg FacePhys weights...")
    output, _ = convert_weights(output_path=path)
    return output


class BlazeFaceDetector:
    def __init__(self, model_path, score_threshold=0.5, iou_threshold=0.3):
        if ort is None:
            raise RuntimeError("onnxruntime is required for BlazeFace. Install requirements-deep.txt.")
        model_path = Path(model_path)
        if not model_path.exists():
            raise RuntimeError(f"BlazeFace model not found: {model_path}")

        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.intra_op_num_threads = 1
        self.session = ort.InferenceSession(str(model_path), options)
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [output.name for output in self.session.get_outputs()]
        input_shape = self.session.get_inputs()[0].shape
        self.input_size = int(input_shape[1] or input_shape[2])
        self.score_threshold = score_threshold
        self.iou_threshold = iou_threshold
        self.anchors = self._generate_anchors()

    def _generate_anchors(self):
        anchors = []
        for stride in (8, 16, 16, 16):
            feature_map_size = self.input_size // stride
            for y in range(feature_map_size):
                for x in range(feature_map_size):
                    for _ in range(2):
                        anchors.append(
                            [
                                (x + 0.5) / feature_map_size,
                                (y + 0.5) / feature_map_size,
                            ]
                        )
        return np.asarray(anchors, dtype=np.float32)

    def preprocess(self, frame_bgr):
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        h, w = frame_rgb.shape[:2]
        scale = min(self.input_size / w, self.input_size / h)
        new_w = int(round(w * scale))
        new_h = int(round(h * scale))
        resized = cv2.resize(frame_rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
        padded = np.zeros((self.input_size, self.input_size, 3), dtype=np.uint8)
        x_offset = (self.input_size - new_w) // 2
        y_offset = (self.input_size - new_h) // 2
        padded[y_offset : y_offset + new_h, x_offset : x_offset + new_w] = resized
        normalized = (padded.astype(np.float32) / 255.0 - 0.5) / 0.5
        return normalized[None, ...], (x_offset, y_offset, scale)

    def _decode_boxes(self, raw_boxes, valid_indices):
        anchors = self.anchors[valid_indices]
        dx = raw_boxes[valid_indices, 0] / self.input_size
        dy = raw_boxes[valid_indices, 1] / self.input_size
        dw = raw_boxes[valid_indices, 2] / self.input_size
        dh = raw_boxes[valid_indices, 3] / self.input_size
        cx = dx + anchors[:, 0]
        cy = dy + anchors[:, 1]
        return np.stack(
            [
                cx - dw * 0.45,
                cy - dh * 0.60,
                cx + dw * 0.45,
                cy + dh * 0.50,
            ],
            axis=1,
        )

    def _nms(self, boxes, scores):
        if len(boxes) == 0:
            return []

        order = np.argsort(scores)[::-1]
        selected = []
        while len(order) > 0:
            current = order[0]
            selected.append(current)
            if len(order) == 1:
                break

            current_box = boxes[current]
            rest = order[1:]
            rest_boxes = boxes[rest]
            x1 = np.maximum(current_box[0], rest_boxes[:, 0])
            y1 = np.maximum(current_box[1], rest_boxes[:, 1])
            x2 = np.minimum(current_box[2], rest_boxes[:, 2])
            y2 = np.minimum(current_box[3], rest_boxes[:, 3])
            intersection = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
            current_area = (current_box[2] - current_box[0]) * (current_box[3] - current_box[1])
            rest_areas = (rest_boxes[:, 2] - rest_boxes[:, 0]) * (rest_boxes[:, 3] - rest_boxes[:, 1])
            iou = intersection / (current_area + rest_areas - intersection + 1e-8)
            order = rest[iou <= self.iou_threshold]
        return selected

    def detect(self, frame_bgr):
        input_tensor, (x_offset, y_offset, scale) = self.preprocess(frame_bgr)
        raw_boxes, raw_scores = self.session.run(self.output_names, {self.input_name: input_tensor})
        raw_boxes = raw_boxes[0]
        raw_scores = raw_scores[0].reshape(-1)
        scores = 1.0 / (1.0 + np.exp(-np.clip(raw_scores, -80, 80)))
        valid_indices = np.where(scores > self.score_threshold)[0]
        if len(valid_indices) == 0:
            return None

        boxes = self._decode_boxes(raw_boxes, valid_indices)
        valid_scores = scores[valid_indices]
        selected = self._nms(boxes, valid_scores)
        faces = []
        for selected_idx in selected:
            box = boxes[selected_idx]
            x1 = (box[0] * self.input_size - x_offset) / scale
            y1 = (box[1] * self.input_size - y_offset) / scale
            x2 = (box[2] * self.input_size - x_offset) / scale
            y2 = (box[3] * self.input_size - y_offset) / scale
            face = clamp_face_box(
                (
                    int(round(x1)),
                    int(round(y1)),
                    int(round(x2 - x1)),
                    int(round(y2 - y1)),
                ),
                frame_bgr.shape,
            )
            if face is not None:
                faces.append(face)
        return choose_face(faces, frame_bgr.shape) if faces else None


def load_torch_demo_detector(args):
    if args.detector == "blaze":
        return {"kind": "blaze", "model": BlazeFaceDetector(args.blaze_model, args.face_confidence)}
    return load_face_detector("yunet", args.yunet_model, (args.width, args.height), args.face_confidence)


def detect_face_for_demo(frame, detector_state):
    if detector_state["kind"] == "blaze":
        return detector_state["model"].detect(frame)
    return detect_face(frame, detector_state)


class AsyncInferenceWorker:
    def __init__(self, model, device, hr_window):
        self.model = model
        self.device = device
        self.hr_window = hr_window
        self.jobs = queue.Queue(maxsize=INFERENCE_QUEUE_SIZE)
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.reset_event = threading.Event()
        self.times = deque()
        self.values = deque()
        self.latency = None
        self.thread = threading.Thread(target=self._run, name="facephys-inference", daemon=True)

    def start(self):
        self.thread.start()

    def submit(self, timestamp, dt, crop):
        try:
            self.jobs.put_nowait((timestamp, dt, crop.copy()))
            return True
        except queue.Full:
            return False

    def reset(self):
        with self.lock:
            self.times.clear()
            self.values.clear()
            self.latency = None
        self.reset_event.set()
        while True:
            try:
                self.jobs.get_nowait()
            except queue.Empty:
                break

    def snapshot(self):
        with self.lock:
            return list(self.times), list(self.values), self.latency

    def stop(self):
        self.stop_event.set()
        try:
            self.jobs.put_nowait(None)
        except queue.Full:
            pass
        self.thread.join(timeout=2.0)

    def _run(self):
        state = self.model.init_state(1, self.device)
        while not self.stop_event.is_set():
            if self.reset_event.is_set():
                state = self.model.init_state(1, self.device)
                self.reset_event.clear()
            try:
                job = self.jobs.get(timeout=0.05)
            except queue.Empty:
                continue
            if job is None:
                break
            timestamp, dt, crop = job
            if self.reset_event.is_set():
                state = self.model.init_state(1, self.device)
                self.reset_event.clear()
            x = face_to_tensor(crop, self.device)
            start = time.perf_counter()
            with torch.no_grad():
                y, state = self.model.step(x, state, dt=1.0 / TARGET_FS)
            latency = time.perf_counter() - start
            value = float(y.detach().cpu().reshape(-1)[0])
            with self.lock:
                self.times.append(timestamp)
                self.values.append(value)
                self.latency = latency
                while self.times and timestamp - self.times[0] > self.hr_window:
                    self.times.popleft()
                    self.values.popleft()


def crop_face(frame, face, scale=1.0):
    if face is None:
        return None
    x, y, w, h = face
    if scale <= 1.0:
        x1, y1, x2, y2 = x, y, x + w, y + h
    else:
        cx = x + w / 2.0
        cy = y + h / 2.0
        scaled_w = w * scale
        scaled_h = h * scale
        x1 = int(round(cx - scaled_w / 2.0))
        y1 = int(round(cy - scaled_h / 2.0))
        x2 = int(round(cx + scaled_w / 2.0))
        y2 = int(round(cy + scaled_h / 2.0))
    fh, fw = frame.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(fw, x2), min(fh, y2)
    if x2 <= x1 or y2 <= y1:
        return None
    return frame[y1:y2, x1:x2]


def face_to_tensor(face_bgr, device):
    face = cv2.resize(face_bgr, (36, 36), interpolation=cv2.INTER_AREA)
    face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    face = np.transpose(face, (2, 0, 1))
    return torch.from_numpy(face).unsqueeze(0).unsqueeze(0).to(device)


def signal_sqi(signal, sr=TARGET_FS, min_freq=0.5, max_freq=3.0, window_size=10):
    def _sqi(segment):
        segment = np.asarray(segment, dtype=np.float64)
        n = len(segment)
        if n < 2:
            return 0.0
        segment = segment - np.mean(segment)
        std = np.std(segment)
        if std < 1e-8:
            return 0.0
        segment = segment / std
        autocorr = np.correlate(segment, segment, mode="full")[n - 1 :]
        if abs(autocorr[0]) < 1e-8:
            return 0.0
        autocorr = autocorr / autocorr[0]
        min_lag = max(1, int(sr / max_freq))
        max_lag = min(len(autocorr) - 1, int(sr / min_freq))
        if min_lag >= max_lag:
            return 0.0
        return float(np.clip(np.max(autocorr[min_lag : max_lag + 1]), 0.0, 1.0))

    signal = np.asarray(signal, dtype=np.float64)
    window_len = round(window_size * sr)
    steps = int(len(signal) / window_len) + 1
    stride = int((len(signal) - window_len) / (steps - 1)) if steps > 1 else 0
    sqis = []
    for i in range(steps):
        sqis.append(_sqi(signal[i * stride : i * stride + window_len]))
    return float(np.mean(sqis)) if sqis else 0.0


def smoothness_detrend(signal, min_freq=0.5, sr=TARGET_FS):
    signal = np.asarray(signal, dtype=np.float64)
    if len(signal) < 4:
        return signal - np.mean(signal)
    lam = 50 * (sr / 30.0) ** 2 * (0.5 / min_freq) ** 2
    n = signal.shape[0]
    d = diags(
        [np.ones(n - 2), -2 * np.ones(n - 2), np.ones(n - 2)],
        [0, 1, 2],
        shape=(n - 2, n),
        format="csc",
    )
    h = eye(n, format="csc")
    trend = spsolve(h + (lam**2) * (d.T @ d), signal)
    return signal - trend


def bandpass_filter(signal, fs=TARGET_FS, lowcut=0.5, highcut=3.0, order=3):
    signal = np.asarray(signal, dtype=np.float64)
    if len(signal) < 16:
        return signal - np.mean(signal)
    b, a = butter(order, [lowcut, highcut], fs=fs, btype="band")
    padlen = 3 * max(len(a), len(b))
    if len(signal) <= padlen:
        return signal - np.mean(signal)
    return filtfilt(b, a, signal)


def normalize_bvp(bvp, sr=TARGET_FS):
    bvp = np.asarray(bvp, dtype=np.float64)
    if len(bvp) < 4:
        return bvp
    if np.any(np.isnan(bvp)):
        finite = np.where(np.isfinite(bvp))[0]
        if len(finite) == 0:
            return np.zeros_like(bvp)
        bvp = np.interp(np.arange(len(bvp)), finite, bvp[finite])

    bvp_work = smoothness_detrend(bvp, sr=sr)
    std = np.std(bvp_work)
    if std < 1e-8:
        return np.zeros_like(bvp_work)
    bvp_work = (bvp_work - np.mean(bvp_work)) / std

    prominence = (1.5, None)
    peaks = np.sort(
        np.concatenate(
            [
                find_peaks(bvp_work, prominence=prominence, distance=0.25 * sr)[0],
                find_peaks(-bvp_work, prominence=prominence, distance=0.25 * sr)[0],
            ]
        )
    )
    if len(peaks) >= 2:
        segments = []
        for start, stop in zip(peaks, peaks[1:] + 1):
            segment = bvp_work[start:stop]
            span = np.max(segment) - np.min(segment)
            if span > 1e-8:
                segments.append((segment - (np.max(segment) + np.min(segment)) / 2) / span)
        if segments:
            normalized = np.concatenate([segment[:-1] for segment in segments[:-1]] + segments[-1:])
            normalized = (normalized - np.mean(normalized)) / (np.std(normalized) + 1e-8)
            bvp_work[peaks[0] : peaks[-1] + 1] = normalized
    return np.clip(bvp_work, -2, np.max(bvp_work))


def estimate_bpm(times, values):
    times = np.asarray(times)
    if len(times) < 2 or times[-1] - times[0] < MIN_ESTIMATE_SECONDS:
        return None, 0.0
    samples, fs = uniform_resample(times, np.asarray(values)[:, None], TARGET_FS)
    raw_bvp = samples[:, 0]
    if len(raw_bvp) < int(2 * fs):
        return None, 0.0

    sqi = signal_sqi(raw_bvp, sr=fs)
    try:
        bvp = normalize_bvp(bandpass_filter(raw_bvp, fs=fs), sr=fs)
        nperseg = int(min(len(bvp) - 1, 256 / 30 * fs))
        if nperseg < 8:
            return None, sqi
        freqs, power = welch(bvp, fs, nfft=20000, nperseg=nperseg)
    except Exception:
        return None, 0.0

    mask = (freqs > HR_MIN_HZ) & (freqs < HR_MAX_HZ)
    if not np.any(mask):
        return None, sqi
    band_freqs = freqs[mask]
    band_power = power[mask]
    if len(band_power) == 0 or not np.any(np.isfinite(band_power)):
        return None, sqi
    bpm = float(band_freqs[int(np.argmax(band_power))] * 60.0)
    return bpm, sqi


def update_display(result, bpm, confidence, now, min_confidence, hold):
    result["raw_bpm"] = bpm
    result["raw_confidence"] = confidence
    if bpm is not None and confidence >= min_confidence:
        result["bpm"] = bpm
        result["confidence"] = confidence
        result["last_reliable_time"] = now
    elif now - result["last_reliable_time"] > hold:
        result["bpm"] = None
        result["confidence"] = None


def empty_display():
    return {"bpm": None, "confidence": None, "raw_bpm": None, "raw_confidence": None, "last_reliable_time": 0.0}


def estimate_ready_seconds(args):
    return max(MIN_ESTIMATE_SECONDS, min(args.hr_window, args.warmup))


def draw_dashboard(frame, face, result, fps, latency, signal_seconds, args, device):
    h, w = frame.shape[:2]
    panel_w = 440
    canvas_h = max(h, 560)
    canvas = np.zeros((canvas_h, w + panel_w, 3), dtype=np.uint8)
    canvas[:h, :w] = frame
    if face is not None:
        x, y, fw, fh = face
        cv2.rectangle(canvas, (x, y), (x + fw, y + fh), (70, 220, 140), 2)
    px = w + 24
    canvas[:, w:] = (24, 26, 29)
    cv2.putText(canvas, "PyTorch FacePhys", (px, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (245, 245, 245), 2)
    lines = [
        f"Device: {device}",
        f"Loop FPS: {fps:4.1f}  requested {args.fps}",
        f"Detector: {args.detector} / {max(1, args.detect_per_n)} frames",
        f"HR window: {args.hr_window:4.1f}s",
        f"Signal: {signal_seconds:4.1f}s",
    ]
    for i, line in enumerate(lines):
        cv2.putText(canvas, line, (px, 82 + i * 26), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (190, 205, 220), 1)

    bpm = result["bpm"]
    conf = result["confidence"]
    raw_bpm = result["raw_bpm"]
    raw_conf = result["raw_confidence"]
    bpm_text = "--" if bpm is None else f"{bpm:5.1f}"
    conf_text = "--" if conf is None else f"{conf:0.2f}"
    raw_bpm_text = "--" if raw_bpm is None else f"{raw_bpm:5.1f}"
    raw_conf_text = "--" if raw_conf is None else f"{raw_conf:0.2f}"
    latency_text = "--" if latency is None else f"{latency:0.3f}s"
    ready_seconds = estimate_ready_seconds(args)
    if face is None:
        status_text = "waiting for face"
    elif signal_seconds < ready_seconds:
        status_text = f"warming up {signal_seconds:0.1f}/{ready_seconds:0.1f}s"
    elif raw_bpm is None:
        status_text = "collecting clean pulse"
    elif conf is None:
        status_text = "waiting for SQI"
    else:
        status_text = "tracking"
    cv2.putText(canvas, bpm_text, (px, 240), cv2.FONT_HERSHEY_SIMPLEX, 2.15, (80, 220, 140), 4)
    cv2.putText(canvas, "BPM", (px + 215, 233), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (210, 210, 210), 2)
    cv2.putText(canvas, f"SQI: {conf_text} min {args.min_sqi:0.2f}", (px, 282), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (210, 210, 210), 1)
    cv2.putText(canvas, status_text, (px, 310), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 188, 198), 1)
    cv2.putText(canvas, f"raw {raw_bpm_text} BPM SQI {raw_conf_text}", (px, 340), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (160, 166, 174), 1)
    cv2.putText(canvas, f"latency {latency_text}", (px, 370), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (160, 166, 174), 1)
    cv2.putText(canvas, "q quit   r reset", (px, canvas_h - 60), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (165, 170, 178), 1)
    return canvas


def main():
    args = parse_args()
    checkpoint = ensure_checkpoint(args.checkpoint, args.no_auto_convert)
    device = resolve_device(args.device)
    model = FacePhysTorch().to(device)
    payload = torch.load(str(checkpoint), map_location=device)
    model.load_state_dict(payload["state_dict"] if isinstance(payload, dict) and "state_dict" in payload else payload)
    model.eval()

    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, args.fps)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {args.camera}")
    detector = load_torch_demo_detector(args)
    inference_worker = AsyncInferenceWorker(model, device, args.hr_window)
    inference_worker.start()
    detector_executor = ThreadPoolExecutor(max_workers=1)
    detector_future = None
    detection_lock = threading.Lock()
    detection_state = {"face": None, "last_seen": None, "error": None}
    display = empty_display()
    previous_face = None
    frame_count = 0
    last_frame = time.perf_counter()
    last_estimate = 0.0
    fps_smooth = 0.0
    latency = None

    def detect_async(frame, timestamp):
        try:
            face = detect_face_for_demo(frame, detector)
        except Exception as exc:
            with detection_lock:
                detection_state["error"] = str(exc)
            return
        with detection_lock:
            detection_state["face"] = face
            if face is not None:
                detection_state["last_seen"] = timestamp

    def reset_runtime_state():
        nonlocal previous_face, display, last_estimate, latency
        inference_worker.reset()
        display = empty_display()
        previous_face = None
        last_estimate = 0.0
        latency = None
        with detection_lock:
            detection_state["face"] = None
            detection_state["last_seen"] = None

    cv2.namedWindow("PyTorch FacePhys", cv2.WINDOW_NORMAL)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            now = time.perf_counter()
            dt_frame = max(1e-6, now - last_frame)
            last_frame = now
            fps_smooth = 0.9 * fps_smooth + 0.1 / dt_frame if fps_smooth else 1.0 / dt_frame

            detect_per_n = max(1, args.detect_per_n)
            if frame_count % detect_per_n == 0 and (detector_future is None or detector_future.done()):
                detector_future = detector_executor.submit(detect_async, frame.copy(), now)
            frame_count += 1

            with detection_lock:
                detected_face = detection_state["face"]
                last_face_seen = detection_state["last_seen"]
            if detected_face is not None:
                previous_face = smooth_face_box(previous_face, detected_face)
            if last_face_seen is not None and now - last_face_seen > FACE_LOST_CLEAR_SECONDS:
                reset_runtime_state()

            crop = crop_face(frame, previous_face)
            if crop is not None:
                inference_worker.submit(now, dt_frame, crop)

            times, values, latency = inference_worker.snapshot()
            signal_seconds = 0.0 if len(times) < 2 else times[-1] - times[0]
            if now - last_estimate >= ESTIMATE_INTERVAL_SECONDS:
                bpm, conf = (None, None)
                if signal_seconds >= estimate_ready_seconds(args):
                    bpm, conf = estimate_bpm(times, values)
                if conf is None:
                    display["raw_bpm"] = None
                    display["raw_confidence"] = None
                else:
                    update_display(display, bpm, conf, now, args.min_sqi, args.hold)
                last_estimate = now
            dashboard = draw_dashboard(frame, previous_face, display, fps_smooth, latency, signal_seconds, args, device)
            cv2.imshow("PyTorch FacePhys", dashboard)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("r"):
                reset_runtime_state()
    finally:
        inference_worker.stop()
        detector_executor.shutdown(wait=False)
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
