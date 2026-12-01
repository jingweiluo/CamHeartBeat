"""Realtime / offline DeepPhys rPPG demo.

DeepPhys is not open-sourced as a standalone repo; its Keras model definition
(`DeepPhys_end_to_end`) was lifted from PhysBench into this repo as
`deepphys_keras.py`, with the pretrained weights vendored under `models/`. This
demo loads that self-contained model and reuses CamHeartBeat's face detection
and HR post-processing pipeline -- no PhysBench checkout required.

Unlike FacePhys (streaming, one frame per `step`), DeepPhys is windowed: it
consumes a whole sequence of 36x36 face crops at once and outputs a per-frame
BVP *difference* signal. We keep a rolling buffer of recent face crops, run the
model every estimate interval, `cumsum` the diff back into a waveform, and feed
that into the shared HR estimator.

Examples:
    python deep_rppg_deepphys.py --video /home/zhizhi22/data/input_face.avi
    python deep_rppg_deepphys.py --camera 0
"""

import argparse
import os
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from scipy.signal import butter, filtfilt, find_peaks, welch
from scipy.sparse import diags, eye
from scipy.sparse.linalg import spsolve

# base_rppg is torch-free (cv2 + numpy only), so it is safe to import in the
# TensorFlow-only DeepPhys environment.
from base_rppg import (
    DISPLAY_HOLD_SECONDS,
    HR_MAX_HZ,
    HR_MIN_HZ,
    TARGET_FS,
    detect_face,
    load_face_detector,
    smooth_face_box,
    uniform_resample,
)


DEFAULT_WEIGHTS = Path(__file__).resolve().parent / "models" / "DeepPhys_CCNU.h5"
DEFAULT_YUNET_MODEL = Path(__file__).resolve().parent / "models" / "face_detection_yunet_2022mar.onnx"

DEEPPHYS_SIZE = 36          # model input is 36x36
MIN_ESTIMATE_SECONDS = 3.0
ESTIMATE_INTERVAL_SECONDS = 1.0
DETECTION_INTERVAL_SECONDS = 0.2
FACE_LOST_CLEAR_SECONDS = 1.5
MIN_DISPLAY_SQI = 0.20
MIN_SIGNAL_SECONDS = 4.0


def parse_args():
    parser = argparse.ArgumentParser(description="DeepPhys (PhysBench) rPPG demo.")
    src = parser.add_mutually_exclusive_group()
    src.add_argument("--camera", type=int, default=None, help="OpenCV camera index.")
    src.add_argument("--video", type=str, default=None, help="Path to a video file to analyze.")
    parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS), help="DeepPhys .h5 weights file.")
    parser.add_argument("--input-range", choices=["01", "255"], default="01",
                        help="Pixel range fed to the model. '01' divides by 255, '255' keeps raw floats. "
                             "If BPM looks wrong, try the other one (validation knob).")
    parser.add_argument("--width", type=int, default=640, help="Camera capture width.")
    parser.add_argument("--height", type=int, default=480, help="Camera capture height.")
    parser.add_argument("--fps", type=int, default=30, help="Requested camera FPS.")
    parser.add_argument("--hr-window", type=float, default=10.0, help="Seconds of recent signal used for HR.")
    parser.add_argument("--estimate-interval", type=float, default=ESTIMATE_INTERVAL_SECONDS,
                        help="Seconds between model inferences (BPM refresh rate). Lower = more responsive "
                             "but more CPU; DeepPhys is windowed, not per-frame.")
    parser.add_argument("--warmup", type=float, default=MIN_SIGNAL_SECONDS, help="Seconds before BPM display.")
    parser.add_argument("--min-sqi", "--min-confidence", dest="min_sqi", type=float, default=MIN_DISPLAY_SQI,
                        help="Minimum SQI to update displayed BPM.")
    parser.add_argument("--hold", type=float, default=DISPLAY_HOLD_SECONDS, help="Seconds to hold last reliable BPM.")
    parser.add_argument("--detector", choices=["yunet", "haar"], default="yunet", help="Face detector backend.")
    parser.add_argument("--yunet-model", default=str(DEFAULT_YUNET_MODEL), help="Path to YuNet ONNX model.")
    parser.add_argument("--face-confidence", type=float, default=0.80, help="Minimum YuNet face confidence.")
    parser.add_argument("--face-scale", type=float, default=1.0, help="Enlarge the detected face box before cropping.")
    parser.add_argument("--headless", action="store_true",
                        help="No GUI window; print BPM/SQI to the terminal. For machines without a display.")
    args = parser.parse_args()
    if args.camera is None and args.video is None:
        args.camera = 0
    return args


# --------------------------------------------------------------------------- #
# DeepPhys model loading (vendored Keras implementation, deepphys_keras.py).
# --------------------------------------------------------------------------- #
def load_deepphys(weights_path):
    weights_path = Path(weights_path)
    if not weights_path.exists():
        raise RuntimeError(f"DeepPhys weights not found: {weights_path}")

    import tensorflow as tf  # noqa: F401  (kept for the dummy forward pass below)
    from deepphys_keras import DeepPhys_end_to_end

    model = DeepPhys_end_to_end(size=(DEEPPHYS_SIZE, DEEPPHYS_SIZE))
    model.build(input_shape=(None, DEEPPHYS_SIZE, DEEPPHYS_SIZE, 3))
    # A dummy forward pass instantiates all variables so load_weights can match.
    model(tf.zeros((16, DEEPPHYS_SIZE, DEEPPHYS_SIZE, 3)))
    model.load_weights(str(weights_path))
    return model


def run_deepphys(model, frames):
    """frames: (T, 36, 36, 3) float array -> per-frame waveform (cumsum of diff)."""
    diff = model(frames.astype(np.float32)).numpy().reshape(-1)
    return np.cumsum(diff)


# --------------------------------------------------------------------------- #
# HR / SQI post-processing (scipy only; ported from deep_rppg_torch so this
# file stays torch-free).
# --------------------------------------------------------------------------- #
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
        autocorr = np.correlate(segment, segment, mode="full")[n - 1:]
        if abs(autocorr[0]) < 1e-8:
            return 0.0
        autocorr = autocorr / autocorr[0]
        min_lag = max(1, int(sr / max_freq))
        max_lag = min(len(autocorr) - 1, int(sr / min_freq))
        if min_lag >= max_lag:
            return 0.0
        return float(np.clip(np.max(autocorr[min_lag:max_lag + 1]), 0.0, 1.0))

    signal = np.asarray(signal, dtype=np.float64)
    window_len = round(window_size * sr)
    steps = int(len(signal) / window_len) + 1
    stride = int((len(signal) - window_len) / (steps - 1)) if steps > 1 else 0
    sqis = []
    for i in range(steps):
        sqis.append(_sqi(signal[i * stride:i * stride + window_len]))
    return float(np.mean(sqis)) if sqis else 0.0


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


def estimate_ready_seconds(args):
    return max(MIN_ESTIMATE_SECONDS, min(args.hr_window, args.warmup))


def empty_display():
    return {"bpm": None, "confidence": None, "raw_bpm": None, "raw_confidence": None, "last_reliable_time": 0.0}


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


# --------------------------------------------------------------------------- #
# Face cropping.
# --------------------------------------------------------------------------- #
def crop_face_box(frame, face, scale=1.0):
    if face is None:
        return None
    x, y, w, h = face
    if scale > 1.0:
        cx, cy = x + w / 2.0, y + h / 2.0
        w, h = w * scale, h * scale
        x, y = cx - w / 2.0, cy - h / 2.0
    fh, fw = frame.shape[:2]
    x1, y1 = max(0, int(round(x))), max(0, int(round(y)))
    x2, y2 = min(fw, int(round(x + w))), min(fh, int(round(y + h)))
    if x2 <= x1 or y2 <= y1:
        return None
    return frame[y1:y2, x1:x2]


def face_to_model_frame(face_bgr, scale):
    face = cv2.resize(face_bgr, (DEEPPHYS_SIZE, DEEPPHYS_SIZE), interpolation=cv2.INTER_CUBIC)
    face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB).astype(np.float32)
    return face * scale


# --------------------------------------------------------------------------- #
# Dashboard.
# --------------------------------------------------------------------------- #
def draw_dashboard(frame, face, result, fps, latency, signal_seconds, source_label, args):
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
    cv2.putText(canvas, "DeepPhys (PhysBench)", (px, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.74, (245, 245, 245), 2)
    weights_name = Path(args.weights).stem
    lines = [
        f"Weights: {weights_name}",
        f"Source: {source_label}",
        f"Loop FPS: {fps:4.1f}",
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

    cv2.putText(canvas, bpm_text, (px, 250), cv2.FONT_HERSHEY_SIMPLEX, 2.15, (80, 220, 140), 4)
    cv2.putText(canvas, "BPM", (px + 215, 243), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (210, 210, 210), 2)
    conf_bar = 0.0 if conf is None else float(np.clip(conf, 0.0, 1.0))
    cv2.putText(canvas, f"SQI: {conf_text} min {args.min_sqi:0.2f}", (px, 292), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (210, 210, 210), 1)
    cv2.rectangle(canvas, (px, 304), (px + 250, 320), (70, 70, 70), 1)
    cv2.rectangle(canvas, (px, 304), (px + int(250 * conf_bar), 320), (80, 180, 120), -1)
    cv2.putText(canvas, status_text, (px, 348), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 188, 198), 1)
    cv2.putText(canvas, f"raw {raw_bpm_text} BPM SQI {raw_conf_text}", (px, 378), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (160, 166, 174), 1)
    cv2.putText(canvas, f"inference {latency_text}", (px, 406), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (160, 166, 174), 1)

    help_lines = [
        "q quit    r reset",
        "Research demo, not medical.",
    ]
    for i, line in enumerate(help_lines):
        cv2.putText(canvas, line, (px, canvas_h - 60 + i * 24), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (165, 170, 178), 1)
    return canvas


# --------------------------------------------------------------------------- #
# Headless terminal status (no GUI; same status logic as the dashboard).
# --------------------------------------------------------------------------- #
def headless_status_line(now, result, fps, latency, signal_seconds, face_present, args):
    ready_seconds = estimate_ready_seconds(args)
    bpm = result["bpm"]
    conf = result["confidence"]
    raw_bpm = result["raw_bpm"]
    if not face_present:
        status = "waiting for face"
    elif signal_seconds < ready_seconds:
        status = f"warming up {signal_seconds:0.1f}/{ready_seconds:0.1f}s"
    elif raw_bpm is None:
        status = "collecting clean pulse"
    elif conf is None:
        status = "waiting for SQI"
    else:
        status = "tracking"
    bpm_text = "  --" if bpm is None else f"{bpm:5.1f}"
    conf_text = "--" if conf is None else f"{conf:0.2f}"
    raw_text = "  --" if raw_bpm is None else f"{raw_bpm:5.1f}"
    lat_text = "--" if latency is None else f"{latency:0.3f}s"
    return (f"t={now:6.1f}s  sig={signal_seconds:4.1f}s  "
            f"BPM={bpm_text}  SQI={conf_text}  raw={raw_text}  "
            f"infer={lat_text}  fps={fps:4.1f}  | {status}")


# --------------------------------------------------------------------------- #
# Main loop.
# --------------------------------------------------------------------------- #
def main():
    args = parse_args()

    print("Loading DeepPhys (this imports TensorFlow, may take a few seconds)...")
    model = load_deepphys(args.weights)
    input_scale = 1.0 / 255.0 if args.input_range == "01" else 1.0

    is_video = args.video is not None
    if is_video:
        if not os.path.exists(args.video):
            raise RuntimeError(f"Video not found: {args.video}")
        cap = cv2.VideoCapture(args.video)
        video_fps = cap.get(cv2.CAP_PROP_FPS) or args.fps
        source_label = f"video @ {video_fps:.0f}fps"
    else:
        cap = cv2.VideoCapture(args.camera)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        cap.set(cv2.CAP_PROP_FPS, args.fps)
        video_fps = None
        source_label = f"camera {args.camera}"
    if not cap.isOpened():
        raise RuntimeError("Could not open the video source.")

    detector = load_face_detector(args.detector, args.yunet_model, (args.width, args.height), args.face_confidence)

    frames_buf = deque()   # (timestamp, 36x36x3 float frame)
    times_buf = deque()
    previous_face = None
    displayed_face = None
    last_detection = -1e9
    last_face_seen = -1e9
    last_estimate = -1e9
    last_wall = time.perf_counter()
    fps_smooth = 0.0
    latency = None
    display = empty_display()
    frame_idx = 0

    def reset_state():
        nonlocal previous_face, displayed_face, display, latency
        frames_buf.clear()
        times_buf.clear()
        previous_face = None
        displayed_face = None
        display = empty_display()
        latency = None

    window_name = "DeepPhys (PhysBench)"
    if not args.headless:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    last_print = -1e9
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                if is_video:
                    print("End of video.")
                break

            wall = time.perf_counter()
            dt_wall = max(1e-6, wall - last_wall)
            last_wall = wall
            fps_smooth = 0.9 * fps_smooth + 0.1 / dt_wall if fps_smooth else 1.0 / dt_wall

            # Use the video's own timeline for HR so playback speed does not bias BPM.
            now = frame_idx / video_fps if is_video else wall
            frame_idx += 1
            if not is_video:
                frame = cv2.flip(frame, 1)  # mirror live camera only

            if now - last_detection > DETECTION_INTERVAL_SECONDS:
                detected = detect_face(frame, detector)
                if detected is not None:
                    previous_face = detected
                    last_face_seen = now
                last_detection = now

            if previous_face is not None and now - last_face_seen > FACE_LOST_CLEAR_SECONDS:
                reset_state()
                last_estimate = now

            displayed_face = smooth_face_box(displayed_face, previous_face)

            crop = crop_face_box(frame, displayed_face, args.face_scale)
            if crop is not None:
                frames_buf.append(face_to_model_frame(crop, input_scale))
                times_buf.append(now)
                while times_buf and now - times_buf[0] > args.hr_window:
                    times_buf.popleft()
                    frames_buf.popleft()

            signal_seconds = 0.0 if len(times_buf) < 2 else times_buf[-1] - times_buf[0]
            if now - last_estimate >= args.estimate_interval:
                if signal_seconds >= estimate_ready_seconds(args) and len(frames_buf) >= 2:
                    frames = np.stack(frames_buf)
                    times = np.array(times_buf)
                    t0 = time.perf_counter()
                    wave = run_deepphys(model, frames)
                    latency = time.perf_counter() - t0
                    bpm, conf = estimate_bpm(times, wave)
                    update_display(display, bpm, conf, now, args.min_sqi, args.hold)
                last_estimate = now

            if args.headless:
                if now - last_print >= 1.0:
                    print(headless_status_line(now, display, fps_smooth, latency,
                                               signal_seconds, displayed_face is not None, args))
                    last_print = now
            else:
                dashboard = draw_dashboard(frame, displayed_face, display, fps_smooth, latency,
                                           signal_seconds, source_label, args)
                cv2.imshow(window_name, dashboard)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("r"):
                    reset_state()
                    last_estimate = now
    except KeyboardInterrupt:
        print("\nInterrupted.")
    finally:
        cap.release()
        if not args.headless:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
