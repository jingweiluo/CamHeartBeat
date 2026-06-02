import argparse
import logging
import time

import cv2
import numpy as np
import torch

from convert_facephys_weights import DEFAULT_OUTPUT
from deep_rppg_demo import import_rppg, parse_hr_result
from deep_rppg_torch_demo import (
    AsyncInferenceWorker,
    BlazeFaceDetector,
    DEFAULT_BLAZE_MODEL,
    DETECT_PER_N,
    MIN_DISPLAY_SQI,
    MIN_SIGNAL_SECONDS,
    crop_face,
    ensure_checkpoint,
    estimate_bpm,
    estimate_ready_seconds,
    resolve_device,
    update_display,
)
from facephys_torch import FacePhysTorch
from realtime_rppg_demo import DISPLAY_HOLD_SECONDS, TARGET_FS, smooth_face_box


HR_UPDATE_INTERVAL_SECONDS = 1.0
FACE_LOST_CLEAR_SECONDS = 3.0
MODEL_NAME = "FacePhys.rlap"


def parse_args():
    parser = argparse.ArgumentParser(description="Compare JAX/open-rppg and PyTorch FacePhys on one camera stream.")
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index.")
    parser.add_argument("--width", type=int, default=640, help="Camera capture/display width.")
    parser.add_argument("--height", type=int, default=480, help="Camera capture/display height.")
    parser.add_argument("--fps", type=int, default=30, help="Requested camera FPS.")
    parser.add_argument("--hr-window", type=float, default=10.0, help="Seconds of signal used for HR.")
    parser.add_argument("--warmup", type=float, default=MIN_SIGNAL_SECONDS, help="Seconds before BPM display.")
    parser.add_argument("--min-sqi", type=float, default=MIN_DISPLAY_SQI, help="Minimum SQI to update displayed BPM.")
    parser.add_argument("--hold", type=float, default=DISPLAY_HOLD_SECONDS, help="Seconds to hold last reliable BPM.")
    parser.add_argument("--checkpoint", default=str(DEFAULT_OUTPUT), help="PyTorch FacePhys checkpoint.")
    parser.add_argument("--device", choices=["auto", "cpu", "mps"], default="auto", help="Torch device.")
    parser.add_argument("--blaze-model", default=str(DEFAULT_BLAZE_MODEL), help="Path to BlazeFace ONNX model.")
    parser.add_argument("--face-confidence", type=float, default=0.50, help="Minimum BlazeFace confidence.")
    parser.add_argument("--detect-per-n", type=int, default=DETECT_PER_N, help="Run face detection every N frames.")
    parser.add_argument("--verbose-rppg", action="store_true", help="Show open-rppg warnings.")
    parser.add_argument("--no-auto-convert", action="store_true", help="Do not auto-convert open-rppg weights if checkpoint is missing.")
    return parser.parse_args()


def empty_result():
    return {
        "bpm": None,
        "sqi": None,
        "raw_bpm": None,
        "raw_sqi": None,
        "latency": None,
        "signal_seconds": 0.0,
        "last_reliable_time": 0.0,
    }


def update_result(result, bpm, sqi, latency, signal_seconds, min_sqi, hold, now):
    result["raw_bpm"] = bpm
    result["raw_sqi"] = sqi
    result["latency"] = latency
    result["signal_seconds"] = signal_seconds
    if bpm is not None and sqi is not None and sqi >= min_sqi:
        result["bpm"] = bpm
        result["sqi"] = sqi
        result["last_reliable_time"] = now
    elif now - result["last_reliable_time"] > hold:
        result["bpm"] = None
        result["sqi"] = None


def reset_jax_model(rppg, current_model=None, current_context=None):
    if current_context is not None:
        current_context.__exit__(None, None, None)
    model = rppg.Model(MODEL_NAME)
    context = model.__enter__()
    return model, context


def load_torch_model(args):
    checkpoint = ensure_checkpoint(args.checkpoint, args.no_auto_convert)
    device = resolve_device(args.device)
    model = FacePhysTorch().to(device)
    payload = torch.load(str(checkpoint), map_location=device)
    model.load_state_dict(payload["state_dict"] if isinstance(payload, dict) and "state_dict" in payload else payload)
    model.eval()
    return model, device


def format_value(value, pattern):
    return "--" if value is None else pattern.format(value)


def metric_status(result, ready_seconds):
    if result["signal_seconds"] < ready_seconds:
        return f"warming {result['signal_seconds']:0.1f}/{ready_seconds:0.1f}s"
    if result["raw_bpm"] is None:
        return "collecting pulse"
    if result["bpm"] is None:
        return "waiting SQI"
    return "tracking"


def draw_metric(canvas, x, y, title, result, color, min_sqi, ready_seconds):
    bpm_text = format_value(result["bpm"], "{:5.1f}")
    sqi_text = format_value(result["sqi"], "{:0.2f}")
    raw_bpm_text = format_value(result["raw_bpm"], "{:5.1f}")
    raw_sqi_text = format_value(result["raw_sqi"], "{:0.2f}")
    latency_text = format_value(result["latency"], "{:0.3f}s")
    signal_text = f"{result['signal_seconds']:0.1f}s"
    sqi_bar = 0.0 if result["sqi"] is None else float(np.clip(result["sqi"], 0.0, 1.0))

    cv2.putText(canvas, title, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.64, (230, 234, 238), 1)
    cv2.putText(canvas, bpm_text, (x, y + 56), cv2.FONT_HERSHEY_SIMPLEX, 1.70, color, 3)
    cv2.putText(canvas, "BPM", (x + 190, y + 50), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (210, 210, 210), 1)
    cv2.putText(canvas, f"SQI: {sqi_text}  min {min_sqi:0.2f}", (x, y + 86), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (190, 198, 208), 1)
    cv2.rectangle(canvas, (x, y + 100), (x + 260, y + 114), (70, 70, 70), 1)
    cv2.rectangle(canvas, (x, y + 100), (x + int(260 * sqi_bar), y + 114), color, -1)
    cv2.putText(canvas, f"raw {raw_bpm_text} BPM  SQI {raw_sqi_text}", (x, y + 142), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (160, 166, 174), 1)
    cv2.putText(canvas, f"latency {latency_text}  signal {signal_text}", (x, y + 168), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (160, 166, 174), 1)
    cv2.putText(canvas, metric_status(result, ready_seconds), (x, y + 194), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (170, 180, 190), 1)


def diff_text(a, b, pattern="{:0.1f}"):
    if a is None or b is None:
        return "--"
    return pattern.format(abs(a - b))


def scale_face(face, source_shape, target_shape):
    if face is None:
        return None
    source_h, source_w = source_shape[:2]
    target_h, target_w = target_shape[:2]
    scale_x = target_w / max(1, source_w)
    scale_y = target_h / max(1, source_h)
    x, y, w, h = face
    return (
        int(round(x * scale_x)),
        int(round(y * scale_y)),
        int(round(w * scale_x)),
        int(round(h * scale_y)),
    )


def draw_dashboard(frame, face, jax_result, torch_result, fps, args, device):
    frame_h, frame_w = frame.shape[:2]
    panel_w = 540
    canvas_h = max(frame_h, 800)
    canvas = np.zeros((canvas_h, frame_w + panel_w, 3), dtype=np.uint8)
    canvas[:frame_h, :frame_w] = frame
    if face is not None:
        x, y, w, h = face
        cv2.rectangle(canvas, (x, y), (x + w, y + h), (70, 220, 140), 2)

    px = frame_w + 24
    canvas[:, frame_w:] = (24, 26, 29)
    cv2.putText(canvas, "Torch vs JAX FacePhys", (px, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (245, 245, 245), 2)
    info_lines = [
        f"Loop FPS: {fps:4.1f}  requested {args.fps}",
        f"Detector: BlazeFace / {max(1, args.detect_per_n)} frames",
        f"Torch device: {device}",
        f"HR window: {args.hr_window:4.1f}s  warmup {args.warmup:4.1f}s",
    ]
    for i, line in enumerate(info_lines):
        cv2.putText(canvas, line, (px, 82 + i * 25), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (190, 205, 220), 1)

    ready_seconds = estimate_ready_seconds(args)
    draw_metric(canvas, px, 190, "JAX / open-rppg", jax_result, (80, 220, 140), args.min_sqi, ready_seconds)
    draw_metric(canvas, px, 440, "PyTorch", torch_result, (90, 210, 250), args.min_sqi, ready_seconds)

    cv2.putText(canvas, "Difference", (px, 680), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (230, 234, 238), 1)
    diff_lines = [
        f"display BPM: {diff_text(jax_result['bpm'], torch_result['bpm'])}",
        f"raw BPM: {diff_text(jax_result['raw_bpm'], torch_result['raw_bpm'])}",
        f"SQI: {diff_text(jax_result['raw_sqi'], torch_result['raw_sqi'], '{:0.2f}')}",
        f"latency: {diff_text(jax_result['latency'], torch_result['latency'], '{:0.3f}s')}",
    ]
    for i, line in enumerate(diff_lines):
        cv2.putText(canvas, line, (px, 710 + i * 23), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (175, 184, 194), 1)
    cv2.putText(canvas, "q quit   r reset", (px, canvas_h - 34), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (165, 170, 178), 1)
    return canvas


def main():
    args = parse_args()
    rppg = import_rppg()
    if not args.verbose_rppg:
        logging.getLogger("open-rppg").setLevel(logging.ERROR)

    torch_model, device = load_torch_model(args)
    torch_worker = AsyncInferenceWorker(torch_model, device, args.hr_window)
    torch_worker.start()
    jax_model, jax_context = reset_jax_model(rppg)
    detector = BlazeFaceDetector(args.blaze_model, args.face_confidence)

    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, args.fps)
    if not cap.isOpened():
        torch_worker.stop()
        jax_context.__exit__(None, None, None)
        raise RuntimeError(f"Could not open camera index {args.camera}")

    jax_result = empty_result()
    torch_result = empty_result()
    previous_face = None
    detected_face = None
    last_face_seen = None
    frame_count = 0
    last_frame = time.perf_counter()
    last_hr_update = 0.0
    fps_smooth = 0.0

    cv2.namedWindow("Torch vs JAX FacePhys", cv2.WINDOW_NORMAL)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            now = time.perf_counter()
            dt = max(1e-6, now - last_frame)
            last_frame = now
            fps_smooth = 0.9 * fps_smooth + 0.1 / dt if fps_smooth else 1.0 / dt

            if frame_count % max(1, args.detect_per_n) == 0:
                detected_face = detector.detect(frame)
                if detected_face is not None:
                    last_face_seen = now
            frame_count += 1

            if detected_face is not None:
                previous_face = smooth_face_box(previous_face, detected_face)
            if last_face_seen is not None and now - last_face_seen > FACE_LOST_CLEAR_SECONDS:
                previous_face = None
                detected_face = None
                torch_worker.reset()
                jax_context.__exit__(None, None, None)
                jax_model, jax_context = reset_jax_model(rppg)
                jax_result = empty_result()
                torch_result = empty_result()
                last_face_seen = None

            face_bgr = crop_face(frame, previous_face)
            if face_bgr is None:
                jax_model.update_face(None, hasface=False)
            else:
                face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
                jax_model.update_face(face_rgb, ts=now)
                torch_worker.submit(now, dt, face_bgr)

            if now - last_hr_update >= HR_UPDATE_INTERVAL_SECONDS:
                jax_signal_seconds = float(getattr(jax_model, "now", 0.0) or 0.0)
                jax_bpm = jax_sqi = jax_latency = None
                if jax_signal_seconds >= estimate_ready_seconds(args):
                    jax_bpm, jax_sqi, jax_latency = parse_hr_result(jax_model.hr(start=-args.hr_window))
                update_result(jax_result, jax_bpm, jax_sqi, jax_latency, jax_signal_seconds, args.min_sqi, args.hold, now)

                torch_times, torch_values, torch_latency = torch_worker.snapshot()
                torch_signal_seconds = 0.0 if len(torch_times) < 2 else torch_times[-1] - torch_times[0]
                torch_bpm = torch_sqi = None
                if torch_signal_seconds >= estimate_ready_seconds(args):
                    torch_bpm, torch_sqi = estimate_bpm(torch_times, torch_values)
                update_result(torch_result, torch_bpm, torch_sqi, torch_latency, torch_signal_seconds, args.min_sqi, args.hold, now)
                last_hr_update = now

            source_shape = frame.shape
            display_frame = frame
            if args.width > 0 and args.height > 0:
                display_frame = cv2.resize(display_frame, (args.width, args.height), interpolation=cv2.INTER_AREA)
            display_face = scale_face(previous_face, source_shape, display_frame.shape)
            dashboard = draw_dashboard(display_frame, display_face, jax_result, torch_result, fps_smooth, args, device)
            cv2.imshow("Torch vs JAX FacePhys", dashboard)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("r"):
                torch_worker.reset()
                jax_context.__exit__(None, None, None)
                jax_model, jax_context = reset_jax_model(rppg)
                jax_result = empty_result()
                torch_result = empty_result()
                previous_face = None
                detected_face = None
                last_face_seen = None
    finally:
        cap.release()
        torch_worker.stop()
        jax_context.__exit__(None, None, None)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
