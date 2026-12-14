"""CamHeartBeat Web 平台服务端（Flask）。

单一摄像头线程抓帧。引擎线程负责在线 rPPG 推理 + 预览编码；
录制帧由摄像头线程直接投递到会话录制器，避免被推理 / 预览耗时拖慢。
浏览器通过 MJPEG 看实时画面，通过 REST 轮询拿 BPM / 波形。
"""
import os
import re
import sys
import threading
import time
from collections import OrderedDict

import cv2
import numpy as np
from flask import Flask, Response, abort, jsonify, request, send_from_directory

_HERE = os.path.dirname(os.path.abspath(__file__))
_PARENT = os.path.dirname(_HERE)
if _PARENT not in sys.path:
    sys.path.insert(0, _PARENT)

import base_rppg as br  # noqa: E402
from webapp.camera import CameraWorker, list_camera_devices, list_cameras  # noqa: E402
from webapp.pipeline import RppgProcessor, VisualFaceDetector  # noqa: E402
from webapp.recorder import SessionRecorder, list_sessions, DEFAULT_ROOT  # noqa: E402
from webapp.oximeter import OximeterWorker, list_oximeters, hid_available  # noqa: E402
from webapp.ble_hr import BleHrWorker, scan_hr_devices, ble_available  # noqa: E402
from webapp.bcg import BCGWorker, list_bcg_ports, serial_available  # noqa: E402
from webapp.vitals import VitalsEstimator, CalibrationStore  # noqa: E402
from webapp.respiration import (  # noqa: E402
    RespirationEstimator,
    VisualRespirationEstimator,
    _load_head_only_predictor,
)
from webapp.rhythmformer import RhythmFormerHeartEstimator  # noqa: E402
from webapp.runtime import configure_opencv_threads  # noqa: E402


class Engine:
    """统一管理摄像头、在线推理、录制和预览。"""

    def __init__(self):
        self.camera = None
        self.processor = None
        self.recorder = None
        self.oximeter = None
        self.ble = None
        self.bcg = None
        self._bcg_lock = threading.Lock()
        self._camera_lock = threading.RLock()
        self.infer_enabled = True
        self.display_method = "pos"
        self._preview_jpeg = None
        self._preview_lock = threading.Lock()
        self._engine_thread = None
        self._measurement_thread = None
        self._measurement_generation = 0
        self._measurement_min_frame_id = 0
        self._measurement_completed_id = 0
        self._measurement_completed_mono = None
        self._running = False
        self._last_error = None
        self._cfg = {}
        self._record_oximeter_samples = None
        self._rgb_cache_lock = threading.Lock()
        self._rgb_by_frame_id = OrderedDict()
        self.vitals = None
        self.vitals_calibration = CalibrationStore()
        self.vitals_subject = None
        self.vitals_error = None
        self.respiration = RespirationEstimator()
        self.respiration_visual = VisualRespirationEstimator(
            clock=self._respiration_result_time,
            shared_head_factory=_load_head_only_predictor,
            shared_active=lambda: (
                isinstance(self.rhythmformer, RhythmFormerHeartEstimator)
                and bool(self.rhythmformer._times)
            ),
        )
        self.rhythmformer = RhythmFormerHeartEstimator(
            on_clip_representations=self._forward_shared_representations,
        )
        self._respiration_control_lock = threading.Lock()
        self._warmup_lock = threading.Lock()
        self._warmup_started = False

    def _forward_shared_representations(self, wave, features, sample_time, frontend_seconds):
        visual = self.respiration_visual
        if visual is not None and hasattr(visual, "consume_shared_representations"):
            visual.consume_shared_representations(wave, features, sample_time, frontend_seconds)

    def warmup_models_async(self):
        """Pre-load PyTorch/RhythmFormer, RR heads, and neurokit2 in background at server start."""
        with self._warmup_lock:
            if self._warmup_started:
                return
            self._warmup_started = True

        def _warmup():
            try:
                if hasattr(self.rhythmformer, "warmup"):
                    self.rhythmformer.warmup()
                if hasattr(self.respiration_visual, "warmup_heads"):
                    self.respiration_visual.warmup_heads()
                import neurokit2  # noqa: F401
            except Exception:  # noqa: BLE001
                pass

        threading.Thread(target=_warmup, name="model-warmup", daemon=True).start()

    # ---- 摄像头 ----
    def start_camera(self, index, width, height, fps):
        with self._camera_lock:
            self._start_camera_locked(index, width, height, fps)

    def _start_camera_locked(self, index, width, height, fps):
        self.stop_camera()
        configure_opencv_threads()
        # 摄像头打开（可能阻塞数秒）与 YuNet 模型加载并行，缩短启动时间
        camera = CameraWorker(index=index, width=width, height=height, fps=fps, buffer_frames=180)
        cam_exc = []

        def _open():
            try:
                camera.start()
            except Exception as exc:  # noqa: BLE001
                cam_exc.append(exc)

        opener = threading.Thread(target=_open, name="camera-open", daemon=True)
        opener.start()
        try:
            processor = RppgProcessor(frame_size=(width, height))
        except Exception:
            opener.join()
            camera.stop()
            raise
        opener.join(timeout=8.0)
        if opener.is_alive():
            camera.stop()
            raise RuntimeError("打开摄像头超时，请确认摄像头未被其他软件占用，或尝试重新扫描/更换摄像头索引")
        if cam_exc:
            camera.stop()
            raise cam_exc[0]
        self.processor = processor
        try:
            vitals = VitalsEstimator(calibration=self.vitals_calibration)
            vitals.set_subject(self.vitals_subject)
            self.vitals, self.vitals_error = vitals, None
        except Exception as exc:  # noqa: BLE001
            self.vitals, self.vitals_error = None, f"血压/血氧模型加载失败: {exc}"
        self.camera = camera
        self._cfg = {"index": index, "width": width, "height": height, "fps": fps}
        with self._respiration_control_lock:
            self._measurement_generation += 1
            self._measurement_min_frame_id = 0
            self._measurement_completed_id = 0
            self._measurement_completed_mono = None
            self._running = True
        detector = VisualFaceDetector()
        self._measurement_thread = threading.Thread(target=self._measurement_loop, args=(camera, detector),
                                                    name="measurement", daemon=True)
        self._measurement_thread.start()
        self._engine_thread = threading.Thread(target=self._loop, name="engine", daemon=True)
        self._engine_thread.start()

    def stop_camera(self):
        with self._camera_lock:
            self._stop_camera_locked()

    def _stop_camera_locked(self):
        with self._respiration_control_lock:
            self._running = False
            self._measurement_generation += 1
        if self._measurement_thread is not None:
            self._measurement_thread.join(timeout=2.0)
            self._measurement_thread = None
        if self._engine_thread is not None:
            self._engine_thread.join(timeout=2.0)
            self._engine_thread = None
        if self.recorder is not None:
            if self.camera is not None:
                self.camera.clear_record_callback()
            try:
                self.recorder.stop_and_finalize(
                    camera_info=self._camera_info(),
                    oximeter_samples=self._oximeter_samples_for_recorder(self.recorder),
                )
                self._finalize_vitals(self.recorder)
            except Exception as exc:  # noqa: BLE001
                self._last_error = f"录制收尾失败: {exc}"
            self.recorder = None
            self._record_oximeter_samples = None
        if self.camera is not None:
            self.camera.stop()
            self.camera = None
        self.processor = None
        self.vitals = None
        with self._respiration_control_lock:
            if self.infer_enabled:
                self.respiration.reset()
                self.respiration_visual.reset()
                self.rhythmformer.reset()
            else:
                self.respiration.update(None, 0, enabled=False)
                self.respiration_visual.update(None, None, 0, enabled=False)
                self.rhythmformer.update(None, None, 0, enabled=False)
        self._clear_frame_rgb_cache()
        with self._preview_lock:
            self._preview_jpeg = None

    def _loop(self):
        camera = self.camera
        processor = self.processor
        last_mono = None
        last_preview = -1e9
        while self._running and camera is not None and self.camera is camera:
            frame, wall_ts, mono_ts, camera_frame_id = camera.read()
            # 只处理新帧：引擎循环快于采集帧率时，避免重复喂入在线推理。
            if frame is None or mono_ts == last_mono:
                time.sleep(0.003)
                continue
            last_mono = mono_ts
            if processor is not None:
                mean_rgb = processor.update(frame, mono_ts, estimate=self.infer_enabled)
                if not self._running or self.camera is not camera or self.processor is not processor:
                    break
                self._remember_frame_rgb(camera_frame_id, mean_rgb)
            if not self._running or self.camera is not camera:
                break
            if self.vitals is not None and self.infer_enabled:
                try:
                    self.vitals.update(frame, mono_ts, ref_spo2=self._oximeter_spo2())
                    self.vitals_error = None
                except Exception as exc:  # noqa: BLE001
                    self.vitals_error = f"血压/血氧估计异常: {exc}"
            if mono_ts - last_preview >= 0.05:
                self._encode_preview(frame)
                last_preview = mono_ts
            time.sleep(0.001)

    def _measurement_loop(self, camera, detector):
        last_id = 0
        detect_tracked = getattr(detector, "detect_tracked", None)
        while self._running and self.camera is camera:
            frames = camera.read_since(last_id)
            if not frames:
                time.sleep(0.003)
                continue
            for frame, _wall_ts, mono_ts, frame_id in frames:
                last_id = frame_id
                with self._respiration_control_lock:
                    if not self._running or self.camera is not camera:
                        return
                    if frame_id <= self._measurement_min_frame_id or not self.infer_enabled:
                        continue
                    generation = self._measurement_generation
                try:
                    if detect_tracked is not None:
                        face = detect_tracked(frame, mono_ts)
                    else:
                        face = detector.detect(frame)
                    error = None
                except Exception as exc:  # noqa: BLE001
                    face, error = None, exc
                resp_rgb = None
                if face is not None:
                    try:
                        rects = br.roi_rects_for_face(frame.shape, face)
                        resp_rgb = br.mean_rgb_from_rects(frame, rects)
                    except (TypeError, ValueError, cv2.error):
                        pass
                with self._respiration_control_lock:
                    if not self._running or self.camera is not camera:
                        return
                    if (generation != self._measurement_generation or frame_id <= self._measurement_min_frame_id
                            or not self.infer_enabled):
                        continue
                    try:
                        self.respiration.update(resp_rgb, mono_ts, enabled=True)
                    except Exception as exc:  # noqa: BLE001
                        self.respiration.fail(exc)
                    try:
                        self.respiration_visual.update(frame, face, mono_ts, enabled=True)
                    except Exception as exc:  # noqa: BLE001
                        self.respiration_visual.fail(exc)
                    if error is not None:
                        self.rhythmformer.fail(error)
                    else:
                        try:
                            self.rhythmformer.update(frame, face, mono_ts, enabled=True)
                        except Exception as exc:  # noqa: BLE001
                            self.rhythmformer.fail(exc)
                    self._measurement_completed_id = frame_id
                    self._measurement_completed_mono = mono_ts

    def _invalidate_measurements_locked(self):
        self._measurement_generation += 1
        camera = self.camera
        self._measurement_min_frame_id = camera.latest_frame_id() if camera is not None and hasattr(camera, "latest_frame_id") else 0
        self._measurement_completed_id = self._measurement_min_frame_id
        self._measurement_completed_mono = None

    def _encode_preview(self, frame):
        preview = cv2.flip(frame, 1)
        _, w = preview.shape[:2]
        if self.processor is not None:
            face, roi_rects = self.processor.overlay_geometry()
            # 叠加时坐标要跟随镜像翻转
            if face is not None:
                x, y, fw, fh = face
                fx = w - x - fw
                cv2.rectangle(preview, (fx, y), (fx + fw, y + fh), (60, 190, 120), 2)
            if roi_rects:
                for x, y, rw, rh in roi_rects:
                    rx = w - x - rw
                    cv2.rectangle(preview, (rx, y), (rx + rw, y + rh), (90, 210, 250), 1)
        # 数值由页面从同一状态快照显示，避免画面烧入的旧读数与页面不一致。
        if self.recorder is not None:
            cv2.circle(preview, (w - 24, 24), 9, (60, 60, 235), -1)
            cv2.putText(preview, "REC", (w - 74, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (60, 60, 235), 2)
        ok, buf = cv2.imencode(".jpg", preview, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            with self._preview_lock:
                self._preview_jpeg = buf.tobytes()

    def preview_jpeg(self):
        with self._preview_lock:
            return self._preview_jpeg

    # ---- 录制 ----
    def start_record(self, subject, notes, environment, save_frames, save_video=True):
        if self.camera is None:
            raise RuntimeError("请先打开摄像头再开始录制")
        if self.recorder is not None:
            raise RuntimeError("已经在录制中")
        self.set_vitals_subject(subject)
        if self.oximeter is not None and hasattr(self.oximeter, "clear_ppg_samples"):
            self.oximeter.clear_ppg_samples()
        self._record_oximeter_samples = None
        self._clear_frame_rgb_cache()
        self.recorder = SessionRecorder(subject=subject, notes=notes,
                                        environment=environment, save_frames=save_frames,
                                        save_video=save_video)
        self.recorder.start()
        self.camera.set_record_callback(self._record_frame_direct)
        return self.recorder.status()

    def stop_record(self):
        if self.recorder is None:
            raise RuntimeError("当前没有在录制")
        if self.camera is not None:
            self.camera.clear_record_callback()
        meta = self.recorder.stop_and_finalize(
            camera_info=self._camera_info(),
            oximeter_samples=self._oximeter_samples_for_recorder(self.recorder),
        )
        vitals_info = self._finalize_vitals(self.recorder)
        if vitals_info is not None:
            meta = {**meta, "vitals": vitals_info}
        self.recorder = None
        self._record_oximeter_samples = None
        return meta

    def _oximeter_spo2(self):
        if self.oximeter is None:
            return None
        reading = self.oximeter.reading()
        return reading.get("spo2") if reading.get("finger") else None

    def set_vitals_subject(self, subject):
        subject = _safe_subject(subject) or None
        if self.recorder is not None and subject != self.vitals_subject:
            raise RuntimeError("录制期间不能更换受试者")
        with self._respiration_control_lock:
            if subject != self.vitals_subject:
                self._invalidate_measurements_locked()
                if self.infer_enabled:
                    self.respiration.reset()
                    self.respiration_visual.reset()
                    self.rhythmformer.reset()
                else:
                    self.respiration.update(None, 0, enabled=False)
                    self.respiration_visual.update(None, None, 0, enabled=False)
                    self.rhythmformer.update(None, None, 0, enabled=False)
            self.vitals_subject = subject
        if self.vitals is not None:
            self.vitals.set_subject(self.vitals_subject)

    def _finalize_vitals(self, recorder):
        if self.vitals is None or recorder is None:
            return None
        try:
            start_mono, end_mono = recorder.capture_window()
            return self.vitals.write_session_csv(recorder.session_dir, start_mono, end_mono)
        except Exception as exc:  # noqa: BLE001
            self.vitals_error = f"写入 vitals_estimates.csv 失败: {exc}"
            return None

    def _record_frame_direct(self, frame, wall_ts, mono_ts, camera_frame_id):
        recorder = self.recorder
        if recorder is None:
            return
        ox = self.oximeter
        oxi = ox.reading() if ox is not None else None
        bl = self.ble
        ble = bl.reading() if bl is not None else None
        mean_rgb = self._nearest_recent_frame_rgb(camera_frame_id)
        recorder.add(
            frame, wall_ts, mono_ts, mean_rgb,
            oximeter=oxi, ble_hr=ble, camera_frame_id=camera_frame_id,
        )

    def _remember_frame_rgb(self, camera_frame_id, mean_rgb):
        if camera_frame_id is None or mean_rgb is None:
            return
        with self._rgb_cache_lock:
            self._rgb_by_frame_id[int(camera_frame_id)] = mean_rgb
            while len(self._rgb_by_frame_id) > 180:
                self._rgb_by_frame_id.popitem(last=False)

    def _nearest_recent_frame_rgb(self, camera_frame_id):
        if camera_frame_id is None:
            return None
        with self._rgb_cache_lock:
            if not self._rgb_by_frame_id:
                return None
            frame_id = int(camera_frame_id)
            exact = self._rgb_by_frame_id.get(frame_id)
            if exact is not None:
                return exact
            last_id, last_rgb = next(reversed(self._rgb_by_frame_id.items()))
            return last_rgb if 0 <= frame_id - last_id <= 5 else None

    def _clear_frame_rgb_cache(self):
        with self._rgb_cache_lock:
            self._rgb_by_frame_id.clear()

    def _oximeter_samples_for_recorder(self, recorder):
        cached = list(self._record_oximeter_samples or [])
        ox = self.oximeter
        if ox is None or not hasattr(ox, "ppg_samples_between"):
            return cached or None
        start_mono, end_mono = recorder.capture_window()
        current = ox.ppg_samples_between(start_mono, end_mono)
        samples = cached + current
        if not samples:
            return None
        samples.sort(key=lambda s: s["mono_time"])
        deduped = []
        seen = set()
        for sample in samples:
            key = sample["mono_time"]
            if key in seen:
                continue
            seen.add(key)
            deduped.append(sample)
        return deduped

    def _camera_info(self):
        info = self.camera.info() if self.camera is not None else {}
        info.update({"requested": self._cfg})
        return info

    # ---- 血氧仪（参考真值）----
    def start_oximeter(self):
        if self.oximeter is not None and self.oximeter.is_running():
            return self.oximeter.info()
        ox = OximeterWorker()
        ox.start()
        self.oximeter = ox
        return ox.info()

    def stop_oximeter(self):
        if self.oximeter is not None:
            if self.recorder is not None and hasattr(self.oximeter, "ppg_samples_between"):
                start_mono, end_mono = self.recorder.capture_window()
                self._record_oximeter_samples = self.oximeter.ppg_samples_between(start_mono, end_mono)
            self.oximeter.stop()
            self.oximeter = None

    # ---- Polar OH1 蓝牙心率带（参考真值）----
    def start_ble(self, address=None):
        if self.ble is not None and self.ble.is_running():
            return self.ble.info()
        bl = BleHrWorker(address=address) if address else BleHrWorker()
        bl.start()
        self.ble = bl
        return bl.info()

    def stop_ble(self):
        if self.ble is not None:
            self.ble.stop()
            self.ble = None

    # ---- BCG UART ----
    def start_bcg(self, port):
        if not port:
            raise ValueError("请选择 BCG 串口")
        with self._bcg_lock:
            if self.bcg is not None:
                if self.bcg.is_running():
                    if self.bcg.port != port:
                        raise RuntimeError("请先断开当前 BCG 串口")
                    return self.bcg.info()
                self.bcg.stop()
                self.bcg = None
            worker = BCGWorker(port)
            worker.start()
            self.bcg = worker
            return worker.info()

    def stop_bcg(self):
        with self._bcg_lock:
            if self.bcg is not None:
                self.bcg.stop()
                self.bcg = None

    # ---- 状态 ----
    def _measurement_sample_times(self, now):
        camera = self.camera
        if (camera is not None and hasattr(camera, "latest_frame_info") and
                self._measurement_completed_mono is not None):
            latest_id, latest_mono = camera.latest_frame_info()
            if latest_id > self._measurement_completed_id and latest_mono is not None:
                capture_age = now - latest_mono
                # Time spent waiting in the measurement queue is not a face outage.
                respiration_now = self._measurement_completed_mono + max(0.0, capture_age)
                heart_now = self._measurement_completed_mono if 0 <= capture_age <= 0.5 else now
                return respiration_now, heart_now
        return now, now

    def _respiration_result_time(self):
        with self._respiration_control_lock:
            respiration_now, _ = self._measurement_sample_times(time.perf_counter())
            return respiration_now

    def status(self):
        bcg = self.bcg
        with self._respiration_control_lock:
            infer_enabled = self.infer_enabled
            now = time.perf_counter()
            respiration_now, heart_now = self._measurement_sample_times(now)
            respiration = self.respiration.snapshot(now=respiration_now)
            respiration_visual, respiration_rppg = self.respiration_visual.snapshot_both(now=respiration_now)
            rhythmformer = self.rhythmformer.snapshot(now=heart_now)
            for result, measurement_now in ((respiration, respiration_now), (respiration_visual, respiration_now),
                                            (respiration_rppg, respiration_now), (rhythmformer, heart_now)):
                lag = max(0.0, now - measurement_now)
                if lag:
                    for key in ("age_seconds", "hrv_age_seconds"):
                        if result.get(key) is not None:
                            result[key] = round(result[key] + lag, 1)
        st = {
            "camera_on": self.camera is not None and self.camera.is_running(),
            "infer_enabled": infer_enabled,
            "display_method": self.display_method,
            "recording": self.recorder is not None,
            "oximeter_on": self.oximeter is not None and self.oximeter.is_running(),
            "ble_on": self.ble is not None and self.ble.is_running(),
            "bcg_on": bcg is not None and bcg.is_running(),
            "last_error": self._last_error,
            "respiration": respiration,
            "respiration_visual": respiration_visual,
            "respiration_rppg": respiration_rppg,
            "rhythmformer": rhythmformer,
        }
        if self.camera is not None:
            st["camera"] = self.camera.info()
        if self.processor is not None:
            st["rppg"] = self.processor.snapshot()
        if self.recorder is not None:
            st["record"] = self.recorder.status()
        if self.oximeter is not None:
            st["oximeter"] = {**self.oximeter.info(), **self.oximeter.reading()}
        if self.ble is not None:
            st["ble"] = {**self.ble.info(), **self.ble.reading()}
        if bcg is not None:
            st["bcg"] = {**bcg.info(), **bcg.reading()}
        if self.vitals is not None:
            st["vitals"] = self.vitals.snapshot()
        else:
            st["vitals"] = {"subject": self.vitals_subject,
                            "calibration": self.vitals_calibration.get(self.vitals_subject) if self.vitals_subject else None}
        st["vitals"]["error"] = self.vitals_error
        return st


engine = Engine()
app = Flask(__name__, static_folder=os.path.join(_HERE, "static"),
            template_folder=os.path.join(_HERE, "templates"))


@app.route("/")
def index():
    return send_from_directory(app.template_folder, "index.html")


@app.route("/video_feed")
def video_feed():
    def gen():
        boundary = b"--frame\r\n"
        blank = np.zeros((360, 640, 3), dtype=np.uint8)
        cv2.putText(blank, "camera off", (200, 190), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (120, 120, 120), 2)
        _, blank_buf = cv2.imencode(".jpg", blank)
        blank_bytes = blank_buf.tobytes()
        while True:
            jpg = engine.preview_jpeg() or blank_bytes
            yield boundary + b"Content-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
            time.sleep(1 / 25.0)
    return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/cameras")
def api_cameras():
    devices = list_camera_devices()
    return jsonify({"cameras": [d["index"] for d in devices], "devices": devices})


@app.route("/api/camera/start", methods=["POST"])
def api_camera_start():
    data = request.get_json(force=True, silent=True) or {}
    try:
        engine.start_camera(
            index=int(data.get("index", 0)),
            width=int(data.get("width", 640)),
            height=int(data.get("height", 480)),
            fps=int(data.get("fps", 30)),
        )
    except Exception as exc:  # noqa: BLE001
        return jsonify({"ok": False, "error": str(exc)}), 400
    return jsonify({"ok": True, "status": engine.status()})


@app.route("/api/camera/stop", methods=["POST"])
def api_camera_stop():
    engine.stop_camera()
    return jsonify({"ok": True})


@app.route("/api/infer", methods=["POST"])
def api_infer():
    data = request.get_json(force=True, silent=True) or {}
    with engine._respiration_control_lock:
        if "enabled" in data:
            was_enabled = engine.infer_enabled
            engine.infer_enabled = bool(data["enabled"])
            if engine.infer_enabled != was_enabled:
                engine._invalidate_measurements_locked()
            if engine.infer_enabled and not was_enabled:
                engine.respiration.reset()
                engine.respiration_visual.reset()
                engine.rhythmformer.reset()
            elif not engine.infer_enabled and was_enabled:
                engine.respiration.update(None, 0, enabled=False)
                engine.respiration_visual.update(None, None, 0, enabled=False)
                engine.rhythmformer.update(None, None, 0, enabled=False)
    if "method" in data and data["method"] in br.RPPG_METHODS:
        engine.display_method = data["method"]
    return jsonify({"ok": True, "infer_enabled": engine.infer_enabled,
                    "display_method": engine.display_method})


@app.route("/api/reset", methods=["POST"])
def api_reset():
    if engine.processor is not None:
        engine.processor.reset()
    with engine._respiration_control_lock:
        engine._invalidate_measurements_locked()
        if engine.infer_enabled:
            engine.respiration.reset()
            engine.respiration_visual.reset()
            engine.rhythmformer.reset()
        else:
            engine.respiration.update(None, 0, enabled=False)
            engine.respiration_visual.update(None, None, 0, enabled=False)
            engine.rhythmformer.update(None, None, 0, enabled=False)
    return jsonify({"ok": True})


@app.route("/api/record/start", methods=["POST"])
def api_record_start():
    data = request.get_json(force=True, silent=True) or {}
    try:
        st = engine.start_record(
            subject=data.get("subject", "subject"),
            notes=data.get("notes", ""),
            environment=data.get("environment", ""),
            save_frames=bool(data.get("save_frames", True)),
            save_video=bool(data.get("save_video", True)),
        )
    except Exception as exc:  # noqa: BLE001
        return jsonify({"ok": False, "error": str(exc)}), 400
    return jsonify({"ok": True, "record": st})


@app.route("/api/record/stop", methods=["POST"])
def api_record_stop():
    try:
        meta = engine.stop_record()
    except Exception as exc:  # noqa: BLE001
        return jsonify({"ok": False, "error": str(exc)}), 400
    return jsonify({"ok": True, "metadata": meta})


@app.route("/api/status")
def api_status():
    return jsonify(engine.status())


@app.route("/api/waveform")
def api_waveform():
    method = request.args.get("method", engine.display_method)
    if engine.processor is None:
        return jsonify({"method": method, "waveform": [], "spectrum": []})
    return jsonify(engine.processor.waveform(method=method))


_SUBJECT_RE = re.compile(r"[^0-9A-Za-z_\-一-鿿]")


def _safe_subject(value):
    return _SUBJECT_RE.sub("", str(value or "").strip())[:64]


def _vitals_json():
    if not request.is_json:
        abort(415)
    return request.get_json(silent=True) or {}


def _bp_pair(data, required=True):
    try:
        sbp, dbp = float(data.get("sbp")), float(data.get("dbp"))
    except (TypeError, ValueError):
        if required:
            raise ValueError("请填写收缩压和舒张压（数字）")
        return None, None
    if not (60 <= sbp <= 260 and 30 <= dbp <= 160 and sbp > dbp):
        raise ValueError("血压数值不合理：收缩压 60-260、舒张压 30-160，且收缩压需大于舒张压")
    return sbp, dbp


@app.route("/api/vitals/subject", methods=["POST"])
def api_vitals_subject():
    data = _vitals_json()
    try:
        engine.set_vitals_subject(_safe_subject(data.get("subject")))
    except RuntimeError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    return jsonify({"ok": True, "subject": engine.vitals_subject})


@app.route("/api/vitals/calibrate", methods=["POST"])
def api_vitals_calibrate():
    data = _vitals_json()
    if engine.recorder is not None:
        return jsonify({"ok": False, "error": "请停止录制后再修改血压校准"}), 400
    subject = _safe_subject(data.get("subject"))
    if not subject:
        return jsonify({"ok": False, "error": "请先填写受试者"}), 400
    try:
        sbp, dbp = _bp_pair(data)
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    engine.set_vitals_subject(subject)
    if engine.vitals is None:
        return jsonify({"ok": False, "error": engine.vitals_error or "请先开启摄像头"}), 400
    entry = engine.vitals.calibrate(subject, sbp, dbp)
    return jsonify({"ok": True, "calibration": entry})


@app.route("/api/vitals/calibration/clear", methods=["POST"])
def api_vitals_calibration_clear():
    data = _vitals_json()
    if engine.recorder is not None:
        return jsonify({"ok": False, "error": "请停止录制后再修改血压校准"}), 400
    subject = _safe_subject(data.get("subject")) or engine.vitals_subject or ""
    engine.vitals_calibration.clear(subject)
    return jsonify({"ok": True, "subject": subject})


@app.route("/api/vitals/reference", methods=["POST"])
def api_vitals_reference():
    data = _vitals_json()
    subject = _safe_subject(data.get("subject"))
    if not subject:
        return jsonify({"ok": False, "error": "请先填写受试者"}), 400
    try:
        sbp, dbp = _bp_pair(data, required=False)
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    if engine.vitals is None:
        return jsonify({"ok": False, "error": engine.vitals_error or "请先开启摄像头"}), 400
    try:
        engine.set_vitals_subject(subject)
    except RuntimeError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    row = engine.vitals.log_reference(subject, sbp, dbp, ref_spo2=engine._oximeter_spo2())
    return jsonify({"ok": True, "row": row})


@app.route("/api/bcg/ports")
def api_bcg_ports():
    return jsonify({"serial_available": serial_available(), "ports": list_bcg_ports()})


@app.route("/api/bcg/start", methods=["POST"])
def api_bcg_start():
    if not request.is_json:
        return jsonify({"ok": False, "error": "请求必须为 JSON"}), 415
    data = request.get_json(silent=True) or {}
    try:
        info = engine.start_bcg(data.get("port"))
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    return jsonify({"ok": True, "bcg": info})


@app.route("/api/bcg/stop", methods=["POST"])
def api_bcg_stop():
    if not request.is_json:
        return jsonify({"ok": False, "error": "请求必须为 JSON"}), 415
    engine.stop_bcg()
    return jsonify({"ok": True})


@app.route("/api/oximeters")
def api_oximeters():
    return jsonify({"hid_available": hid_available(), "oximeters": list_oximeters()})


@app.route("/api/oximeter/start", methods=["POST"])
def api_oximeter_start():
    try:
        info = engine.start_oximeter()
    except Exception as exc:  # noqa: BLE001
        return jsonify({"ok": False, "error": str(exc)}), 400
    return jsonify({"ok": True, "oximeter": info})


@app.route("/api/oximeter/stop", methods=["POST"])
def api_oximeter_stop():
    engine.stop_oximeter()
    return jsonify({"ok": True})


@app.route("/api/oximeter/waveform")
def api_oximeter_waveform():
    ox = engine.oximeter
    if ox is None:
        return jsonify({"pleth": [], "finger": False})
    return jsonify({"pleth": ox.pleth_waveform(), "finger": ox.reading().get("finger", False)})


@app.route("/api/ble/scan")
def api_ble_scan():
    return jsonify({"ble_available": ble_available(), "devices": scan_hr_devices()})


@app.route("/api/ble/start", methods=["POST"])
def api_ble_start():
    data = request.get_json(force=True, silent=True) or {}
    try:
        info = engine.start_ble(address=data.get("address"))
    except Exception as exc:  # noqa: BLE001
        return jsonify({"ok": False, "error": str(exc)}), 400
    return jsonify({"ok": True, "ble": info})


@app.route("/api/ble/stop", methods=["POST"])
def api_ble_stop():
    engine.stop_ble()
    return jsonify({"ok": True})


@app.route("/api/recordings")
def api_recordings():
    return jsonify({"root": DEFAULT_ROOT, "sessions": list_sessions()})


def run(host="127.0.0.1", port=5000, debug=False):
    configure_opencv_threads()
    engine.warmup_models_async()
    try:
        app.run(host=host, port=port, debug=debug, threaded=True, use_reloader=False)
    finally:
        engine.stop_bcg()
