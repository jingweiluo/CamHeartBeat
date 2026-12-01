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
from datetime import datetime

import cv2
import numpy as np
from flask import Flask, Response, abort, jsonify, request, send_from_directory

_HERE = os.path.dirname(os.path.abspath(__file__))
_PARENT = os.path.dirname(_HERE)
if _PARENT not in sys.path:
    sys.path.insert(0, _PARENT)

import base_rppg as br  # noqa: E402
from webapp.camera import create_camera, list_cameras, CAMERA_KINDS, CAMERA_KIND_UVC  # noqa: E402
from webapp.dothinkey import dothinkey_available  # noqa: E402
from webapp.pipeline import RppgProcessor  # noqa: E402
from webapp.recorder import SessionRecorder, list_sessions, DEFAULT_ROOT  # noqa: E402
from webapp.oximeter import OximeterWorker, list_oximeters, hid_available  # noqa: E402
from webapp.ble_hr import BleHrWorker, scan_hr_devices, ble_available  # noqa: E402
from webapp.vitals import VitalsEstimator, CalibrationStore  # noqa: E402


class Engine:
    """统一管理摄像头、在线推理、录制和预览。"""

    def __init__(self):
        self.camera = None
        self.processor = None
        self.recorder = None
        self.dt_recorder = None
        self._dt_import_video = True
        self.oximeter = None
        self.ble = None
        self.infer_enabled = True
        self.display_method = "pos"
        self._preview_jpeg = None
        self._preview_lock = threading.Lock()
        self._engine_thread = None
        self._tick_thread = None
        self._tick_running = False
        self._running = False
        self._last_error = None
        self._cfg = {}
        self._record_oximeter_samples = None
        self._rgb_cache_lock = threading.Lock()
        self._rgb_by_frame_id = OrderedDict()
        self._sync_enabled = False
        self._sync_markers = []
        # 视频血压 / 血氧估计（webapp/vitals.py）；校准跨摄像头重启保留
        self.vitals = None
        self.vitals_calibration = CalibrationStore()
        self.vitals_subject = None
        self.vitals_error = None

    # ---- 摄像头 ----
    def start_camera(self, index, width, height, fps, kind=CAMERA_KIND_UVC):
        self.stop_camera()
        # 摄像头打开（可能阻塞数秒）与 YuNet 模型加载并行，缩短启动时间
        camera = create_camera(kind=kind, index=index, width=width, height=height, fps=fps)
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
        except Exception as exc:  # noqa: BLE001  血压/血氧模型缺失不影响心率与采集
            self.vitals, self.vitals_error = None, f"血压/血氧模型加载失败: {exc}"
        self.camera = camera
        self._cfg = {"kind": kind, "index": index, "width": width, "height": height, "fps": fps}
        self._running = True
        self._engine_thread = threading.Thread(target=self._loop, name="engine", daemon=True)
        self._engine_thread.start()

    def stop_camera(self):
        self._running = False
        if self._engine_thread is not None:
            self._engine_thread.join(timeout=2.0)
            self._engine_thread = None
        if self.recorder is not None:
            self._stop_tick()
            if self.camera is not None:
                self.camera.clear_record_callback()
            extra = self._finalize_dt_recorder()
            try:
                self.recorder.stop_and_finalize(
                    camera_info=self._camera_info(),
                    extra=extra,
                    oximeter_samples=self._oximeter_samples_for_recorder(self.recorder),
                )
                self._finalize_vitals(self.recorder)
            except Exception as exc:  # noqa: BLE001
                self._last_error = f"录制收尾失败: {exc}"
            self.recorder = None
            self._record_oximeter_samples = None
        elif self.dt_recorder is not None:
            try:
                self.dt_recorder.stop(wait_timeout=3)
            except Exception:  # noqa: BLE001
                pass
            self.dt_recorder = None
        if self.camera is not None:
            self.camera.stop()
            self.camera = None
        self.processor = None
        self.vitals = None
        self._clear_frame_rgb_cache()
        with self._preview_lock:
            self._preview_jpeg = None

    def _loop(self):
        last_mono = None
        while self._running and self.camera is not None:
            # 先只读元数据判重，避免没有新帧时反复拷贝整帧大图（窗口采集帧较大时尤其明显）
            _wall, mono_ts, _fid = self.camera.latest_meta()
            if mono_ts is None or mono_ts == last_mono:
                time.sleep(0.003)
                continue
            frame, wall_ts, mono_ts, camera_frame_id = self.camera.read()
            if frame is None:
                time.sleep(0.003)
                continue
            last_mono = mono_ts
            if self.processor is not None:
                mean_rgb = self.processor.update(frame, mono_ts, estimate=self.infer_enabled)
                self._remember_frame_rgb(camera_frame_id, mean_rgb)
            vitals = self.vitals
            if vitals is not None and self.infer_enabled:
                try:
                    vitals.update(frame, mono_ts, ref_spo2=self._oximeter_spo2())
                except Exception as exc:  # noqa: BLE001  估计异常不能拖垮采集循环
                    self.vitals_error = f"血压/血氧估计异常: {exc}"
            self._encode_preview(frame)
            time.sleep(0.001)

    def _encode_preview(self, frame):
        preview = cv2.flip(frame, 1)
        h, w = preview.shape[:2]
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
            snap = self.processor.snapshot()
            res = snap["results"].get(self.display_method, {})
            bpm = res.get("bpm")
            label = "-- BPM" if bpm is None else f"{bpm:.1f} BPM"
            cv2.putText(preview, f"{self.display_method.upper()}  {label}", (14, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (80, 220, 140), 2)
        ox = self.oximeter
        if ox is not None:
            oxi = ox.reading()
            if oxi["spo2"] is not None:
                txt = f"CMS50E  SpO2 {oxi['spo2']}%  PR {oxi['pr']}"
                color = (230, 170, 60)
            else:
                txt = "CMS50E  no finger"
                color = (120, 120, 120)
            cv2.putText(preview, txt, (14, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        bl = self.ble
        if bl is not None:
            ble = bl.reading()
            if ble["hr"] is not None:
                txt = f"OH1  HR {ble['hr']}"
                color = (250, 120, 120)
            else:
                txt = "OH1  --"
                color = (120, 120, 120)
            cv2.putText(preview, txt, (14, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        vt = self.vitals
        if vt is not None:
            v = vt.snapshot()
            if v["sbp"] is not None:
                bp_txt = f"BP {v['sbp']:.0f}/{v['dbp']:.0f}"
            elif v["model_sbp"] is not None:
                bp_txt = f"BP {v['model_sbp']:.0f}/{v['model_dbp']:.0f}*"
            else:
                bp_txt = "BP --/--"
            sp_txt = "--" if v["spo2"] is None else f"{v['spo2']:.1f}%"
            cv2.putText(preview, f"{bp_txt}  SpO2 {sp_txt}", (14, h - 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 150, 255), 2)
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
    def start_record(self, subject, notes, environment, save_frames, save_video=True,
                     car_video="window", video_fps=None):
        if self.recorder is not None:
            raise RuntimeError("已经在录制中")
        mode = str(car_video).lower()
        use_dt = mode in ("dt_test", "dt_test_only", "dttest", "dt")
        no_capture = mode == "dt_test_only"  # 仅触发 dtTest 录制，不抓窗口
        if not no_capture and self.camera is None:
            raise RuntimeError("请先打开摄像头再开始录制")

        if self.oximeter is not None and hasattr(self.oximeter, "clear_ppg_samples"):
            self.oximeter.clear_ppg_samples()
        self._record_oximeter_samples = None
        self._clear_frame_rgb_cache()

        dt_rec = None
        try:
            if use_dt:
                from webapp.dt_recorder import DtTestRecorder
                target_fps = int(video_fps or (self._cfg or {}).get("fps") or 30)
                dt_rec = DtTestRecorder(record_fps=target_fps)
                dt_rec.start()  # 触发失败则抛错，避免漏录车机视频
            # 在 dt_test_only 模式下：
            # - save_video=True 以保存 dtTest 录制的 vid.avi
            # - save_frames=False 因为不抓窗口帧
            self.recorder = SessionRecorder(
                subject=subject, notes=notes, environment=environment,
                save_frames=bool(save_frames) and not no_capture,
                save_video=bool(save_video),  # 窗口采集和 dtTest 模式都保存 vid.avi
            )
            # 设置同步方法
            if no_capture:
                self.recorder.set_sync_method("dtTest")
            elif self.sync_enabled:
                self.recorder.set_sync_method("manual")
            self.recorder.start()
            # 录制开始时自动触发同步标记（如果启用了同步）
            self._trigger_sync_on_start()
        except Exception:
            if dt_rec is not None:
                try:
                    dt_rec.stop(wait_timeout=3)
                except Exception:  # noqa: BLE001
                    pass
            self.recorder = None
            raise
        self.dt_recorder = dt_rec
        self._dt_import_video = bool(save_video)  # 是否把 dtTest 原视频导入为 vid.avi
        self.set_vitals_subject(subject)
        if no_capture:
            # 无摄像头：用 30Hz 定时器采样心率设备并写时间轴
            self._start_tick()
        elif self.camera is not None:
            self.camera.set_record_callback(self._record_frame_direct)
        return self.recorder.status()

    @property
    def sync_enabled(self):
        return self._sync_enabled

    def fire_sync_marker(self):
        """触发同步标记并记录。"""
        marker = {
            "mono_time": time.perf_counter(),
            "wall_time": time.time(),
            "timestamp": datetime.now().isoformat(timespec="seconds"),
        }
        self._sync_markers.append(marker)
        if self.recorder:
            self.recorder.add_sync_marker(marker)
        return marker

    def _trigger_sync_on_start(self):
        """录制开始时自动触发同步标记（如果启用了同步）。"""
        if self._sync_enabled and self.recorder:
            return self.fire_sync_marker()
        return None

    def _start_tick(self):
        self._tick_running = True
        self._tick_thread = threading.Thread(target=self._tick_loop, name="record-tick", daemon=True)
        self._tick_thread.start()

    def _stop_tick(self):
        self._tick_running = False
        if self._tick_thread is not None:
            self._tick_thread.join(timeout=1.0)
            self._tick_thread = None

    def _tick_loop(self):
        interval = 1.0 / 30.0
        while self._tick_running and self.recorder is not None:
            started = time.perf_counter()
            wall = time.time()
            mono = time.perf_counter()
            ox = self.oximeter
            oxi = ox.reading() if ox is not None else None
            bl = self.ble
            ble = bl.reading() if bl is not None else None
            try:
                self.recorder.add(None, wall, mono, None,
                                  oximeter=oxi, ble_hr=ble, camera_frame_id=None)
            except Exception:  # noqa: BLE001
                pass
            elapsed = time.perf_counter() - started
            if elapsed < interval:
                time.sleep(interval - elapsed)

    def _finalize_dt_recorder(self):
        """停止 dtTest 录制，把原视频复制进会话目录并（按设置）转成 vid.avi。
        
        同时提取视频的精确时间锚点信息，用于与生理数据对齐。
        """
        rec = self.dt_recorder
        self.dt_recorder = None
        if rec is None:
            return {}
        try:
            rec.stop()
        except Exception as exc:  # noqa: BLE001
            rec._last_info = {"error": f"停止 dtTest 录制失败: {exc}"}
        info = rec.last_info or {}
        if self.recorder is not None:
            session_start = getattr(self.recorder, "_start_wall", None)
            if session_start and info.get("start_wall"):
                # 视频起点相对本次会话起点的偏移（秒），便于与 timestamps.csv 对齐
                info["offset_from_session_start"] = round(info["start_wall"] - session_start, 3)
            # 新增：捕获 dtTest 视频精确时间锚点
            anchor_info = info.get("anchor_info")
            if anchor_info:
                self.recorder.set_dt_video_anchor(anchor_info)
                # 计算时钟漂移：文件名解析时间 vs ffprobe 首帧 PTS
                filename_start = info.get("start_wall")
                ffprobe_start = anchor_info.get("ffprobe_start_pts")
                if filename_start is not None and ffprobe_start is not None:
                    # start_wall 是 epoch 秒，需要转为相对时间
                    # ffprobe_start_pts 是视频内部的相对时间（秒）
                    # 偏移量 = filename_start - ffprobe_start（近似，实际需要更精确计算）
                    self.recorder.set_clock_drift_info({
                        "filename_start_wall": filename_start,
                        "ffprobe_first_frame_pts": ffprobe_start,
                        "note": "filename_start_wall 是文件名解析的 epoch 时间，"
                                "ffprobe_first_frame_pts 是视频内部首帧 PTS。"
                                "使用 tools/align.py 计算精确偏移。",
                    })
            cfg = self._cfg or {}
            # dt_test_only 模式没有摄像头配置：默认下采样到 640×480（UBFC-rPPG 标准）
            out_w = cfg.get("width") or 640
            out_h = cfg.get("height") or 480
            out_fps = cfg.get("fps") or 30
            try:
                rec.import_to(
                    self.recorder.session_dir,
                    filename="vid.avi",
                    size=(out_w, out_h),
                    fps=out_fps,
                    codec="rawvideo",
                    transcode=bool(getattr(self, "_dt_import_video", True)),
                    keep_original=True,
                )
            except Exception as exc:  # noqa: BLE001
                info["import_error"] = str(exc)
        out = dict(info)
        out.pop("file", None)
        return {"dt_video": out}

    def stop_record(self):
        if self.recorder is None:
            raise RuntimeError("当前没有在录制")
        self._stop_tick()
        if self.camera is not None:
            self.camera.clear_record_callback()
        extra = self._finalize_dt_recorder()
        meta = self.recorder.stop_and_finalize(
            camera_info=self._camera_info(),
            extra=extra,
            oximeter_samples=self._oximeter_samples_for_recorder(self.recorder),
        )
        vitals_info = self._finalize_vitals(self.recorder)
        if vitals_info is not None:
            meta = {**meta, "vitals": vitals_info}
        self.recorder = None
        self._record_oximeter_samples = None
        return meta

    # ---- 血压 / 血氧（视频估计）----
    def _oximeter_spo2(self):
        ox = self.oximeter
        if ox is None:
            return None
        r = ox.reading()
        return r.get("spo2") if r.get("finger") else None

    def set_vitals_subject(self, subject):
        self.vitals_subject = _safe_subject(subject) or None
        if self.vitals is not None:
            self.vitals.set_subject(self.vitals_subject)

    def _finalize_vitals(self, recorder):
        """把录制时段内每窗的血压/血氧估计写入会话目录 vitals_estimates.csv。"""
        vt = self.vitals
        if vt is None or recorder is None:
            return None
        try:
            start_mono, end_mono = recorder.capture_window()
            return vt.write_session_csv(recorder.session_dir, start_mono, end_mono)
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

    # ---- 状态 ----
    def status(self):
        st = {
            "camera_on": self.camera is not None and self.camera.is_running(),
            "infer_enabled": self.infer_enabled,
            "display_method": self.display_method,
            "recording": self.recorder is not None,
            "dt_recording": self.dt_recorder is not None,
            "oximeter_on": self.oximeter is not None and self.oximeter.is_running(),
            "ble_on": self.ble is not None and self.ble.is_running(),
            "last_error": self._last_error,
            # 新增：同步状态
            "sync_enabled": self._sync_enabled,
            "sync_markers_count": len(self._sync_markers),
        }
        if self.camera is not None:
            st["camera"] = self.camera.info()
        if self.processor is not None:
            st["rppg"] = self.processor.snapshot()
        if self.recorder is not None:
            st["record"] = self.recorder.status()
            # 同步相关信息
            st["sync"] = {
                "method": self.recorder._sync_method,
                "markers": self.recorder._sync_markers,
                "dt_video_anchor": self.recorder._dt_video_anchor,
                "clock_drift_info": self.recorder._clock_drift_info,
            }
        if self.oximeter is not None:
            st["oximeter"] = {**self.oximeter.info(), **self.oximeter.reading()}
        if self.ble is not None:
            st["ble"] = {**self.ble.info(), **self.ble.reading()}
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
    return jsonify({
        "cameras": list_cameras(),
        "kinds": list(CAMERA_KINDS),
        "dothinkey": dothinkey_available(),
    })


@app.route("/api/camera/start", methods=["POST"])
def api_camera_start():
    data = request.get_json(force=True, silent=True) or {}
    try:
        engine.start_camera(
            index=int(data.get("index", 0)),
            width=int(data.get("width", 640)),
            height=int(data.get("height", 480)),
            fps=int(data.get("fps", 30)),
            kind=data.get("kind", CAMERA_KIND_UVC),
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
    if "enabled" in data:
        engine.infer_enabled = bool(data["enabled"])
    if "method" in data and data["method"] in br.RPPG_METHODS:
        engine.display_method = data["method"]
    return jsonify({"ok": True, "infer_enabled": engine.infer_enabled,
                    "display_method": engine.display_method})


@app.route("/api/reset", methods=["POST"])
def api_reset():
    if engine.processor is not None:
        engine.processor.reset()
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
            car_video=data.get("car_video", "window"),
            video_fps=data.get("fps"),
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


@app.route("/api/sync/enable", methods=["POST"])
def api_sync_enable():
    """启用/禁用同步标记功能。"""
    data = request.get_json(force=True, silent=True) or {}
    engine._sync_enabled = bool(data.get("enabled", True))
    return jsonify({"ok": True, "sync_enabled": engine._sync_enabled})


@app.route("/api/sync/marker", methods=["POST"])
def api_sync_marker():
    """手动触发同步标记（录制开始前调用）。"""
    if engine.recorder is None:
        return jsonify({"ok": False, "error": "当前没有在录制中"}), 400
    marker = engine.fire_sync_marker()
    return jsonify({"ok": True, "marker": marker})


@app.route("/api/status")
def api_status():
    return jsonify(engine.status())


@app.route("/api/waveform")
def api_waveform():
    method = request.args.get("method", engine.display_method)
    if engine.processor is None:
        return jsonify({"method": method, "waveform": [], "spectrum": []})
    return jsonify(engine.processor.waveform(method=method))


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


_SUBJECT_RE = re.compile(r"[^0-9A-Za-z_\-一-鿿]")


def _safe_subject(value):
    """受试者名只保留字母数字、下划线、连字符和汉字（防 CSV 公式注入 / 路径问题），最长 64。"""
    return _SUBJECT_RE.sub("", str(value or "").strip())[:64]


def _vitals_json():
    """/api/vitals/* 只接受 application/json：跨站页面无法在不经预检的情况下伪造这类请求（防 CSRF）。"""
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
    engine.set_vitals_subject(_safe_subject(data.get("subject")))
    return jsonify({"ok": True, "subject": engine.vitals_subject})


@app.route("/api/vitals/calibrate", methods=["POST"])
def api_vitals_calibrate():
    """个体校准：填入袖带测得的 SBP/DBP，锁定当前（最近 30 s）模型均值作为基线。"""
    data = _vitals_json()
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
    subject = _safe_subject(data.get("subject")) or engine.vitals_subject or ""
    engine.vitals_calibration.clear(subject)
    return jsonify({"ok": True, "subject": subject})


@app.route("/api/vitals/reference", methods=["POST"])
def api_vitals_reference():
    """记录一次参考测量（袖带血压 + 血氧仪读数）与当时的视频估计，追加到 data/vitals_reference_log.csv。"""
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
    engine.set_vitals_subject(subject)
    row = engine.vitals.log_reference(subject, sbp, dbp, ref_spo2=engine._oximeter_spo2())
    return jsonify({"ok": True, "row": row})


@app.route("/api/recordings")
def api_recordings():
    return jsonify({"root": DEFAULT_ROOT, "sessions": list_sessions()})


def configure_dtTest_video_fps(fps=30, crf=None):
    """启动时把 dtTest base.ini 的录制帧率改成 fps（默认 30），返回结果或 None。

    dtTest 通常只在启动时读 base.ini，所以框架应在 dtTest 启动前调用本函数，
    这样第一次录制就是目标帧率。
    """
    try:
        from webapp.dt_recorder import ensure_video_config, find_dtTest_exe
        exe = find_dtTest_exe()
        if exe:
            return ensure_video_config(exe, fps, crf)
    except Exception as exc:  # noqa: BLE001
        print(f"[server] 配置 dtTest 录制帧率失败（可忽略）: {exc}")
    return None


def run(host="127.0.0.1", port=5000, debug=False):
    result = configure_dtTest_video_fps(30)
    if result and result.get("changed"):
        print(f"[server] 已把 dtTest 录制帧率设为 30fps：{result.get('ini')}")
        print("[server] 若 dtTest 已在运行，请重启一次 dtTest 让 30fps 生效。")
    app.run(host=host, port=port, debug=debug, threaded=True, use_reloader=False)
