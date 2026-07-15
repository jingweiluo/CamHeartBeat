"""会话录制：保存为 rPPG-Toolbox 兼容格式（UBFC-rPPG 风格）。

每个会话目录结构：
  data/recordings/<session_id>/
    frames/000001.png ...   无损 PNG 帧（rPPG 首选，避免压缩伤及弱信号）
    vid.avi                 可选，MJPG 容器（save_frames=False 时用；与 UBFC 命名一致）
    timestamps.csv          idx, wall_time, mono_time, rel_time
    ground_truth.txt        UBFC 三行：BVP / HR / 时间戳（科学计数法，空格分隔）
    bvp_estimate.csv        在线 POS BVP + 逐帧 HR（质控 / 占位真值来源）
    metadata.json           全部采集参数 + 受试者 + 环境 + 真值来源说明
    README.txt              本会话格式说明 + rPPG-Toolbox 载入提示

注意：真正的接触式 PPG 真值（Zephyr / Masimo）到位前，ground_truth.txt 内为
rPPG 自身估计的占位值，metadata.json 的 ground_truth_source 字段会标明。
"""
import csv
import json
import os
import queue
import shutil
import sys
import tempfile
import threading
import time
from datetime import datetime

import cv2
import numpy as np

_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PARENT not in sys.path:
    sys.path.insert(0, _PARENT)

import base_rppg as br  # noqa: E402

DEFAULT_ROOT = os.path.join(_PARENT, "data", "recordings")


class SessionRecorder:
    """后台线程写盘，尽量不阻塞采集循环。"""

    def __init__(self, root=None, subject="subject", notes="", environment="",
                 save_frames=True, fourcc="MJPG"):
        self.root = root or DEFAULT_ROOT
        self.subject = subject or "subject"
        self.notes = notes or ""
        self.environment = environment or ""
        self.save_frames = bool(save_frames)
        self.fourcc = fourcc

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_subject = "".join(c for c in self.subject if c.isalnum() or c in ("-", "_")) or "subject"
        self.session_id = f"{ts}_{safe_subject}"
        self.session_dir = os.path.join(self.root, self.session_id)
        self.frames_dir = os.path.join(self.session_dir, "frames")

        self._queue = queue.Queue(maxsize=512)
        self._thread = None
        self._running = False
        self._writer = None            # cv2.VideoWriter（save_frames=False 时）
        self._avi_tmp = None           # VideoWriter 的 ASCII 临时路径（避免中文路径）
        self._ts_file = None
        self._ts_writer = None
        self._frame_size = None
        self._write_error = None       # imencode/imwrite 失败时记录

        self._idx = 0
        self._dropped = 0
        self._start_wall = None
        self._start_mono = None
        # 累积每帧 (rel_time, mean_rgb)，finalize 时算 BVP 占位真值
        self._rel_times = []
        self._rgb_series = []
        # 每帧对齐的血氧仪读数（dict 或 None），有则作为接触式真值来源
        self._oxi_series = []
        # 每帧对齐的 Polar OH1 心率读数（dict 或 None）
        self._ble_series = []

    def start(self):
        os.makedirs(self.session_dir, exist_ok=True)
        if self.save_frames:
            os.makedirs(self.frames_dir, exist_ok=True)
        self._ts_file = open(os.path.join(self.session_dir, "timestamps.csv"), "w", newline="")
        self._ts_writer = csv.writer(self._ts_file)
        self._ts_writer.writerow(["idx", "wall_time", "mono_time", "rel_time"])
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="recorder", daemon=True)
        self._thread.start()

    def add(self, frame_bgr, wall_ts, mono_ts, mean_rgb=None, oximeter=None, ble_hr=None):
        """采集线程调用；队列满则丢帧并计数（保证不阻塞采集）。

        oximeter / ble_hr：该帧时刻的血氧仪 / OH1 心率读数快照（dict）或 None，与帧对齐。
        """
        if not self._running:
            return
        if self._start_mono is None:
            self._start_mono = mono_ts
            self._start_wall = wall_ts
        try:
            self._queue.put_nowait((frame_bgr, wall_ts, mono_ts, mean_rgb, oximeter, ble_hr))
        except queue.Full:
            self._dropped += 1

    def _loop(self):
        while self._running or not self._queue.empty():
            try:
                frame, wall_ts, mono_ts, mean_rgb, oximeter, ble_hr = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue
            self._write_one(frame, wall_ts, mono_ts, mean_rgb, oximeter, ble_hr)

    def _write_one(self, frame, wall_ts, mono_ts, mean_rgb, oximeter=None, ble_hr=None):
        if self._frame_size is None:
            h, w = frame.shape[:2]
            self._frame_size = (w, h)
            if not self.save_frames:
                # VideoWriter 在 Windows 上不支持非 ASCII 路径，先写 ASCII 临时文件，finalize 时移回
                self._avi_tmp = os.path.join(tempfile.gettempdir(), f"camhb_{self.session_id}.avi")
                fourcc = cv2.VideoWriter_fourcc(*self.fourcc)
                self._writer = cv2.VideoWriter(self._avi_tmp, fourcc, 30.0, (w, h))

        rel = 0.0 if self._start_mono is None else (mono_ts - self._start_mono)
        if self.save_frames:
            fname = os.path.join(self.frames_dir, f"{self._idx:06d}.png")
            # 用 imencode + tofile 而非 cv2.imwrite：后者在 Windows 上无法处理非 ASCII 路径（静默失败）
            ok, buf = cv2.imencode(".png", frame)
            if ok:
                try:
                    buf.tofile(fname)
                except OSError as exc:
                    self._write_error = f"写帧失败: {exc}"
            else:
                self._write_error = "cv2.imencode 失败"
        elif self._writer is not None:
            self._writer.write(frame)

        self._ts_writer.writerow([self._idx, f"{wall_ts:.6f}", f"{mono_ts:.6f}", f"{rel:.6f}"])
        self._rel_times.append(rel)
        self._rgb_series.append(mean_rgb if mean_rgb is not None else (np.nan, np.nan, np.nan))
        self._oxi_series.append(oximeter)
        self._ble_series.append(ble_hr)
        self._idx += 1

    def stop_and_finalize(self, camera_info=None, extra=None):
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=10.0)
            self._thread = None
        if self._writer is not None:
            self._writer.release()
            self._writer = None
        # 把 ASCII 临时 AVI 移回会话目录
        if self._avi_tmp is not None and os.path.exists(self._avi_tmp):
            try:
                shutil.move(self._avi_tmp, os.path.join(self.session_dir, "vid.avi"))
            except OSError as exc:
                self._write_error = f"移动视频失败: {exc}"
            self._avi_tmp = None
        if self._ts_file is not None:
            self._ts_file.close()
            self._ts_file = None

        gt_source = self._write_ground_truth()
        oxi_summary = self._write_oximeter()
        ble_summary = self._write_ble()
        meta = self._write_metadata(camera_info, extra, gt_source, oxi_summary, ble_summary)
        self._write_readme(gt_source)
        return meta

    # ---- 真值 / 元数据 ----
    @staticmethod
    def _fill_nan(arr):
        """按索引线性插值填补 NaN；无有效点返回 None。"""
        arr = np.asarray(arr, dtype=np.float64)
        idx = np.arange(len(arr))
        good = np.isfinite(arr)
        if not good.any():
            return None
        return np.interp(idx, idx[good], arr[good])

    def _oximeter_arrays(self):
        """把每帧血氧读数拆成 (spo2, pr, pleth) 三个逐帧数组，缺失填 NaN。"""
        n = len(self._oxi_series)
        spo2 = np.full(n, np.nan)
        pr = np.full(n, np.nan)
        pleth = np.full(n, np.nan)
        for i, o in enumerate(self._oxi_series):
            if not o:
                continue
            fresh = o.get("finger") and not o.get("stale")
            if o.get("spo2") is not None:
                spo2[i] = o["spo2"]
            if o.get("pr") is not None:
                pr[i] = o["pr"]
            if fresh and o.get("pleth") is not None:
                pleth[i] = o["pleth"]
        return spo2, pr, pleth

    def _ble_hr_array(self):
        """把每帧 OH1 心率拆成逐帧数组，缺失/过期填 NaN。"""
        n = len(self._ble_series)
        hr = np.full(n, np.nan)
        for i, b in enumerate(self._ble_series):
            if b and b.get("hr") is not None and not b.get("stale"):
                hr[i] = b["hr"]
        return hr

    def _rppg_bvp_hr(self):
        """从整段 ROI-RGB 序列算 POS BVP 与整段 HR；数据不足返回 (None, None)。"""
        rgbs = np.asarray(self._rgb_series, dtype=np.float64)
        rels = np.asarray(self._rel_times, dtype=np.float64)
        n = len(rels)
        if n < br.MIN_ESTIMATE_SAMPLES or not np.isfinite(rgbs).all(axis=1).any():
            return None, None
        valid = np.isfinite(rgbs).all(axis=1)
        if valid.sum() < br.MIN_ESTIMATE_SAMPLES:
            return None, None
        vt = rels[valid]
        vrgb = rgbs[valid]
        samples, fs = br.uniform_resample(vt, vrgb, target_fs=br.TARGET_FS)
        bvp_uniform = br.pos_signal(samples, fs)
        bvp_filt = br.bandpass_fft(bvp_uniform, fs)
        # 把均匀网格 BVP 插回到每帧时间轴（UBFC 逐帧对齐）
        grid = np.linspace(vt[0], vt[-1], len(bvp_filt))
        bvp_per_frame = np.interp(rels, grid, bvp_filt, left=0.0, right=0.0)
        _, _, _, bpm, _ = br.estimate_hr_from_samples(samples, fs, "pos")
        return bvp_per_frame, bpm

    def _write_ground_truth(self):
        """写 UBFC 风格 ground_truth.txt（三行 BVP/HR/时间戳）+ bvp_estimate.csv。

        真值优先级——HR：CMS50E 脉率 > OH1 心率 > rPPG 估计；
        BVP：CMS50E 脉搏波 > rPPG 估计。全无接触式设备时退回 rPPG 占位。
        """
        n = len(self._rel_times)
        if n == 0:
            return "none"
        rels = np.asarray(self._rel_times, dtype=np.float64)

        bvp_rppg, hr_rppg = self._rppg_bvp_hr()
        # rPPG 估计始终写入 bvp_estimate.csv 作为质控参考
        if bvp_rppg is not None:
            hr_col = hr_rppg if hr_rppg is not None else 0.0
            with open(os.path.join(self.session_dir, "bvp_estimate.csv"), "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["idx", "rel_time", "bvp_estimate", "hr_estimate"])
                for i in range(n):
                    w.writerow([i, f"{rels[i]:.6f}", f"{bvp_rppg[i]:.6f}", f"{hr_col:.4f}"])

        spo2, pr, pleth = self._oximeter_arrays()
        ohr = self._ble_hr_array()
        min_valid = max(5, int(0.3 * n))
        pr_ok = np.isfinite(pr).sum() >= min_valid
        pleth_ok = np.isfinite(pleth).sum() >= min_valid
        ohr_ok = np.isfinite(ohr).sum() >= min_valid

        # HR 真值来源（按优先级）
        if pr_ok:
            hr_line, hr_src = self._fill_nan(pr), "cms50e_pr"
        elif ohr_ok:
            hr_line, hr_src = self._fill_nan(ohr), "polar_oh1_hr"
        elif hr_rppg is not None:
            hr_line, hr_src = np.full(n, hr_rppg, dtype=np.float64), "rppg_hr"
        else:
            hr_line, hr_src = None, None

        # BVP 真值来源（按优先级）
        if pleth_ok:
            bvp_line, bvp_src = self._fill_nan(pleth), "cms50e_ppg"
        elif bvp_rppg is not None:
            bvp_line, bvp_src = bvp_rppg, "rppg_bvp"
        else:
            bvp_line, bvp_src = None, None

        if hr_line is None and bvp_line is None:
            return "none"
        if hr_line is None:
            hr_line, hr_src = np.zeros(n), "none"
        if bvp_line is None:
            bvp_line, bvp_src = np.zeros(n), "none"

        # 组合来源标签（两者都来自 CMS50E → 接触式真值；纯 rPPG → 占位）
        if hr_src == "cms50e_pr" and bvp_src == "cms50e_ppg":
            source = "cms50e_contact_ppg"
        elif hr_src == "rppg_hr" and bvp_src == "rppg_bvp":
            source = "rppg_estimate_placeholder"
        else:
            source = f"{hr_src}+{bvp_src}"

        gt_path = os.path.join(self.session_dir, "ground_truth.txt")
        with open(gt_path, "w") as f:
            f.write(" ".join(f"{v:.7e}" for v in bvp_line) + "\n")
            f.write(" ".join(f"{v:.7e}" for v in hr_line) + "\n")
            f.write(" ".join(f"{v:.7e}" for v in rels) + "\n")
        return source

    def _write_oximeter(self):
        """写逐帧 oximeter.csv，并返回整段血氧统计摘要（无数据返回 None）。"""
        n = len(self._oxi_series)
        spo2, pr, pleth = self._oximeter_arrays()
        if not np.isfinite(spo2).any() and not np.isfinite(pr).any():
            return None
        rels = self._rel_times
        with open(os.path.join(self.session_dir, "oximeter.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["idx", "rel_time", "spo2", "pr", "pleth", "finger"])
            for i in range(n):
                o = self._oxi_series[i]
                fin = 1 if (o and o.get("finger")) else 0
                w.writerow([
                    i, f"{rels[i]:.6f}",
                    "" if not np.isfinite(spo2[i]) else int(spo2[i]),
                    "" if not np.isfinite(pr[i]) else int(pr[i]),
                    "" if not np.isfinite(pleth[i]) else int(pleth[i]),
                    fin,
                ])
        has_pr = bool(np.isfinite(pr).any())
        has_spo2 = bool(np.isfinite(spo2).any())
        return {
            "device": "Contec CMS50E",
            "valid_frames": int(np.isfinite(spo2).sum()),
            "coverage": round(float(np.isfinite(spo2).mean()), 3) if n else 0.0,
            "spo2_mean": round(float(np.nanmean(spo2)), 1) if has_spo2 else None,
            "spo2_min": int(np.nanmin(spo2)) if has_spo2 else None,
            "pr_mean": round(float(np.nanmean(pr)), 1) if has_pr else None,
            "pr_min": int(np.nanmin(pr)) if has_pr else None,
            "pr_max": int(np.nanmax(pr)) if has_pr else None,
        }

    def _write_ble(self):
        """写逐帧 polar_oh1.csv，并返回 OH1 心率统计摘要（无数据返回 None）。"""
        n = len(self._ble_series)
        hr = self._ble_hr_array()
        if not np.isfinite(hr).any():
            return None
        rels = self._rel_times
        with open(os.path.join(self.session_dir, "polar_oh1.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["idx", "rel_time", "hr", "rr_ms"])
            for i in range(n):
                b = self._ble_series[i]
                rr = ""
                if b and b.get("rr"):
                    rr = ";".join(str(x) for x in b["rr"])
                w.writerow([i, f"{rels[i]:.6f}",
                            "" if not np.isfinite(hr[i]) else int(hr[i]), rr])
        return {
            "device": "Polar OH1",
            "valid_frames": int(np.isfinite(hr).sum()),
            "coverage": round(float(np.isfinite(hr).mean()), 3) if n else 0.0,
            "hr_mean": round(float(np.nanmean(hr)), 1),
            "hr_min": int(np.nanmin(hr)),
            "hr_max": int(np.nanmax(hr)),
        }

    def _write_metadata(self, camera_info, extra, gt_source, oxi_summary=None, ble_summary=None):
        duration = self._rel_times[-1] if self._rel_times else 0.0
        eff_fps = (self._idx / duration) if duration > 0 else 0.0
        if "cms50e" in gt_source or "polar_oh1" in gt_source:
            gt_note = (
                f"ground_truth.txt 使用接触式设备读数（来源 {gt_source}）作为真值，"
                "与摄像头帧同步对齐，可直接用于 rPPG 精度评估。"
            )
        else:
            gt_note = (
                "当前 ground_truth.txt 为 rPPG(POS) 自身估计的占位真值，"
                "接触式设备(CMS50E/Polar OH1/Zephyr/Masimo)到位后应替换为真实同步真值。"
            )
        meta = {
            "session_id": self.session_id,
            "subject": self.subject,
            "notes": self.notes,
            "environment": self.environment,
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "start_wall_time": self._start_wall,
            "frame_count": self._idx,
            "dropped_frames": self._dropped,
            "duration_seconds": round(duration, 3),
            "effective_fps": round(eff_fps, 3),
            "frame_size": self._frame_size,
            "storage": "png_frames" if self.save_frames else "video_avi",
            "color_order": "BGR (cv2.imwrite); 读回后需 cv2.cvtColor BGR2RGB",
            "ground_truth_source": gt_source,
            "oximeter": oxi_summary,
            "polar_oh1": ble_summary,
            "write_error": self._write_error,
            "ground_truth_note": gt_note,
            "format": "UBFC-rPPG-like",
            "camera": camera_info or {},
        }
        if extra:
            meta.update(extra)
        with open(os.path.join(self.session_dir, "metadata.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        return meta

    def _write_readme(self, gt_source):
        text = f"""会话 {self.session_id}
================================================
本目录采用 UBFC-rPPG 风格，便于导入 rPPG-Toolbox。

文件：
- frames/000001.png ...   无损 PNG 帧（BGR 存储，读回后 cv2.cvtColor(..., BGR2RGB)）
- vid.avi                 若采用视频存储则在此（MJPG）
- timestamps.csv          每帧 idx / 墙钟时间 / 单调时间 / 相对时间（秒）
- ground_truth.txt        UBFC 三行：第1行 BVP，第2行 HR，第3行时间戳（科学计数法 %.7e）
- bvp_estimate.csv        在线 POS 估计的 BVP / HR（质控用）
- oximeter.csv            康泰 CMS50E 逐帧 SpO2 / 脉率 / 脉搏波 / 手指状态（若连接了血氧仪）
- polar_oh1.csv           Polar OH1 逐帧心率 / RR 间期（若连接了心率带）
- metadata.json           采集参数、受试者、环境、真值来源

真值来源：{gt_source}
  * cms50e_contact_ppg = 康泰 CMS50E 接触式读数（脉搏波→BVP，脉率→HR），真实真值。
  * polar_oh1_hr+rppg_bvp = OH1 心率作 HR 真值，BVP 回退 rPPG。
  * cms50e_pr / cms50e_pr+rppg_bvp 等 = 组合来源（HR：CMS50E脉率>OH1心率>rPPG；BVP：CMS50E脉搏波>rPPG）。
  * rppg_estimate_placeholder = rPPG 自身估计的占位真值（未接任何接触式设备时）。

rPPG-Toolbox 载入提示：
  * 帧率不恒定，务必以 timestamps.csv 为准做重采样，不要假设固定 30fps。
  * 若用 UBFCLoader，可将 frames 合成 vid.avi 或直接改 loader 读 PNG 序列。
"""
        with open(os.path.join(self.session_dir, "README.txt"), "w", encoding="utf-8") as f:
            f.write(text)

    def status(self):
        return {
            "session_id": self.session_id,
            "session_dir": self.session_dir,
            "frames_written": self._idx,
            "dropped": self._dropped,
            "queue": self._queue.qsize(),
            "save_frames": self.save_frames,
            "write_error": self._write_error,
        }


def list_sessions(root=None):
    root = root or DEFAULT_ROOT
    if not os.path.isdir(root):
        return []
    out = []
    for name in sorted(os.listdir(root), reverse=True):
        d = os.path.join(root, name)
        meta_path = os.path.join(d, "metadata.json")
        if os.path.isdir(d) and os.path.exists(meta_path):
            try:
                with open(meta_path, encoding="utf-8") as f:
                    meta = json.load(f)
            except Exception:
                meta = {}
            out.append({
                "session_id": name,
                "subject": meta.get("subject"),
                "frame_count": meta.get("frame_count"),
                "duration_seconds": meta.get("duration_seconds"),
                "effective_fps": meta.get("effective_fps"),
                "ground_truth_source": meta.get("ground_truth_source"),
                "created_at": meta.get("created_at"),
            })
    return out
