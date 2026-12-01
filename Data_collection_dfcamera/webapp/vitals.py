"""视频血压 / 血氧在线估计（单阶段时空图 CNN，纯 NumPy 推理，无需 torch）。

模型来源：东风 BP 实验第 117 批（VV-small 77 名开发人员全量训练，冻结后在 20 人保留集测试一次）。
    BP  : BP_raw.npz       输入 = 人脸 4x4 分块 RGB 均值 / 255         -> (SBP, DBP) mmHg
    SpO2: SpO2_relative.npz 输入 = 100*(x - 窗均值)/max(窗均值, 1)      -> SpO2 %
输入构造与训练完全一致：
    1. 人脸框同训练数据 run_pipeline.face_roi（Haar 最大人脸框，中心不变放大 1.5 倍）；车机上 Haar 漏检多，
       漏检或框到别处时用 YuNet 补（按 VV 上拟合的比例换算成 Haar 尺度）；
       轻微抖动沿用原框，单次漏检沿用上一个框；
    2. 框内裁剪 -> INTER_AREA 缩放到 128x128 -> RGB -> 4x4 分块均值（16 块 x 3 通道）；
    3. 按 30 Hz 网格取最近帧，160 帧（5.33 s）为一窗，得到 [3, 16, 160] 时空图。
血压按指标要求做个体校准：输出 = 袖带值 + (当前模型均值 - 校准时模型均值)。

注意：保留集测试中两项模型与"训练集中位数常数"无显著差异（BP 14.59 vs 14.53 mmHg，
SpO2 1.10 vs 1.18 个百分点），血压读数主要由校准值决定。仅供研究演示，不是医疗读数。
"""
import csv
import json
import os
import threading
import time
from collections import deque

import cv2
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_PARENT = os.path.dirname(_HERE)
MODEL_DIR = os.path.join(_PARENT, "models", "vitals")
DATA_DIR = os.path.join(_PARENT, "data")
CALIB_FILE = os.path.join(DATA_DIR, "vitals_calibration.json")
EVAL_LOG = os.path.join(DATA_DIR, "vitals_reference_log.csv")

BP_MODEL = "BP_raw"
SPO2_MODEL = "SpO2_relative"
FS = 30.0
WIN = 160
CROP = 128
DETECT_INTERVAL_S = 1.0     # Haar 检测间隔
ESTIMATE_INTERVAL_S = 1.0   # 每秒出一窗
FACE_LOST_S = 5.0           # 连续这么久检不到脸才清空缓冲（Haar 单次漏检时沿用上一个框）
BOX_SWITCH_IOU = 0.3        # 新框与当前框 IoU 低于此值（明显移动）才换框并清空缓冲；轻微抖动沿用原框
MAX_GAP_S = 0.5             # 窗内相邻帧最大间隔，超过视为断流
BP_AVG_S = 30.0             # 血压按最近 30 s 的窗平均
SPO2_AVG_S = 10.0           # 血氧按最近 10 s 的窗平均
MIN_CALIB_WINDOWS = 5       # 校准至少需要的窗数


# ---------------------------------------------------------------- NumPy 版 CNN
def _conv2d(x, w, b, stride, pad):
    """x [N,C,H,W], w [O,C,kh,kw]；与 torch.nn.Conv2d 相同（zero padding, cross-correlation）。"""
    kh, kw = w.shape[2:]
    xp = np.pad(x, ((0, 0), (0, 0), (pad[0], pad[0]), (pad[1], pad[1])))
    win = np.lib.stride_tricks.sliding_window_view(xp, (kh, kw), axis=(2, 3))[:, :, ::stride[0], ::stride[1]]
    return np.einsum("nchwij,ocij->nohw", win, w, optimize=True) + b[None, :, None, None]


def _avgpool2(x):
    n, c, h, w = x.shape
    return x[:, :, :h // 2 * 2, :w // 2 * 2].reshape(n, c, h // 2, 2, w // 2, 2).mean((3, 5))


def _adaptive_avgpool(x, out=(2, 2)):
    """与 torch.nn.AdaptiveAvgPool2d 相同的分箱：start=floor(i*In/Out), end=ceil((i+1)*In/Out)。"""
    h, w = x.shape[2:]
    res = np.empty(x.shape[:2] + out, dtype=x.dtype)
    for i in range(out[0]):
        h0, h1 = (i * h) // out[0], -((-(i + 1) * h) // out[0])
        for j in range(out[1]):
            w0, w1 = (j * w) // out[1], -((-(j + 1) * w) // out[1])
            res[:, :, i, j] = x[:, :, h0:h1, w0:w1].mean((2, 3))
    return res


class StmapCNN:
    """Conv(3,8,(3,7),s=(1,3),p=(1,3)) -> ReLU -> AvgPool2 -> Conv(8,16,3,p=1) -> ReLU -> AdaptiveAvg(2,2) -> Linear(64,n)"""

    def __init__(self, name):
        path = os.path.join(MODEL_DIR, name + ".npz")
        with np.load(path) as z:
            self.p = {k: z[k].astype(np.float64) for k in z.files if k not in ("weights_sha256",)}
            self.sha = str(z["weights_sha256"]) if "weights_sha256" in z.files else None
        self.name = name
        self.mid = self.p.pop("mid")
        self.scale = self.p.pop("scale")

    def __call__(self, x):
        """x [N,3,16,160] -> [N, n_out]（已反标准化到物理单位）。"""
        p = self.p
        h = np.maximum(_conv2d(np.asarray(x, np.float64), p["0_weight"], p["0_bias"], (1, 3), (1, 3)), 0)
        h = _avgpool2(h)
        h = np.maximum(_conv2d(h, p["3_weight"], p["3_bias"], (1, 1), (1, 1)), 0)
        h = _adaptive_avgpool(h).reshape(len(h), -1)
        return (h @ p["7_weight"].T + p["7_bias"]) * self.scale + self.mid


def stmap_raw(blocks):
    """blocks [160,16,3]（0-255 分块均值）-> [3,16,160]，同训练 /255。"""
    return blocks.transpose(2, 1, 0) / 255.0


def stmap_relative(blocks):
    values = blocks.transpose(2, 1, 0).astype(np.float64)
    dc = values.mean(axis=-1, keepdims=True)
    return 100.0 * (values - dc) / np.maximum(dc, 1.0)


# ---------------------------------------------------------------- 人脸框与分块
_HAAR = None


def face_box_haar(frame_bgr):
    """与训练数据完全相同：最大 Haar 人脸，中心不变放大 1.5 倍，返回 (x1, y1, x2, y2) 或 None。"""
    global _HAAR
    if _HAAR is None:
        _HAAR = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    h, w = frame_bgr.shape[:2]
    ratio = min(1.0, 640 / w)
    small = cv2.resize(frame_bgr, (round(w * ratio), round(h * ratio)))
    boxes = _HAAR.detectMultiScale(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY),
                                   scaleFactor=1.1, minNeighbors=5, minSize=(45, 45))
    if len(boxes) == 0:
        return None
    x, y, bw, bh = max(boxes, key=lambda b: b[2] * b[3]) / ratio
    cx, cy = x + bw / 2, y + bh / 2
    return (max(0, int(cx - .75 * bw)), max(0, int(cy - .75 * bh)),
            min(w, int(cx + .75 * bw)), min(h, int(cy + .75 * bh)))


# YuNet 框 -> 训练用 Haar 框的换算（在 VV-small 6 段开发视频 180 对检测上拟合：
# Haar 边长 = 1.052 * sqrt(YuNet 宽*高)，中心偏移 dx=-0.011、dy=-0.009 个 Haar 边长）。
# 车机摄像头上 Haar 检出率只有 37%~87%，YuNet 为 100%，所以 Haar 漏检时用 YuNet 补。
YUNET_MODEL = os.path.join(_PARENT, "models", "face_detection_yunet_2023mar.onnx")
YUNET_TO_HAAR = dict(k=1.052, dx=-0.011, dy=-0.009)


class FaceBoxDetector:
    """返回与训练一致的人脸框 (x1, y1, x2, y2)：Haar 尺度的方框、中心不变放大 1.5 倍。"""

    def __init__(self, yunet_model=YUNET_MODEL):
        self.yunet_model = yunet_model
        self._yunet = None
        self._size = None
        self.yunet_ok = os.path.exists(yunet_model)
        self.last_source = None

    def _yunet_faces(self, frame_bgr):
        h, w = frame_bgr.shape[:2]
        if self._yunet is None or self._size != (w, h):
            self._yunet = cv2.FaceDetectorYN.create(self.yunet_model, "", (w, h), 0.6, 0.3, 5000)
            self._size = (w, h)
        _, faces = self._yunet.detect(frame_bgr)
        return [] if faces is None else faces

    def detect(self, frame_bgr, prefer=None):
        """先用 Haar（与训练完全一致）；Haar 漏检或框到别处（与当前框不重叠）时用 YuNet 补。"""
        haar = face_box_haar(frame_bgr)
        if haar is not None and (prefer is None or _iou(haar, prefer) >= BOX_SWITCH_IOU):
            self.last_source = "haar"
            return haar
        yn = self._detect_yunet(frame_bgr, prefer)
        if yn is not None:
            self.last_source = "yunet"
            return yn
        self.last_source = "haar" if haar is not None else None
        return haar

    def _detect_yunet(self, frame_bgr, prefer=None):
        h, w = frame_bgr.shape[:2]
        if self.yunet_ok:
            try:
                faces = self._yunet_faces(frame_bgr)
            except Exception:  # noqa: BLE001  OpenCV 版本不支持时退回 Haar
                self.yunet_ok, faces = False, []
            boxes = []
            for f in faces:
                x, y, bw, bh = (float(v) for v in f[:4])
                side = YUNET_TO_HAAR["k"] * np.sqrt(max(bw * bh, 1.0))
                cx = x + bw / 2 + YUNET_TO_HAAR["dx"] * side
                cy = y + bh / 2 + YUNET_TO_HAAR["dy"] * side
                boxes.append((max(0, int(cx - .75 * side)), max(0, int(cy - .75 * side)),
                              min(w, int(cx + .75 * side)), min(h, int(cy + .75 * side))))
            boxes = [b for b in boxes if b[2] - b[0] >= 16 and b[3] - b[1] >= 16]
            if boxes:
                if prefer is not None:   # 多张脸时跟踪当前这张，而不是跳到最大的那张
                    best = max(boxes, key=lambda b: _iou(b, prefer))
                    if _iou(best, prefer) > 0:
                        return best
                return max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
        return None


def block_means(frame_bgr, box):
    x1, y1, x2, y2 = box
    crop = cv2.cvtColor(cv2.resize(frame_bgr[y1:y2, x1:x2], (CROP, CROP), interpolation=cv2.INTER_AREA),
                        cv2.COLOR_BGR2RGB)
    return crop.reshape(4, 32, 4, 32, 3).mean((1, 3), dtype=np.float32).reshape(16, 3)


def _iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


# ---------------------------------------------------------------- 校准存储
class CalibrationStore:
    """按受试者保存袖带校准（data/vitals_calibration.json），跨摄像头重启保留。"""

    def __init__(self, path=CALIB_FILE):
        self.path = path
        self._lock = threading.Lock()
        try:
            with open(path, encoding="utf-8") as f:
                self.data = json.load(f)
        except (OSError, ValueError):
            self.data = {}

    def get(self, subject):
        with self._lock:
            return dict(self.data[subject]) if subject in self.data else None

    def set(self, subject, entry):
        with self._lock:
            self.data[subject] = entry
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            tmp = self.path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self.data, f, ensure_ascii=False, indent=1)
            os.replace(tmp, self.path)

    def clear(self, subject):
        with self._lock:
            if subject in self.data:
                del self.data[subject]
                with open(self.path, "w", encoding="utf-8") as f:
                    json.dump(self.data, f, ensure_ascii=False, indent=1)


# ---------------------------------------------------------------- 在线估计器
class VitalsEstimator:
    """接在引擎循环里：update(frame, mono_ts) 每帧调用一次；snapshot() 给接口和预览叠加用。"""

    def __init__(self, calibration=None):
        self.bp_net = StmapCNN(BP_MODEL)
        self.spo2_net = StmapCNN(SPO2_MODEL)
        self.calibration = calibration or CalibrationStore()
        self.subject = None
        self._lock = threading.Lock()
        self.detector = FaceBoxDetector()
        self._box = None
        self._last_detect = -1e9
        self._last_face = -1e9
        self._last_estimate = -1e9
        self._t = deque()
        self._b = deque()
        self.windows = deque()      # (mono, wall, sbp, dbp, spo2, ref_spo2)
        self._detects = deque()     # (mono, hit) 最近 30 s 的检测结果，用于显示命中率
        self.status_note = "等待人脸"

    # ---- 帧输入 ----
    def update(self, frame_bgr, ts_mono, ref_spo2=None):
        if ts_mono - self._last_detect >= DETECT_INTERVAL_S:
            self._last_detect = ts_mono
            box = self.detector.detect(frame_bgr, prefer=self._box)
            self._detects.append((ts_mono, box is not None))
            while self._detects and ts_mono - self._detects[0][0] > 30:
                self._detects.popleft()
            if box is not None:
                self._last_face = ts_mono
                if self._box is None or _iou(box, self._box) < BOX_SWITCH_IOU:
                    self._box = box
                    self._clear_buffer("人脸位置变化较大，重新积累")
        if self._box is None or ts_mono - self._last_face > FACE_LOST_S:
            if self._box is not None:
                self._box = None
                self._clear_buffer(f"超过 {FACE_LOST_S:g} s 未检测到人脸，已清空")
            elif not self._detects or not any(h for _, h in self._detects):
                self.status_note = "未检测到人脸（请正对摄像头，保证光照）"
            return
        self._t.append(ts_mono)
        self._b.append(block_means(frame_bgr, self._box))
        while self._t and ts_mono - self._t[0] > WIN / FS + 2.0:
            self._t.popleft()
            self._b.popleft()
        if ts_mono - self._last_estimate >= ESTIMATE_INTERVAL_S:
            self._estimate(ts_mono, ref_spo2)

    def _clear_buffer(self, note):
        self._t.clear()
        self._b.clear()
        self.status_note = note

    def _window(self, t_end):
        """按 30 Hz 网格取最近帧（同训练缓存的最近邻对齐），返回 [160,16,3] 或 None。"""
        t = np.fromiter(self._t, dtype=np.float64)
        if len(t) < 2 or t_end - t[0] < (WIN - 1) / FS:
            return None
        grid = t_end - np.arange(WIN - 1, -1, -1) / FS
        idx = np.searchsorted(t, grid).clip(0, len(t) - 1)
        prev = np.maximum(idx - 1, 0)
        idx = np.where(np.abs(t[prev] - grid) < np.abs(t[idx] - grid), prev, idx)
        used = t[idx]
        if np.max(np.abs(used - grid)) > MAX_GAP_S or np.max(np.diff(t[(t >= grid[0] - 0.1)])) > MAX_GAP_S:
            return None
        b = list(self._b)
        return np.stack([b[i] for i in idx])

    def _estimate(self, ts_mono, ref_spo2):
        self._last_estimate = ts_mono
        blocks = self._window(ts_mono)
        if blocks is None:
            span = self._t[-1] - self._t[0] if len(self._t) > 1 else 0.0
            if span >= (WIN - 1) / FS:
                self.status_note = f"画面断流（帧间隔 > {MAX_GAP_S:g} s），等待连续画面"
            else:
                self.status_note = f"积累中 {span:.1f}/{WIN / FS:.1f} s"
            return
        sbp, dbp = self.bp_net(stmap_raw(blocks)[None])[0]
        spo2 = float(self.spo2_net(stmap_relative(blocks)[None])[0, 0])
        with self._lock:
            self.windows.append((ts_mono, time.time(), float(sbp), float(dbp), spo2,
                                 None if ref_spo2 is None else float(ref_spo2)))
            while self.windows and ts_mono - self.windows[0][0] > 600:
                self.windows.popleft()
        self.status_note = "估计中"
        cal = self.calibration.get(self.subject) if self.subject else None
        if cal and cal.get("model_sbp") is None:
            self._finish_pending_calibration(cal)

    # ---- 汇总 ----
    def _recent(self, seconds):
        with self._lock:
            if not self.windows:
                return []
            t_last = self.windows[-1][0]
            return [w for w in self.windows if t_last - w[0] <= seconds]

    def model_bp(self):
        w = self._recent(BP_AVG_S)
        if not w:
            return None
        return float(np.mean([x[2] for x in w])), float(np.mean([x[3] for x in w])), len(w)

    def model_spo2(self):
        w = self._recent(SPO2_AVG_S)
        return (float(np.mean([x[4] for x in w])), len(w)) if w else None

    # ---- 个体校准 ----
    def calibrate(self, subject, cuff_sbp, cuff_dbp):
        """记录袖带值；若已有足够窗口立即锁定模型基线，否则在攒够窗口后自动锁定。"""
        self.subject = subject
        entry = {"cuff_sbp": float(cuff_sbp), "cuff_dbp": float(cuff_dbp), "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                 "model_sbp": None, "model_dbp": None, "model_windows": 0,
                 "bp_model": BP_MODEL, "bp_model_sha256": self.bp_net.sha}
        m = self.model_bp()
        if m is not None and m[2] >= MIN_CALIB_WINDOWS:
            entry.update(model_sbp=m[0], model_dbp=m[1], model_windows=m[2])
        self.calibration.set(subject, entry)
        return entry

    def _finish_pending_calibration(self, cal):
        m = self.model_bp()
        if m is not None and m[2] >= MIN_CALIB_WINDOWS:
            cal.update(model_sbp=m[0], model_dbp=m[1], model_windows=m[2])
            self.calibration.set(self.subject, cal)

    def set_subject(self, subject):
        self.subject = subject or None

    def snapshot(self):
        m = self.model_bp()
        s = self.model_spo2()
        cal = self.calibration.get(self.subject) if self.subject else None
        det = list(self._detects)
        out = {
            "detect_rate": round(sum(h for _, h in det) / len(det), 2) if det else None,
            "detector": self.detector.last_source,
            "subject": self.subject,
            "status": self.status_note,
            "face": self._box is not None,
            "buffer_seconds": round(self._t[-1] - self._t[0], 2) if len(self._t) > 1 else 0.0,
            "bp_model": BP_MODEL, "spo2_model": SPO2_MODEL,
            "model_sbp": None if m is None else round(m[0], 1),
            "model_dbp": None if m is None else round(m[1], 1),
            "bp_windows": 0 if m is None else m[2],
            "spo2": None if s is None else round(s[0], 1),
            "spo2_windows": 0 if s is None else s[1],
            "calibration": cal,
            "calibrated": bool(cal and cal.get("model_sbp") is not None),
            "sbp": None, "dbp": None,
        }
        if m is not None and out["calibrated"]:
            out["sbp"] = round(cal["cuff_sbp"] + m[0] - cal["model_sbp"], 1)
            out["dbp"] = round(cal["cuff_dbp"] + m[1] - cal["model_dbp"], 1)
        return out

    # ---- 日志 ----
    def windows_between(self, start_mono, end_mono):
        with self._lock:
            return [w for w in self.windows if start_mono <= w[0] <= end_mono]

    def write_session_csv(self, session_dir, start_mono, end_mono):
        """录制结束时把本段所有窗口估计写入 vitals_estimates.csv（含同刻血氧仪读数）。"""
        rows = self.windows_between(start_mono, end_mono)
        cal = self.calibration.get(self.subject) if self.subject else None
        ok = bool(cal and cal.get("model_sbp") is not None)
        path = os.path.join(session_dir, "vitals_estimates.csv")
        with open(path, "w", newline="", encoding="utf-8") as f:
            wr = csv.writer(f)
            wr.writerow(["mono_time", "wall_time", "sbp_model", "dbp_model", "sbp_calibrated", "dbp_calibrated",
                         "spo2_pred", "spo2_oximeter"])
            for mono, wall, sbp, dbp, spo2, ref in rows:
                wr.writerow([f"{mono:.3f}", f"{wall:.3f}", f"{sbp:.2f}", f"{dbp:.2f}",
                             f"{cal['cuff_sbp'] + sbp - cal['model_sbp']:.2f}" if ok else "",
                             f"{cal['cuff_dbp'] + dbp - cal['model_dbp']:.2f}" if ok else "",
                             f"{spo2:.2f}", "" if ref is None else f"{ref:.1f}"])
        return {"file": "vitals_estimates.csv", "windows": len(rows), "subject": self.subject,
                "calibration": cal, "bp_model": BP_MODEL, "spo2_model": SPO2_MODEL}

    def log_reference(self, subject, ref_sbp, ref_dbp, ref_spo2=None):
        """记录一次参考测量（袖带 / 血氧仪）与当时的估计值，用于评估 MAE。"""
        snap = self.snapshot() if subject == self.subject else {**self.snapshot(), "sbp": None, "dbp": None}
        row = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "subject": subject,
               "ref_sbp": ref_sbp, "ref_dbp": ref_dbp, "ref_spo2": ref_spo2,
               "est_sbp": snap["sbp"], "est_dbp": snap["dbp"], "model_sbp": snap["model_sbp"],
               "model_dbp": snap["model_dbp"], "est_spo2": snap["spo2"], "calibrated": snap["calibrated"],
               "bp_windows": snap["bp_windows"]}
        os.makedirs(DATA_DIR, exist_ok=True)
        new = not os.path.exists(EVAL_LOG)
        with open(EVAL_LOG, "a", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=list(row))
            if new:
                wr.writeheader()
            wr.writerow(row)
        return row
