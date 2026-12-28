"""Dongfeng RetinaFace in source pixels. Fixed offline ROI and adaptive live ROI."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from hashlib import sha256
import os
import sys
from pathlib import Path
from time import monotonic
from typing import NamedTuple

import cv2
import numpy as np


WARMUP = 300
STEP = 30
MODEL_HOME = Path(__file__).resolve().parent / "models"
WEIGHTS = MODEL_HOME / ".deepface" / "weights" / "retinaface.h5"
WEIGHTS_URL = "https://github.com/serengil/deepface_models/releases/download/v1.0/retinaface.h5"
WEIGHTS_SHA256 = "ecb2393a89da3dd3d6796ad86660e298f62a0c8ae7578d92eb6af14e0bb93adf"


class StableBox(NamedTuple):
    """Already expanded exactly once. All branches must crop these same pixels."""
    x: int
    y: int
    w: int
    h: int

    @property
    def bounds(self):
        return self.x, self.y, self.x + self.w, self.y + self.h


def _check_weights():
    # The offline package supplies this file. A fresh clone needs the same exact bytes.
    if not WEIGHTS.is_file():
        from torch.hub import download_url_to_file
        WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
        download_url_to_file(WEIGHTS_URL, str(WEIGHTS), hash_prefix=WEIGHTS_SHA256)
    elif sha256(WEIGHTS.read_bytes()).hexdigest() != WEIGHTS_SHA256:
        raise ValueError(f"Wrong 2026-09-30 RetinaFace weights: {WEIGHTS}")


@lru_cache(maxsize=1)
def _model():
    _check_weights()
    os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
    os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")
    if sys.version_info >= (3, 12):
        os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
    from retinaface import RetinaFace
    import tensorflow as tf
    tf.config.set_visible_devices([], "GPU")
    previous = os.environ.get("DEEPFACE_HOME")
    os.environ["DEEPFACE_HOME"] = str(MODEL_HOME)
    try:
        return RetinaFace.detect_faces, RetinaFace.build_model()
    finally:
        if previous is None:
            del os.environ["DEEPFACE_HOME"]
        else:
            os.environ["DEEPFACE_HOME"] = previous


def detect_rgb(rgb):
    detect, model = _model()
    return detect(rgb, threshold=0.90, model=model)


def expanded_face(faces, shape):
    if not isinstance(faces, dict):
        return None
    height, width = shape[:2]
    candidates = []
    for face in faces.values():
        bounds = face.get("facial_area")
        if bounds is None or len(bounds) != 4:
            continue
        x, y, right, bottom = map(float, bounds)
        w, h = right - x, bottom - y
        if w > 0 and h > 0:
            # Use sensor coordinates before the mirrored preview, independent of aspect ratio.
            distance = ((x + w / 2) / width) ** 2 + (1 - (y + h / 2) / height) ** 2
            candidates.append((distance, -w * h, -float(face.get("score", 0)), x, y, w, h))
    if not candidates:
        return None
    _, _, _, x, y, w, h = min(candidates, key=lambda item: item[:3])
    # BaseLoader rounds the origin and size separately before clipping the far edge.
    x, y = max(0, round(x - w * .25)), max(0, round(y - h * .25))
    w, h = min(round(w * 1.5), width - x), min(round(h * 1.5), height - y)
    if min(w, h) <= 1 or w * h / (width * height) > .60:
        return None
    return x, y, w, h


def candidate(frame_bgr):
    # The September pipeline passed RGB from the video reader directly to RetinaFace.
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    return expanded_face(detect_rgb(rgb), rgb.shape)


def stable_box(candidates):
    boxes = np.asarray([box for box in candidates if box is not None], dtype=np.float32)
    if not len(boxes):
        raise ValueError("No face detected with a valid RetinaFace stable box")
    xy, wh = boxes[:, :2], boxes[:, 2:]
    end = xy + wh
    overlap = np.minimum(end[:, None], end) - np.maximum(xy[:, None], xy)
    inter = np.maximum(overlap, 0).prod(axis=2)
    areas = wh.prod(axis=1)
    neighbors = inter / (areas[:, None] + areas - inter) >= .30
    # np.argmax preserves the earliest reference on a tie, as in evaluate_session_trial10s.
    keep = neighbors[neighbors.sum(axis=1).argmax()]
    return StableBox(*map(int, np.median(boxes[keep], axis=0)))


def video_box(path, limit=WARMUP):
    """First pass on original frames. A second pass applies this ROI from frame zero."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError(f"Cannot open {path}")
    candidates = []
    try:
        for i in range(min(WARMUP, limit)):
            if not cap.grab():
                break
            if i % STEP == 0:
                ok, frame = cap.retrieve()
                if not ok:
                    raise ValueError(f"Cannot decode face sample {i}")
                candidates.append(candidate(frame))
    finally:
        cap.release()
    return stable_box(candidates)


# A slow CPU must never build a queue of old camera positions.
_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="retinaface")
SEARCH_SECONDS = .5
STABLE_FRAMES = 30
RECHECK_SECONDS = 30.


@lru_cache(maxsize=1)
def _live_model():
    if __package__:
        from .retinaface_torch import RetinaFace
    else:
        from retinaface_torch import RetinaFace
    _check_weights()
    return RetinaFace(WEIGHTS).eval()


def _live_faces(bgr):
    from retinaface.commons import postprocess as pp

    # The original RGB call is channel-reversed by retina-face 0.0.13 before inference.
    outs = _live_model().predict(bgr)
    detections = []
    for stride, sizes, scores, deltas in zip((32, 16, 8), ((512, 256), (128, 64), (32, 16)),
                                             outs[::2], outs[1::2]):
        scores = scores[..., 2:].reshape(-1)
        keep = scores >= .90
        if not keep.any():
            continue
        # The original two square anchors per grid cell are centered at (7.5, 7.5).
        base = np.array([[8-s//2, 8-s//2, 7+s//2, 7+s//2] for s in sizes], np.float32)
        anchors = pp.anchors_plane(*deltas.shape[1:3], stride, base).reshape(-1, 4)
        boxes = pp.bbox_pred(anchors[keep], deltas.reshape(-1, 4)[keep])
        detections.append(np.column_stack((pp.clip_boxes(boxes, bgr.shape[:2]), scores[keep])))
    if not detections:
        return {}
    det = np.vstack(detections).astype(np.float32)
    det = det[det[:, 4].argsort()[::-1]]
    return {i: dict(facial_area=det[i, :4].astype(int), score=det[i, 4])
            for i in pp.cpu_nms(det, .4)}


def live_candidate(frame):
    h, w = frame.shape[:2]
    # Keep a little more detail in wide cabin views. All measurements use source pixels.
    limit = 320 if max(w, h) <= 800 else 480
    scale = min(1., limit / max(w, h))
    if scale < 1:
        frame = cv2.resize(frame, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    faces = _live_faces(frame)
    if scale < 1:
        sy, sx = h / frame.shape[0], w / frame.shape[1]
        for face in faces.values():
            face["facial_area"] = np.asarray(face["facial_area"]) * (sx, sy, sx, sy)
    return expanded_face(faces, (h, w))


def _same_position(a, b):
    # Check both center and scale. A smaller face can fit entirely inside an old box.
    for i in (0, 1):
        size = a[i + 2]
        delta = b[i + 2] - size
        if abs(delta) > .20 * size or abs(b[i] - a[i] + delta / 2) > .15 * size:
            return False
    return True


def _gray(frame):
    # Only the short detection interval stores frames, capped at 30 small grayscale images.
    return cv2.cvtColor(cv2.resize(frame, (320, 240), interpolation=cv2.INTER_AREA),
                        cv2.COLOR_BGR2GRAY)


def _tile(gray, box, shape):
    x, y, w, h = box
    sy, sx = gray.shape[0] / shape[0], gray.shape[1] / shape[1]
    patch = gray[int(y*sy):int(np.ceil((y+h)*sy)), int(x*sx):int(np.ceil((x+w)*sx))]
    return cv2.resize(patch, (60, 60), interpolation=cv2.INTER_AREA)


def _stable(reference, tile):
    # The unexpanded face is about 40 pixels wide here. Two pixels correspond to 5%.
    if abs(reference.mean() - tile[10:50, 10:50].mean()) > 18:
        return False
    corr = cv2.matchTemplate(tile, reference, cv2.TM_CCOEFF_NORMED)
    _, score, _, (x, y) = cv2.minMaxLoc(corr)
    return score >= .65 and max(abs(x - 10), abs(y - 10)) <= 2


class StableFaceDetector:
    """Check 30 successive frames at acquisition, then probe every 30 seconds."""
    _warmup = None

    @classmethod
    def warmup(cls):
        cls._warmup = _worker.submit(live_candidate, np.zeros((240, 320, 3), np.uint8))
        return cls._warmup

    def __init__(self):
        self.pending = None
        self.reset()

    def reset(self):
        self.box = None
        self.misses = 0
        self._restart("searching", 0.)

    def _restart(self, state, next_check):
        if self.pending is not None:
            self.pending.cancel()
        self.pending = None
        self.proposal = self.reference = None
        self.buffer = deque(maxlen=STABLE_FRAMES)
        self.count = 0
        self.state = state
        self.next_check = next_check

    def interrupt(self):
        # A dropped frame breaks confirmation, not an already locked measurement.
        if self.state != "locked" or self.pending is not None:
            self._restart("searching", 0.)

    def _observe(self, box, now):
        if box is None:
            self.misses += 1
            if self.misses >= 2:
                self.box = None
            self._restart("missing" if self.box is None else "checking", now + SEARCH_SECONDS)
            return
        self.misses = 0
        if self.box is not None and _same_position(self.box, box):
            # Keep the exact original pixels so no signal window is interrupted.
            self._restart("locked", now + RECHECK_SECONDS)
        elif self.proposal is None:
            self.proposal = box
            self.state = "confirming"
        elif _same_position(self.proposal, box):
            self.box = stable_box([self.proposal, box])
            self._restart("locked", now + RECHECK_SECONDS)
        else:
            self._restart("searching", now)

    def detect(self, frame):
        now = monotonic()
        if now < self.next_check:
            return self.box
        if self._warmup is not None:
            if not self._warmup.done():
                self.state = "loading"
                return None
            self._warmup.result()
        if self.pending is not None:
            if not self.pending.done():
                if self.proposal is None:
                    self.buffer.append(_gray(frame))
                return self.box
            try:
                self._observe(self.pending.result(), now)
            except Exception:
                self.reset()
                raise
            self.pending = None
            if now < self.next_check:
                return self.box

        self.buffer.append(_gray(frame))
        if self.proposal is not None:
            # Include source frames that arrived during the first RetinaFace inference.
            while self.buffer:
                tile = _tile(self.buffer.popleft(), self.proposal, frame.shape)
                if self.reference is None:
                    self.reference = tile[10:50, 10:50].copy()
                elif not _stable(self.reference, tile):
                    self._restart("searching", now)
                    self.buffer.append(_gray(frame))
                    break
                self.count += 1
            if 0 < self.count < STABLE_FRAMES:
                return self.box
        if self.proposal is None:
            self.state = "checking" if self.box is not None else "searching"
        self.pending = _worker.submit(live_candidate, frame)
        return self.box
