"""Lightweight temporal heart-rate smoother shared by RhythmFormer and POS/CHROM."""
from collections import deque

import numpy as np


class HeartRateSmoother:
    """Suppress sudden HR spikes with median reference, outlier confirmation, and rate-limited EMA."""

    def __init__(self, window_size=5, max_jump_bpm=12.0, max_step_bpm=5.0,
                 ema_alpha=0.45, confirm_count=3, min_confidence=0.0,
                 low_conf_jump_bpm=6.0):
        self.window_size = max(1, int(window_size))
        self.max_jump_bpm = float(max_jump_bpm)
        self.max_step_bpm = float(max_step_bpm)
        self.ema_alpha = float(ema_alpha)
        self.confirm_count = max(2, int(confirm_count))
        self.min_confidence = float(min_confidence)
        self.low_conf_jump_bpm = float(low_conf_jump_bpm)
        self._value = None
        self._history = deque(maxlen=self.window_size)
        self._outliers = deque(maxlen=self.confirm_count)

    @property
    def value(self):
        return self._value

    @property
    def is_confirmed(self):
        return len(self._history) >= 3

    def reset(self):
        self._value = None
        self._history.clear()
        self._outliers.clear()

    def update(self, raw_bpm, confidence=None):
        if raw_bpm is None or not np.isfinite(raw_bpm):
            return self._value
        raw = float(raw_bpm)
        if self._value is None:
            self._value = raw
            self._history.append(raw)
            self._outliers.clear()
            return self._value
        if (confidence is not None and np.isfinite(confidence)
                and float(confidence) < self.min_confidence
                and abs(raw - self._value) > self.low_conf_jump_bpm):
            return self._value

        reference = float(np.median(self._history)) if self._history else self._value
        if abs(raw - reference) <= self.max_jump_bpm:
            self._outliers.clear()
            self._history.append(raw)
            target = float(np.median(self._history))
            delta = self.ema_alpha * (target - self._value)
            delta = float(np.clip(delta, -self.max_step_bpm, self.max_step_bpm))
            self._value += delta
            return self._value

        self._outliers.append(raw)
        # Recover quickly if the very first cold-start reading was itself an outlier.
        if len(self._history) == 1 and len(self._outliers) >= 2:
            recent2 = list(self._outliers)[-2:]
            if max(recent2) - min(recent2) <= self.max_jump_bpm:
                self._history.clear()
                self._history.extend(recent2)
                self._outliers.clear()
                self._value = float(np.median(recent2))
                return self._value

        if len(self._outliers) >= self.confirm_count:
            recent = list(self._outliers)[-self.confirm_count:]
            if max(recent) - min(recent) <= self.max_jump_bpm:
                target = float(np.median(recent))
                self._history.clear()
                self._history.extend(recent)
                self._outliers.clear()
                step = float(np.clip(0.5 * (target - self._value),
                                     -2.0 * self.max_step_bpm, 2.0 * self.max_step_bpm))
                self._value += step
                return self._value

        return self._value
