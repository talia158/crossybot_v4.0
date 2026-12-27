"""Estimate vertical camera travel independently from periodic lane boundaries."""

import cv2
import numpy as np

from .character_model import LANE_PITCH


class GridScrollEstimator:
    """Unwrap the phase of horizontal edges in a 480 by 960 transformed frame."""

    def __init__(self, lane_h: float = LANE_PITCH, sobel_thresh: int = 21):
        self.sobel_thresh = sobel_thresh
        self.cum_scroll_y = 0.0
        self.set_lane_h(lane_h)

    def set_lane_h(self, lane_h: float) -> None:
        self.pitch = max(2.0, float(lane_h))
        self.bins = round(self.pitch)
        self.prev_offset = None

    def phase(self, edges: np.ndarray) -> float:
        # Interpolate BEFORE folding. Rounding 44.3 to 44 at each row would
        # introduce six pixels of drift over twenty lanes.
        count = int(len(edges) / self.pitch)
        rows = np.arange(count * self.bins) * (self.pitch / self.bins)
        samples = np.interp(rows, np.arange(len(edges)), edges)
        score = samples.reshape(count, self.bins).sum(axis=0)
        peak = int(np.argmax(score))
        left, center, right = score[peak - 1], score[peak], score[(peak + 1) % self.bins]
        curvature = left - 2 * center + right
        subpixel = 0.5 * (left - right) / curvature if abs(curvature) > 1e-9 else 0.0
        return ((peak + subpixel) * (self.pitch / self.bins) + 18) % self.pitch

    def update(self, frame: np.ndarray) -> float:
        gray = cv2.cvtColor(frame[60:840, 40:360], cv2.COLOR_BGR2GRAY)
        sobel = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        edges = (np.abs(sobel) >= self.sobel_thresh).sum(axis=1)
        if len(edges) < self.pitch or not edges.any():
            return self.cum_scroll_y
        phase = self.phase(edges)
        if self.prev_offset is not None:
            delta = phase - self.prev_offset
            self.cum_scroll_y += (delta + self.pitch / 2) % self.pitch - self.pitch / 2
        self.prev_offset = phase
        return self.cum_scroll_y
