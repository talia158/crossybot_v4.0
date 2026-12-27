"""Track camera translation in transformed 480x960 BGR frames.

Run separately from PyAV to avoid loading two macOS FFmpeg builds together.
"""

import cv2
import numpy as np


def scenery_corners(frame, gray):
    """Prefer corners on trees and rocks near grass in the daytime feed."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, (30, 80, 50), (60, 255, 255))
    # Allow the corner itself to be on a rock or trunk. Exclude the scoreboard,
    # black wedges from the affine transform and the edges of the video.
    mask = cv2.boxFilter(green, -1, (23, 23)) > 100
    mask &= (
        cv2.erode(gray, np.ones((29, 29), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
        > 10
    )
    mask[:95] = False
    # Blur before corner selection to suppress jaggies along straight lane edges.
    points = cv2.goodFeaturesToTrack(
        cv2.GaussianBlur(gray, (5, 5), 1.1),
        maxCorners=90,
        qualityLevel=0.04,
        minDistance=12,
        mask=mask.astype(np.uint8),
        blockSize=5,
    )
    return points.reshape(-1, 2) if points is not None else np.empty((0, 2), np.float32)


class SceneryTracker:
    """One causal tracker per run. Feed transformed frames before drawing overlays.

    update() returns cumulative [camera right, camera forward] in pixels, or
    NaNs when there is insufficient support. The first usable frame is zero.
    Recreate the tracker on a restart or a change of screen transform.
    """

    MIN_POINTS = 6
    MIN_SPAN = 80  # A single sprite should not be able to move the camera.
    KEYFRAME_TRAVEL = 85
    FLOW = dict(
        winSize=(17, 17),
        maxLevel=2,
        flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 15, 0.01),
    )

    def __init__(self):
        self.reference = None
        self.origin = np.zeros(2)
        self.shift = np.zeros(2, np.float32)

    def _enough(self, points):
        return len(points) >= self.MIN_POINTS and np.ptp(points, axis=0).max() >= self.MIN_SPAN

    def _set_reference(self, frame, gray):
        points = scenery_corners(frame, gray)
        if not self._enough(points):
            return False
        self.reference = gray
        self.points = points
        self.origin += self.shift
        self.shift.fill(0)
        return True

    def _matches(self, gray):
        # Seed LK with the previous displacement but always match to the same
        # keyframe. Summing subpixel frame-to-frame estimates accumulates bias.
        p = self.points
        q, forward, error = cv2.calcOpticalFlowPyrLK(
            self.reference, gray, p, p + self.shift, **self.FLOW
        )
        back, reverse, _ = cv2.calcOpticalFlowPyrLK(gray, self.reference, q, p.copy(), **self.FLOW)
        valid = (
            (forward[:, 0] != 0)
            & (reverse[:, 0] != 0)
            & (error[:, 0] < 13)
            & (np.linalg.norm(back - p, axis=1) < 0.65)
        )
        return p[valid], (q - p)[valid]

    def update(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self.reference is None:
            if self._set_reference(frame, gray):
                return np.zeros(2)
            return np.full(2, np.nan)

        points, motion = self._matches(gray)
        if len(points) < self.MIN_POINTS:
            return np.full(2, np.nan)
        # Cars, the player and animated props can pass the round-trip check.
        # Require a spatially distributed majority agreeing on one translation.
        median = np.median(motion, axis=0)
        agree = np.linalg.norm(motion - median, axis=1) < 1.15
        count = np.count_nonzero(agree)
        if count * 2 <= len(points) or not self._enough(points[agree]):
            # Keep the last good reference for recovery after an occlusion.
            return np.full(2, np.nan)
        self.shift = np.median(motion[agree], axis=0)
        if np.max(np.abs(self.shift)) >= self.KEYFRAME_TRAVEL or count < len(self.points) / 4:
            self._set_reference(frame, gray)
        # Scenery moves left when the camera moves right, down as it advances.
        return (self.origin + self.shift) * (-1, 1)


def align_offsets(timestamps, offsets, video_us):
    by_time = dict(zip(timestamps, offsets, strict=True))
    if len(by_time) != len(timestamps):
        raise ValueError("Video decoder did not report unique frame timestamps")
    return np.array([by_time.get(t, (np.nan, np.nan)) for t in video_us], dtype=float).reshape(
        -1, 2
    )
