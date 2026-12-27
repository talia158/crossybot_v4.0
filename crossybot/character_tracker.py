"""Locate the player by clusters of distinctive colours in the 480x960 feed."""

from typing import NamedTuple

import cv2
import numpy as np


class Detection(NamedTuple):
    box: tuple[int, int, int, int]
    feet: tuple[int, int]


# BGR centres sampled from the transformed H.264 feed. The gold range
# had no background matches in the calibration clip. Other shades alone
# also appeared on scenery and vehicles.
GOLD = (97, 168, 236)
PEACH = (155, 183, 221)
BRONZE = (72, 116, 165)
TAUPE = (109, 104, 125)
TOLERANCE = 14
WINDOW = (37, 33)


def colour_mask(frame, colour):
    low = tuple(c - TOLERANCE for c in colour)
    high = tuple(c + TOLERANCE for c in colour)
    return cv2.inRange(frame, low, high)


def local_count(mask):
    # Sum binary pixels without reflecting edge pixels into the window.
    return cv2.boxFilter(
        mask & 1, cv2.CV_16U, WINDOW, normalize=False, borderType=cv2.BORDER_CONSTANT
    )


def detect_player(frame: np.ndarray) -> Detection | None:
    gold = colour_mask(frame, GOLD)
    if cv2.countNonZero(gold) < 12:
        return None

    # Require multiple materials in one sprite-sized patch. No fixed screen
    # position or pose is needed. Counts allow for compression and motion.
    counts = local_count(gold)
    support = local_count(colour_mask(frame, PEACH) | colour_mask(frame, BRONZE))
    trim = local_count(colour_mask(frame, TAUPE))
    valid = (counts >= 12) & (support >= 6) & (trim >= 16)
    if not valid.any():
        return None

    # Pick the strongest patch, then locate the gold pixels themselves to
    # avoid jitter when several adjacent windows have identical counts.
    strength = 2 * counts + support + np.minimum(trim, 60)
    _, _, _, (x, y) = cv2.minMaxLoc(strength, mask=valid.view(np.uint8))
    rx, ry = WINDOW[0] // 2, WINDOW[1] // 2
    left, top = max(0, x - rx), max(0, y - ry)
    ys, xs = np.nonzero(gold[top : y + ry + 1, left : x + rx + 1])
    cx, cy = left + round(xs.mean()), top + round(ys.mean())

    # Approximate visible body and ground point from the gold patch.
    height, width = frame.shape[:2]
    x0, y0 = max(0, cx - 18), max(0, cy - 14)
    x1, y1 = min(width, cx + 24), min(height, cy + 28)
    return Detection((x0, y0, x1 - x0, y1 - y0), (cx, y1 - 1))


def draw_player(frame, player):
    colour = (0, 255, 255)
    x, y, w, h = player.box
    cv2.rectangle(frame, (x, y), (x + w - 1, y + h - 1), colour, 1)
    cv2.drawMarker(frame, player.feet, colour, cv2.MARKER_CROSS, 12, 2)
    cv2.putText(
        frame, "Player", (x, max(15, y - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 1, cv2.LINE_AA
    )
