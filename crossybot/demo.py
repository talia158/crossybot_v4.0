"""Generate a geometric test sequence with known camera motion and a short occlusion."""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from .capture.recording import Recording
from .character_model import LANE_PITCH
from .character_tracker import Detection

FPS = 30
DURATION = 9
PRESSES = [
    (0.4, "up"),
    (0.9, "up"),
    (1.5, "left"),
    (1.92, "left"),
    (2.53, "up"),
    (3.1, "right"),
    (3.45, "right"),
    (3.88, "right"),
    (4.32, "up"),
    (4.7, "up"),
    (5.42, "left"),
    (5.8, "left"),
    (6.4, "up"),
    (6.78, "up"),
    (7.3, "right"),
    (8.25, "up"),
]


def trajectory(t):
    """Analytic ground truth. Move a point, then follow with a slower camera."""
    x = y = 0.0
    for when, key in PRESSES:
        phase = np.clip((t - when - 0.244) / 0.315, 0.0, 1.0)
        progress = phase * (2 - phase)
        x += 59 * {"left": -1, "right": 1}.get(key, 0) * progress
        y += LANE_PITCH * (key == "up") * progress
    right = np.zeros_like(t)
    forward = np.zeros_like(t)
    for i in range(1, len(t)):
        gain = 1 - np.exp(-(t[i] - t[i - 1]) / 0.5)
        right[i] = right[i - 1] + gain * ((x[i] + x[i - 1]) / 2 - right[i - 1])
        forward[i] = forward[i - 1] + gain * (y[i] - forward[i - 1])
    camera = np.column_stack((right - 0.033 * forward, forward))
    player = np.column_stack((321 + x - 0.033 * y - camera[:, 0], 665 - y + forward))
    return camera, player


def background():
    """Fixed landmarks and repeating bands for the two independent estimators."""
    field = np.full((1440, 880, 3), (99, 203, 145), np.uint8)
    rng = np.random.default_rng(17)
    for i in range(33):
        y = round(i * LANE_PITCH)
        if i % 5 in (0, 1):
            cv2.rectangle(field, (0, y), (879, round((i + 1) * LANE_PITCH) - 1), (66, 52, 36), -1)
            for x in range(0, 880, 56):
                cv2.rectangle(field, (x, y + 21), (x + 22, y + 23), (130, 115, 95), -1)
        else:
            if i % 2:
                cv2.rectangle(
                    field, (0, y), (879, round((i + 1) * LANE_PITCH) - 1), (105, 215, 154), -1
                )
            for x in rng.integers(15, 865, size=8):
                point = (int(x), y + 22)
                cv2.circle(field, point, 14, (46, 110, 68), -1, cv2.LINE_AA)
                cv2.circle(field, (int(x) - 2, y + 18), 11, (55, 155, 98), -1, cv2.LINE_AA)
                cv2.rectangle(field, (int(x) - 6, y + 12), (int(x), y + 18), (103, 221, 157), -1)
    return field


def frames():
    times = np.arange(FPS * DURATION) / FPS
    camera, player = trajectory(times)
    field = background()
    for t, (dx, dy), (px, py) in zip(times, camera, player, strict=True):
        frame = cv2.getRectSubPix(field, (480, 960), (439.5 + dx, 879.5 - dy))
        for j in range(7):
            y = round(j * 5 * LANE_PITCH + 20 + dy - 400)
            x = round((t * 135 + 83 * j) % 630 - 100 - dx)
            cv2.rectangle(frame, (x, y - 13), (x + 74, y + 13), (89, 103, 248), -1)
            cv2.rectangle(frame, (x + 50, y - 9), (x + 65, y + 9), (65, 52, 45), -1)
        x, y = round(px), round(py)
        detection = None
        if not 3.53 <= t < 3.83:
            for radius, color in [(17, (30, 36, 37)), (14, (29, 173, 255)), (7, (240, 248, 255))]:
                cv2.circle(frame, (x, y), radius, color, -1, cv2.LINE_AA)
            detection = Detection((x - 18, y - 18, 36, 36), (x, y))
        yield t, frame, detection


def generate(directory: Path) -> Path:
    recording = Recording(directory)
    origin = time.monotonic_ns()
    recording.toggle(origin)
    for when, key in PRESSES:
        recording.press(origin + round(when * 1e9), key)
    for t, frame, detected in frames():
        recording.sample(origin + round(t * 1e9), detected, frame)
    return recording.save(origin + DURATION * 10**9)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("logs"))
    path = generate(parser.parse_args().output)
    print(f"Inspect with crossy-view {path}")


if __name__ == "__main__":
    main()
