"""Decode once for both measurements. Run outside the PyAV viewer process."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from .lane_grid import GridScrollEstimator
from .replay import Motion, RecordingLog
from .scenery import SceneryTracker, align_offsets


def measure(log: RecordingLog, progress: Path | None = None) -> Motion:
    if not log.video:
        raise FileNotFoundError(log.path.with_suffix(".mp4"))
    camera = SceneryTracker()
    grid = GridScrollEstimator()
    video = cv2.VideoCapture(str(log.video))
    stamps, offsets, lanes = [], [], []
    try:
        while True:
            ok, frame = video.read()
            if not ok:
                break
            stamps.append(round(video.get(cv2.CAP_PROP_POS_MSEC) * 1000))
            offsets.append(camera.update(frame))
            lanes.append(grid.update(frame))
            if progress and len(stamps) % 20 == 0:
                progress.write_text(str(min(99, 100 * len(stamps) // len(log.frames))))
    finally:
        video.release()
    # The encoder may have received a frame after the stop event.
    target = [f["video_us"] for f in log.frames]
    scenery = align_offsets(stamps, offsets, target)
    lookup = dict(zip(stamps, lanes, strict=True))
    scroll = np.array([lookup.get(t, np.nan) for t in target])
    if not np.isfinite(scroll).any():
        raise ValueError(f"No matching presentation times for {log.video}")
    return Motion(scroll, scenery)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    motion = measure(RecordingLog.load(args.log), args.output.with_suffix(".txt"))
    np.save(args.output, np.column_stack((motion.lanes, motion.scenery)))


if __name__ == "__main__":
    main()
