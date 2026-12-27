"""Persist synchronized events and BGR frames without burning in annotations."""

import json
import subprocess
import sys
import time
from pathlib import Path


class Recording:
    def __init__(self, directory=Path("logs")):
        self.directory = directory
        self.start = None

    def toggle(self, timestamp):
        if self.start is not None:
            return self.save(timestamp)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.start = timestamp
        self.unix_ns = time.time_ns() - (time.monotonic_ns() - timestamp)
        self.video = None
        self.path = self.directory / f"char_pos_{self.unix_ns}.json"
        self.positions = []
        self.presses = []
        print("Recording started")

    def sample(self, timestamp, player, frame):
        if self.start is None or timestamp < self.start:
            return
        if self.video is None:
            h, w = frame.shape[:2]
            self.video = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "crossybot.capture.encode",
                    str(self.path.with_suffix(".mp4")),
                    str(w),
                    str(h),
                ],
                stdin=subprocess.PIPE,
            )
            self.origin = timestamp
            self.last_pts = -1

        # Encode before drawing. Preserve irregular frame intervals and keep
        # a unique seek timestamp even for frames decoded in the same µs.
        pts = max(self.last_pts + 1, (timestamp - self.origin) // 1000)
        self.video.stdin.write(pts.to_bytes(8, "little"))
        self.video.stdin.write(frame)
        self.last_pts = pts
        self.positions.append(
            {
                "elapsed_ns": timestamp - self.start,
                "video_us": pts,
                "position": player.feet if player else None,
                "box": player.box if player else None,
            }
        )

    def press(self, timestamp, direction):
        if self.start is not None and timestamp >= self.start:
            self.presses.append({"elapsed_ns": timestamp - self.start, "key": direction})

    def close_encoder(self):
        if self.video is None:
            return False
        try:
            self.video.stdin.close()
        except BrokenPipeError:
            pass
        ok = self.video.wait() == 0
        self.video = None
        return ok

    def finish(self, timestamp, save):
        if self.start is None:
            return
        if save:
            return self.save(timestamp)
        if self.video is not None:
            self.close_encoder()
            self.path.with_suffix(".mp4").unlink(missing_ok=True)
        self.start = None
        print("Recording discarded")

    def save(self, timestamp):
        if self.start is None:
            return
        video_ok = self.close_encoder()
        if not video_ok and self.positions:
            print("Video encoding failed. Saving positions and key presses only.")
        duration = timestamp - self.start
        data = {
            "start_unix_ns": self.unix_ns,
            "duration_ns": duration,
            "coordinates": "transformed 480x960 pixels [x, y] from top left, feet or null",
            "timing": "ns since Space, frame decode time and macOS key-down event time",
            "frames": [f for f in self.positions if f["elapsed_ns"] <= duration],
            "keypresses": [p for p in self.presses if p["elapsed_ns"] <= duration],
        }
        path = self.path
        if video_ok and data["frames"]:
            data["video"] = path.with_suffix(".mp4").name
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(data, indent=2))
        temp.replace(path)
        self.start = None
        print("Saved", path)
        return path
