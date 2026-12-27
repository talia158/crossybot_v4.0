"""Encode timestamped BGR frames in a separate process.

On macOS, OpenCV and PyAV bundle conflicting versions of libavdevice.
Keep their native libraries in separate processes.
"""

import sys
from fractions import Fraction

import av
import numpy as np


def encode(source, path, width, height):
    with av.open(path, mode="w") as video:
        track = video.add_stream("libx264", rate=60)
        track.codec_context.width, track.codec_context.height = width, height
        track.codec_context.pix_fmt = "yuv420p"
        track.codec_context.time_base = Fraction(1, 1_000_000)
        track.codec_context.options = {
            "preset": "ultrafast",
            "tune": "zerolatency",
            "crf": "18",
            "g": "12",
        }
        while stamp := source.read(8):
            raw = source.read(width * height * 3)
            pixels = np.frombuffer(raw, np.uint8).reshape(height, width, 3)
            image = av.VideoFrame.from_ndarray(pixels, format="bgr24")
            image.time_base = Fraction(1, 1_000_000)
            image.pts = int.from_bytes(stamp, "little")
            for packet in track.encode(image):
                video.mux(packet)
        for packet in track.encode():
            video.mux(packet)


if __name__ == "__main__":
    encode(sys.stdin.buffer, sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
