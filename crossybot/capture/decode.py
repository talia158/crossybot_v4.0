"""Keep the PyAV decoder in a different process from the OpenCV window."""

import sys

import av

from .android import HEIGHT, WIDTH


def decode(source, output):
    with av.open(
        source, format="h264", options={"probesize": "32768", "analyzeduration": "0"}
    ) as stream:
        for frame in stream.decode(video=0):
            output.write(frame.to_ndarray(width=WIDTH, height=HEIGHT, format="bgr24"))


if __name__ == "__main__":
    decode(sys.stdin.buffer, sys.stdout.buffer)
