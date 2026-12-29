"""Read the most recent Android frame, dropping stale frames during inference."""

import subprocess
import threading
from collections import deque

import numpy as np


def android_frames(serial):
    adb = ["adb"]
    if serial:
        adb.extend(["-s", serial])
    subprocess.run([*adb, "get-state"], check=True, timeout=5)
    record = [
        *adb,
        "exec-out",
        "screenrecord",
        "--output-format=h264",
        "--size=480x960",
        "/dev/stdout",
    ]
    decode = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-probesize",
        "32768",
        "-analyzeduration",
        "0",
        "-flags",
        "low_delay",
        "-threads",
        "1",
        "-f",
        "h264",
        "-i",
        "pipe:0",
        "-vf",
        "scale=480:960",
        "-pix_fmt",
        "bgr24",
        "-f",
        "rawvideo",
        "pipe:1",
    ]
    # Android ends screenrecord automatically after its time limit.
    while True:
        latest = deque(maxlen=1)
        ready = threading.Event()
        source = subprocess.Popen(record, stdout=subprocess.PIPE)
        try:
            decoder = subprocess.Popen(decode, stdin=source.stdout, stdout=subprocess.PIPE)
            source.stdout.close()
            reader = threading.Thread(
                target=_read, args=(decoder.stdout, latest, ready), daemon=True
            )
            reader.start()
            try:
                while reader.is_alive() or latest:
                    if not ready.wait(timeout=12):
                        raise TimeoutError("Android screen capture stalled")
                    ready.clear()
                    if latest:
                        yield np.frombuffer(latest.pop(), np.uint8).reshape(960, 480, 3)
                if decoder.wait() or source.wait():
                    raise RuntimeError("Android screen capture failed")
            finally:
                # FFmpeg can block while flushing a full pipe on SIGTERM.
                decoder.kill()
                decoder.wait()
                reader.join()
                decoder.stdout.close()
        finally:
            source.terminate()
            source.wait()


def _read(pipe, latest, ready):
    size = 480 * 960 * 3
    while len(data := pipe.read(size)) == size:
        latest.append(data)
        ready.set()
    ready.set()
