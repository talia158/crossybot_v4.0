"""Read the most recent Android frame, dropping stale frames during inference."""

import subprocess
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np

WIDTH, HEIGHT = 480, 960
FRAME_SHAPE = (HEIGHT, WIDTH, 3)


def prefetch(frames):
    """Overlap a single inference with display. Never queue a backlog of predictions."""
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="detector") as worker:
        pending = worker.submit(next, frames, None)
        while (item := pending.result()) is not None:
            pending = worker.submit(next, frames, None)
            yield item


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
        f"--size={WIDTH}x{HEIGHT}",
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
        f"scale={WIDTH}:{HEIGHT}",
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
                        yield np.frombuffer(latest.pop(), np.uint8).reshape(FRAME_SHAPE)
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
    size = WIDTH * HEIGHT * 3
    while len(data := pipe.read(size)) == size:
        latest.append(data)
        ready.set()
    ready.set()
