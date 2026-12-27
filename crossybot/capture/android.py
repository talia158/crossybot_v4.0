"""Select one Android emulator and stream its screen over ADB."""

import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from queue import Empty, Full, Queue

import numpy as np

WIDTH, HEIGHT = 480, 960
DPAD = {"up": 19, "down": 20, "left": 21, "right": 22}


def emulators():
    output = subprocess.check_output(["adb", "devices"], text=True)
    devices = []
    for line in output.splitlines():
        fields = line.split()
        if len(fields) >= 2 and fields[0].startswith("emulator-") and fields[1] == "device":
            devices.append(fields[0])
    return devices


def connect(avd: str, serial: str | None):
    """Reuse an emulator or own the lifetime of a newly started one."""
    devices = emulators()
    if serial:
        if serial not in devices:
            raise RuntimeError(f"Emulator {serial} is unavailable")
        return serial, None
    if len(devices) > 1:
        raise RuntimeError("Multiple emulators detected. Select one with --serial.")
    if devices:
        return devices[0], None
    sdk = (
        os.getenv("ANDROID_HOME")
        or os.getenv("ANDROID_SDK_ROOT")
        or Path.home() / "Library/Android/sdk"
    )
    binary = shutil.which("emulator") or Path(sdk) / "emulator/emulator"
    process = subprocess.Popen(
        [str(binary), "-avd", avd, "-no-audio", "-no-boot-anim", "-no-snapshot-load"]
    )
    try:
        for _ in range(60):
            if process.poll() is not None:
                raise RuntimeError(f"Could not start AVD {avd}")
            for device in emulators():
                boot = subprocess.run(
                    ["adb", "-s", device, "shell", "getprop", "sys.boot_completed"],
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                if boot.stdout.strip() == "1":
                    return device, process
            time.sleep(2)
        raise TimeoutError("Emulator did not boot within two minutes")
    except BaseException:
        process.terminate()
        raise


def launch(serial, package):
    adb = ["adb", "-s", serial, "shell"]
    if not package:
        raw = subprocess.check_output([*adb, "pm", "list", "packages"], text=True)
        matches = [s.removeprefix("package:") for s in raw.splitlines() if "crossy" in s.lower()]
        if len(matches) != 1:
            raise RuntimeError("Specify the installed game with --package.")
        package = matches[0]
    subprocess.run(
        [*adb, "monkey", "-p", package, "-c", "android.intent.category.LAUNCHER", "1"],
        check=True,
        timeout=10,
    )


def send_direction(serial, direction):
    try:
        subprocess.run(
            ["adb", "-s", serial, "shell", "input", "keyevent", str(DPAD[direction])],
            check=True,
            timeout=3,
        )
    except subprocess.SubprocessError as error:
        print(f"ADB input failed: {error}", file=sys.stderr)


class FrameStream:
    """Restart screenrecord after its time limit. Bound latency on slow machines."""

    def __init__(self, serial):
        self.serial = serial
        self.frames = Queue(maxsize=12)
        self.paused = False
        self.done = threading.Event()
        self.source = None
        self.decoder = None
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()

    def _read(self):
        while not self.done.is_set():
            self.source = subprocess.Popen(
                [
                    "adb",
                    "-s",
                    self.serial,
                    "exec-out",
                    "screenrecord",
                    "--output-format=h264",
                    f"--size={WIDTH}x{HEIGHT}",
                    "/dev/stdout",
                ],
                stdout=subprocess.PIPE,
            )
            try:
                self.decoder = subprocess.Popen(
                    [sys.executable, "-m", "crossybot.capture.decode"],
                    stdin=self.source.stdout,
                    stdout=subprocess.PIPE,
                )
                self.source.stdout.close()
                try:
                    self._consume()
                finally:
                    self.decoder.stdout.close()
                    self.decoder.terminate()
                    self.decoder.wait()
            finally:
                self.source.terminate()
                self.source.wait()
            self.done.wait(0.2)

    def _consume(self):
        size = HEIGHT * WIDTH * 3
        while not self.done.is_set():
            data = self.decoder.stdout.read(size)
            if len(data) != size:
                return
            if not self.paused:
                frame = np.frombuffer(data, np.uint8).reshape(HEIGHT, WIDTH, 3)
                try:
                    self.frames.put_nowait((time.monotonic_ns(), frame))
                except Full:
                    # The event clock stays valid even if a frame is dropped.
                    continue

    def pause(self):
        self.paused = True
        while True:
            try:
                self.frames.get_nowait()
            except Empty:
                return

    def stop(self):
        self.done.set()
        for child in (self.source, self.decoder):
            if child is not None:
                child.terminate()
        self.reader.join(timeout=3)
