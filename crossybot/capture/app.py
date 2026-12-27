"""Focus Detections. Space records or saves, arrows move, Q ends a take, X quits."""

import argparse
import math
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Empty

import cv2
import numpy as np
from PIL import Image

from ..character_tracker import detect_player, draw_player
from .android import FrameStream, connect, launch, send_direction
from .recording import Recording

try:
    import AppKit as Cocoa
    import objc
except ImportError:
    Cocoa = None

ROTATE_DEG = 14.5
SHEAR_DEG = ROTATE_DEG
WINDOW = "Detections"
ARROWS = {126: "up", 125: "down", 123: "left", 124: "right"}


def transform_frame(
    frame: np.ndarray, shift_x: int = 0, shear_deg: float = SHEAR_DEG
) -> np.ndarray:
    """Rotate and shear into the coordinate system used by the 480×960 calibration."""
    h, w = frame.shape[:2]
    # Both passes interpolate channels independently, preserving BGR order.
    rotated = Image.fromarray(frame).rotate(
        ROTATE_DEG,
        resample=Image.Resampling.BILINEAR,
        center=(w / 2, h / 2),
    )
    shear = math.tan(math.radians(shear_deg))
    # Pillow maps output to input, so positive shift_x moves the image left.
    transformed = rotated.transform(
        (w, h),
        Image.Transform.AFFINE,
        (1, -shear, shear * h / 2 + shift_x, 0, 1, 0),
        resample=Image.Resampling.BILINEAR,
    )
    return np.array(transformed)


def ask_to_save():
    alert = Cocoa.NSAlert.alloc().init()
    alert.setMessageText_("Save this recording?")
    alert.setInformativeText_("Yes saves the JSON log and video. No discards this recording.")
    alert.addButtonWithTitle_("Yes")
    alert.addButtonWithTitle_("No")
    return alert.runModal() == Cocoa.NSAlertFirstButtonReturn


def handle_key(event, window, recording, send):
    # Only key-down events delivered to this app's focused viewer.
    if event.window() != window or not window.isKeyWindow() or event.isARepeat():
        return None
    timestamp = round(event.timestamp() * 1_000_000_000)
    code = event.keyCode()
    if code == 49:  # Space
        recording.toggle(timestamp)
    elif code in ARROWS:
        direction = ARROWS[code]
        recording.press(timestamp, direction)
        send(direction)
    else:
        key = event.charactersIgnoringModifiers().lower()
        if key in ("q", "x"):
            return key, timestamp
    return None


def pump_events(app, window, recording, send):
    # OpenCV waitKey discards NSEvent timestamps. Process only this
    # application's Cocoa queue, leaving clicks and focus changes to Cocoa.
    while True:
        event = app.nextEventMatchingMask_untilDate_inMode_dequeue_(
            Cocoa.NSEventMaskAny, Cocoa.NSDate.distantPast(), Cocoa.NSDefaultRunLoopMode, True
        )
        if event is None:
            break
        if event.type() == Cocoa.NSEventTypeKeyDown and event.window() == window:
            action = handle_key(event, window, recording, send)
            if action is not None:
                return action
        else:
            app.sendEvent_(event)
    app.updateWindows()
    return None if window.isVisible() else ("close", time.monotonic_ns())


def collect(stream, recording):
    cv2.namedWindow(WINDOW)
    app = Cocoa.NSApplication.sharedApplication()
    window = next(w for w in app.windows() if w.title() == WINDOW)
    print(__doc__)
    # Serialize ADB taps without blocking the window or altering key times.
    with ThreadPoolExecutor(max_workers=1) as worker:

        def send(direction):
            worker.submit(send_direction, stream.serial, direction)

        while True:
            with objc.autorelease_pool():
                action = pump_events(app, window, recording, send)
                if action is not None:
                    key, timestamp = action
                    if key == "close":
                        return False
                    if recording.start is not None:
                        # Keep draining the decoder without buffering video during the prompt.
                        stream.pause()
                        try:
                            recording.finish(timestamp, ask_to_save())
                        finally:
                            stream.paused = False
                    if key == "x":
                        return True
                    continue
                try:
                    timestamp, raw = stream.frames.get(timeout=0.005)
                except Empty:
                    if not stream.reader.is_alive():
                        raise RuntimeError("Video reader stopped") from None
                    continue
                frame = transform_frame(raw)
                player = detect_player(frame)
                recording.sample(timestamp, player, frame)
                if player:
                    draw_player(frame, player)
                active = recording.start is not None
                cv2.putText(
                    frame,
                    "REC   Q: finish   X: quit" if active else "Space: record   X: quit",
                    (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 0, 255) if active else (255, 255, 255),
                    2,
                )
                cv2.imshow(WINDOW, frame)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--avd", default="Small_Phone", help="AVD to start when none is running")
    parser.add_argument("--serial", help="Target a running emulator, e.g. emulator-5554")
    parser.add_argument("--package", help="Game package (auto-detected by default)")
    parser.add_argument("--output", type=Path, default=Path("logs"))
    args = parser.parse_args()
    if sys.platform != "darwin":
        parser.error(
            "Capture requires macOS. Replay and the synthetic demo run on other platforms."
        )
    if Cocoa is None:
        parser.error("Install the macOS capture dependencies with pip install '.[capture]'")
    serial, emulator = connect(args.avd, args.serial)
    quit_emulator = False
    try:
        launch(serial, args.package)
        recording = Recording(args.output)
        stream = FrameStream(serial)
        try:
            quit_emulator = collect(stream, recording)
        finally:
            stopped = time.monotonic_ns()
            stream.stop()
            recording.save(stopped)
    finally:
        cv2.destroyAllWindows()
        if emulator is not None:
            emulator.terminate()
        elif quit_emulator:
            subprocess.run(["adb", "-s", serial, "emu", "kill"], check=True, timeout=5)


if __name__ == "__main__":
    main()
