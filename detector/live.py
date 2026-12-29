"""Display YOLO detections from an Android stream or a rectified v4 replay."""

import argparse
import time
from contextlib import ExitStack, closing
from pathlib import Path

import cv2
import numpy as np
import torch
from common import COLORS, NAMES, detection_classes, rectify
from emulator import running_game
from preview import LivePreview
from stream import android_frames, prefetch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "weights"
TITLE = "Crossybot | Traffic detector"
INK = (42, 30, 19)


def video_frames(path, pace):
    video = cv2.VideoCapture(str(path))
    last_pts = None
    previous = time.perf_counter()
    try:
        while True:
            ok, frame = video.read()
            if not ok:
                return
            pts = video.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if pace and last_pts is not None:
                time.sleep(max(0, min(pts - last_pts, 0.5) - (time.perf_counter() - previous)))
            last_pts = pts
            previous = time.perf_counter()
            yield frame
    finally:
        video.release()


def overlay(image, boxes, fps, class_ids):
    # Enlarge only the preview so the labels and counts remain legible.
    if image.shape[1] < 480:
        scale = 480 / image.shape[1]
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
        boxes = boxes.copy()
        boxes[:, :4] *= scale
    height, width = image.shape[:2]
    counts = np.zeros(len(NAMES), int)
    font = cv2.FONT_HERSHEY_SIMPLEX
    for x0, y0, x1, y1, confidence, category in boxes:
        if int(category) not in class_ids:
            continue
        category = class_ids.index(int(category))
        counts[category] += 1
        color = COLORS[category]
        label = f"{NAMES[category]} {confidence:.0%}"
        x, y = int(x0), int(y0)
        cv2.rectangle(image, (x, y), (int(x1), int(y1)), color, 2, cv2.LINE_AA)
        w = cv2.getTextSize(label, font, 0.5, 1)[0][0] + 10
        x = min(x, width - w)
        y = min(y, height - 22)
        cv2.rectangle(image, (x, y), (x + w, y + 21), color, -1)
        cv2.putText(image, label, (x + 5, y + 15), font, 0.5, INK, 1, cv2.LINE_AA)

    view = cv2.copyMakeBorder(image, 48, 0, 0, 0, cv2.BORDER_CONSTANT, value=INK)
    for category, name in enumerate(NAMES):
        cv2.putText(
            view,
            f"{name.upper()} {counts[category]}",
            (14 + category * 170, 31),
            font,
            0.57,
            COLORS[category],
            2,
            cv2.LINE_AA,
        )
    cv2.putText(
        view,
        f"{fps:.0f} FPS",
        (width - 100, 31),
        font,
        0.55,
        (250, 250, 250),
        1,
        cv2.LINE_AA,
    )
    return view, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        default="emulator",
        help="emulator (default), adb (attach only), latest, or a video path",
    )
    parser.add_argument(
        "--avd", default="Small_Phone", help="AVD to start if no emulator is running"
    )
    parser.add_argument("--package", help="Android package to open (auto-detected by default)")
    parser.add_argument("--serial", help="ADB device if more than one is connected")
    parser.add_argument(
        "--weights",
        type=Path,
        default=WEIGHTS / "best.pt" if (WEIGHTS / "best.pt").is_file() else WEIGHTS / "expo.pt",
        help="YOLO checkpoint (defaults to weights/best.pt, then weights/expo.pt)",
    )
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else None)
    parser.add_argument("--conf", type=float, default=0.8)
    parser.add_argument(
        "--raw", action="store_true", help="Apply the capture transform to a raw video"
    )
    parser.add_argument("--limit", type=int, help="Stop after this many frames")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument(
        "--threaded",
        action=argparse.BooleanOptionalAction,
        help="Overlap inference with display (enabled by default for live Android streams)",
    )
    parser.add_argument("--snapshot", type=Path, help="Save the busiest annotated frame")
    args = parser.parse_args()
    if not 0 <= args.conf <= 1 or (args.limit is not None and args.limit < 1):
        parser.error("Use a positive limit and confidence between zero and one.")
    live = args.source in ("emulator", "adb")
    if args.threaded is None:
        args.threaded = live
    if args.threaded and not live:
        parser.error("--threaded is for live Android streams only.")
    weights = args.weights
    if not weights.is_file():
        parser.error("Pass --weights with a local YOLO checkpoint.")
    model = YOLO(weights)
    try:
        class_ids = detection_classes(model.names)
    except ValueError as error:
        parser.error(str(error))
    print("Using", weights, flush=True)
    with ExitStack() as stack:
        if live:
            serial = args.serial
            if args.source == "emulator":
                serial = stack.enter_context(running_game(args.avd, serial, args.package))
            title = f"{TITLE} | LIVE | {serial or 'ADB'}"
            frames = android_frames(serial)
            raw = True
        else:
            path = Path(args.source)
            if args.source == "latest":
                path = max((ROOT.parent / "logs").glob("char_pos_*.mp4"), default=None)
            if not path or not path.is_file():
                parser.error("No replay found. Pass --source path/to/video.mp4")
            title = f"{TITLE} | REPLAY | {path.name}"
            frames = video_frames(path, not args.headless)
            raw = args.raw
        print(title, flush=True)
        stack.enter_context(closing(frames))
        predictions = stack.enter_context(closing(detect(model, frames, raw, args, class_ids)))
        if args.threaded:
            predictions = stack.enter_context(closing(prefetch(predictions)))
        preview = LivePreview(title) if live and not args.headless else None
        display(predictions, title, args, class_ids, preview)


def detect(model, frames, raw, args, class_ids):
    for frame in frames:
        # v4 recordings already went through the camera transform once.
        if raw:
            frame = rectify(frame)
        elif not frame.flags.writeable:
            frame = frame.copy()
        result = model.predict(
            frame,
            imgsz=480,
            conf=args.conf,
            classes=class_ids,
            device=args.device,
            verbose=False,
        )[0]
        boxes = result.boxes.data.cpu().numpy()
        yield frame, boxes


def display(predictions, title, args, class_ids, preview=None):
    totals = np.zeros(len(NAMES), int)
    count = 0
    peak = -1
    fps = 0.0
    window_start = None
    window_frames = 0
    try:
        for frame, boxes in predictions:
            now = time.perf_counter()
            # Count frames over elapsed time so bursts after a stall don't inflate FPS.
            if window_start is None:
                window_start = now
                window_frames = count
            elif now - window_start >= 0.5:
                fps = (count - window_frames) / (now - window_start)
                window_start = now
                window_frames = count
            view, counts = overlay(frame, boxes, fps, class_ids)
            if count == 0:
                print(
                    f"Receiving {frame.shape[1]} × {frame.shape[0]} frames. Detection is running.",
                    flush=True,
                )
            totals += counts
            count += 1
            if args.snapshot and len(boxes) > peak:
                peak = len(boxes)
                snapshot = view
            if not args.headless:
                if count == 1:
                    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
                    cv2.resizeWindow(title, 380, round(380 * view.shape[0] / view.shape[1]))
                if preview is not None:
                    visible, paused = preview.show(view)
                    if paused:
                        window_start = None
                    if not visible:
                        break
                else:
                    cv2.imshow(title, view)
                    key = cv2.waitKey(1) & 255
                    if key == 32:
                        key = cv2.waitKey(0) & 255
                        window_start = None
                    if (
                        key in (27, ord("q"))
                        or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1
                    ):
                        break
            if args.limit and count >= args.limit:
                break
    finally:
        if not args.headless:
            cv2.destroyAllWindows()
    if not count:
        raise RuntimeError("No decodable frames")
    if args.snapshot and not cv2.imwrite(str(args.snapshot), snapshot):
        raise OSError(f"Cannot write {args.snapshot}")
    print(count, "frames", dict(zip(NAMES, totals.tolist(), strict=True)))


if __name__ == "__main__":
    main()
