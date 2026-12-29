"""Display YOLO detections from an Android stream or a rectified v4 replay."""

import argparse
import time
from contextlib import closing
from pathlib import Path

import cv2
import numpy as np
import torch
from common import COLORS, NAMES, rectify
from stream import android_frames
from ultralytics import YOLO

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


def overlay(image, boxes, fps):
    height, width = image.shape[:2]
    counts = np.zeros(len(NAMES), int)
    font = cv2.FONT_HERSHEY_SIMPLEX
    for x0, y0, x1, y1, confidence, category in boxes:
        category = int(category)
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
    for i, name in enumerate(NAMES):
        cv2.putText(
            view,
            f"{name.upper()} {counts[i]}",
            (14 + i * 115, 31),
            font,
            0.57,
            COLORS[i],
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
    parser.add_argument("--source", default="adb", help="adb, latest, or a video path")
    parser.add_argument("--serial", help="ADB device if more than one is connected")
    parser.add_argument(
        "--weights",
        type=Path,
        default=Path("weights/expo.pt"),
        help="Three-class YOLO checkpoint",
    )
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else None)
    parser.add_argument("--conf", type=float, default=0.8)
    parser.add_argument(
        "--raw", action="store_true", help="Apply the capture transform to a raw video"
    )
    parser.add_argument("--limit", type=int, help="Stop after this many frames")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--snapshot", type=Path, help="Save the busiest annotated frame")
    args = parser.parse_args()
    if not 0 <= args.conf <= 1 or (args.limit is not None and args.limit < 1):
        parser.error("Use a positive limit and confidence between zero and one.")
    weights = args.weights
    if not weights.is_file():
        parser.error("Pass --weights with a local three-class checkpoint.")
    android = args.source == "adb"
    if android:
        frames = android_frames(args.serial)
    else:
        path = Path(args.source)
        if args.source == "latest":
            path = max(Path("../logs").glob("char_pos_*.mp4"), default=None)
        if not path or not path.is_file():
            parser.error("No replay found. Pass --source path/to/video.mp4")
        frames = video_frames(path, not args.headless)
        print("Replay", path)
    model = YOLO(weights)
    if model.names != dict(enumerate(NAMES)):
        parser.error(f"Expected {NAMES}, got {model.names}")
    print("Using", weights, flush=True)
    totals = np.zeros(len(NAMES), int)
    count = 0
    peak = -1
    fps = 0
    previous = time.perf_counter()
    try:
        with closing(frames):
            for frame in frames:
                # v4 recordings already went through the camera transform once.
                if android or args.raw:
                    frame = rectify(frame)
                elif not frame.flags.writeable:
                    frame = frame.copy()
                result = model.predict(
                    frame, imgsz=480, conf=args.conf, device=args.device, verbose=False
                )[0]
                boxes = result.boxes.data.cpu().numpy()
                now = time.perf_counter()
                rate = 1 / max(now - previous, 1e-6)
                fps = 0.85 * fps + 0.15 * rate if count else rate
                previous = now
                view, counts = overlay(frame, boxes, fps)
                totals += counts
                count += 1
                if args.snapshot and len(boxes) > peak:
                    peak = len(boxes)
                    snapshot = view
                if not args.headless:
                    if count == 1:
                        cv2.namedWindow(TITLE, cv2.WINDOW_NORMAL)
                        cv2.resizeWindow(TITLE, 380, round(380 * view.shape[0] / view.shape[1]))
                    cv2.imshow(TITLE, view)
                    key = cv2.waitKey(1) & 255
                    if key == 32:
                        key = cv2.waitKey(0) & 255
                    if (
                        key in (27, ord("q"))
                        or cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) < 1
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
