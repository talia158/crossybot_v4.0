"""Generate car and log training and validation scenes with visible-pixel boxes."""

import argparse
import random
from pathlib import Path

import cv2
import numpy as np

if __package__:
    from .common import COLORS, NAMES, rectify
    from .scene import HEIGHT, WIDTH, Scene
else:
    from common import COLORS, NAMES, rectify
    from scene import HEIGHT, WIDTH, Scene

CAR, LOG = NAMES.index("car"), NAMES.index("log")

CARS = [
    "police_car",
    "blue_car",
    "blue_truck",
    "green_car",
    "orange_car",
    "purple_car",
    "red_truck",
    "taxi",
]
LANES = ["grass"] * 9 + ["road"] * 6 + ["water"] * 5 + ["rail"] * 2


def sample(rng):
    scene = Scene()
    classes = []
    lanes = LANES.copy()
    rng.shuffle(lanes)
    phase = rng.uniform(-0.5, 0.5)
    for row, terrain in enumerate(lanes):
        z = row - 10 + phase
        direction = rng.choice([-1, 1])
        if terrain == "grass":
            scene.place(
                "environment/grass",
                (0, 0, z),
                texture=("light-grass", "dark-grass")[row % 2],
            )
            for x in rng.sample(range(-5, 6), rng.randint(0, 5)):
                item = rng.choice(["tree", "tree", "boulder"])
                variant = rng.randrange(4 if item == "tree" else 2)
                scene.place(f"environment/{item}/{variant}", (x, 0.4, z))
        elif terrain == "rail":
            scene.place("environment/railroad", (0, 0, z))
            if rng.random() < 0.6:
                # Instance 0 keeps trains visible and occluding, without a YOLO label.
                x = rng.uniform(-12, 3) * direction
                for part in ("front", "middle", "middle", "back"):
                    scene.place(
                        f"vehicles/train/{part}",
                        (x, 0.4, z + 0.1),
                        2 if direction < 0 else 0,
                        instance=0,
                    )
                    x += direction * (5 if part == "front" else 4.5)
        else:
            road = terrain == "road"
            if road:
                scene.place(
                    "environment/road",
                    (0, 0, z),
                    texture=rng.choice(["blank-texture", "stripes-texture"]),
                )
            else:
                scene.place("environment/river", (0, 0, z))
            if rng.random() < 0.16:
                continue
            x = rng.uniform(-6, -1)
            while x < 6:
                classes.append(CAR if road else LOG)
                if road:
                    scene.place(
                        "vehicles/" + rng.choice(CARS),
                        (x, 0.25, z),
                        direction,
                        instance=len(classes),
                    )
                else:
                    scene.place(
                        f"environment/log/{rng.randrange(4)}",
                        (x, -0.1, z),
                        instance=len(classes),
                    )
                x += rng.uniform(3.5 if road else 4.2, 7)

    # Rectify the completed instance buffer so clipped objects and occlusions
    # contribute only their visible pixels.
    ids = rectify(scene.ids, mask=True)
    boxes = []
    for index, cls in enumerate(classes, start=1):
        x, y, w, h = cv2.boundingRect(cv2.compare(ids, index, cv2.CMP_EQ))
        if min(w, h) >= 6 and w * h >= 200:
            boxes.append((cls, x, y, w, h))
    return rectify(scene.image), boxes


def generate(folder, count, seed):
    folder.mkdir(parents=True, exist_ok=False)
    for split, total in [("train", count), ("val", max(4, count // 4))]:
        rng = random.Random(f"{seed}-{split}")
        images = folder / "images" / split
        labels = folder / "labels" / split
        images.mkdir(parents=True)
        labels.mkdir(parents=True)
        counts = np.zeros(len(NAMES), int)
        for i in range(total):
            image, boxes = sample(rng)
            if not cv2.imwrite(str(images / f"{i:05}.png"), image):
                raise OSError("Could not save dataset image")
            rows = []
            for cls, x, y, w, h in boxes:
                counts[cls] += 1
                rows.append(
                    f"{cls} {(x + w / 2) / WIDTH:.6f} {(y + h / 2) / HEIGHT:.6f} {w / WIDTH:.6f} {h / HEIGHT:.6f}\n"
                )
                if i == 0:
                    cv2.rectangle(image, (x, y), (x + w - 1, y + h - 1), COLORS[cls], 2)
                    cv2.putText(
                        image,
                        NAMES[cls],
                        (x + 2, y + 15),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        COLORS[cls],
                        1,
                        cv2.LINE_AA,
                    )
            (labels / f"{i:05}.txt").write_text("".join(rows))
            if i == 0:
                cv2.imwrite(str(folder / f"{split}.jpg"), image)
        print(split, total, "images", dict(zip(NAMES, counts.tolist(), strict=True)), flush=True)
        if not counts.all():
            raise ValueError("Some classes missing. Generate more scenes.")
    (folder / "dataset.yaml").write_text(
        f"train: images/train\nval: images/val\nnames: [{', '.join(NAMES)}]\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("dataset"))
    parser.add_argument(
        "--count",
        type=int,
        default=64,
        help="Training images, plus 25%% for validation",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.count < 4 or args.out.exists():
        parser.error("Use --count >= 4 and a new --out directory.")
    generate(args.out, args.count, args.seed)
