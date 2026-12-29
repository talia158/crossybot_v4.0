"""Fine-tune YOLO11n on the generated scenes and validate on separate images."""

import argparse
from pathlib import Path

import torch
import yaml
from common import NAMES
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("dataset/dataset.yaml"))
    parser.add_argument(
        "--weights",
        default="weights/yolo11n.pt" if Path("weights/yolo11n.pt").is_file() else "yolo11n.pt",
        help="Starting model or local checkpoint",
    )
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else None)
    parser.add_argument("--name", default="traffic")
    args = parser.parse_args()
    if not args.data.is_file():
        parser.error("Missing dataset. Run python generate.py first.")
    if args.epochs < 1 or args.batch < 1:
        parser.error("Epochs and batch size must be positive.")
    # Old datasets used class 1 for trains. Never reinterpret those labels as logs.
    names = yaml.safe_load(args.data.read_text()).get("names")
    if names != list(NAMES) and names != dict(enumerate(NAMES)):
        parser.error(
            "Expected [car, log]. Generate a fresh dataset with generate.py --out dataset_cars_logs."
        )
    model = YOLO(args.weights)
    model.train(
        data=str(args.data.resolve()),
        project=str(Path("runs").resolve()),
        name=args.name,
        device=args.device,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=480,
        workers=0,
        optimizer="AdamW",
        lr0=0.0003,
        warmup_epochs=0.5,
        # Preserve the fixed viewing angle and the lane scale.
        mosaic=0,
        scale=0.1,
        translate=0.04,
        fliplr=0.5,
        seed=42,
        amp=False,
        plots=False,
    )
    print("Best weights:", model.trainer.best)


if __name__ == "__main__":
    main()
