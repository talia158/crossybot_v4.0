# Traffic detector

Generate synthetic scenes, train YOLO11n on cars, trains and logs, or inspect an existing detector. Each command is independent. Run commands from this folder.

## Inspect a checkpoint

Use Python 3.12 with the packages in `requirements.txt`. The viewer defaults to `weights/expo.pt` when you have the original three-class checkpoint. Use `--weights path/to/best.pt` for any other trained checkpoint. The class order must be car, train, log.

```sh
python live.py --source latest
python live.py --source ../logs/char_pos_1798393672227294084.mp4
python live.py --source adb
```

The first two commands read v4 MP4 recordings, which have already been rotated and sheared. Add `--raw` for an untransformed 480 × 960 video. For live capture, open the game on a running Android emulator with `adb` and `ffmpeg` on your PATH. Add `--serial emulator-5554` to select a device. Control the game in the emulator.

Space pauses or resumes the display. Q or Escape closes it. Lower `--conf 0.8` to see less confident predictions. The header counts detections in the current frame. A model trained on synthetic scenes can mistake title graphics, the score or an empty rail crossing for traffic.

## Generate a test set

Only NumPy and OpenCV are needed for generation. No Expo server, browser or GPU is required.

```sh
python generate.py --count 64 --out dataset_test
```

This creates 64 training images and 16 separate validation images, paired YOLO labels, a relative-path `dataset.yaml` and two annotated previews, `train.jpg` and `val.jpg`. Increase `--count` for larger sets. Choose a fresh output folder and change `--seed` to generate different scenes. The default output directory is `dataset`.

The renderer projects textured meshes into a 480 × 960 orthographic view. A depth buffer records which instance is visible at each pixel. The same 14.5° rotation and centered shear apply to pixels and instance IDs. Boxes enclose the visible part of each object, with a single ID shared by all carriages of a train. The generated images omit the player and interface.

## Windows setup for the RTX 5060 Ti

In PowerShell, create a separate environment on the desktop.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

Use the [PyTorch installer](https://pytorch.org/get-started/locally/) to install a CUDA build of torch and torchvision for your GPU and driver with the same environment's Python. Then install the remaining dependencies and check CUDA.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -c "import torch; print(torch.cuda.get_device_name(0), torch.ones(1, device='cuda').item())"
```

### Training on the desktop

Only run this step when ready. The example uses the generated test set. Adjust the dataset path if using another folder.

```powershell
.\.venv\Scripts\python.exe train.py --data dataset_test/dataset.yaml --device 0 --epochs 5 --batch 8
```

The trainer looks for `weights/yolo11n.pt` and otherwise requests the standard YOLO11n base model through Ultralytics. Pass `--weights` to select a different starting checkpoint. The trainer prints the selected output path under `runs/`. Transfer the resulting `best.pt` back to the Mac for the viewer. A short run on the test set only checks the pipeline. Validate on separate gameplay clips before relying on detections.

## Credits

The vehicle and environment meshes, textures and camera calibration come from [Expo-Crossy-Road](https://github.com/talia158/Expo-Crossy-Road), based on Evan Bacon's project. The [original MIT notice](assets/LICENSE) is retained. Local checkpoints, recordings and generated datasets are excluded from Git.
