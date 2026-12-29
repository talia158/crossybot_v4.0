# Traffic detector

Generate synthetic scenes, train YOLO11n on cars and logs, or inspect an existing detector. Each command is independent. Run commands from this folder.

## Inspect a checkpoint

Use Python 3.12 with the packages in `requirements.txt`. Place your trained checkpoint at `weights/best.pt`. The viewer uses it for both live and replay detection. If it is absent, the viewer looks for the original `weights/expo.pt`. Use `--weights path/to/best.pt` for any other trained checkpoint. New checkpoints use `0 = car` and `1 = log`. The viewer also reads older checkpoints with `0 = car`, `1 = train` and `2 = log`, filtering out train predictions.

### Live emulator

With Android SDK Platform Tools and FFmpeg on your PATH, run this from the detector folder.

```sh
python live.py
```

This opens Crossy Road and a **LIVE** detector window. It reuses a running emulator or starts the `Small_Phone` AVD. The live stream uses 480 × 960 frames. Set the AVD display to 480 × 960 for native capture. Play directly in the emulator. The detector does not send keystrokes. Quitting the detector closes an emulator it started and leaves an existing emulator open.

Live Android detection uses threading by default. Run `python live.py --no-threaded` to disable it. Replays stay single-threaded. One worker processes the next live frame while the main thread displays the current result. The FPS counter measures frames processed over half-second intervals.

The live preview targets a 60 Hz cadence. It waits up to 5 ms for early frames and submits late ones immediately. On macOS, install the updated dependencies with `python -m pip install -r requirements.txt` to enable native window events. Replay timing follows the recording.

Use `--avd NAME` to start a different AVD, `--serial emulator-5554` to select a running emulator, or `--package NAME` to specify the installed game. Use `--source adb` to watch an existing Android screen without launching an app.

### Recorded video

```sh
python live.py --source latest
python live.py --source ../logs/char_pos_1798393672227294084.mp4
```

These commands open a **REPLAY** window. The first uses the newest v4 recording. Add `--raw` only for video that still needs rotation and shear.

Space pauses or resumes the display. Q or Escape closes it. Lower `--conf 0.8` to see less confident predictions. The header counts detections in the current frame. A model trained on synthetic scenes can mistake title graphics, the score or an empty rail crossing for traffic.

## Generate a test set

Only NumPy and OpenCV are needed for generation. No Expo server, browser or GPU is required.

```sh
python generate.py --count 64 --out dataset_cars_logs
```

This creates 64 training images and 16 separate validation images, paired YOLO labels, a relative-path `dataset.yaml` and two annotated previews, `train.jpg` and `val.jpg`. Increase `--count` for larger sets. Choose a fresh output folder and change `--seed` to generate different scenes. The default output directory is `dataset`.

Generate a fresh dataset when migrating from three classes. The trainer rejects old three-class manifests. Editing the old YAML alone would incorrectly label trains as logs.

The renderer projects textured meshes into a 480 × 960 orthographic view. A depth buffer records which instance is visible at each pixel. The same 14.5° rotation and centered shear apply to pixels and instance IDs. Boxes enclose each visible object. Both truck variants belong to the car class. Trains appear on rail crossings as unlabeled background. They can obscure cars and logs, but never get their own boxes. The generated images omit the player and interface.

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
.\.venv\Scripts\python.exe train.py --data dataset_cars_logs/dataset.yaml --device 0 --epochs 5 --batch 8
```

The trainer looks for `weights/yolo11n.pt` and otherwise requests the standard YOLO11n base model through Ultralytics. Pass `--weights` to select a different starting checkpoint. The trainer prints the selected output path under `runs/`. Transfer the resulting `best.pt` back to the Mac for the viewer. A short run on the test set only checks the pipeline. Validate on separate gameplay clips before relying on detections.

## Credits

The vehicle and environment meshes, textures and camera calibration come from [Expo-Crossy-Road](https://github.com/talia158/Expo-Crossy-Road), based on Evan Bacon's project. The [original MIT notice](assets/LICENSE) is retained. Local checkpoints, recordings and generated datasets are excluded from Git.
