# Crossybot · Camera motion and player tracking

When the player moves left on screen, how much of that motion came from the player and how much came from the camera?

Crossybot estimates both from Crossy Road recordings. It tracks static landmarks, removes camera motion from the player's detected position, and predicts the next hop in world coordinates. A synchronized viewer lets you inspect the frames where the prediction drifts.

![The trajectory inspector showing measured and predicted world coordinates, directional inputs, and a synchronized frame from the geometric demo](docs/preview.png)

*The demo hides the target for nine frames during a rightward hop. Around 3.6 seconds the blue measurements disappear while the orange prediction continues.*

## Try it locally

Use Python 3.10+ and a desktop Matplotlib backend for the viewer. The generated example runs without Android, game footage or model weights.

```sh
git clone https://github.com/talia158/crossybot_v4.0.git
cd crossybot_v4.0
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
crossy-demo
crossy-evaluate logs/char_pos_*.json
crossy-view
```

The demo writes a nine-second MP4 and a matching JSON file. The evaluator runs headlessly. The viewer opens the newest recording and analyzes its video in a background process.

1. Choose **World XY** and scrub to frame 110 to see the prediction during the dropout.
2. Choose **Show camera** and **Draw rectangle**. Drag around a static landmark on the first frame. Scrub forward to compare the cyan scenery track with the pink camera simulation.
3. Adjust **Key shift**, **Min gap** or **Model controls** to see how timing affects the fit. **Save settings** writes a separate file beside the log. The evaluator always uses the defaults.

## How it works

| Stage | Implementation | Design choice |
| --- | --- | --- |
| Capture | [Recorder](crossybot/capture/recording.py) · [Detector](crossybot/character_tracker.py) | Record input and frame times on the same monotonic clock. Store video presentation timestamps for exact seeking, including irregular frame intervals. |
| Estimate camera translation | [Scenery tracker](crossybot/scenery.py) | Track Shi–Tomasi corners near grass with pyramidal Lucas–Kanade flow. Check matches in both directions and require a majority spread over at least 80 pixels. |
| Separate player motion | [Character model](crossybot/character_model.py) | Undo camera translation and the horizontal component of forward travel. Predict eased, overlapping hops and use observations to correct subsequent frames. |
| Diagnose drift | [Camera model](crossybot/camera_model.py) · [Lane grid](crossybot/lane_grid.py) | Compare scenery motion with a horizontal follow simulation and an independent vertical estimate from repeating lane edges. |
| Inspect and score | [Replay](crossybot/replay.py) · [Viewer](crossybot/ui/viewer.py) | Join video and detections by timestamp. The viewer and command-line evaluator share the simulation code. |

**Why use a keyframe?** Summing tiny frame-to-frame errors can move a stationary landmark several pixels over a run. The tracker measures displacement from one reference until travel reaches 85 px or too few matches remain. A weak consensus produces a gap. The camera model bridges that gap for display, and the player estimator skips the observation.

**What is causal?** The player model emits a prediction before applying that frame's detection. Missing detections leave the prediction running. The separate camera diagnostic can look ahead to classify a blocked move and uses sparse player corrections. Logs without video still open in the viewer with this limited horizontal replay.

## Validation

The [integration test](tests/test_pipeline.py) encodes and decodes 270 synthetic frames, checks camera translation against a known trajectory within 0.5 px, and verifies that no player updates occur during the dropout. The demo provides its own target coordinates and uses the same hop law as the predictor. It tests the pipeline, including video compression and synchronization, separately from sprite detection.

On five local gameplay recordings with Python 3.12 and OpenCV 5.1, the default parameters produced the following **mean absolute errors in pixels**. Each valid frame has equal weight.

| Recordings | Player frames | Camera frames | Player X | Player Y | Camera X | Camera Y |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Four calibration runs | 4,189 | 4,265 | 0.627 | 0.845 | 0.485 | 0.144 |
| Later run, unchanged parameters | 493 | 496 | 1.079 | 1.627 | 7.133 | 3.103 |

Scoring ends at the final recorded key-down and excludes scenery gaps. Player error compares the prediction with detected feet where visible. Camera error measures disagreement with tracked scenery. Neither reference is game-engine ground truth.

The later run illustrates why both metrics matter. Frequent player corrections kept the screen prediction close while the horizontal camera simulation disagreed with the scenery by over seven pixels on average. The original gameplay recordings stay local. Run `crossy-evaluate` on your own files to produce the same report format.

## Record gameplay on macOS

Capture uses AppKit for key-down timestamps. Install Android SDK Platform Tools, put `adb` on your PATH, and install the game on an Android Virtual Device. The collector reuses a single running emulator or starts the requested AVD. Set `ANDROID_HOME` if the SDK is outside the default location.

```sh
python -m pip install -e '.[capture]'
crossy-collect --avd Small_Phone
```

Use `--serial emulator-5554` to select among running emulators and `--package` if package detection is ambiguous. Control the game directly in the emulator. Focus **Detections** to use these local recording controls. The collector only timestamps arrows pressed in its own window.

| Control | Action |
| --- | --- |
| Space | Start a recording or save the current take |
| Arrow keys | Mark a direction and timestamp in the recording without moving the player |
| Q | Choose whether to save or discard the take |
| Close window | Save the active take and leave a previously running emulator open |
| X | Quit and shut down the selected emulator, including a reused one |

The detector is calibrated for one character palette and a rotated, sheared 480 × 960 daytime view. Other skins, lighting and screen geometries may require recalibration. The estimator assumes translation and needs enough visible stationary landmarks.

Existing `char_pos_*.json` and matching MP4 pairs can be opened directly with `crossy-view path/to/recording.json`. The original script entry points [char_pos_data_collection.py](char_pos_data_collection.py) and [visualize_char_pos.py](visualize_char_pos.py) are also available.

## Development

```sh
python -m pip install -e '.[dev]'
ruff check .
ruff format --check .
python -m unittest discover -v
```

The test suite generates temporary recordings. OpenCV analysis and PyAV playback run in separate processes to avoid loading incompatible FFmpeg libraries together on macOS.
