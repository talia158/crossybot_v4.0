"""Log loading, simulation and evaluation shared by GUI and CLI."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .camera_model import Model


def adjusted_times(presses, gap_ms, shift_ms):
    """Delay only presses that violate the gap after the last adjusted press."""
    gap_ns = int(gap_ms) * 1_000_000
    shift_ns = int(shift_ms) * 1_000_000
    previous = None
    for press in presses:
        t = press["elapsed_ns"]
        if previous is not None:
            t = max(t, previous + gap_ns)
        previous = t
        yield (t + shift_ns) / 1e9


@dataclass
class RecordingLog:
    path: Path
    duration: float
    frames: list[dict]
    presses: list[dict]
    seconds: np.ndarray
    positions: np.ndarray
    video: Path | None

    @classmethod
    def load(cls, path: Path):
        data = json.loads(path.read_text())
        frames = data["frames"]
        seconds = np.array([f["elapsed_ns"] for f in frames]) / 1e9
        if np.any(np.diff(seconds) < 0):
            raise ValueError(f"Out of order frames in {path}")
        positions = np.array([f["position"] or [np.nan, np.nan] for f in frames], float).reshape(
            -1, 2
        )
        presses = sorted(data["keypresses"], key=lambda p: p["elapsed_ns"])
        video = path.with_suffix(".mp4")
        available = data.get("video") and frames and video.is_file()
        return cls(
            path,
            data["duration_ns"] / 1e9,
            frames,
            presses,
            seconds,
            positions,
            video if available else None,
        )

    @property
    def fit_count(self):
        """Stop at the final raw input so tuning delay never changes the sample."""
        if not self.presses:
            return 0
        last = self.presses[-1]["elapsed_ns"] / 1e9
        return int(np.searchsorted(self.seconds, last, side="right"))


@dataclass
class Motion:
    lanes: np.ndarray
    scenery: np.ndarray

    @property
    def tracked(self):
        return np.isfinite(self.scenery).all(axis=1)

    @classmethod
    def load(cls, path: Path, length: int):
        data = np.load(path, allow_pickle=False)
        if data.shape != (length, 3):
            raise ValueError("Expected one lane measurement and two scenery coordinates per frame")
        return cls(data[:, 0], data[:, 1:])


@dataclass
class Replay:
    times: list[float]
    player: np.ndarray
    camera: np.ndarray
    comparison: np.ndarray
    world: np.ndarray | None
    measured_world: np.ndarray | None
    status: dict[int, str]
    updates: np.ndarray


def simulate(
    log: RecordingLog, model: Model, motion: Motion | None, gap_ms=166, shift_ms=244
) -> Replay:
    """Keep retrospective diagnostics isolated from the causal player estimate."""
    times = list(adjusted_times(log.presses, gap_ms, shift_ms))
    inputs = (log.seconds, log.presses, times, log.positions)
    lanes = motion.lanes if motion is not None else None
    player, comparison, updates = model.predict_with_lane_scroll(*inputs, lanes)
    camera = comparison
    measured_world = world = None
    if motion is not None and motion.tracked[1:].any():
        player, camera, updates = model.predict_with_scenery(*inputs, motion.scenery, lanes)
        measured_world, world = model.world_measurements, model.world_prediction
    return Replay(
        times, player, camera, comparison, world, measured_world, model.press_status, updates
    )


def errors(actual, predicted):
    """Absolute error for valid observations. Each axis may have different gaps."""
    diff = np.abs(actual - predicted)
    return [axis[np.isfinite(axis)] for axis in diff.T]
