"""Scenery-based character tracking and independent camera replay diagnostics."""

import numpy as np

from .camera_axes import HorizontalModel
from .character_model import LANE_PITCH, CharacterModel, to_screen, to_world

# Fitted to scenery motion in the transformed 480x960 recordings.
# Key, label, initial value, minimum, maximum, slider increment.
PARAMETERS = [
    ("tile_x", "X step (px)", 59, 1, 120, 0.25),
    ("ease_x_ms", "X hop (ms)", 315, 1, 1000, 1),
    ("gain_x", "X gain", 0.75, 0, 1, 0.01),
    ("start_x", "Starting X (px)", 321, 0, 479, 1),
    ("tile_y", "Y step (px)", LANE_PITCH, 1, 120, 0.1),
    ("ease_y_ms", "Y hop (ms)", 315, 1, 1000, 1),
    ("vertical_gain", "Y gain", 0.75, 0, 1, 0.01),
    ("start_y", "Starting Y (px)", 665, 0, 959, 1),
    ("decay_ms", "Correction decay (ms)", 500, 1, 2000, 1),
    ("min_move_x", "Min move (px)", 10, 0, 60, 0.5),
    ("lane_limit", "Lanes per side", 4, 1, 20, 1),
    ("forward_x_pct", "Forward → X (%)", -3.3, -25, 25, 0.01),
    ("follow_x_ms", "Camera lag (ms)", 500, 1, 2000, 1),
    ("left", "Left limit (px)", 148, 0, 480, 1),
    ("right", "Right limit (px)", 207, 0, 480, 1),
    ("observe_x_ms", "Replay delay (ms)", 165, 0, 500, 1),
    ("world_x", "Replay player share", 0.95, 0, 1, 0.01),
]
DEFAULTS = {key: value for key, _, value, *_ in PARAMETERS}


def axis_settings(saved):
    """Migrate shared settings from recordings saved before the axis split."""
    values = DEFAULTS.copy()
    if isinstance(saved, dict):
        for key, _, default, low, high, _ in PARAMETERS:
            old_key = key.replace("_x_ms", "_ms")
            if key == "gain_x":
                old_key = "gain"
            value = saved.get(key, saved.get(old_key, default))
            if isinstance(value, (float, int)) and low <= value <= high:
                values[key] = round(value) if key == "lane_limit" else value
    return values


def lane_travel(seconds, lane_scroll):
    """Return cumulative grid travel, holding the last sample during gaps."""
    if lane_scroll is None:
        return np.zeros(len(seconds))
    scroll = np.asarray(lane_scroll, dtype=float)
    if scroll.shape != (len(seconds),):
        raise ValueError("Lane scroll must have one value per frame")
    # Grid travel starts at zero. Never use a future sample to fill a gap.
    indices = np.where(np.isfinite(scroll), np.arange(1, len(scroll) + 1), 0)
    return np.r_[0.0, scroll][np.maximum.accumulate(indices)]


def anchor_camera(prediction, scenery):
    """Use measured XY when available, model deltas through tracking gaps.

    Both paths are cumulative camera pixels. Keep the original prediction
    separate for scoring against the independent scenery measurements.
    """
    prediction = np.asarray(prediction, dtype=float)
    scenery = np.asarray(scenery, dtype=float)
    if prediction.shape != scenery.shape or prediction.ndim != 2 or prediction.shape[1] != 2:
        raise ValueError("Expected one camera and scenery XY pair per frame")
    valid = np.isfinite(scenery).all(axis=1)
    indices = np.where(valid, np.arange(1, len(scenery) + 1), 0)
    offsets = np.vstack(([0.0, 0.0], scenery - prediction))
    result = prediction + offsets[np.maximum.accumulate(indices)]
    result[valid] = scenery[valid]
    return result


def unconfirmed_presses(seconds, presses, times, measurements, threshold):
    """Check each recorded hop against a local, direction-specific X excursion.

    This is a replay filter. A dip or peak need not return to baseline before
    the next hop, but one noisy frame alone cannot establish movement.
    """
    if measurements is None or threshold <= 0:
        return {}
    x = measurements[:, 0]
    valid = np.isfinite(x)
    t, x = seconds[valid], x[valid]
    lateral = [i for i, press in enumerate(presses) if press["key"] in ("left", "right")]
    status = {}
    for j, i in enumerate(lateral):
        start = times[i]
        # Allow one frame of timing variation around the ~165 ms hop.
        end = start + 0.180
        if j + 1 < len(lateral):
            end = min(end, times[lateral[j + 1]])
        lo, hi = np.searchsorted(t, [start - 0.050, end])
        mid = np.searchsorted(t, start, side="right")
        before, after = x[lo:mid], x[mid:hi]
        if not len(before) and len(after) and t[mid] <= start + 0.050:
            # A dropout just before the key can still leave most of the hop.
            before, after = after[:1], after[1:]
        if not len(before) or len(after) < 2:
            status[i] = "missing"
            continue
        direction = 1 if presses[i]["key"] == "right" else -1
        crossed = direction * (after - np.median(before)) >= threshold
        if not np.any(crossed[:-1] & crossed[1:]):
            status[i] = "blocked"
    return status


def observation_indices(seconds, times, measurements, delay):
    """At most one observation per press, with 50 ms grace for dropped frames.

    Each sample can correct the state only once. Ignore missing detections
    and stale samples, including events predating the recording.
    """
    valid = np.flatnonzero(np.isfinite(measurements).all(axis=1))
    pending = np.asarray(times) + delay
    pending = pending[pending >= 0]
    matches = np.searchsorted(seconds[valid], pending - 1e-9)
    found = matches < len(valid)
    indices = valid[matches[found]]
    return np.unique(indices[seconds[indices] <= pending[found] + 0.050 + 1e-9])


def predict(
    seconds, presses, times, params=None, *, observations=None, updates=(), lane_scroll=None
):
    """Simulate X only. Lane travel measures camera Y, never player Y."""
    p = axis_settings(params)
    x = HorizontalModel(seconds, presses, times, p)
    update_x = set(updates)
    for i in range(len(seconds) - 1):
        if i in update_x and observations is not None and np.isfinite(observations[i, 0]):
            predicted_x = p["start_x"] + x.displacement(i)
            x.observe(np.clip(observations[i, 0] - predicted_x, -30, 30))
        x.advance(i)

    scroll = lane_travel(seconds, lane_scroll)
    # Forward scenery drift still contributes to horizontal camera travel.
    camera_x = x.camera + (p["forward_x_pct"] / 100) * scroll
    player = np.column_stack((p["start_x"] + (x.world - x.camera), np.full(len(seconds), np.nan)))
    return player, np.column_stack((camera_x, scroll))


class Model:
    """Replay facade. The scenery estimator and diagnostic simulation share only settings."""

    def __init__(self):
        self.params = DEFAULTS.copy()

    def predict(self, seconds, presses, times):
        return predict(seconds, presses, times, self.params)

    def predict_with_scenery(
        self, seconds, presses, times, measurements, scenery, lane_scroll=None
    ):
        """Track the character with camera motion supplied by scenery, frame by frame.

        The optional grid and key-only simulation bridge camera gaps for display.
        Only an actual scenery match can turn a detection into an observation.
        """
        if len(presses) != len(times):
            raise ValueError("Expected one adjusted time per keypress")
        _, motion = predict(seconds, presses, times, self.params, lane_scroll=lane_scroll)
        camera = anchor_camera(motion, scenery)
        if measurements is None:
            measurements = np.full_like(camera, np.nan)
        if np.shape(measurements) != camera.shape:
            raise ValueError("Expected one character XY pair per frame")
        valid = np.isfinite(scenery).all(axis=1) & np.isfinite(measurements).all(axis=1)
        observed = to_world(measurements, scenery, self.params)
        observed[~valid] = np.nan
        character = CharacterModel(self.params)
        world = np.empty_like(camera)
        key = 0
        for i, t in enumerate(seconds):
            while key < len(times) and times[key] <= t:
                character.press(presses[key]["key"], times[key], key)
                key += 1
            world[i] = character.update(t, observed[i])
        self.world_measurements = observed
        self.world_prediction = world
        self.press_status = character.press_status
        indices = np.flatnonzero(valid)
        self.updates_by_axis = tuple(
            indices if gain > 0 else indices[:0] for gain in character.gain
        )
        updates = indices if character.gain.any() else indices[:0]
        return to_screen(world, camera, self.params), camera, updates

    def predict_with_lane_scroll(self, seconds, presses, times, measurements, lane_scroll):
        """Optional viewer hook for aligned grid measurements in screen pixels."""
        return self.predict_with_observations(
            seconds, presses, times, measurements, lane_scroll=lane_scroll
        )

    def predict_with_observations(self, seconds, presses, times, measurements, *, lane_scroll=None):
        """Skip flat or wrong-way traces, retaining predictions during dropouts."""
        self.press_status = unconfirmed_presses(
            seconds, presses, times, measurements, self.params["min_move_x"]
        )
        # Filter before counting lanes and building the camera's follow target.
        # Keep the original adjusted times so later presses never move earlier.
        if self.press_status:
            keep = [i for i in range(len(presses)) if self.press_status.get(i) != "blocked"]
            presses = [presses[i] for i in keep]
            times = [times[i] for i in keep]
        indices = np.empty(0, dtype=int)
        if measurements is not None and self.params["gain_x"] > 0:
            horizontal = [
                t
                for press, t in zip(presses, times, strict=True)
                if press["key"] in ("left", "right")
            ]
            delay = self.params["observe_x_ms"] / 1000
            indices = observation_indices(seconds, horizontal, measurements[:, :1], delay)
            indices = indices[indices < len(seconds) - 1]
        self.updates_by_axis = indices, np.empty(0, dtype=int)
        player, camera = predict(
            seconds,
            presses,
            times,
            self.params,
            observations=measurements,
            updates=indices,
            lane_scroll=lane_scroll,
        )
        return player, camera, indices

    def settings(self):
        return self.params.copy()

    def restore(self, saved):
        """Load per-recording values without triggering partial simulations."""
        self.params = axis_settings(saved)
