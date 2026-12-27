"""Causal character motion in the transformed game's tile coordinates."""

import math
from dataclasses import dataclass

import numpy as np

LANE_PITCH = 44.3


def to_world(screen, camera, params):
    """Remove camera translation and the horizontal component of forward travel."""
    world = np.asarray(screen, dtype=float) + np.asarray(camera) * (1, -1)
    world[..., 0] -= params["forward_x_pct"] / 100 * (params["start_y"] - world[..., 1])
    return world


def to_screen(world, camera, params):
    """Project a predicted position using its own Y, never the current detection."""
    world = np.asarray(world, dtype=float)
    screen = world + np.asarray(camera) * (-1, 1)
    screen[..., 0] += params["forward_x_pct"] / 100 * (params["start_y"] - world[..., 1])
    return screen


@dataclass
class _Hop:
    start: float
    duration: float
    axis: int
    distance: float

    def travel(self, t):
        progress = max(0.0, (t - self.start) / self.duration)
        return self.distance * (1 - max(0.0, 1 - progress) ** 2)


class CharacterModel:
    """One player per run. Pass camera_model.DEFAULTS or the viewer settings.

    Call press() as each adjusted key time arrives. update() returns the world
    prediction BEFORE applying the observation to the next prediction.
    """

    def __init__(self, params):
        self.params = params.copy()
        self.rest = np.array([params["start_x"], params["start_y"]], dtype=float)
        self.offset = np.zeros(2)
        self.gain = np.array([params["gain_x"], params["vertical_gain"]])
        self.time = None
        self.hops = []
        self.lane = 0
        self.press_status = {}
        self.pending = None
        self.last_sample = None

    def press(self, key, start, index=None):
        """Begin a tentative hop. Resolve the preceding attempt before a new one."""
        self._resolve()
        axis = 0 if key in ("left", "right") else 1
        direction = {"left": -1, "right": 1, "up": -1, "down": 1}[key]
        if axis == 0:
            if abs(self.lane + direction) > self.params["lane_limit"]:
                self.press_status[index] = "blocked"
                return
            self.lane += direction
        distance = direction * self.params[("tile_x", "tile_y")[axis]]
        duration = self.params[("ease_x_ms", "ease_y_ms")[axis]] / 1000
        hop = _Hop(start, duration, axis, distance)
        self.hops.append(hop)
        if self.params["min_move_x"] > 0:
            self.pending = hop
            self.press_index = index
            self.before = None
            if self.last_sample is not None and 0 <= start - self.last_sample[0] <= 0.05:
                self.before = self.last_sample[1][axis]
            self.saved_offset = self.offset[axis]
            self.samples = self.streak = 0

    def _resolve(self):
        """Only change future state if an attempted move failed to materialise."""
        hop = self.pending
        if hop is None:
            return
        self.pending = None
        if self.samples < 2:
            self.press_status[self.press_index] = "missing"
            return
        self.press_status[self.press_index] = "blocked"
        if hop.axis == 0:
            self.lane -= int(np.sign(hop.distance))
        if self.hops and self.hops[-1] is hop:
            self.hops.pop()
        else:
            self.rest[hop.axis] -= hop.distance
        # Undo the corrections that were counteracting the tentative hop.
        self.offset[hop.axis] = self.saved_offset
        self.last_sample[1][hop.axis] += hop.travel(self.last_sample[0])

    def _check_motion(self, t, residual):
        hop = self.pending
        if hop is None:
            return
        if t <= hop.start:
            self.before = residual[hop.axis]
            return
        if self.before is None:
            return
        # Cancel the part of the excursion due to older, overlapping hops.
        move = residual[hop.axis] + hop.travel(t) - self.before
        self.samples += 1
        crossed = move * np.sign(hop.distance) >= self.params["min_move_x"]
        self.streak = self.streak + 1 if crossed else 0
        if self.streak >= 2:
            self.pending = None

    def update(self, t, observed=None):
        """Predict at time t in seconds, then correct with a world XY pair."""
        if self.time is not None:
            if t < self.time:
                raise ValueError("Frame timestamps must be chronological")
            decay = math.exp(-(t - self.time) * 1000 / self.params["decay_ms"])
            self.offset *= decay
            if self.pending is not None:
                self.saved_offset *= decay
        self.time = t
        if self.pending is not None and t > self.pending.start + 0.180:
            self._resolve()

        active = []
        travel = np.zeros(2)
        for hop in self.hops:
            if t >= hop.start + hop.duration:
                self.rest[hop.axis] += hop.distance
            else:
                travel[hop.axis] += hop.travel(t)
                active.append(hop)
        self.hops = active
        nominal = self.rest + travel
        predicted = nominal + self.offset
        if observed is not None and np.isfinite(observed).all():
            residual = np.asarray(observed) - nominal
            self._check_motion(t, residual)
            self.last_sample = t, residual
            self.offset += self.gain * np.clip(residual - self.offset, -30, 30)
        return predicted
