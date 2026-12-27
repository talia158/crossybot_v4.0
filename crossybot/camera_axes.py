"""Horizontal hop easing and camera follow in game coordinates."""

import numpy as np


class HorizontalModel:
    """X follows left/right moves, respecting lane and camera limits."""

    def __init__(self, seconds, presses, times, params):
        self.params = params
        self.step = params["tile_x"]
        self.gain = params["gain_x"]
        self.player_offset = 0.0
        self.lag_state = 0.0
        self.world = np.zeros(len(seconds))
        self.camera = np.zeros(len(seconds))
        duration = params["ease_x_ms"] / 1000
        settled = np.zeros(len(seconds))
        for start, direction in self.steps(presses, times):
            lo, hi = np.searchsorted(seconds, [start, start + duration])
            progress = (seconds[lo:hi] - start) / duration
            distance = self.step * direction
            self.world[lo:hi] += distance * (1 - (1 - progress) ** 2)
            if hi < len(seconds):
                settled[hi] += distance
        self.world += settled.cumsum()
        goal = self.target()
        self.midpoints = (goal[1:] + goal[:-1]) * 0.5
        tau = params["follow_x_ms"] / 1000
        self.weights = -np.expm1(-np.diff(seconds) / tau)

    def displacement(self, i):
        return self.world[i] - self.camera[i]

    def advance(self, i):
        self.lag_state += self.weights[i] * (self.midpoints[i] - self.lag_state)
        self.player_offset *= 1 - self.weights[i]
        self.world[i + 1] += self.player_offset
        self.camera[i + 1] = self.lag_state

    def observe(self, residual):
        # A sprite's detected centre shifts during a hop. Split that residual
        # between the player and camera, letting both corrections decay. Adding
        # a permanent common offset would move the scenery without changing
        # the predicted screen position of the player.
        correction = self.gain * residual
        share = self.params["world_x"]
        limit = self.step / 2
        self.player_offset = np.clip(self.player_offset + share * correction, -limit, limit)
        self.lag_state -= (1 - share) * correction

    def steps(self, presses, times):
        lane = 0
        for press, start in zip(presses, times, strict=True):
            direction = {"left": -1, "right": 1}.get(press["key"])
            if direction and abs(lane + direction) <= self.params["lane_limit"]:
                lane += direction
                yield start, direction

    def target(self):
        return np.clip(self.world, -self.params["left"], self.params["right"])
