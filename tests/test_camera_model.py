import unittest

import numpy as np

from crossybot.camera_model import Model, anchor_camera, observation_indices


class CameraFeedbackTests(unittest.TestCase):
    def setUp(self):
        self.model = Model()
        self.t = np.arange(101) / 100
        self.keys = [{"key": "right"}, {"key": "up"}]
        self.times = [0.1, 0.266]
        self.inputs = self.t, self.keys, self.times
        self.player, self.camera = self.model.predict(*self.inputs)

    def test_every_lane_sample_is_used_without_lag_or_keypresses(self):
        lanes = np.sin(15 * self.t) * 93
        for inputs in (self.inputs, (self.t, [], [])):
            player, camera, updates = self.model.predict_with_lane_scroll(*inputs, None, lanes)
            np.testing.assert_array_equal(camera[:, 1], lanes)
            self.assertTrue(np.isnan(player[:, 1]).all())
            self.assertEqual(len(updates), 0)

    def test_y_ignores_detections_and_legacy_settings(self):
        self.model.restore({"gain_y": 0, "right_y_pct": 10, "scroll": 100, "observe_y_ms": 500})
        lanes = self.t * 100
        xy = self.player.copy()
        xy[:, 1] = 450
        _, camera, updates = self.model.predict_with_lane_scroll(*self.inputs, xy, lanes)
        np.testing.assert_array_equal(camera[:, 1], lanes)
        np.testing.assert_array_equal(updates, [27])
        self.assertEqual(len(self.model.updates_by_axis[1]), 0)
        self.assertNotIn("gain_y", self.model.settings())

    def test_scroll_gaps_hold_previous_sample_and_resume_immediately(self):
        lanes = np.full(len(self.t), np.nan)
        lanes[[2, 40, 100]] = [5, -12, 60]
        _, camera, _ = self.model.predict_with_lane_scroll(*self.inputs, self.player, lanes)
        np.testing.assert_array_equal(camera[:2, 1], 0)
        np.testing.assert_array_equal(camera[2:40, 1], 5)
        np.testing.assert_array_equal(camera[40:100, 1], -12)
        self.assertEqual(camera[-1, 1], 60)
        self.assertTrue(np.isnan(lanes[3]))

    def test_no_lanes_means_no_vertical_motion(self):
        for lanes in (None, np.full(len(self.t), np.nan)):
            player, camera, _ = self.model.predict_with_observations(
                *self.inputs, self.player + 8, lane_scroll=lanes
            )
            np.testing.assert_array_equal(camera[:, 1], 0)
            self.assertTrue(np.isnan(player[:, 1]).all())
            self.assertFalse(np.allclose(player[:, 0], self.player[:, 0]))

    def test_flat_wrong_way_and_single_spike_skip_hop_and_feedback(self):
        self.model.restore({"forward_x_pct": -3.4})
        for delta in (0, -30, 3, 45):
            with self.subTest(delta=delta):
                xy = np.full_like(self.player, 320)
                xy[15 : 16 if delta == 45 else 27, 0] += delta
                lanes = 44 * self.t
                player, camera, updates = self.model.predict_with_lane_scroll(
                    *self.inputs, xy, lanes
                )
                self.assertEqual(self.model.press_status, {0: "blocked"})
                self.assertEqual(len(updates), 0)
                np.testing.assert_array_equal(player[:, 0], 321)
                np.testing.assert_allclose(camera[:, 0], -0.034 * lanes)
                np.testing.assert_array_equal(camera[:, 1], lanes)

    def test_adjacent_presses_cannot_share_one_dip_or_consume_a_lane(self):
        self.model.restore({"lane_limit": 1})
        keys = [{"key": "left"}, {"key": "left"}]
        xy = np.full_like(self.player, 321)
        xy[27:36, 0] -= 30
        both = self.model.predict_with_observations(self.t, keys, [0.1, 0.266], xy)
        self.assertEqual(self.model.press_status, {0: "blocked"})
        np.testing.assert_array_equal(both[2], [44])
        second = self.model.predict_with_observations(self.t, keys[1:], [0.266], xy)
        for a, b in zip(both, second, strict=True):
            np.testing.assert_array_equal(a, b)

    def test_signed_peak_threshold_and_disable_filter(self):
        xy = np.full_like(self.player, 321)
        xy[13:22, 0] += 12
        for threshold, expected in [(10, [27]), (13, []), (0, [27])]:
            self.model.restore({"min_move_x": threshold})
            _, _, updates = self.model.predict_with_observations(*self.inputs, xy)
            np.testing.assert_array_equal(updates, expected)

    def test_missing_trace_preserves_prediction_and_marks_uncertainty(self):
        xy = self.player.copy()
        xy[10:35, 0] = np.nan
        player, camera, updates = self.model.predict_with_observations(*self.inputs, xy)
        self.assertEqual(self.model.press_status, {0: "missing"})
        self.assertEqual(len(updates), 0)
        np.testing.assert_array_equal(player, self.player)
        np.testing.assert_array_equal(camera, self.camera)

    def test_misaligned_scroll_is_rejected(self):
        with self.assertRaises(ValueError):
            self.model.predict_with_lane_scroll(*self.inputs, self.player, self.t[:-1])

    def test_axis_feedback_schedule_and_legacy_settings(self):
        self.model.restore({"observe_ms": 100, "observe_y_ms": 200, "follow_ms": 420, "gain": 0.6})
        self.assertEqual(self.model.params["follow_x_ms"], 420)
        self.assertEqual(self.model.params["gain_x"], 0.6)
        self.model.predict_with_lane_scroll(*self.inputs, self.player, self.t)
        x, y = self.model.updates_by_axis
        np.testing.assert_array_equal(x, [20])
        self.assertEqual(len(y), 0)

    def test_vertical_keys_do_not_move_or_correct_player_x(self):
        self.model.restore({"forward_x_pct": -3.4})
        inputs = self.t, [{"key": "up"}, {"key": "down"}], self.times
        player, _ = self.model.predict(*inputs)
        corrected, camera, updates = self.model.predict_with_lane_scroll(
            *inputs, player + [12, 8], self.t * 100
        )
        for path in (player, corrected):
            np.testing.assert_array_equal(path[:, 0], self.model.params["start_x"])
        self.assertEqual(len(updates), 0)
        np.testing.assert_allclose(camera[:, 0], -0.034 * camera[:, 1])

    def test_mixed_keys_match_horizontal_only_even_with_missing_y(self):
        lateral = [{"key": "right"}, {"key": "left"}]
        mixed = [lateral[0], {"key": "up"}, lateral[1], {"key": "down"}]
        xy, _ = self.model.predict(self.t, lateral, [0.1, 0.5])
        xy[:, 0] += 10
        reference, _, _ = self.model.predict_with_observations(self.t, lateral, [0.1, 0.5], xy)
        actual, _, _ = self.model.predict_with_lane_scroll(
            self.t, mixed, [0.1, 0.266, 0.5, 0.7], xy, 100 * self.t
        )
        np.testing.assert_array_equal(self.model.updates_by_axis[0], [27, 67])
        np.testing.assert_array_equal(actual[:, 0], reference[:, 0])

    def test_scroll_slope_changes_only_camera_x(self):
        self.model.restore({"forward_x_pct": -4})
        lanes = 44 * self.t
        player, camera, _ = self.model.predict_with_lane_scroll(*self.inputs, None, lanes)
        np.testing.assert_array_equal(player, self.player)
        np.testing.assert_allclose(camera[:, 0], self.camera[:, 0] - 0.04 * lanes)
        np.testing.assert_array_equal(camera[:, 1], lanes)

    def test_x_observation_only_affects_later_predictions(self):
        self.model.restore({"gain": 1, "world_x": 0})
        xy = np.full_like(self.player, np.nan)
        xy[27, 0] = self.player[27, 0] + 10
        player, camera, updates = self.model.predict_with_observations(*self.inputs, xy)
        np.testing.assert_array_equal(updates, [27])
        np.testing.assert_array_equal(player[:28], self.player[:28])
        np.testing.assert_array_equal(camera[:28], self.camera[:28])
        remaining = 10 * np.exp(-0.01 / (self.model.params["follow_x_ms"] / 1000))
        self.assertAlmostEqual(player[28, 0] - self.player[28, 0], remaining)
        self.assertAlmostEqual(camera[28, 0] - self.camera[28, 0], -remaining)

    def test_player_correction_does_not_permanently_move_scenery(self):
        xy = self.player.copy()
        xy[27, 0] += 10
        for share in (0, 0.6, 1):
            self.model.restore({"gain_x": 1, "world_x": share})
            player, camera, _ = self.model.predict_with_observations(*self.inputs, xy)
            remaining = 10 * np.exp(-(self.t[28:] - self.t[27]) / 0.5)
            np.testing.assert_allclose(player[28:, 0] - self.player[28:, 0], remaining)
            np.testing.assert_allclose(
                camera[28:, 0] - self.camera[28:, 0], -(1 - share) * remaining
            )

    def test_scenery_gaps_use_only_model_travel_since_last_good_pair(self):
        predicted = np.array([[0, 0], [2, 3], [1, 5], [-2, 6], [-4, 9]])
        observed = np.array([[np.nan, np.nan], [5, 2], [np.nan, 9], [np.nan, np.nan], [-7, 12]])
        expected = [[0, 0], [5, 2], [4, 4], [1, 5], [-7, 12]]
        np.testing.assert_allclose(anchor_camera(predicted, observed), expected)
        self.assertTrue(np.isnan(observed[2, 0]))
        self.assertEqual(predicted[1, 0], 2)
        with self.assertRaises(ValueError):
            anchor_camera(predicted, observed[:-1])

    def test_missing_late_and_duplicate_observations(self):
        xy = np.full_like(self.player, np.nan)
        xy[[29, 50]] = self.player[[29, 50]]
        idx = observation_indices(self.t, [0.1, 0.11, 0.266], xy[:, :1], 0.165)
        np.testing.assert_array_equal(idx, [29])

    def test_no_feedback_matches_prediction(self):
        for gain, xy in [(0, self.player + 30), (0.75, self.player * np.nan)]:
            self.model.restore({"gain": gain})
            player, camera, indices = self.model.predict_with_observations(*self.inputs, xy)
            self.assertEqual(len(indices), 0)
            np.testing.assert_array_equal(player, self.player)
            np.testing.assert_array_equal(camera, self.camera)


if __name__ == "__main__":
    unittest.main()
