import unittest

import numpy as np

from crossybot.camera_model import DEFAULTS, Model
from crossybot.character_model import CharacterModel, to_screen, to_world


class CharacterModelTests(unittest.TestCase):
    def setUp(self):
        self.model = Model()
        self.t = np.array([0.0, 0.017, 0.035, 0.081, 0.10, 0.24, 0.4])
        self.camera = np.column_stack((60 * self.t, 130 * self.t))
        self.rest = np.array([321.0, 665.0])
        self.stationary = self.rest + self.camera * (-1, 1)

    def test_projection_handles_both_camera_axes_and_forward_skew(self):
        # 100 pixels of forward travel also displaces the image left 3.3 px.
        world = to_world([321 + 59 - 3.3 - 20, 665 - 100 + 8], [20, 8], DEFAULTS)
        np.testing.assert_allclose(world, [380, 565])
        np.testing.assert_allclose(to_screen(world, [20, 8], DEFAULTS), [356.7, 573])

    def test_camera_alone_does_not_move_character_in_world(self):
        player, camera, updates = self.model.predict_with_scenery(
            self.t, [], [], self.stationary, self.camera
        )
        np.testing.assert_array_equal(camera, self.camera)
        np.testing.assert_allclose(player, self.stationary)
        np.testing.assert_allclose(
            self.model.world_prediction, np.tile(self.rest, (len(self.t), 1))
        )
        np.testing.assert_array_equal(updates, np.arange(len(self.t)))

    def test_frame_observation_affects_next_prediction_only_and_cannot_move_camera(self):
        xy = self.stationary.copy()
        xy[2] += [10, -5]
        player, camera, _ = self.model.predict_with_scenery(self.t, [], [], xy, self.camera)
        np.testing.assert_array_equal(camera, self.camera)
        np.testing.assert_allclose(player[:3], self.stationary[:3])
        correction = 0.75 * np.exp(-(0.081 - 0.035) / 0.5)
        np.testing.assert_allclose(player[3] - self.stationary[3], correction * np.array([10, -5]))

    def test_invalid_matches_and_missing_detections_skip_corrections(self):
        xy = self.stationary.copy()
        xy[1] = np.nan
        xy[2:4] += 400
        scenery = self.camera.copy()
        scenery[2, 0] = np.nan
        scenery[3, 1] = np.nan
        player, camera, updates = self.model.predict_with_scenery(
            self.t, [], [], xy, scenery, self.camera[:, 1]
        )
        np.testing.assert_array_equal(updates, [0, 4, 5, 6])
        self.assertTrue(np.isnan(self.model.world_measurements[1:4]).all())
        self.assertTrue(np.isfinite(player).all())
        np.testing.assert_allclose(player[4:], self.stationary[4:])
        _, without_player, _ = self.model.predict_with_scenery(
            self.t, [], [], None, scenery, self.camera[:, 1]
        )
        np.testing.assert_array_equal(camera, without_player)

    def test_gain_disable_and_bounded_feedback(self):
        self.model.restore({"gain_x": 0, "vertical_gain": 1})
        xy = self.stationary.copy()
        xy[0] += [10.0, 1000.0]
        player, _, _ = self.model.predict_with_scenery(self.t, [], [], xy, self.camera)
        self.assertEqual(len(self.model.updates_by_axis[0]), 0)
        self.assertAlmostEqual(player[1, 1] - self.stationary[1, 1], 30 * np.exp(-0.017 / 0.5))
        self.assertAlmostEqual(self.model.world_prediction[1, 0], 321.0)

    def test_camera_and_character_prefix_unchanged_by_future_evidence_of_block(self):
        keys = [{"key": "right"}]
        p = self.model.predict_with_scenery
        early = p(self.t[:4], keys, [0.01], self.stationary[:4], self.camera[:4])
        full = p(self.t, keys, [0.01], self.stationary, self.camera)
        self.assertEqual(self.model.press_status, {0: "blocked"})
        for short, long in zip(early, full, strict=True):
            np.testing.assert_allclose(short, long[: len(short)])
        np.testing.assert_allclose(full[0][-1], self.stationary[-1])

    def test_blocked_hop_does_not_consume_lane_or_leave_persistent_bias(self):
        character = CharacterModel(dict(DEFAULTS, lane_limit=1))
        character.update(0, self.rest)
        character.press("right", 0.01, 0)
        for t in (0.05, 0.09, 0.14):
            character.update(t, self.rest)
        character.press("right", 0.18, 1)
        np.testing.assert_allclose(character.update(0.18), self.rest)
        np.testing.assert_allclose(character.update(0.6), self.rest + [59, 0])
        self.assertEqual(character.press_status, {0: "blocked", 1: "missing"})

    def test_overlapping_hops_survive_detection_gap(self):
        keys = [{"key": "up"}, {"key": "left"}]
        t = np.array([0.0, 0.1, 0.2, 0.52])
        self.model.predict_with_scenery(t, keys, [0.01, 0.18], None, np.zeros((4, 2)))
        np.testing.assert_allclose(self.model.world_prediction[-1], self.rest + [-59, -44.3])
        self.assertEqual(self.model.press_status, {0: "missing", 1: "missing"})

    def test_invalid_alignment_is_rejected(self):
        for xy, camera in [
            (self.stationary[:-1], self.camera),
            (self.stationary, self.camera[:-1]),
        ]:
            with self.assertRaises(ValueError):
                self.model.predict_with_scenery(self.t, [], [], xy, camera)


if __name__ == "__main__":
    unittest.main()
