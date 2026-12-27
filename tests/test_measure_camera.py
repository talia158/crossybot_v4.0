import unittest

import cv2
import numpy as np

from crossybot.lane_grid import GridScrollEstimator
from crossybot.scenery import SceneryTracker, align_offsets


class LanePitchTests(unittest.TestCase):
    def test_fractional_period_does_not_round_each_crossing(self):
        grid = GridScrollEstimator(lane_h=44.3)
        rows = np.arange(960)
        # Move alternating stripes twenty lanes. Rounding each lane to 44
        # would leave a six-pixel error at the end of the run.
        for distance in np.linspace(0, 886, 65):
            levels = 50 + 100 * (np.floor((rows - distance) / 44.3) % 2)
            frame = np.full((960, 360, 3), levels[:, None, None], np.uint8)
            self.assertAlmostEqual(grid.update(frame), distance, delta=0.3)
        grid.set_lane_h(44)
        self.assertIsNone(grid.prev_offset)
        self.assertAlmostEqual(grid.update(frame), 886, delta=0.3)


class SceneryTests(unittest.TestCase):
    def setUp(self):
        self.tracker = SceneryTracker()
        # Textured islands on grass, with a road through the centre.
        self.scene = np.full((480, 480, 3), (90, 224, 159), np.uint8)
        self.scene[210:285] = (90, 80, 69)
        rng = np.random.default_rng(42)
        for y in (110, 160, 300, 370, 430):
            for x in range(30, 450, 68):
                left = x + rng.integers(-10, 10)
                self.scene[y : y + 26, left : left + 32] = (25, 110, 75)

    def frame(self, x, y, car=140):
        matrix = np.float32([[1, 0, -x], [0, 1, y]])
        frame = cv2.warpAffine(self.scene, matrix, (480, 480))
        # Fixed HUD and independently moving object.
        frame[10:60, 40:300:8] = 255
        frame[155:220, car : car + 70] = (20, 30, 240)
        return frame

    def test_subpixel_motion_reversal_and_keyframe_changes(self):
        # Force repeated reference changes in both directions.
        for i in [*range(65), *range(63, -1, -1)]:
            x, y = i * 1.75, i * 1.5
            actual = self.tracker.update(self.frame(x, y, 30 + 5 * i))
            np.testing.assert_allclose(actual, (x, y), atol=0.35)

    def test_lost_frame_does_not_rebase_or_become_a_zero_measurement(self):
        blank = np.zeros_like(self.scene)
        self.assertTrue(np.isnan(self.tracker.update(blank)).all())
        np.testing.assert_array_equal(self.tracker.update(self.scene), [0, 0])
        np.testing.assert_allclose(self.tracker.update(self.frame(-3, 4)), [-3, 4], atol=0.1)
        self.assertTrue(np.isnan(self.tracker.update(blank)).all())
        np.testing.assert_allclose(self.tracker.update(self.frame(-5, 6)), [-5, 6], atol=0.1)

    def test_one_small_object_is_insufficient(self):
        frame = np.full_like(self.scene, (90, 224, 159))
        frame[185:235:15, 140:190:15] = (20, 40, 50)
        self.assertTrue(np.isnan(self.tracker.update(frame)).all())

    def test_alignment_uses_pts_even_when_the_video_has_an_extra_frame(self):
        times = [0, 12000, 33000, 49000]
        offsets = [[0, 0], [1, 2], [3, 4], [5, 6]]
        aligned = align_offsets(times, offsets, [0, 17000, 33000])
        np.testing.assert_equal(aligned, [[0, 0], [np.nan, np.nan], [3, 4]])
        with self.assertRaises(ValueError):
            align_offsets([0, 0], offsets[:2], [0])
