"""Verify live frame deadlines without a GUI, GPU or wall-clock sleeps."""

import unittest
from unittest.mock import patch

from detector.preview import LivePreview


class PreviewTests(unittest.TestCase):
    @patch("detector.preview.time")
    def test_short_burst_and_stall(self, clock):
        preview = LivePreview("test")
        clock.perf_counter.side_effect = [1.0, 1.014, 1.018, 1.1]
        preview.pace()
        clock.sleep.assert_not_called()
        preview.pace()
        self.assertAlmostEqual(clock.sleep.call_args.args[0], 1 / 60 - 0.014)
        preview.pace()
        self.assertAlmostEqual(clock.sleep.call_args.args[0], 0.005)
        preview.pace()
        self.assertEqual(clock.sleep.call_count, 2)
        self.assertEqual(preview.deadline, 1.1)

    @patch("detector.preview.time")
    @patch("detector.preview.cv2")
    def test_pause_can_resume_or_quit(self, cv, clock):
        preview = LivePreview("test")
        clock.perf_counter.return_value = 1.0
        cv.getWindowProperty.return_value = 1
        with patch.object(preview, "key", side_effect=[32, None, 32, 32, ord("q")]):
            self.assertEqual(preview.show(None), (True, True))
            self.assertEqual(preview.show(None), (False, True))
