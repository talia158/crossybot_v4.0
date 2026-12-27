"""Exercise the same MP4, timestamps and subprocess boundaries used during capture."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from crossybot.analysis import measure
from crossybot.camera_model import Model
from crossybot.capture.recording import Recording
from crossybot.demo import DURATION, FPS, generate, trajectory
from crossybot.replay import RecordingLog, simulate


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.log = RecordingLog.load(generate(Path(directory.name)))
        cls.motion = measure(cls.log)

    def test_camera_agrees_with_known_translation(self):
        truth, _ = trajectory(self.log.seconds)
        self.assertEqual(len(self.log.frames), DURATION * FPS)
        self.assertTrue(self.motion.tracked.all())
        np.testing.assert_allclose(self.motion.scenery, truth, atol=0.5)
        self.assertLess(np.mean(np.abs(self.motion.lanes - truth[:, 1])), 0.5)

    def test_predict_through_occlusion_without_updating(self):
        replay = simulate(self.log, Model(), self.motion)
        _, truth = trajectory(self.log.seconds)
        gap = np.isnan(self.log.positions[:, 0])
        self.assertEqual(gap.sum(), 9)
        np.testing.assert_array_equal(replay.updates, np.flatnonzero(~gap))
        np.testing.assert_allclose(replay.player[gap], truth[gap], atol=2)

    def test_viewer_seeks_and_restores_settings(self):
        # Run the PyAV UI separately from OpenCV, as in interactive use.
        subprocess.run(
            [sys.executable, "-m", "tests.viewer_smoke", str(self.log.path)],
            env={**os.environ, "MPLBACKEND": "Agg"},
            check=True,
            timeout=90,
        )


class RecordingTests(unittest.TestCase):
    def test_trim_after_stop_and_preserve_microsecond_order(self):
        with tempfile.TemporaryDirectory() as folder:
            take = Recording(Path(folder))
            take.toggle(1000)
            frame = np.zeros((64, 64, 3), np.uint8)
            for stamp in (900, 1200, 1300, 5000):
                take.sample(stamp, None, frame)
                take.press(stamp, "up")
            log = RecordingLog.load(take.save(4000))
            self.assertEqual([p["elapsed_ns"] for p in log.presses], [200, 300])
            self.assertEqual([f["video_us"] for f in log.frames], [0, 1])
            self.assertEqual(log.fit_count, 2)

    def test_discard_removes_partial_video(self):
        with tempfile.TemporaryDirectory() as folder:
            take = Recording(Path(folder))
            take.toggle(0)
            take.sample(1000, None, np.zeros((64, 64, 3), np.uint8))
            take.finish(2000, save=False)
            self.assertEqual(list(Path(folder).iterdir()), [])
