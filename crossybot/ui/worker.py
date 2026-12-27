"""Isolate OpenCV from the viewer's PyAV runtime on macOS."""

import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from ..replay import Motion, RecordingLog


class AnalysisJob:
    def __init__(self, log: RecordingLog):
        self.temp = TemporaryDirectory()
        self.output = Path(self.temp.name) / "motion.npy"
        self.length = len(log.frames)
        self.process = subprocess.Popen(
            [sys.executable, "-m", "crossybot.analysis", str(log.path), str(self.output)]
        )

    def progress(self) -> str:
        try:
            return self.output.with_suffix(".txt").read_text().strip() or "0"
        except FileNotFoundError:
            return "0"

    def result(self) -> Motion | None:
        status = self.process.poll()
        if status is None:
            return None
        if status:
            raise ValueError(f"Analysis exited with code {status}")
        return Motion.load(self.output, self.length)

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.temp.cleanup()
