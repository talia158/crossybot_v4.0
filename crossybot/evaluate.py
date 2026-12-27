"""Report prediction errors on one or more recordings, without opening a window."""

import argparse
from pathlib import Path

import numpy as np

from .analysis import measure
from .camera_model import Model
from .replay import RecordingLog, errors, simulate


def evaluate(path: Path):
    log = RecordingLog.load(path)
    motion = measure(log)
    replay = simulate(log, Model(), motion)
    valid = motion.tracked & (np.arange(len(log.frames)) < log.fit_count)
    return errors(log.positions[valid], replay.player[valid]) + errors(
        motion.scenery[valid], replay.comparison[valid]
    )


def report(name, columns):
    values = " ".join(f"{c.mean():8.3f}" if len(c) else f"{'—':>8}" for c in columns)
    print(f"{name:<34} {len(columns[0]):6} {len(columns[2]):6} {values}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path, nargs="+")
    files = parser.parse_args().logs
    print("Mean absolute error in pixels through the final key-down")
    print(
        f"{'Recording':<34} {'Player':>6} {'Camera':>6} {'Player X':>8} {'Player Y':>8} {'Cam X':>8} {'Cam Y':>8}"
    )
    rows = []
    for path in files:
        row = evaluate(path)
        report(path.stem, row)
        rows.append(row)
    if len(rows) > 1:
        report("All frames", [np.concatenate(c) for c in zip(*rows, strict=True)])


if __name__ == "__main__":
    main()
