"""Inspect a synchronized recording in screen, world, camera and lane coordinates."""

import argparse
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.widgets import Button, Slider

from ..camera_model import Model
from ..replay import RecordingLog, errors, simulate
from .preview import Preview
from .widgets import ModelControls, TextBox
from .worker import AnalysisJob

KEYS = {
    "up": ("↑", "#09836b"),
    "down": ("↓", "#ca4e24"),
    "left": ("←", "#8147bd"),
    "right": ("→", "#bc3271"),
}
INK = "#142d44"
BLUE = "#196691"
ORANGE = "#d17900"


class Viewer:
    def __init__(self, paths, index=0, shift_ms=None):
        self.paths = paths
        self.model = Model()
        self.controls = ModelControls(self.model)
        self.cache = {}
        self.job = None
        self.cutoff = self.scrubber = None
        self.fig, self.axes = plt.subplots(2, 1, sharex=True, figsize=(14, 8), facecolor="#f6f9fb")
        self.fig.canvas.manager.set_window_title("Crossybot · trajectory inspector")
        self.fig.subplots_adjust(left=0.085, right=0.72, top=0.81, bottom=0.32, hspace=0.2)
        self.title = self.fig.text(0.085, 0.947, "", fontsize=13, weight="bold", color=INK)
        self.summary = self.fig.text(0.085, 0.906, "", color="#49576a")
        self.metrics = self.fig.text(0.72, 0.906, "", ha="right", color=INK)
        self.readout = self.fig.text(0.865, 0.244, "", ha="center", fontsize=9, color=BLUE)
        self.state = self.fig.text(0.03, 0.155, "", color=INK, fontsize=9)
        handles = [
            Line2D([], [], color=BLUE, label="Measured", lw=2),
            Line2D([], [], color=ORANGE, label="Model", ls="--", lw=2),
        ]
        handles.extend(
            Line2D([], [], label=f"{arrow} {key.title()}", color=color)
            for key, (arrow, color) in KEYS.items()
        )
        self.fig.legend(
            handles=handles,
            ncol=6,
            bbox_to_anchor=(0.075, 0.894),
            loc="upper left",
            frameon=False,
            columnspacing=1.2,
            handlelength=1.5,
        )
        self.buttons = []
        self.camera_button = self.button(
            [0.486, 0.932, 0.11, 0.046], "Show camera", lambda _: self.view("camera")
        )
        self.lane_button = self.button([0.604, 0.932, 0.116, 0.046], "Lane scroll", self.lanes)
        self.world_button = self.button(
            [0.02, 0.19, 0.108, 0.043], "World XY", lambda _: self.view("world")
        )
        self.button(
            [0.565, 0.845, 0.155, 0.043],
            "Model controls",
            lambda _: self.controls.show_controls(self.recompute),
        )
        self.button([0.76, 0.932, 0.1, 0.046], "Previous", lambda _: self.load(self.index - 1))
        self.button([0.87, 0.932, 0.1, 0.046], "Next", lambda _: self.load(self.index + 1))
        self.save_button = self.button([0.87, 0.87, 0.1, 0.045], "Save settings", self.save)
        self.preview = Preview(self.fig, self.rewind, self.mark_changed)
        self.timer = self.fig.canvas.new_timer(interval=200)
        self.timer.add_callback(self.poll)
        self.fig.canvas.mpl_connect("close_event", self.close)
        self.load(index, shift_ms)

    def button(self, bounds, label, action):
        button = Button(self.fig.add_axes(bounds), label, color="#e7eef3", hovercolor="#c9e3ed")
        button.label.set_color(INK)
        button.on_clicked(action)
        self.buttons.append(button)
        return button

    def mark_changed(self, event=None):
        self.save_button.label.set_text("Save settings")

    def save(self, event=None):
        self.models["camera_model"] = self.model.settings()
        data = {
            "models": self.models,
            "rectangle": self.preview.rectangle,
            "cutoff_s": float(self.cutoff.val),
            "frame_index": int(self.scrubber.val),
            "shift_ms": int(self.shift.val),
            "gap_ms": int(self.gap.val),
        }
        temp = self.settings.with_suffix(".tmp")
        try:
            temp.write_text(json.dumps(data, indent=2) + "\n")
            temp.replace(self.settings)
            self.save_button.label.set_text("Settings saved")
        except OSError as error:
            print(f"Cannot save settings — {error}")
            self.save_button.label.set_text("Retry save")
        self.fig.canvas.draw_idle()

    def restore(self):
        self.settings = self.log.path.with_name(f".viewer_{self.log.path.stem}.json")
        self.models = {}
        try:
            data = json.loads(self.settings.read_text())
            cutoff = float(data["cutoff_s"])
            if not math.isfinite(cutoff):
                raise ValueError("Invalid cutoff")
            values = (
                int(data["shift_ms"]),
                max(0, int(data["gap_ms"])),
                cutoff,
                int(data["frame_index"]),
            )
            rect = data.get("rectangle")
            if (
                isinstance(rect, list)
                and len(rect) == 4
                and all(isinstance(v, int) for v in rect)
                and min(rect[2:]) > 0
            ):
                self.preview.rectangle = rect
            if isinstance(data.get("models"), dict):
                self.models = data["models"]
            return values
        except FileNotFoundError:
            pass
        except (OSError, ValueError, TypeError, KeyError, OverflowError) as error:
            print(f"Ignoring invalid settings — {error}")
        return 244, 166, self.log.duration, 0

    def load(self, index, shift_ms=None):
        self.stop_job()
        self.index = index % len(self.paths)
        self.log = log = RecordingLog.load(self.paths[self.index])
        self.motion = self.cache.get(log.path)
        self.mode = "screen"
        self.preview.load(log)
        shift, gap, end, frame = self.restore()
        self.controls.restore(self.models.get("camera_model", {}))
        self.title.set_text(f"{self.index + 1} / {len(self.paths)}    {log.path.name}")
        missing = np.isnan(log.positions[:, 0]).sum()
        self.summary.set_text(
            f"{log.duration:.2f} s    •    {len(log.frames)} frames    •    {missing} missing    •    {len(log.presses)} inputs"
        )
        self.reset_axes()
        self.setup_sliders(shift if shift_ms is None else shift_ms, gap, end, frame)
        self.recompute()
        if self.preview.video and self.motion is None:
            self.start_job()

    def reset_axes(self):
        self.traces = []
        self.markers = []
        for ax in self.axes:
            ax.clear()
            ax.grid(color="#e0e8ef", lw=0.7)
            ax.spines[["top", "right"]].set_visible(False)
            (measured,) = ax.plot([], [], color=BLUE, lw=1.7, marker=".", ms=2, zorder=3)
            (predicted,) = ax.plot([], [], "--", color=ORANGE, lw=1.7, zorder=4)
            cursor = ax.axvline(0, color=INK, ls="--", lw=1.1, zorder=5)
            self.traces.append((measured, predicted, cursor))
            ax.margins(y=0.13)
            ax.callbacks.connect("xlim_changed", self.update_labels)
        for press in self.log.presses:
            key = press["key"]
            ax = self.axes[0 if key in ("left", "right") else 1]
            arrow, color = KEYS[key]
            line = ax.axvline(0, color=color, lw=1, alpha=0.65)
            label = ax.text(
                0,
                1.015,
                arrow,
                transform=ax.get_xaxis_transform(),
                color=color,
                ha="center",
                fontsize=13,
            )
            self.markers.append((line, label, arrow))
        self.axes[-1].set_xlabel("Elapsed time (s)")

    def setup_sliders(self, shift, gap, end, frame):
        duration = max(0.001, self.log.duration)
        if self.cutoff is None:
            self.shift = self.timing_control("Key shift (ms)", 0.094, True)
            self.gap = self.timing_control("Min gap (ms)", 0.036, False)
            self.cutoff_ax = self.fig.add_axes([0.21, 0.207, 0.67, 0.032])
            self.scrub_ax = self.fig.add_axes([0.21, 0.145, 0.76, 0.032])
        else:
            for slider in (self.cutoff, self.scrubber):
                slider.disconnect_events()
                slider.ax.clear()
        for slider, value in [(self.shift, shift), (self.gap, gap)]:
            slider.eventson = False
            slider.set_val(value)
            slider.eventson = True
            slider.entry.eventson = False
            slider.entry.set_val(str(value))
            slider.entry.eventson = True
        end = max(0, min(end, duration))
        self.cutoff = Slider(
            self.cutoff_ax,
            "Cutoff (s)  ",
            0,
            duration,
            valinit=end,
            valfmt="%.3f s",
            color="#09836b",
        )
        self.cutoff.on_changed(self.set_cutoff)
        last = max(0, len(self.log.frames) - 1)
        self.scrubber = Slider(
            self.scrub_ax,
            "Frame  ",
            0,
            max(1, last),
            valinit=min(last, max(0, frame)),
            valstep=1,
            color=BLUE,
        )
        self.scrubber.valtext.set_visible(False)
        self.scrubber.on_changed(self.show_frame)

    def timing_control(self, label, y, signed):
        slider = Slider(
            self.fig.add_axes([0.21, y - 0.016, 0.49, 0.032]),
            label + "  ",
            -1000 if signed else 0,
            1000,
            valstep=1,
            color=BLUE,
        )
        slider.valtext.set_visible(False)
        entry = TextBox(
            self.fig.add_axes([0.74, y - 0.022, 0.105, 0.044]),
            "",
            initial="0",
            textalignment="center",
        )
        slider.entry = entry

        def changed(value):
            entry.eventson = False
            entry.set_val(str(int(value)))
            entry.eventson = True
            self.recompute()

        def submit(text):
            try:
                value = int(text)
            except ValueError:
                value = slider.val
            slider.set_val(min(slider.valmax, max(slider.valmin, value)))

        slider.on_changed(changed)
        entry.on_submit(submit)
        self.button([0.87, y - 0.022, 0.1, 0.044], "Zero", lambda _: slider.set_val(0))
        return slider

    def start_job(self):
        self.job = AnalysisJob(self.log)
        self.timer.start()
        self.lane_button.label.set_text("Cancel · 0%")
        self.state.set_text("Tracking scenery…")
        self.fig.canvas.draw_idle()

    def stop_job(self):
        if self.job:
            self.timer.stop()
            self.job.close()
            self.job = None

    def poll(self):
        if not self.job:
            return
        try:
            motion = self.job.result()
            if motion is None:
                self.lane_button.label.set_text(f"Cancel · {self.job.progress()}%")
                self.fig.canvas.draw_idle()
                return
            self.motion = self.cache[self.log.path] = motion
        except (OSError, ValueError) as error:
            print(f"Video analysis failed — {error}")
        self.stop_job()
        self.recompute()

    def lanes(self, event=None):
        if self.job:
            self.stop_job()
            self.refresh()
        elif self.motion is None:
            self.start_job()
        else:
            self.view("lanes")

    def view(self, mode):
        self.mode = "screen" if mode == self.mode else mode
        self.refresh()

    def recompute(self, event=None):
        self.replay = simulate(self.log, self.model, self.motion, self.gap.val, self.shift.val)
        for i, (line, label, arrow) in enumerate(self.markers):
            t = self.replay.times[i]
            reason = self.replay.status.get(i)
            line.set_xdata([t, t])
            line.set_linestyle({"blocked": "--", "missing": ":"}.get(reason, "-"))
            label.set_x(t)
            label.set_text(arrow + {"blocked": "×", "missing": "?"}.get(reason, ""))
        self.set_cutoff(self.cutoff.val)
        self.save_button.label.set_text("Save settings")

    def update_labels(self, ax):
        lo, hi = sorted(ax.get_xlim())
        for line, label, _ in self.markers:
            t = line.get_xdata()[0]
            label.set_visible(lo <= t <= hi)

    def set_cutoff(self, end):
        self.count = int(np.searchsorted(self.log.seconds, end, side="right"))
        last = max(0, self.count - 1)
        self.scrubber.valmax = last
        self.scrub_ax.set_xlim(0, max(1, last))
        self.scrubber.set_active(last > 0)
        self.axes[0].set_xlim(0, max(end, 1e-6))
        self.refresh()

    def series(self):
        r = self.replay
        if self.mode == "camera":
            comparison = r.comparison.copy()
            comparison[:, 1] = self.motion.lanes
            return self.motion.scenery, comparison, ("Camera right", "Camera forward")
        if self.mode == "world":
            return r.measured_world, r.world, ("World X", "World Y down")
        if self.mode == "lanes":
            return (
                np.column_stack((self.log.positions[:, 0], self.motion.lanes)),
                np.column_stack((r.player[:, 0], np.full(len(r.player), np.nan))),
                ("Screen X", "Lane scroll"),
            )
        return self.log.positions, r.player, ("Screen X", "Screen Y")

    def refresh(self):
        n = self.count
        fit = min(n, self.log.fit_count)
        tracking = self.replay.world is not None
        self.camera_button.ax.set_visible(tracking)
        self.world_button.ax.set_visible(tracking)
        self.lane_button.ax.set_visible(self.preview.video is not None)
        self.camera_button.label.set_text("Show player" if self.mode == "camera" else "Show camera")
        self.world_button.label.set_text("Screen XY" if self.mode == "world" else "World XY")
        if not self.job:
            self.lane_button.label.set_text(
                "Run analysis"
                if self.motion is None
                else "Show player"
                if self.mode == "lanes"
                else "Lane scroll"
            )
            self.state.set_text(
                f"Updates · {(self.replay.updates < n).sum()}/{n}"
                if tracking
                else "Replay fallback"
            )
        measured, predicted, labels = self.series()
        for i, (ax, (trace, overlay, _)) in enumerate(zip(self.axes, self.traces, strict=True)):
            ax.set_ylabel(labels[i] + " (px)")
            trace.set_data(self.log.seconds[:n], measured[:n, i])
            overlay.set_data(self.log.seconds[:fit], predicted[:fit, i])
            ax.relim()
            ax.autoscale(enable=True, axis="y")
        valid = self.motion.tracked[:fit] if tracking else np.ones(fit, dtype=bool)
        diff = errors(measured[:fit][valid], predicted[:fit][valid])
        values = [f"{a.mean():.2f} px" if len(a) else "—" for a in diff]
        self.metrics.set_text(
            f"MAE    X {values[0]}    Y {values[1]}" if fit else "No frames to score"
        )
        self.scrubber.set_val(min(self.scrubber.val, max(n - 1, 0)))

    def rewind(self):
        if not self.count:
            self.cutoff.set_val(self.cutoff.valmax)
        self.scrubber.set_val(0)

    def show_frame(self, value):
        i = min(int(value), self.count - 1)
        self.mark_changed()
        for _, _, cursor in self.traces:
            cursor.set_visible(i >= 0)
            if i >= 0:
                cursor.set_xdata([self.log.seconds[i]] * 2)
        self.preview.show(i, self.count, self.replay, self.motion, self.mode == "camera")
        message = ""
        if i >= 0 and self.replay.world is not None:
            if not self.motion.tracked[i]:
                message = "Scenery tracking gap"
            elif self.mode == "camera":
                dx, dy = self.replay.comparison[i] - self.motion.scenery[i]
                message = f"Model − scenery    X {dx:+.2f}    Y {dy:+.2f} px"
            else:
                x, y = (self.replay.world if self.mode == "world" else self.replay.player)[i]
                message = f"Prediction    X {x:.1f}    Y {y:.1f} px"
        self.readout.set_text(message)
        self.fig.canvas.draw_idle()

    def close(self, event=None):
        self.stop_job()
        self.controls.close_controls()
        self.preview.close_video()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", nargs="?", type=Path)
    parser.add_argument("--shift-ms", type=int)
    args = parser.parse_args()
    folder = args.log.parent if args.log else Path("logs")
    paths = sorted(folder.glob("char_pos_*.json"), reverse=True)
    if args.log and not args.log.is_file():
        parser.error(f"Missing recording {args.log}")
    if args.log and args.log not in paths:
        paths.insert(0, args.log)
    if not paths:
        parser.error("No recordings found. Run crossy-demo or supply a JSON path.")
    viewer = Viewer(paths, paths.index(args.log) if args.log else 0, args.shift_ms)
    try:
        plt.show()
    finally:
        viewer.close()


if __name__ == "__main__":
    main()
