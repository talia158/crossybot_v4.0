"""Exact-PTS playback and non-destructive measurement overlays."""

import json

import av
import matplotlib.patheffects as effects
import numpy as np
from matplotlib.patches import Rectangle
from matplotlib.widgets import Button


class Preview:
    def __init__(self, fig, rewind, mark_changed):
        self.fig = fig
        self.video = None
        self.rewind = rewind
        self.mark_changed = mark_changed
        self.preview = fig.add_axes([0.745, 0.29, 0.24, 0.54])
        self.measure_hint = fig.text(0.865, 0.85, "", ha="center", va="center", fontsize=9)
        self.status = fig.text(0.865, 0.266, "", ha="center", fontsize=10)
        self.rectangle_button = Button(fig.add_axes([0.76, 0.87, 0.10, 0.045]), "Draw rectangle")
        self.rectangle_button.on_clicked(self.toggle_rectangle)
        for name, callback in [
            ("button_press_event", self.measure_click),
            ("motion_notify_event", self.measure_move),
            ("button_release_event", self.finish_rectangle),
        ]:
            fig.canvas.mpl_connect(name, callback)

    def close_video(self):
        if self.video is not None:
            self.video.close()
            self.video = None

    def load(self, log):
        self.log = log
        path = log.path
        self.close_video()
        self.frames = log.frames
        self.preview.clear()
        self.preview.set_axis_off()
        self.preview.set_navigate(False)
        self.status.set_text("")
        video_path = path.with_suffix(".mp4")
        message = "No video for this log"
        if log.video:
            try:
                self.video = av.open(str(video_path))
                self.stream = self.video.streams.video[0]
                self.stream.thread_count = 1
            except (OSError, av.error.FFmpegError, IndexError):
                self.close_video()
                message = "Video missing or unreadable"
        if self.video is None:
            self.preview.text(
                0.5, 0.5, message, ha="center", va="center", transform=self.preview.transAxes
            )
        self.measure_path = path.with_name(f"measurements_{path.stem}.json")
        self.measurements = {}
        self.measure_error = False
        if self.video is not None and self.measure_path.exists():
            try:
                saved = json.loads(self.measure_path.read_text())
                self.measurements = {item["frame_index"]: item for item in saved["measurements"]}
            except (OSError, ValueError, KeyError, TypeError) as error:
                self.measure_error = True
                print(f"Cannot load {self.measure_path} — {error}")
        (self.ruler,) = self.preview.plot(
            [], [], color="#00ffff", marker="|", markersize=12, markeredgewidth=2, lw=2, zorder=6
        )
        self.rectangle = None
        self.drawing_rectangle = False
        self.rectangle_button.set_active(self.video is not None)
        self.rectangle_button.ax.set_visible(self.video is not None)
        self.rectangle_patch = Rectangle(
            (0, 0),
            1,
            1,
            fill=False,
            edgecolor="#ff52da",
            lw=2,
            visible=False,
            zorder=7,
            path_effects=[effects.withStroke(linewidth=3.5, foreground="#29132e")],
        )
        self.preview.add_patch(self.rectangle_patch)
        self.tracked_patch = Rectangle(
            (0, 0),
            1,
            1,
            fill=False,
            edgecolor="#00ffff",
            lw=1.4,
            visible=False,
            zorder=8,
            path_effects=[effects.withStroke(linewidth=2.8, foreground="#00363b")],
        )
        self.preview.add_patch(self.tracked_patch)
        self.anchor = None
        self.image = None
        self.box = Rectangle((0, 0), 1, 1, edgecolor="yellow", fill=False, lw=1.4)
        self.preview.add_patch(self.box)
        (self.cross,) = self.preview.plot([], [], "+", color="yellow", ms=12, mew=2)

    def read_image(self, target_us):
        # Seek to the preceding keyframe, then decode to the exact recorded PTS.
        base = self.stream.time_base
        target = round(target_us * base.denominator / (1_000_000 * base.numerator))
        self.video.seek(target, stream=self.stream, backward=True)
        for frame in self.video.decode(self.stream):
            if frame.pts == target:
                return frame.to_ndarray(format="rgb24")
            if frame.pts > target:
                break
        return None

    def show(self, i, visible_count, replay, motion, camera_view):
        self.replay = replay
        self.motion = motion
        self.camera_view = camera_view
        self.current_index = i
        self.drawing_rectangle = False
        self.rectangle_patch.set_visible(False)
        self.tracked_patch.set_visible(False)
        self.rectangle_button.label.set_text(
            "Clear rectangle" if self.rectangle else "Draw rectangle"
        )
        self.anchor = None
        self.ruler.set_data([], [])
        self.measure_hint.set_text("")
        self.box.set_visible(False)
        self.cross.set_visible(False)
        if not visible_count:
            if self.image is not None:
                self.image.set_visible(False)
            self.status.set_text("No frames")
            return
        sample = self.frames[i]
        t = self.log.seconds[i]
        pos = sample["position"]
        location = f"({pos[0]}, {pos[1]})" if pos else "No detection"
        if self.video is not None:
            try:
                pixels = self.read_image(sample["video_us"])
            except (av.error.FFmpegError, KeyError):
                pixels = None
            if pixels is None:
                if self.image is not None:
                    self.image.set_visible(False)
                location = "Frame unavailable"
            else:
                if self.image is None:
                    self.image = self.preview.imshow(pixels)
                    self.preview.set_autoscale_on(False)
                else:
                    self.image.set_data(pixels)
                    self.image.set_visible(True)
                self.restore_measurement()
                self.project_rectangle()
                if pos:
                    self.cross.set_data([pos[0]], [pos[1]])
                    self.cross.set_visible(True)
                    if sample.get("box"):
                        self.box.set_bounds(*sample["box"])
                        self.box.set_visible(True)
        self.status.set_text(f"{i + 1}/{visible_count}   •   {t:.3f} s   •   {location}")
        self.fig.canvas.draw_idle()

    def toggle_rectangle(self, event=None):
        if self.video is None:
            return
        if self.rectangle or self.drawing_rectangle:
            self.rectangle = None
            self.drawing_rectangle = False
            self.rectangle_patch.set_visible(False)
            self.tracked_patch.set_visible(False)
            self.rectangle_button.label.set_text("Draw rectangle")
            self.mark_changed(None)
            if self.current_index >= 0:
                self.restore_measurement()
        else:
            self.rewind()
            if self.image is None or not self.image.get_visible():
                return
            self.drawing_rectangle = True
            self.rectangle_button.label.set_text("Cancel")
            self.measure_hint.set_text("Frame 0 · Drag across fixed scenery")
        self.fig.canvas.draw_idle()

    def rectangle_bounds(self, point):
        x, y = self.anchor
        x2, y2 = point
        return min(x, x2), min(y, y2), abs(x2 - x), abs(y2 - y)

    def finish_rectangle(self, event):
        if not self.drawing_rectangle or self.anchor is None or event.button != 1:
            return
        point = self.image_point(event)
        bounds = self.rectangle_bounds(point) if point is not None else None
        if bounds is None or min(bounds[2:]) < 2:
            self.anchor = None
            self.rectangle_patch.set_visible(False)
            self.measure_hint.set_text("Drag diagonally inside the video")
        else:
            self.rectangle = bounds
            self.drawing_rectangle = False
            self.rectangle_button.label.set_text("Clear rectangle")
            self.mark_changed(None)
            self.restore_measurement()
            self.project_rectangle()
        self.fig.canvas.draw_idle()

    def project_rectangle(self):
        if (
            self.rectangle is None
            or self.replay is None
            or self.current_index < 0
            or self.image is None
            or not self.image.get_visible()
        ):
            return
        x, y, width, height = self.rectangle
        # The camera moves right/forward, scenery moves left/down in image pixels.
        dx, dy = self.replay.comparison[self.current_index] - self.replay.comparison[0]
        x, y = x - dx, y + dy
        self.rectangle_patch.set_bounds(x, y, width, height)
        extrapolated = self.current_index >= self.log.fit_count
        self.rectangle_patch.set_linestyle("--" if extrapolated else "-")
        tracking = self.replay.world is not None
        compare = self.camera_view and tracking
        self.rectangle_patch.set_visible(not tracking or compare)
        self.tracked_patch.set_visible(tracking)
        if tracking:
            tx, ty = self.replay.camera[self.current_index] - self.replay.camera[0]
            self.tracked_patch.set_bounds(
                self.rectangle[0] - tx, self.rectangle[1] + ty, width, height
            )
            tracked = np.isfinite(self.motion.scenery[self.current_index]).all()
            self.tracked_patch.set_linestyle("-" if tracked else "--")
        if self.current_index not in self.measurements and self.anchor is None:
            if tracking:
                source = "scenery" if tracked else "gap + model motion"
                model = "     Pink · model" if compare else ""
                self.measure_hint.set_text(f"Cyan · {source}{model}")
            else:
                mode = "Extrapolated" if extrapolated else "Predicted"
                self.measure_hint.set_text(f"{mode} · ({x:.0f}, {y:.0f}) · {width} × {height} px")

    def restore_measurement(self):
        self.anchor = None
        self.ruler.set_data([], [])
        item = self.measurements.get(self.current_index)
        if self.measure_error:
            self.measure_hint.set_text("Cannot read measurements")
        elif item:
            self.ruler.set_data([item["x1"], item["x2"]], [item["y"]] * 2)
            self.measure_hint.set_text(f"{item['length_px']} px  ·  Right-click to clear")
        else:
            self.measure_hint.set_text("Click two points to measure")

    def image_point(self, event):
        if (
            event.inaxes is not self.preview
            or self.image is None
            or not self.image.get_visible()
            or (self.measure_error and not self.drawing_rectangle)
            or event.xdata is None
            or event.ydata is None
            or self.fig.canvas.widgetlock.locked()
        ):
            return None
        # imshow data coordinates are original video pixels, independent of zoom.
        h, w = self.image.get_array().shape[:2]
        return (max(0, min(w - 1, round(event.xdata))), max(0, min(h - 1, round(event.ydata))))

    def measure_move(self, event):
        if self.anchor is None:
            return
        point = self.image_point(event)
        if point is not None:
            if self.drawing_rectangle:
                x, y, width, height = self.rectangle_bounds(point)
                self.rectangle_patch.set_bounds(x, y, width, height)
                self.rectangle_patch.set_linestyle("-")
                self.rectangle_patch.set_visible(True)
                self.measure_hint.set_text(f"Frame 0 · {width} × {height} px")
                self.fig.canvas.draw_idle()
                return
            x, y = self.anchor
            self.ruler.set_data([x, point[0]], [y, y])
            self.measure_hint.set_text(f"{abs(point[0] - x)} px  ·  Click to save")
            self.fig.canvas.draw_idle()

    def measure_click(self, event):
        point = self.image_point(event)
        if point is None or event.button not in (1, 3):
            return
        if self.drawing_rectangle:
            if event.button == 3:
                self.toggle_rectangle()
            else:
                self.anchor = point
            return
        i = self.current_index
        updated = self.measurements.copy()
        if event.button == 3:
            if self.anchor is not None:
                self.restore_measurement()
                self.fig.canvas.draw_idle()
                return
            if i not in updated:
                return
            del updated[i]
        elif self.anchor is None:
            self.anchor = point
            self.ruler.set_data([point[0]], [point[1]])
            self.measure_hint.set_text("Click endpoint  ·  Right-click to cancel")
            self.fig.canvas.draw_idle()
            return
        else:
            x, y = self.anchor
            updated[i] = {
                "frame_index": i,
                "frame_number": i + 1,
                "elapsed_ns": self.frames[i]["elapsed_ns"],
                "x1": x,
                "x2": point[0],
                "y": y,
                "length_px": abs(point[0] - x),
            }

        data = {"log": self.log.path.name, "measurements": [updated[k] for k in sorted(updated)]}
        temp = self.measure_path.with_suffix(".tmp")
        try:
            temp.write_text(json.dumps(data, indent=2) + "\n")
            temp.replace(self.measure_path)
        except OSError as error:
            print(f"Could not save measurements — {error}")
            self.restore_measurement()
            self.measure_hint.set_text("Save failed  ·  Try again")
        else:
            self.measurements = updated
            self.restore_measurement()
        self.fig.canvas.draw_idle()
