"""Matplotlib controls shared by the viewer and its model windows."""

from matplotlib.widgets import TextBox as MatplotlibTextBox

from ..camera_model import PARAMETERS


class TextBox(MatplotlibTextBox):
    def _resize(self, event):
        # Matplotlib 3.11.1 treats resize as a mouse event, but ResizeEvent
        # has no inaxes attribute. Only the edit needs to end here.
        self.stop_typing()


class ModelControls:
    def __init__(self, model):
        self.model = model
        self.window = None
        self.controls = {}

    @property
    def params(self):
        return self.model.params

    def restore(self, saved):
        self.model.restore(saved)
        for key in self.controls:
            self._sync(key)
        if self.window:
            self.window.canvas.draw_idle()

    def _sync(self, key):
        # Text and slider updates must not recursively invoke each other.
        slider, entry = self.controls[key]
        value = self.params[key]
        for widget, new in ((slider, value), (entry, f"{value:g}")):
            widget.eventson = widget.drawon = False
            try:
                widget.set_val(new)
            finally:
                widget.eventson = widget.drawon = True

    def _add_row(self, spec, y, on_change, left):
        from matplotlib.widgets import Slider

        key, label, _, low, high, step = spec
        value = self.params[key]
        slider = Slider(
            self.window.add_axes([left + 0.18, y - 0.017, 0.20, 0.034]),
            label + "  ",
            low,
            high,
            valinit=value,
            valstep=step,
            color="#d17900",
        )
        slider.valtext.set_visible(False)
        entry = TextBox(
            self.window.add_axes([left + 0.395, y - 0.021, 0.084, 0.042]),
            "",
            initial=f"{value:g}",
            textalignment="center",
        )
        self.controls[key] = slider, entry

        def edit(raw):
            try:
                number = float(raw)
            except ValueError:
                number = self.params[key]
            if not low <= number <= high:
                number = self.params[key]
            if key == "lane_limit":
                number = round(number)
            changed = self.params[key] != number
            self.params[key] = number
            self._sync(key)
            self.window.canvas.draw_idle()
            if changed:
                on_change()

        slider.on_changed(edit)
        entry.on_submit(edit)

    def show_controls(self, on_change):
        import matplotlib.pyplot as plt
        from matplotlib.widgets import Button

        if self.window is not None:
            plt.figure(self.window.number)
            self.window.show()
            return
        fig = self.window = plt.figure(figsize=(12, 6.5))
        fig.canvas.manager.set_window_title("Character and camera")
        fig.text(0.035, 0.91, "Character and camera", weight="bold", fontsize=15)
        fig.text(
            0.035,
            0.84,
            "Scenery corrects the player every frame. Replay delay and share only affect the comparison model.",
            color="#49576a",
        )
        for i, spec in enumerate(PARAMETERS):
            column, row = divmod(i, 9)
            self._add_row(spec, 0.765 - row * 0.08, on_change, 0.005 + column * 0.495)
        fig.text(
            0.035,
            0.045,
            "Min move 0 disables filtering. × marks a blocked press. ? keeps the prediction during a detection gap.",
            fontsize=9,
            color="#49576a",
        )

        def reset(event):
            self.restore({})
            on_change()

        self.reset_button = Button(fig.add_axes([0.67, 0.885, 0.29, 0.075]), "Reset defaults")
        self.reset_button.on_clicked(reset)
        fig.canvas.mpl_connect("close_event", self._closed)
        fig.show()

    def _closed(self, event=None):
        self.controls.clear()
        self.window = None
        self.reset_button = None

    def close_controls(self):
        if self.window is not None:
            import matplotlib.pyplot as plt

            plt.close(self.window)
            self._closed()
