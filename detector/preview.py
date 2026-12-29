"""Smooth the live preview without queuing old detections."""

import sys
import time

import cv2

Cocoa = None
if sys.platform == "darwin":
    try:
        import AppKit as Cocoa
        import objc
    except ImportError:
        # Existing installations can still use HighGUI until dependencies are updated.
        pass


class LivePreview:
    """Pace early frames to the emulator's 60 Hz cadence. Present late ones immediately."""

    INTERVAL = 1 / 60
    MAX_WAIT = 0.005

    def __init__(self, title):
        self.title = title
        self.deadline = 0.0

    def pace(self):
        now = time.perf_counter()
        # Follow the previous target, not the actual wake time, to avoid accumulating drift.
        self.deadline = max(now, min(self.deadline + self.INTERVAL, now + self.MAX_WAIT))
        if self.deadline > now:
            time.sleep(self.deadline - now)

    def key(self):
        if Cocoa is None:
            return cv2.waitKey(1) & 255
        # On macOS waitKey(1) can occupy most of a 16.7 ms frame. Drain pending
        # window events on the main thread without waiting for more to arrive.
        with objc.autorelease_pool():
            app = Cocoa.NSApplication.sharedApplication()
            key = None
            while True:
                event = app.nextEventMatchingMask_untilDate_inMode_dequeue_(
                    Cocoa.NSEventMaskAny,
                    Cocoa.NSDate.distantPast(),
                    Cocoa.NSDefaultRunLoopMode,
                    True,
                )
                if event is None:
                    break
                if (
                    event.type() == Cocoa.NSEventTypeKeyDown
                    and event.window() is not None
                    and event.window().title() == self.title
                ):
                    if not event.isARepeat():
                        text = event.charactersIgnoringModifiers().lower()
                        if text in ("q", " ", "\x1b"):
                            key = ord(text)
                    continue
                app.sendEvent_(event)
            app.updateWindows()
            return key

    def show(self, image):
        self.pace()
        cv2.imshow(self.title, image)
        key = self.key()
        paused = key == 32
        while key == 32:
            if cv2.getWindowProperty(self.title, cv2.WND_PROP_VISIBLE) < 1:
                return False, paused
            time.sleep(0.02)
            event = self.key()
            if event in (27, ord("q"), 32):
                key = event
                break
        visible = cv2.getWindowProperty(self.title, cv2.WND_PROP_VISIBLE) >= 1
        return visible and key not in (27, ord("q")), paused
