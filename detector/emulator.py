"""Start the game without forwarding keyboard or mouse input to Android."""

import os
import re
import shutil
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path


def devices():
    output = subprocess.check_output(["adb", "devices"], text=True, timeout=10)
    return [line.split()[0] for line in output.splitlines() if line.startswith("emulator-")]


def start_avd(avd):
    sdk = (
        os.getenv("ANDROID_HOME")
        or os.getenv("ANDROID_SDK_ROOT")
        or Path.home() / "Library/Android/sdk"
    )
    binary = shutil.which("emulator") or Path(sdk) / "emulator/emulator"
    print(f"Starting Android emulator {avd}…", flush=True)
    return subprocess.Popen(
        [str(binary), "-avd", avd, "-no-audio", "-no-boot-anim", "-no-snapshot-load"],
        stdout=subprocess.DEVNULL,
    )


def wait_for_boot(serial, process):
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        if process is not None and process.poll() is not None:
            raise RuntimeError("Emulator exited during startup. Check the AVD name.")
        if not serial:
            available = devices()
            if len(available) > 1:
                raise RuntimeError("Multiple emulators detected. Select one with --serial.")
            serial = next(iter(available), None)
        if serial:
            boot = subprocess.run(
                ["adb", "-s", serial, "shell", "getprop", "sys.boot_completed"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if boot.stdout.strip() == "1":
                return serial
        time.sleep(1)
    raise TimeoutError("Emulator did not boot within two minutes.")


def open_game(serial, package):
    shell = ["adb", "-s", serial, "shell"]
    if not package:
        output = subprocess.check_output([*shell, "pm", "list", "packages"], text=True, timeout=10)
        games = [
            line.removeprefix("package:")
            for line in output.splitlines()
            if "crossy" in line.lower()
        ]
        if len(games) != 1:
            raise RuntimeError(
                "Install Crossy Road on this AVD or specify its package with --package."
            )
        package = games[0]
    if not re.fullmatch(r"[A-Za-z0-9_.]+", package):
        raise ValueError("Invalid Android package name")
    print(f"Opening {package} on {serial}…", flush=True)
    # As in v3, request exactly one launcher event for the selected package.
    subprocess.run(
        [*shell, "monkey", "-p", package, "-c", "android.intent.category.LAUNCHER", "1"],
        check=True,
        timeout=15,
    )


@contextmanager
def running_game(avd, serial=None, package=None):
    """Leave existing emulators open. Only shut down a process we started."""
    available = devices()
    if serial and serial not in available:
        raise RuntimeError(f"Emulator {serial} is unavailable.")
    if not serial and len(available) > 1:
        raise RuntimeError("Multiple emulators detected. Select one with --serial.")
    process = None if available else start_avd(avd)
    try:
        serial = wait_for_boot(serial or next(iter(available), None), process)
        open_game(serial, package)
        yield serial
    finally:
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
