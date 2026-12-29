"""Exercise the detector's emulator lifecycle without starting Android."""

import unittest
from unittest.mock import Mock, patch

from detector import emulator


class EmulatorTests(unittest.TestCase):
    @patch.object(emulator, "open_game")
    @patch.object(emulator, "start_avd")
    @patch.object(emulator, "devices", side_effect=[[], ["emulator-5554"]])
    def test_cold_start_and_cleanup(self, devices, start, launch):
        process = start.return_value
        process.poll.return_value = None
        with patch.object(emulator.subprocess, "run", return_value=Mock(stdout="1\n")):
            with emulator.running_game("Small_Phone") as serial:
                self.assertEqual(serial, "emulator-5554")
                launch.assert_called_once_with(serial, None)
                process.terminate.assert_not_called()
        start.assert_called_once_with("Small_Phone")
        process.terminate.assert_called_once()

    @patch.object(emulator, "start_avd")
    @patch.object(emulator, "devices", return_value=["emulator-5554", "emulator-5556"])
    def test_existing_device_requires_selection_and_stays_open(self, devices, start):
        with self.assertRaisesRegex(RuntimeError, "--serial"), emulator.running_game("Small_Phone"):
            self.fail("Should have requested a device")
        with patch.object(emulator.subprocess, "run", return_value=Mock(stdout="1\n")) as run:
            with emulator.running_game("Small_Phone", "emulator-5556", "com.example.crossy"):
                pass
        start.assert_not_called()
        self.assertEqual(
            [call.args[0][1:3] for call in run.call_args_list], [["-s", "emulator-5556"]] * 2
        )
        self.assertEqual(run.call_args.args[0][-1], "1")

    @patch.object(emulator, "open_game", side_effect=RuntimeError("missing package"))
    @patch.object(emulator, "wait_for_boot", return_value="emulator-5554")
    @patch.object(emulator, "start_avd")
    @patch.object(emulator, "devices", return_value=[])
    def test_launch_failure_cleans_up_started_emulator(self, devices, start, boot, launch):
        start.return_value.poll.return_value = None
        with (
            self.assertRaisesRegex(RuntimeError, "missing package"),
            emulator.running_game("Small_Phone"),
        ):
            self.fail("Should have failed to open the app")
        start.return_value.terminate.assert_called_once()
