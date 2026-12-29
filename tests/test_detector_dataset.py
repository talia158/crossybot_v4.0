"""Check the rendered training targets and compatibility with older checkpoints."""

import random
import unittest
from unittest.mock import patch

import numpy as np

from detector import generate
from detector.common import NAMES, detection_classes


class DatasetTests(unittest.TestCase):
    def test_trains_are_visible_without_boxes(self):
        class EmptyTracks(generate.Scene):
            def place(self, name, *args, **kwargs):
                if not name.startswith("vehicles/train/"):
                    super().place(name, *args, **kwargs)

        with patch.object(generate, "LANES", ["rail"] * 22):
            image, boxes = generate.sample(random.Random(42))
            with patch.object(generate, "Scene", EmptyTracks):
                empty, _ = generate.sample(random.Random(42))
        self.assertFalse(np.array_equal(image, empty))
        self.assertEqual(boxes, [])

    def test_both_trucks_are_cars(self):
        for truck in ("red_truck", "blue_truck"):
            with self.subTest(truck=truck):
                self.assertIn(truck, generate.CARS)
                with (
                    patch.object(generate, "CARS", [truck]),
                    patch.object(generate, "LANES", ["road"] * 22),
                ):
                    _, boxes = generate.sample(random.Random(42))
                self.assertEqual({box[0] for box in boxes}, {0})

    def test_checkpoint_ids_in_display_order(self):
        self.assertEqual(NAMES, ("car", "log"))
        self.assertEqual(detection_classes({0: "car", 1: "log"}), [0, 1])
        self.assertEqual(detection_classes({0: "car", 1: "train", 2: "log"}), [0, 2])
        with self.assertRaises(ValueError):
            detection_classes({0: "car", 1: "train"})
