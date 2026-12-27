import unittest

import numpy as np

from crossybot.character_tracker import BRONZE, GOLD, PEACH, TAUPE, detect_player, draw_player


class CharacterTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((960, 480, 3), np.uint8)

    def test_coincident_colours_and_compression(self):
        self.frame[630:635, 318:323] = (100, 172, 248)
        self.frame[636:640, 320:324] = PEACH
        self.frame[640:645, 320:325] = TAUPE
        hit = detect_player(self.frame)
        self.assertEqual(hit.feet, (320, 659))
        draw_player(self.frame, hit)
        self.assertTrue(self.frame[659, 320].any())

    def test_isolated_or_scattered_colours(self):
        self.assertIsNone(detect_player(self.frame))
        self.frame[600:635, 300:335] = GOLD
        self.assertIsNone(detect_player(self.frame))
        self.frame[100:120, 100:120] = BRONZE
        self.frame[110:115, 100:110] = TAUPE
        self.assertIsNone(detect_player(self.frame))

    def test_stronger_cluster_and_edge_clipping(self):
        for y in (300, 950):
            self.frame[y : y + 4, :4] = GOLD
            self.frame[y : y + 4, 4:8] = BRONZE
            self.frame[y : y + 4, 8:14] = TAUPE
        self.frame[946:950, :4] = GOLD
        hit = detect_player(self.frame)
        self.assertEqual(hit.feet, (2, 959))
        self.assertEqual(hit.box[0], 0)
