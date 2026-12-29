"""Static dataset renderer for the textured triangle meshes from Expo-Crossy-Road."""

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

ASSETS = Path(__file__).resolve().parent / "assets"
WIDTH, HEIGHT = 480, 960


def unit(v):
    return np.asarray(v) / np.linalg.norm(v)


# CrossyCamera's orientation and orthographic zoom at the larger capture size.
BACK = unit([-1.006, 3.409, -2.9])
RIGHT = unit(np.cross([0, 1, 0], BACK))
VIEW = np.stack([RIGHT * 61.3, np.cross(RIGHT, BACK) * 61.3, BACK])
LIGHT = unit([20, 30, 0.05])


@lru_cache(maxsize=48)
def tile(name, quarter_turns=0, texture="0"):
    """Rasterize once per orientation. Translation preserves depth in this projection."""
    folder = ASSETS / name
    lines = next(folder.glob("*.obj")).read_text().splitlines()
    vertices = np.array([line.split()[1:] for line in lines if line.startswith("v ")], float)
    uv = np.array([line.split()[1:3] for line in lines if line.startswith("vt ")], float)
    pixels = cv2.imread(str(folder / f"{texture}.png"))
    uv = (uv * (1, -1) + (0, 1)) * pixels.shape[1::-1]

    for _ in range(quarter_turns % 4):
        vertices[:, [0, 2]] = vertices[:, [2, 0]] * (1, -1)
    points = vertices @ VIEW.T
    offset = np.floor(points[:, :2].min(0)).astype(int)
    points[:, :2] -= offset
    w, h = np.ceil(points[:, :2].max(0)).astype(int) + 1
    rgb = np.zeros((h, w, 3), np.uint8)
    depth = np.full((h, w), -np.inf, np.float32)

    for line in lines:
        if not line.startswith("f "):
            continue
        # All included OBJ files contain triangulated faces and positive UV indices.
        indices = np.array([part.split("/")[:2] for part in line.split()[1:]], int) - 1
        a, b, c = vertices[indices[:, 0]]
        normal = unit(np.cross(b - a, c - a))
        if normal @ BACK <= 0:
            continue
        triangle = points[indices[:, 0]]
        xy = triangle[:, :2]
        left, top = np.floor(xy.min(0)).astype(int)
        right, bottom = np.ceil(xy.max(0)).astype(int)
        y, x = np.mgrid[top:bottom, left:right]
        # Barycentric weights interpolate both texture coordinates and camera depth.
        inv = np.linalg.inv(np.column_stack((xy, np.ones(3))))
        weights = np.stack([x + 0.5, y + 0.5, np.ones_like(x)], axis=-1) @ inv
        z = weights @ triangle[:, 2]
        keep = (weights.min(-1) >= -1e-7) & (z > depth[y, x])
        x, y = x[keep], y[keep]
        depth[y, x] = z[keep]
        u, v = (weights[keep] @ uv[indices[:, 1]]).astype(int).T
        shade = (2 + 1.5 * max(0, normal @ LIGHT)) / np.pi
        rgb[y, x] = np.clip(
            pixels[v.clip(0, pixels.shape[0] - 1), u.clip(0, pixels.shape[1] - 1)] * shade,
            0,
            255,
        )
    return rgb, depth, offset


class Scene:
    def __init__(self):
        self.image = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
        self.depth = np.full((HEIGHT, WIDTH), -np.inf, np.float32)
        self.ids = np.zeros((HEIGHT, WIDTH), np.uint16)

    def place(self, name, position, turn=0, texture="0", instance=0):
        image, depth, offset = tile(name, turn, texture)
        dx, dy, dz = VIEW @ position
        x, y = offset + np.rint([WIDTH / 2 + dx, HEIGHT / 2 + dy]).astype(int)
        h, w = depth.shape
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(WIDTH, x + w), min(HEIGHT, y + h)
        if x0 >= x1 or y0 >= y1:
            return
        dst = np.s_[y0:y1, x0:x1]
        src = np.s_[y0 - y : y1 - y, x0 - x : x1 - x]
        z = depth[src] + dz
        visible = z > self.depth[dst]
        self.depth[dst][visible] = z[visible]
        self.image[dst][visible] = image[src][visible]
        self.ids[dst][visible] = instance
