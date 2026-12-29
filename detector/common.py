"""Geometry shared between generation and live screen capture."""

import cv2
import numpy as np

NAMES = ("car", "train", "log")
COLORS = ((246, 211, 61), (109, 112, 255), (67, 194, 255))


def rectify(frame, *, mask=False):
    """Apply the recorder's centered 14.5 degree rotation and horizontal shear."""
    height, width = frame.shape[:2]
    center = (width / 2, height / 2)
    rotation = cv2.getRotationMatrix2D(center, 14.5, 1)
    shear = np.tan(np.deg2rad(14.5))
    rotation[0] += shear * rotation[1]
    rotation[0, 2] -= shear * center[1]
    mode = cv2.INTER_NEAREST if mask else cv2.INTER_LINEAR
    return cv2.warpAffine(frame, rotation, (width, height), flags=mode)
