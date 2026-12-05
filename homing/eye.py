"""One interface for both possible "eyes" on the dog.

* raw camera frame (XIAO ESP32S3 cam over WiFi, any USB/phone camera): ``View.from_frame``
  -> grayscale 8 x 32 strip (what the fly ring neurons see) + the full frame (for ORB).
* Petoi AI vision module (reports coloured cards / blobs as detections, no image):
  ``View.from_detections([(colour, bearing_rad, width_px), ...])`` -> the cards are drawn into
  the same 8 x 32 strip, so the fly navigator runs unchanged. ORB cannot run on this input.
"""
import math

import numpy as np

STRIP = (8, 32)
FOV_H = math.radians(66)
DET_W = 160                                 # detector's image width in px (for width_px)
COLOUR_VALUE = {"red": 0.0, "blue": 0.25, "green": 0.75, "yellow": 1.0}


def to_gray(frame):
    f = np.asarray(frame)
    if f.ndim == 3:                         # BGR (OpenCV) or RGB: plain mean is fine here
        f = f[..., :3].mean(axis=2)
    f = f.astype(np.float32)
    return f / 255.0 if f.max() > 1.5 else f


def block_mean(img, shape):
    """Area-average resize (no OpenCV needed)."""
    H, W = img.shape
    R, C = shape
    re = np.linspace(0, H, R + 1).astype(int)
    ce = np.linspace(0, W, C + 1).astype(int)
    out = np.empty((R, C), np.float32)
    for i in range(R):
        rows = img[re[i]:max(re[i + 1], re[i] + 1)]
        for j in range(C):
            out[i, j] = rows[:, ce[j]:max(ce[j + 1], ce[j] + 1)].mean()
    return out


def class_value(c):
    """Gray level that stands for a landmark class (colour name or vision-module class id)."""
    if c in COLOUR_VALUE:
        return COLOUR_VALUE[c]
    return 0.05 + 0.9 * ((int(c) * 0.618034) % 1.0)


class View:
    def __init__(self, strip, frame=None, dets=None):
        self.strip, self.frame, self.dets = strip, frame, dets

    @classmethod
    def from_frame(cls, frame, strip=STRIP):
        g = to_gray(frame)
        return cls(block_mean(g, strip), frame=g)

    @classmethod
    def from_detections(cls, dets, strip=STRIP, fov=FOV_H, det_w=DET_W):
        R, C = strip
        s = np.full((R, C), 0.5, np.float32)
        for col, bearing, wpx in dets:
            c = (0.5 - bearing / fov) * C                 # bearing + = left = small column
            half = max(0.5, wpx / det_w * C / 2)
            c0, c1 = int(max(0, math.floor(c - half))), int(min(C, math.ceil(c + half)))
            if c1 > c0:
                s[R // 3: R // 3 + max(2, R // 3), c0:c1] = class_value(col)
        return cls(s, frame=None, dets=list(dets))

    @classmethod
    def blind(cls, strip=STRIP):
        return cls(np.zeros(strip, np.float32), frame=np.zeros((120, 160), np.float32))
