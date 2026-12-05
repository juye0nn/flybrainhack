"""
Baseline detectors to compare against the fly circuit.

1. FrameDiffDetector  - classic "something changed" detector (absdiff + threshold).
2. MobileNetDetector  - torchvision SSDLite-MobileNetV3 object detector; DANGER when a
                        detected box grows fast (approaching). Needs torch + torchvision.
"""
import time
from collections import deque

import numpy as np
import cv2

from .base import Detection, Detector, column_to_direction


class FrameDiffDetector(Detector):
    name = "framediff"

    def __init__(self, size=(160, 120), pix_thresh=25, area_thresh=0.06, consecutive=2):
        self.size, self.pix_thresh = size, pix_thresh
        self.area_thresh, self.consecutive = area_thresh, consecutive
        self.reset()

    def reset(self):
        self.prev = None
        self.count = 0

    def n_params(self):
        return 3

    def process(self, frame_bgr):
        g = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if frame_bgr.ndim == 3 else frame_bgr
        g = cv2.GaussianBlur(cv2.resize(g, self.size, interpolation=cv2.INTER_AREA), (5, 5), 0)
        if self.prev is None:
            self.prev = g
            return Detection(False, None, 0.0, {})
        mask = (cv2.absdiff(g, self.prev) > self.pix_thresh)
        self.prev = g
        thirds = np.array_split(np.arange(mask.shape[1]), 3)
        fr = np.array([mask[:, t].mean() for t in thirds])
        score = float(fr.max())
        self.count = self.count + 1 if score > self.area_thresh else 0
        danger = self.count >= self.consecutive
        direction = ["left", "center", "right"][int(fr.argmax())] if danger else None
        return Detection(danger, direction, score, {"mask": mask, "fractions": fr,
                                                   "threshold": self.area_thresh})


class MobileNetDetector(Detector):
    """SSDLite320 + MobileNetV3-Large (COCO). Approach = box area growing quickly."""
    name = "mobilenet"

    def __init__(self, score_thresh=0.4, growth_thresh=1.25, min_area=0.03, history=3,
                 classes=None, device="cpu", pretrained=True):
        try:
            import torch
            import torchvision
            from torchvision.models.detection import (ssdlite320_mobilenet_v3_large,
                                                      SSDLite320_MobileNet_V3_Large_Weights)
        except ImportError as e:
            raise SystemExit("MobileNet baseline needs torch + torchvision: "
                             "pip install -r requirements-ml.txt") from e
        self.torch = torch
        w = SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
        # pretrained=False only for offline smoke tests (random weights, same speed)
        self.model = ssdlite320_mobilenet_v3_large(
            weights=w if pretrained else None, weights_backbone=None).eval().to(device)
        self.categories = w.meta["categories"]
        self.device = device
        self.score_thresh, self.growth_thresh = score_thresh, growth_thresh
        self.min_area, self.history = min_area, history
        self.classes = classes  # None = any class
        torch.set_num_threads(max(1, torch.get_num_threads()))
        self.reset()

    def reset(self):
        self.areas = deque(maxlen=self.history + 1)

    def n_params(self):
        return sum(p.numel() for p in self.model.parameters())

    def process(self, frame_bgr):
        torch = self.torch
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        x = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255).to(self.device)
        with torch.no_grad():
            out = self.model([x])[0]
        keep = out["scores"] > self.score_thresh
        boxes = out["boxes"][keep].cpu().numpy()
        labels = out["labels"][keep].cpu().numpy()
        if self.classes is not None:
            m = np.isin(labels, self.classes)
            boxes, labels = boxes[m], labels[m]
        if len(boxes) == 0:
            self.areas.append(0.0)
            return Detection(False, None, 0.0, {"boxes": boxes})
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]) / (w * h)
        i = int(areas.argmax())
        a = float(areas[i])
        self.areas.append(a)
        growth = a / self.areas[0] if len(self.areas) > self.history and self.areas[0] > 0 else 1.0
        danger = a > self.min_area and growth > self.growth_thresh
        cx = (boxes[i, 0] + boxes[i, 2]) / 2 / w
        names = [self.categories[l] for l in labels]
        return Detection(danger, column_to_direction(cx) if danger else None, float(growth),
                         {"boxes": boxes, "names": names, "area": a})


def make_detector(name, **kw):
    name = name.lower()
    if name == "fly":
        from .fly_circuit import FlyLoomingDetector
        return FlyLoomingDetector(**kw)
    if name == "fly_noego":   # ablation: no ego-motion suppression
        from .fly_circuit import FlyLoomingDetector, FlyParams
        return FlyLoomingDetector(FlyParams(ego_subtract=False, ego_gain=0.0))
    if name == "fly_hand":    # ignore connectome_weights.json (hand-coded weights)
        from .fly_circuit import FlyLoomingDetector
        return FlyLoomingDetector(connectome_json=False)
    if name == "fly_noinh":   # ablation: no LPi inward-motion inhibition
        from .fly_circuit import FlyLoomingDetector, FlyParams
        return FlyLoomingDetector(FlyParams(inh_w=0.0))
    if name == "framediff":
        return FrameDiffDetector(**kw)
    if name == "mobilenet":
        return MobileNetDetector(**kw)
    raise ValueError(f"unknown detector {name}")
