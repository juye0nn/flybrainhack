"""Standard baselines with the same navigator API as fly.FlyNavigator.

* DeadReckoning: gyro integration (heading) + step counting (distance) -> home vector.
  No vision. This is what an engineer would do first.
* ORBSnapshot: dead reckoning + OpenCV ORB snapshot matching (the standard visual-homing
  baseline): at home it stores one full-resolution frame per heading of the scan; on the way it
  matches the current frame to the stored frames near its heading estimate and corrects the
  heading from the horizontal shift of matched keypoints; near home, familiarity = fraction of
  matched keypoints (used by the same view-matching search as the fly).
"""
import math
import time
from pathlib import Path

import numpy as np

from .fly import PathIntegrator, wrap

FOV_H = math.radians(66)


class DeadReckoning:
    name = "dead_reckoning"
    uses_vision = False
    n_neurons = 0

    def __init__(self):
        self.h = 0.0
        self.pi = PathIntegrator()
        self.see_ms = []

    def reset(self, heading=0.0):
        self.h = heading
        self.pi.reset()

    def imu(self, gyro, dt):
        self.h = wrap(self.h + float(np.sum(gyro)) * dt)

    def walked(self, dist):
        self.pi.step(dist, self.h)

    def see(self, view, mode="run"):
        self.see_ms.append(0.0)

    def familiarity(self, view=None):
        return None

    @property
    def heading(self):
        return self.h

    def home_vector(self):
        return self.pi.home_vector()


class ORBSnapshot(DeadReckoning):
    name = "orb_snapshot"
    uses_vision = True

    def __init__(self, n_features=400, max_dist=48, min_matches=8, alpha=0.5):
        super().__init__()
        import cv2
        self.cv2 = cv2
        self.orb = cv2.ORB_create(nfeatures=n_features, edgeThreshold=10, patchSize=11,
                                  fastThreshold=7)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self.max_dist, self.min_matches, self.alpha = max_dist, min_matches, alpha
        self.snaps = []                       # (heading, xs, descriptors)
        self._last = None

    def reset(self, heading=0.0):
        super().reset(heading)
        self.snaps = []

    def _features(self, frame):
        img = (np.clip(frame, 0, 1) * 255).astype(np.uint8)
        kp, des = self.orb.detectAndCompute(img, None)
        xs = np.array([k.pt[0] for k in kp]) if kp else np.zeros(0)
        return xs, des, img.shape[1]

    def _match(self, xs, des, snap):
        h, sx, sdes = snap
        if des is None or sdes is None or len(des) < 2 or len(sdes) < 2:
            return 0, 0.0
        m = [mm for mm in self.bf.match(des, sdes) if mm.distance < self.max_dist]
        if not m:
            return 0, 0.0
        dx = np.median([xs[mm.queryIdx] - sx[mm.trainIdx] for mm in m])
        return len(m), float(dx)

    def see(self, view, mode="run"):
        t0 = time.perf_counter()
        if view.frame is None:
            self._last = None
            self.see_ms.append(0.0)
            return
        xs, des, W = self._features(view.frame)
        self._last = (xs, des, W)
        if mode == "home":
            if des is not None and len(des) >= self.min_matches:
                self.snaps.append((self.h, xs, des))
        elif mode == "run" and self.snaps and des is not None:
            best = (0, None)
            for snap in self.snaps:
                if abs(wrap(snap[0] - self.h)) < math.radians(60):
                    n, dx = self._match(xs, des, snap)
                    if n > best[0]:
                        best = (n, snap[0] + dx * FOV_H / W)
            if best[0] >= self.min_matches:
                self.h = wrap(self.h + self.alpha * wrap(best[1] - self.h))
        self.see_ms.append(1000 * (time.perf_counter() - t0))

    def familiarity(self, view=None):
        if not self.snaps:
            return None
        if view is not None:
            self.see(view, mode="look")
        if self._last is None or self._last[1] is None:
            return None
        xs, des, W = self._last
        best = 0.0
        for snap in self.snaps:
            if abs(wrap(snap[0] - self.h)) < math.radians(35):
                n, _ = self._match(xs, des, snap)
                best = max(best, n / max(1, len(snap[2])))
        return best


MOBILENET_URL = ("https://media.githubusercontent.com/media/onnx/models/main/validated/vision/"
                 "classification/mobilenet/model/mobilenetv2-12.onnx")
MOBILENET_PATH = Path(__file__).resolve().parent / "data" / "mobilenetv2-12.onnx"


def get_mobilenet():
    """MobileNetV2 (ImageNet-trained, ONNX model zoo, Apache-2.0), ~14 MB, downloaded once."""
    if not MOBILENET_PATH.exists():
        import urllib.request
        print("downloading MobileNetV2 (14 MB) ...")
        urllib.request.urlretrieve(MOBILENET_URL, MOBILENET_PATH)
    return MOBILENET_PATH


class CNNPlace(DeadReckoning):
    """Dead reckoning + MobileNetV2 place embedding (the 'deep learning' visual baseline).
    At home: embed one frame per heading of the scan. On the way: embed the frame, find the most
    similar stored embedding among headings within +-60 deg of the estimate, pull the heading
    toward that snapshot's heading. Familiarity = best cosine similarity."""
    name = "cnn_place"
    uses_vision = True
    view_search = False
    MACS = 300e6                     # MobileNetV2 1.0 @224: ~300 M multiply-adds
    PARAMS = 3.5e6

    def __init__(self, alpha=0.3, min_sim=0.5):
        super().__init__()
        import cv2
        self.cv2 = cv2
        self.net = cv2.dnn.readNetFromONNX(str(get_mobilenet()))
        self.alpha, self.min_sim = alpha, min_sim
        self.snaps = []
        self._last = None

    def reset(self, heading=0.0):
        super().reset(heading)
        self.snaps = []

    def _embed(self, frame):
        img = (np.clip(frame, 0, 1) * 255).astype(np.uint8)
        img = self.cv2.cvtColor(img, self.cv2.COLOR_GRAY2BGR)
        b = self.cv2.dnn.blobFromImage(img, 1 / 58.0, (224, 224), (123.7, 116.3, 103.5), swapRB=True)
        self.net.setInput(b)
        e = self.net.forward().ravel().astype(np.float32)
        e -= e.mean()
        return e / (np.linalg.norm(e) + 1e-9)

    def see(self, view, mode="run"):
        t0 = time.perf_counter()
        if view.frame is None or float(np.std(view.frame)) < 0.01:
            self._last = None
            self.see_ms.append(1000 * (time.perf_counter() - t0))
            return
        e = self._embed(view.frame)
        self._last = e
        if mode == "home":
            self.snaps.append((self.h, e))
        elif mode == "run" and self.snaps:
            cand = [(float(s @ e), h) for h, s in self.snaps if abs(wrap(h - self.h)) < math.radians(60)]
            if cand:
                sim, h = max(cand)
                if sim >= self.min_sim:
                    self.h = wrap(self.h + self.alpha * wrap(h - self.h))
        self.see_ms.append(1000 * (time.perf_counter() - t0))

    def familiarity(self, view=None):
        if view is not None:
            self.see(view, mode="look")
        if self._last is None or not self.snaps:
            return None
        return max(float(s @ self._last) for h, s in self.snaps)
