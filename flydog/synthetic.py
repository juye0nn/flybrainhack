"""
Synthetic test scenes so everything can be tested without a camera.

Each scene yields BGR frames (320x240, 30 fps) and has ground truth:
  threat (bool), direction, collision_frame (frame where the object would hit).
"""
import numpy as np
import cv2

W, H, FPS = 320, 240, 30


def _background(rng, w=W * 2, h=H * 2):
    """Textured background (random blobs) bigger than the frame so we can shake it."""
    bg = np.full((h, w), 150, np.uint8)
    for _ in range(250):
        c = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        cv2.circle(bg, c, int(rng.integers(3, 18)), int(rng.integers(60, 230)), -1)
    bg = cv2.GaussianBlur(bg, (0, 0), 1.5)
    return cv2.cvtColor(bg, cv2.COLOR_GRAY2BGR)


SCENES = {
    # name: (threat, direction)
    "loom_center": (True, "center"),
    "loom_left": (True, "left"),
    "loom_right": (True, "right"),
    "shake_loom_center": (True, "center"),
    "translate": (False, None),
    "recede": (False, None),
    "shake": (False, None),
    "walk_forward": (False, None),     # whole-field expansion from the camera moving forward
    "static": (False, None),
}


def make_scene(name, n_frames=60, seed=0):
    """Return (frames list, info dict)."""
    rng = np.random.default_rng(seed)
    threat, direction = SCENES[name]
    bg = _background(rng)
    frames = []
    collision = n_frames - 5 if threat else None
    xpos = {"left": 0.2, "center": 0.5, "right": 0.8}
    for t in range(n_frames):
        # camera motion
        ox, oy, zoom = W // 2, H // 2, 1.0
        roll = 0.0
        if name.startswith("shake"):   # camera shake: bob, sway and roll
            ox += int(10 * np.sin(t * 0.9) + rng.normal(0, 3))
            oy += int(7 * np.sin(t * 1.8 + 1) + rng.normal(0, 3))
            roll = 3.0 * np.sin(t * 0.9 + 0.5)
        if name == "walk_forward":
            zoom = 1.0 + 0.006 * t
        crop = bg[oy:oy + H, ox:ox + W].copy()
        if zoom != 1.0 or roll != 0.0:
            M = cv2.getRotationMatrix2D((W / 2, H / 2), roll, zoom)
            crop = cv2.warpAffine(crop, M, (W, H), borderMode=cv2.BORDER_REFLECT)
        frame = crop
        # object
        if name.endswith("loom_center") or name in ("loom_left", "loom_right"):
            # r(t) = r0 * d0 / (d0 - v t): classic looming profile
            # pinhole camera: ball (R=0.15 m) approaches from 4 m to 0.3 m at constant speed
            # r_px = f * R / distance  (f = 300 px for a 320 px wide ~56 deg camera)
            dist = max(4.0 - 3.7 * max(t - 10, 0) / (collision - 10), 0.25)
            r = 300 * 0.15 / dist
            cx = int(xpos[direction] * W)
            # object sits still at 4 m for 10 frames, then starts approaching (onset)
            if True:
                cv2.circle(frame, (cx, H // 2), int(min(r, 200)), (30, 30, 30), -1)
        elif name == "translate":
            cx = int(-30 + (W + 60) * t / n_frames)
            cv2.circle(frame, (cx, H // 2), 25, (30, 30, 30), -1)
        elif name == "recede":
            r = 80 * 8 / (8 + t * 0.5)
            cv2.circle(frame, (W // 2, H // 2), int(r), (30, 30, 30), -1)
        noise = rng.normal(0, 3, frame.shape)
        frame = np.clip(frame.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        frames.append(frame)
    info = {"name": name, "threat": threat, "direction": direction,
            "collision_frame": collision, "onset_frame": 10 if threat else None, "fps": FPS}
    return frames, info


class SyntheticSource:
    """Loops a synthetic scene forever (used by live.py --source synthetic:loom_center)."""

    def __init__(self, name="loom_center", n_frames=60):
        self.names = list(SCENES) if name == "all" else [name]
        self.n = n_frames
        self.i = 0
        self._load()

    def _load(self):
        name = self.names[self.i % len(self.names)]
        self.frames, self.info = make_scene(name, self.n, seed=self.i)
        self.k = 0

    def read(self):
        if self.k >= len(self.frames):
            self.i += 1
            self._load()
        f = self.frames[self.k]
        self.k += 1
        return True, f

    def release(self):
        pass
