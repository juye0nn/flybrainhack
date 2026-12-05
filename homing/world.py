"""Simulated room + Petoi Bittle for visual homing.

Units: metres, seconds, radians; angles positive = counter-clockwise = LEFT.

* Room: walls at +-ROOM (6 x 6 m) covered with random "furniture" segments (brightness,
  height, horizontal bands) plus a few coloured landmark cards at dog eye level.
* Dog: moves only in skills, like the real Bittle: turn in place (vtL / vtR) or walk (wkF),
  each for a duration, then pauses. Each trial has an unknown stride factor, walk veer and
  turn-rate factor, so odometry (step counting) is wrong in a systematic way.
* IMU: gyro yaw rate with per-trial bias, noise and +-250 deg/s saturation (MPU6050 default).
* Camera: forward-facing, 66 deg x 50 deg, 160 x 120 grayscale (XIAO ESP32S3 cam class), or
  a detector that reports coloured cards as (colour, bearing, width) (Petoi AI vision module).
"""
import math
from dataclasses import dataclass

import numpy as np

ROOM = 3.0                  # half side of the room (walls at +-3 m)
CAM_H = 0.08                # camera height (m)
FOV_H = math.radians(66)
EL_LO, EL_HI = math.radians(-12), math.radians(38)
IMG_W, IMG_H = 160, 120
GYRO_SAT = math.radians(250)

WALK_SPEED = 0.10           # nominal walk speed (m/s), Bittle wkF on a hard floor
TURN_RATE = math.radians(60)  # nominal turn-in-place rate (rad/s)
SKILL_S = 0.5               # one walk skill = 0.5 s
CARD_COLOURS = ("red", "green", "blue", "yellow")


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


# ---------------------------------------------------------------- room
class Room:
    """Walls described as a 1D strip along the perimeter (s in [0, 4 * 2 ROOM))."""

    def __init__(self, seed=0, n_cards=6):
        rng = np.random.default_rng(1000 + seed)
        per = 8 * ROOM
        edges = [0.0]
        while edges[-1] < per:
            edges.append(edges[-1] + rng.uniform(0.25, 1.2))
        edges[-1] = per
        self.edges = np.array(edges)
        n = len(edges) - 1
        self.bright = rng.uniform(0.1, 0.95, n)
        self.top = rng.uniform(0.25, 2.6, n)
        self.band = rng.uniform(0.15, 0.8, n) * (rng.random(n) < 0.5)
        # cards: (s centre, width, z bottom, z top, gray, colour)
        cs = (np.arange(n_cards) + rng.uniform(0.2, 0.8, n_cards)) * per / n_cards
        self.cards = [(float(s), 0.30, 0.05, 0.35, float(g), CARD_COLOURS[i % len(CARD_COLOURS)])
                      for i, (s, g) in enumerate(zip(cs, rng.choice([0.05, 0.98], n_cards)))]

    @staticmethod
    def cast(x, y, ang):
        """Hit distance and perimeter coordinate s for rays from (x, y) at angles ang."""
        c, s = np.cos(ang), np.sin(ang)
        with np.errstate(divide="ignore", invalid="ignore"):
            tx = np.where(c > 0, (ROOM - x) / c, np.where(c < 0, (-ROOM - x) / c, np.inf))
            ty = np.where(s > 0, (ROOM - y) / s, np.where(s < 0, (-ROOM - y) / s, np.inf))
        t = np.minimum(tx, ty)
        px, py = x + t * c, y + t * s
        L = 2 * ROOM
        # perimeter coordinate: bottom wall (y=-R) left->right, right wall up, top wall right->left, left wall down
        sp = np.where(tx < ty,
                      np.where(c > 0, L + (py + ROOM), 3 * L + (ROOM - py)),
                      np.where(s < 0, px + ROOM, 2 * L + (ROOM - px)))
        return t, sp

    def render(self, x, y, h, rng=None, w=IMG_W, hh=IMG_H, noise=0.02, gain=1.0):
        """Grayscale image in [0, 1], shape (hh, w); column 0 = left edge of view."""
        az = h + FOV_H / 2 - (np.arange(w) + 0.5) / w * FOV_H
        el = EL_HI - (np.arange(hh) + 0.5) / hh * (EL_HI - EL_LO)
        d, sp = self.cast(x, y, az)
        seg = np.clip(np.searchsorted(self.edges, sp, side="right") - 1, 0, len(self.bright) - 1)
        z = CAM_H + d[None, :] * np.tan(el)[:, None]                      # (hh, w)
        wall = self.bright[seg][None, :] + self.band[seg][None, :] * 0.3 * np.sign(np.sin(2 * np.pi * z / 0.3))
        img = np.where(z > self.top[seg][None, :], 0.8, wall)
        for (sc, cw, z0, z1, g, _) in self.cards:
            on = np.abs((sp - sc + 4 * ROOM) % (8 * ROOM) - 4 * ROOM) < cw / 2
            img = np.where(on[None, :] & (z > z0) & (z < z1), g, img)
        # floor: faint tiles
        with np.errstate(divide="ignore"):
            fd = np.where(el < 0, CAM_H / np.tan(-el), np.inf)[:, None]
        fx, fy = x + fd * np.cos(az)[None, :], y + fd * np.sin(az)[None, :]
        with np.errstate(invalid="ignore"):
            tiles = 0.33 + 0.05 * np.sign(np.sin(np.pi * fx / 0.3) * np.sin(np.pi * fy / 0.3))
        img = np.where(z < 0, tiles, img)
        img = np.clip(img * gain, 0, 1)
        if rng is not None and noise:
            img = np.clip(img + rng.normal(0, noise, img.shape), 0, 1)
        return img

    def detect(self, x, y, h, rng=None, min_px=4, max_d=4.5):
        """Petoi-vision-module style output: list of (colour, bearing rad (+ = left), width px)."""
        out = []
        for (sc, cw, z0, z1, g, col) in self.cards:
            # card centre in the world
            L = 2 * ROOM
            k, u = int(sc // L) % 4, sc % L
            cx, cy = [(-ROOM + u, -ROOM), (ROOM, -ROOM + u), (ROOM - u, ROOM), (-ROOM, ROOM - u)][k]
            dx, dy = cx - x, cy - y
            d = math.hypot(dx, dy)
            b = wrap(math.atan2(dy, dx) - h)
            wpx = cw / max(d, 1e-3) / FOV_H * IMG_W
            if abs(b) < FOV_H / 2 and d < max_d and wpx >= min_px:
                # occlusion is ignored (cards are on the walls, nothing in between)
                if rng is not None:
                    b += rng.normal(0, math.radians(2))
                    wpx *= 1 + rng.normal(0, 0.05)
                out.append((col, float(b), float(wpx)))
        return out


# ---------------------------------------------------------------- dog + IMU
@dataclass
class DogParams:
    stride: float = 1.0          # true / nominal walk distance (unknown to the robot)
    veer: float = 0.0            # mean heading change per walk skill (rad)
    veer_sd: float = math.radians(4)
    stride_sd: float = 0.15
    turn_gain: float = 1.0       # true / nominal turn rate
    gyro_bias: float = 0.0       # rad/s
    gyro_sd: float = math.radians(1.0)

    @classmethod
    def random(cls, rng):
        return cls(stride=rng.uniform(0.7, 1.3), veer=rng.normal(0, math.radians(3)),
                   turn_gain=rng.uniform(0.75, 1.25), gyro_bias=rng.normal(0, math.radians(0.5)))


class Dog:
    """True pose + the skill physics. ``skill`` returns the IMU yaw-rate samples (50 Hz)."""
    DT = 0.02

    def __init__(self, x, y, h, params: DogParams, rng):
        self.x, self.y, self.h, self.p, self.rng = x, y, h, params, rng
        self.odo = 0.0          # true walked distance (m)
        self.t = 0.0            # time spent in skills + pauses (s)

    def _gyro(self, w):
        g = w + self.p.gyro_bias + self.rng.normal(0, self.p.gyro_sd)
        return float(np.clip(g, -GYRO_SAT, GYRO_SAT))

    def skill(self, name, dur):
        """Run 'walk' | 'left' | 'right' for dur seconds. Returns list of gyro samples."""
        n = max(1, int(round(dur / self.DT)))
        self.t += n * self.DT + 0.2
        gy = []
        if name == "walk":
            dist = WALK_SPEED * dur * self.p.stride * (1 + self.rng.normal(0, self.p.stride_sd))
            dh = (self.p.veer + self.rng.normal(0, self.p.veer_sd)) * dur / SKILL_S
            for _ in range(n):
                self.h = wrap(self.h + dh / n)
                x0, y0 = self.x, self.y
                self.x += dist / n * math.cos(self.h)
                self.y += dist / n * math.sin(self.h)
                lim = ROOM - 0.15
                self.x, self.y = min(max(self.x, -lim), lim), min(max(self.y, -lim), lim)
                self.odo += math.hypot(self.x - x0, self.y - y0)
                gy.append(self._gyro(dh / n / self.DT))
        else:
            sgn = 1 if name == "left" else -1
            w = sgn * TURN_RATE * self.p.turn_gain * (1 + self.rng.normal(0, 0.05))
            for _ in range(n):
                self.h = wrap(self.h + w * self.DT)
                gy.append(self._gyro(w))
        # gait-switch pause (0.2 s standing; the gyro still sees bias/noise)
        for _ in range(10):
            gy.append(self._gyro(0.0))
        return gy

    def pick_up_and_spin(self, angle, rate=math.radians(500)):
        """Someone picks the dog up and spins it (the gyro saturates at 250 deg/s)."""
        n = max(1, int(abs(angle) / rate / self.DT))
        gy = []
        for _ in range(n):
            self.h = wrap(self.h + angle / n)
            gy.append(self._gyro(angle / n / self.DT))
        return gy

    @property
    def pose(self):
        return self.x, self.y, self.h
