"""Prey brains: a looming DETECTOR (when / which side) + the same robot-dog SKILL controller.

Every prey gets the same 1D panoramic image (world.render) and the same body. Only the
detector (and for the fly, the compass) differs:

  fly           connectome escape circuit (kit: LC4 + LPLC2 -> giant fiber DNp01, FlyWire v783)
  fly_rewired   same circuit on a degree-preserving rewired connectome (control)
  fly_compass   fly detector, heading held by the kit's connectome ring attractor instead of
                the gyro (optional; the kit's own benchmark shows it cannot dead-reckon)
All others hold their escape heading with the IMU gyro (integrated yaw).
  size_rate     kit baseline: threshold on d(angular size)/dt (same input as the fly)
  framediff     standard baseline: threshold on |frame difference| per half of the view
  cnn           small 1D CNN trained on simulated frames (cnn.py)
  null          never escapes

Skills (a hand-sized robot dog, like Petoi Bittle; each new skill starts SKILL_DELAY later):
  walk      slow wander, 0.10 m/s
  turnL/R   turn in place away from the threat, 1.8 rad/s
  trot      run 0.25 m/s for TROT_T s, steering to hold the escape heading
"""
import math

import numpy as np

from . import kit  # noqa: F401  (puts the starter kit on sys.path)
from .world import LEFT, PIX_DEG, PREY_TROT, RIGHT, wrap

WALK_V = 0.10
TURN_W = 2.5
TROT_T = 2.5
SKILL_DELAY = 0.30          # gait switch: decision -> the legs actually do the new skill
FLEE_ANGLE = math.radians(120)
REFRACTORY = 1.0


# ------------------------------------------------------------------ detectors
def dark_size(img):
    """OFF pathway: how much of each half of the view is covered by a dark object (deg)."""
    dark = np.clip((0.30 - img) / 0.25, 0.0, 1.0)
    return float(dark[LEFT].sum() * PIX_DEG), float(dark[RIGHT].sum() * PIX_DEG)


class _Edge:
    def __init__(self, thr):
        self.thr, self.last, self.above, self.t = thr, -1e9, False, 0.0

    def __call__(self, drive, dt):
        self.t += dt
        above = drive >= self.thr
        fire = above and not self.above and self.t - self.last >= REFRACTORY
        self.above = above
        if fire:
            self.last = self.t
        return fire


class FlyDetector:
    """Connectome escape circuit. Angular size per side -> LPLC2 (size) and LC4 (its growth),
    exactly the kit's input convention (proximity 0..1 per side)."""
    tunable = "size_ref"

    def __init__(self, size_ref=60.0, variant="connectome", seed=0):
        from flybrain_models.escape import EscapeCircuit
        self.size_ref = size_ref
        self.c = EscapeCircuit.from_pack("escape", variant=variant, seed=seed)
        self.n_neurons = self.c.n_neurons
        self.n_params = self.c.n_params_fitted + 1

    def reset(self):
        self.c.reset()

    def step(self, img, dt):
        sl, sr = dark_size(img)
        o = self.c.step(min(1, sl / self.size_ref), min(1, sr / self.size_ref), dt)
        return o.trigger, o.side, o.drive


class SizeRateDetector:
    """Kit baseline: threshold on the rate of growth of angular size (same input as the fly)."""
    tunable = "thr"

    def __init__(self, thr=0.6, size_ref=60.0):
        self.thr, self.size_ref = thr, size_ref
        self.n_neurons, self.n_params = 0, 1

    def reset(self):
        self.prev, self.edge = None, _Edge(self.thr)

    def step(self, img, dt):
        sl, sr = dark_size(img)
        p = np.array([sl, sr]) / self.size_ref
        rate = np.zeros(2) if self.prev is None else np.clip((p - self.prev) / dt, 0, None)
        self.prev = p
        drive = float(rate.max())
        side = 0 if abs(sl - sr) < 0.15 * max(sl, sr, 1e-9) else (1 if sl > sr else -1)
        return self.edge(drive, dt), side, drive


class FrameDiffDetector:
    """Standard baseline: mean absolute frame difference in each half of the view."""
    tunable = "thr"

    def __init__(self, thr=0.06):
        self.thr = thr
        self.n_neurons, self.n_params = 0, 1

    def reset(self):
        self.prev, self.edge = None, _Edge(self.thr)

    def step(self, img, dt):
        if self.prev is None:
            self.prev = img
            return False, 0, 0.0
        d = np.abs(img - self.prev)
        self.prev = img
        dl, dr = float(d[LEFT].mean()), float(d[RIGHT].mean())
        drive = max(dl, dr)
        return self.edge(drive, dt), (1 if dl > dr else -1), drive


class CNNDetector:
    tunable = "thr"

    def __init__(self, thr=0.5, weights=None):
        from .cnn import TinyCNN, default_weights
        self.net = TinyCNN.load(weights or default_weights())
        self.thr = thr
        self.n_neurons, self.n_params = 0, self.net.n_params

    def reset(self):
        self.prev, self.edge = None, _Edge(self.thr)

    def step(self, img, dt):
        prev = img if self.prev is None else self.prev
        self.prev = img
        p = self.net.predict(np.stack([img, img - prev])[None])[0]     # none, left, right
        drive = float(p[1] + p[2])
        return self.edge(drive, dt), (1 if p[1] > p[2] else -1), drive


class NullDetector:
    n_neurons, n_params, tunable = 0, 0, None

    def reset(self):
        pass

    def step(self, img, dt):
        return False, 0, 0.0


# ------------------------------------------------------------------ heading sense
class Compass:
    """Connectome head-direction ring attractor (kit), driven by the IMU gyro."""

    def __init__(self):
        from flybrain_models.compass import RingAttractor
        self.ring = RingAttractor.from_pack("central_complex")

    def reset(self):
        self.ring.reset(0.0)

    def step(self, gyro, dt):
        return self.ring.step(gyro, dt)


class GyroIntegrator:
    def reset(self):
        self.h = 0.0

    def step(self, gyro, dt):
        self.h = wrap(self.h + gyro * dt)
        return self.h


class NoHeading:
    """No heading sense: the dog cannot correct drift while running."""

    def reset(self):
        pass

    def step(self, gyro, dt):
        return None


# ------------------------------------------------------------------ the dog
class DogPrey:
    def __init__(self, detector, heading=None, name="prey"):
        self.det = detector
        self.head = heading or GyroIntegrator()
        self.name = name
        self.last_gyro = 0.0

    def reset(self, rng):
        self.rng = rng
        self.det.reset()
        self.head.reset()
        self.last_gyro = 0.0
        self.skill, self.t_skill = "walk", 0.0
        self.pending = None          # (skill, time it starts, goal)
        self.goal = None
        self.wander = 0.0

    def _start(self, skill, now, goal=None):
        self.pending = (skill, now + SKILL_DELAY, goal)

    def step(self, img, gyro, dt, wall):
        trig, side, drive = self.det.step(img, dt)
        est = self.head.step(gyro, dt)
        if trig:
            base = est if est is not None else 0.0
            off = -side * FLEE_ANGLE if side != 0 else math.pi
            self._start("turnL" if off > 0 else "turnR", self.t_skill, wrap(base + off))
            self._turn_left = abs(off) / TURN_W     # used when there is no heading sense
        self.t_skill += dt
        if self.pending and self.t_skill >= self.pending[1]:
            self.skill, _, self.goal = self.pending
            self.pending, self.t_in = None, 0.0
        self.t_in = getattr(self, "t_in", 0.0) + dt

        if self.skill == "walk":
            self.wander += -self.wander * dt + 0.6 * math.sqrt(2 * dt) * self.rng.normal()
            turn, speed = self.wander + wall, WALK_V
        elif self.skill in ("turnL", "turnR"):
            sgn = 1 if self.skill == "turnL" else -1
            turn, speed = sgn * TURN_W, 0.0
            done = (abs(wrap(self.goal - est)) < math.radians(15)) if est is not None \
                else self.t_in >= self._turn_left
            if done or self.t_in > 2.0:
                self.skill, self.t_in = "trot", 0.0
        else:  # trot
            hold = 0.0 if est is None else float(np.clip(2.0 * wrap(self.goal - est), -0.8, 0.8))
            turn, speed = hold + wall, PREY_TROT
            if self.t_in > TROT_T:
                self.skill, self.t_in = "walk", 0.0
        self.last_turn, self.last_speed = turn, speed
        return turn, speed, {"trigger": trig, "side": side, "drive": drive, "skill": self.skill}


def make_prey(kind, **kw):
    if kind == "fly":
        return DogPrey(FlyDetector(**kw), GyroIntegrator(), kind)
    if kind == "fly_rewired":
        return DogPrey(FlyDetector(variant="rewired", **kw), GyroIntegrator(), kind)
    if kind == "fly_compass":     # heading from the kit's ring attractor (see README: weak)
        return DogPrey(FlyDetector(**kw), Compass(), kind)
    if kind == "size_rate":
        return DogPrey(SizeRateDetector(**kw), GyroIntegrator(), kind)
    if kind == "framediff":
        return DogPrey(FrameDiffDetector(**kw), GyroIntegrator(), kind)
    if kind == "cnn":
        return DogPrey(CNNDetector(**kw), GyroIntegrator(), kind)
    if kind == "null":
        return DogPrey(NullDetector(), GyroIntegrator(), kind)
    raise ValueError(kind)


PREY_KINDS = ("fly", "fly_rewired", "size_rate", "framediff", "cnn", "null")
