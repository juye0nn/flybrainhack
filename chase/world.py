"""Top-down 2D arena: one prey robot, one hunter robot.

Units: metres, seconds, radians. Angles positive = counter-clockwise = LEFT.

The prey sees the world through a 1D panoramic eye (110 pixels of 3 deg, covering +-165 deg;
the 30 deg behind it is a blind spot, like a fly). The walls carry a black/white stripe pattern,
the hunter is a dark disc. Every prey brain gets exactly the same image.
The hunter gets the prey's bearing (+ noise) and range, like the kit's pursuit demo.
"""
import math
from dataclasses import dataclass, field

import numpy as np

ARENA = 1.25                # half side of the square arena (2.5 x 2.5 m, robot-dog scale)
DT = 0.02                   # 50 Hz control loop
T_MAX = 30.0                # trial length (s)
CAPTURE_R = 0.15            # centre distance that counts as a catch

N_PIX = 110
PIX_DEG = 3.0
PIX_AZ = np.radians(-163.5 + PIX_DEG * np.arange(N_PIX))      # pixel centres (rad, + = left)
_SUB = 5
_SUB_AZ = (PIX_AZ[:, None] + np.radians(PIX_DEG) * ((np.arange(_SUB) + 0.5) / _SUB - 0.5)).ravel()
LEFT = PIX_AZ > 0
RIGHT = PIX_AZ < 0

HUNTER_R = 0.08             # hunter body radius (what the prey sees)
HUNTER_GRAY = 0.05
STRIPE = 0.25               # wall stripe period (m)

# prey = a hand-sized robot dog moving in discrete skills (see prey.py)
PREY_TURN_MAX = 3.0
PREY_TROT = 0.30
# hunter body (a small robot car or dog with continuous steering)
HUNTER_SPEED = 0.15
HUNTER_TURN_MAX = 1.2
HUNTER_FOV = math.radians(150)


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def render(x, y, h, ox, oy, phase, rng=None, noise=0.02):
    """1D panoramic image seen from (x, y) heading h, with the hunter disc at (ox, oy)."""
    ang = h + _SUB_AZ
    c, s = np.cos(ang), np.sin(ang)
    with np.errstate(divide="ignore"):
        tx = np.where(c > 0, (ARENA - x) / c, np.where(c < 0, (-ARENA - x) / c, np.inf))
        ty = np.where(s > 0, (ARENA - y) / s, np.where(s < 0, (-ARENA - y) / s, np.inf))
    hit_x = tx < ty                                   # hits a vertical wall (x = +-ARENA)
    t = np.minimum(tx, ty)
    px, py = x + t * c, y + t * s
    pos = np.where(hit_x, py + np.sign(px) * 10.0, px + np.sign(py) * 20.0)
    img = 0.55 + 0.2 * np.sign(np.sin(2 * np.pi * pos / STRIPE + phase))
    dx, dy = ox - x, oy - y
    d = math.hypot(dx, dy)
    half = math.asin(min(1.0, HUNTER_R / max(d, 1e-6)))
    b = wrap(math.atan2(dy, dx) - h)
    inside = np.abs(wrap(_SUB_AZ - b)) < half
    img = np.where(inside, HUNTER_GRAY, img)
    img = img.reshape(N_PIX, _SUB).mean(1)
    if rng is not None and noise > 0:
        img = img + rng.normal(0, noise, N_PIX)
    return img


@dataclass
class Body:
    x: float
    y: float
    h: float
    v: float = 0.0
    trail: list = field(default_factory=list)


def bearing_dist(a: Body, b: Body):
    dx, dy = b.x - a.x, b.y - a.y
    return wrap(math.atan2(dy, dx) - a.h), math.hypot(dx, dy)


def move(b: Body, turn, speed, dt, margin=0.06):
    b.h = wrap(b.h + turn * dt)
    b.v = speed
    b.x = float(np.clip(b.x + speed * math.cos(b.h) * dt, -ARENA + margin, ARENA - margin))
    b.y = float(np.clip(b.y + speed * math.sin(b.h) * dt, -ARENA + margin, ARENA - margin))


def wall_turn(b: Body, look=0.3, gain=3.0):
    """Simple wall avoidance (a whisker / IR bumper): turn away from a wall straight ahead."""
    fx, fy = b.x + look * math.cos(b.h), b.y + look * math.sin(b.h)
    if abs(fx) < ARENA - 0.05 and abs(fy) < ARENA - 0.05:
        return 0.0
    # steer toward the arena centre
    to_c = wrap(math.atan2(-b.y, -b.x) - b.h)
    return gain * to_c


def start_positions(rng):
    while True:
        p = rng.uniform(-ARENA * 0.6, ARENA * 0.6, 2)
        q = rng.uniform(-ARENA * 0.85, ARENA * 0.85, 2)
        if np.hypot(*(p - q)) > 1.4:
            break
    prey = Body(float(p[0]), float(p[1]), float(rng.uniform(-math.pi, math.pi)))
    to_prey = math.atan2(p[1] - q[1], p[0] - q[0])
    hunter = Body(float(q[0]), float(q[1]), wrap(to_prey + rng.uniform(-1.0, 1.0)))
    return prey, hunter


def run_trial(prey_brain, hunter_brain, seed, t_max=T_MAX, record=False, on_step=None):
    """One chase. Returns a dict of measurements (and a frame log if record)."""
    rng = np.random.default_rng(seed)
    prey, hunter = start_positions(rng)
    phase = float(rng.uniform(0, 2 * math.pi))
    prey_brain.reset(rng)
    hunter_brain.reset(rng)
    slip = 0.0                       # heading disturbance on the prey (OU, rad/s)
    n = int(round(t_max / DT))
    triggers, onset, captured, t_cap = [], None, False, t_max
    prev_d = None
    compute = {"prey": 0.0, "hunter": 0.0}
    log = []
    import time as _time
    for k in range(n):
        t = k * DT
        img = render(prey.x, prey.y, prey.h, hunter.x, hunter.y, phase, rng)
        bh, dh = bearing_dist(prey, hunter)       # hunter as seen from prey (truth)
        bp, dp = bearing_dist(hunter, prey)       # prey as seen from hunter (truth)
        closing = 0.0 if prev_d is None else (prev_d - dh) / DT
        prev_d = dh
        visible = abs(bh) < math.radians(165)
        if onset is None and dh < 0.8 and closing > 0.03 and visible:
            onset = t
        # --- prey brain
        t0 = _time.perf_counter()
        turn, speed, info = prey_brain.step(img, prey_brain.last_gyro, DT, wall_turn(prey))
        compute["prey"] += _time.perf_counter() - t0
        if info.get("trigger"):
            triggers.append({"t": t, "side": info.get("side", 0), "dist": dh,
                             "bearing": bh, "visible": visible})
        # --- hunter brain
        seen = abs(bp) < HUNTER_FOV
        obs = wrap(bp + rng.normal(0, math.radians(2))) if seen else None
        t0 = _time.perf_counter()
        hturn, hspeed = hunter_brain.step(obs, dp, DT)
        compute["hunter"] += _time.perf_counter() - t0
        hturn = float(np.clip(hturn + wall_turn(hunter, look=0.15), -HUNTER_TURN_MAX, HUNTER_TURN_MAX))
        # --- physics
        slip += (-slip / 0.3) * DT + 0.8 * math.sqrt(2 * DT / 0.3) * rng.normal()
        turn = float(np.clip(turn, -PREY_TURN_MAX, PREY_TURN_MAX))
        w_true = turn + slip * min(1.0, abs(speed) / PREY_TROT)
        move(prey, w_true, speed, DT)
        prey_brain.last_gyro = w_true + rng.normal(0, 0.05)
        hunter_brain.applied_turn = hturn          # what the hunter's own IMU would report
        move(hunter, hturn, hspeed, DT)
        if record:
            log.append({"t": t, "skill": info.get("skill"), "gf": info.get("drive", 0.0), "prey": (prey.x, prey.y, prey.h), "hunter": (hunter.x, hunter.y, hunter.h),
                        "img": img, "info": info, "dist": dh})
        if on_step is not None:
            on_step(t, prey, hunter, img, info)
        if math.hypot(prey.x - hunter.x, prey.y - hunter.y) < CAPTURE_R:
            captured, t_cap = True, t + DT
            break
    first = next((tr for tr in triggers if onset is not None and tr["t"] >= onset), None)
    out = {
        "seed": seed, "captured": captured, "survival": t_cap,
        "n_triggers": len(triggers),
        "false_alarms": sum(1 for tr in triggers if tr["dist"] > 1.2),
        "latency": (first["t"] - onset) if first else None,
        "trigger_dist": first["dist"] if first else None,
        "side_correct": [int(np.sign(tr["bearing"])) == tr["side"] for tr in triggers
                         if tr["dist"] < 0.8 and tr["side"] != 0],
        "steps": k + 1,
        "prey_ms": 1000 * compute["prey"] / (k + 1),
        "hunter_ms": 1000 * compute["hunter"] / (k + 1),
    }
    if record:
        out["log"] = log
    return out
