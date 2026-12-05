"""Skill-based homing controller, shared by the simulator and the real dog.

The dog only does skills (turn left / turn right / walk 0.5 s) and looks with the camera
only while it stands still between skills. Any navigator (fly, dead reckoning, ORB) plugs in.

  remember_home(io, nav)   turn in place one full circle, looking every ~30 deg (learning scan)
  go_home(io, nav)         1) path integration: turn until the home direction is within 20 deg,
                              walk 0.5 s, re-check, ... until the home vector is short;
                           2) view matching (navigators with vision): small steps, keep going
                              while the view gets more familiar, turn ~120 deg when it gets
                              worse; stop when the view matches the stored home view.

``io`` is anything with  io.skill(name, seconds) -> list of gyro yaw-rate samples (rad/s, at
io.dt)  and  io.look() -> eye.View.  SimIO below; the real dog is in live.py.
"""
import math

import numpy as np

from .fly import wrap
from .world import SKILL_S, TURN_RATE, WALK_SPEED

TURN_TOL = math.radians(20)
ARRIVE_M = 0.10
SEARCH_RADIUS = 0.35


def do(io, nav, name, dur):
    gy = io.skill(name, dur)
    nav.imu(gy, io.dt)
    if name == "walk":
        nav.walked(WALK_SPEED * dur)


def remember_home(io, nav, step_s=0.25):
    """Learning scan at home. Returns the familiarity of the home view right after it."""
    nav.reset(0.0)
    turned = 0.0
    h_prev = nav.heading
    for _ in range(int(2.5 * 2 * math.pi / (TURN_RATE * step_s))):   # cap: broken compass
        if turned >= 2 * math.pi + math.radians(15):
            break
        nav.see(io.look(), mode="home")
        do(io, nav, "left", step_s)
        turned += wrap(nav.heading - h_prev)
        h_prev = nav.heading
    nav.pi.reset()
    v = io.look()
    nav.see(v)
    f = nav.familiarity(v)
    nav.home_familiarity = f
    return f


def steer_step(io, nav, target):
    err = wrap(target - nav.heading)
    if abs(err) > TURN_TOL:
        do(io, nav, "left" if err > 0 else "right", min(abs(err) / TURN_RATE, 1.5))
        return "turn"
    do(io, nav, "walk", SKILL_S)
    return "walk"


def go_home(io, nav, max_decisions=150, search_budget=40, fam_frac=0.85, log=None):
    """Returns (reason, n_decisions)."""
    phase = "pi"
    f_home = getattr(nav, "home_familiarity", None)
    can_search = getattr(nav, "view_search", nav.uses_vision) and f_home
    f_prev, n_search, turn_dir = None, 0, 1
    for k in range(max_decisions):
        view = io.look()
        nav.see(view)
        dist, hdir = nav.home_vector()
        fam = nav.familiarity() if can_search else None
        if log is not None:
            log(k, phase, dist, hdir, fam)
        if phase == "pi":
            if dist < ARRIVE_M:
                if not can_search or fam is None:
                    return "home_vector_zero", k
                phase = "search"
            else:
                steer_step(io, nav, hdir)
                continue
        # ---- view-matching search near home
        if fam is None:
            return "blind", k
        if fam >= fam_frac * f_home:
            return "view_match", k
        n_search += 1
        if n_search > search_budget:
            return "search_budget", k
        if dist > SEARCH_RADIUS:                       # do not wander off: back toward the PI home
            steer_step(io, nav, hdir)
        elif f_prev is not None and fam < f_prev:
            do(io, nav, "left" if turn_dir > 0 else "right", math.radians(120) / TURN_RATE)
            turn_dir = -turn_dir
            do(io, nav, "walk", SKILL_S)
        else:
            do(io, nav, "walk", SKILL_S)
        f_prev = fam
    return "max_decisions", max_decisions


# ---------------------------------------------------------------- simulator io
class SimIO:
    def __init__(self, room, dog, rng, eye="frame", frame_res=(120, 160), strip=(8, 32),
                 blind=False):
        self.room, self.dog, self.rng = room, dog, rng
        self.eye, self.frame_res, self.strip, self.blind = eye, frame_res, strip, blind
        self.dt = dog.DT
        self.n_skills = 0
        self.phase = "home"
        self.trace = []          # true (x, y, h, phase) at every look

    def skill(self, name, dur):
        self.n_skills += 1
        return self.dog.skill(name, dur)

    def look(self):
        from .eye import View
        self.trace.append((*self.dog.pose, self.phase))
        if self.blind:
            return View.blind(self.strip)
        x, y, h = self.dog.pose
        if self.eye == "cards":
            return View.from_detections(self.room.detect(x, y, h, self.rng), self.strip)
        H, W = self.frame_res
        img = self.room.render(x, y, h, self.rng, w=W, hh=H,
                               gain=1.0 + self.rng.normal(0, 0.05))
        return View.from_frame(img, self.strip)
