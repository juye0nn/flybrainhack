"""Hunter brains. Input: the prey's bearing (rad, + = left, None if outside the view) and range.
Output: (turn rad/s, speed m/s).

  fly           kit connectome pursuit circuit: LC10a -> AOTU019/AOTU025 -> DNa02
                (the male fly's courtship-chase pathway, FlyWire v783, 265 neurons, 1 fitted scalar)
  fly_rewired   the same on a rewired connectome (control)
  proportional  standard baseline: turn = k * bearing (kit's fitted k)
  stealth       not fly-like: a dragonfly-style constant-bearing (proportional navigation)
                interceptor that creeps slowly, then lunges. Tests the fly escape's weak spot.
"""
import math

from . import kit  # noqa: F401
from .world import HUNTER_SPEED, wrap


class FlyHunter:
    def __init__(self, variant="connectome", seed=0):
        from flybrain_models.pursuit import PursuitCircuit
        self.c = PursuitCircuit.from_pack("pursuit", variant=variant, seed=seed)
        self.n_neurons, self.n_params = self.c.n_neurons, self.c.n_params_fitted

    def reset(self, rng):
        self.c.reset()

    def step(self, bearing, dist, dt):
        return self.c.step(bearing, dt).turn, HUNTER_SPEED


class PropHunter:
    def __init__(self):
        from flybrain_models.pursuit import ProportionalSteer
        self.c = ProportionalSteer()
        self.n_neurons, self.n_params = 0, 1

    def reset(self, rng):
        self.c.reset()

    def step(self, bearing, dist, dt):
        return self.c.step(bearing, dt).turn, HUNTER_SPEED


class StealthHunter:
    """Proportional navigation: turn = N * d(line-of-sight angle)/dt, keeps the bearing
    constant so the prey sees little sideways motion; slow creep, fast lunge when close."""
    n_neurons, n_params = 0, 3

    def __init__(self, N=3.0, creep=0.13, lunge_at=0.35, lunge=0.30):
        self.N, self.creep, self.lunge_at, self.lunge = N, creep, lunge_at, lunge

    def reset(self, rng):
        self.los, self.h, self.applied_turn = None, 0.0, 0.0

    def step(self, bearing, dist, dt):
        if bearing is None:
            self.los = None
            return 1.0, self.creep
        # own heading from its gyro (the turn actually applied); LOS in a fixed frame
        self.h = wrap(self.h + self.applied_turn * dt)
        los = wrap(self.h + bearing)
        rate = 0.0 if self.los is None else wrap(los - self.los) / dt
        self.los = los
        turn = self.N * rate + 0.8 * bearing       # small bias so it first lines up
        speed = self.lunge if dist < self.lunge_at else self.creep
        return turn, speed


def make_hunter(kind):
    return {"fly": lambda: FlyHunter(),
            "fly_rewired": lambda: FlyHunter("rewired"),
            "proportional": PropHunter,
            "stealth": StealthHunter}[kind]()


HUNTER_KINDS = ("fly", "fly_rewired", "proportional", "stealth")
