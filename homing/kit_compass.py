"""Upgraded starter-kit compass for the robot.

Base: the Neuraffica starter kit's ``flybrain_models.compass.RingAttractor``, unchanged inside
(151 neurons EPG / PEN_a / PEN_b / PEG / Delta7, weights = FlyWire v783 signed synapse counts,
the kit's fitted scalars, its velocity input to the PENs and its cue input to the EPGs).

The kit's own benchmark (compass_benchmark.json) shows the network cannot integrate angular
velocity by itself: dead-reckoning error 85 deg (our check: 99 deg after 42 s of turning),
but it tracks a heading cue well (error ~11 deg). The upgrade uses exactly that strength:

 1. ``step(w, dt)`` integrates the IMU yaw rate into a heading estimate inside the class and
    gives it to the network as its cue, every step (the kit's demo uses an IMU yaw sample as
    the cue; here the robot only has to send yaw rate). The network still gets the velocity.
 2. ``visual(heading, weight)``: a landmark heading from the ring neurons nudges that
    integrated heading, so gyro drift is corrected by vision.
 3. ``heading`` is the network's decoded EPG bump, as in the kit.

Tried and dropped (made it worse in our checks): rotating the EPG activity directly by the
yaw (PEN shift by hand), and replacing the EPG loop by its ring average.
"""
import math

import numpy as np

from chase import kit  # noqa: F401  (puts the starter kit on sys.path)
from flybrain_models.compass import RingAttractor, wrap


class UpgradedRingAttractor(RingAttractor):
    @classmethod
    def from_kit(cls):
        from flybrain_data import load_pack
        from flybrain_models.compass import load_params
        return cls(load_pack("central_complex"), load_params("connectome"))

    def reset(self, heading_rad=0.0):
        self.integrated = float(wrap(heading_rad))
        super().reset(heading_rad)

    def step(self, angular_velocity_rad_s, dt, cue_rad=None):
        self.integrated = float(wrap(getattr(self, "integrated", 0.0) + angular_velocity_rad_s * dt))
        return super().step(angular_velocity_rad_s, dt,
                            cue_rad=self.integrated if cue_rad is None else cue_rad)

    def visual(self, heading_rad, weight=0.25, settle_s=0.15):
        self.integrated = float(wrap(self.integrated + weight * wrap(heading_rad - self.integrated)))
        return super().step(0.0, settle_s, cue_rad=self.integrated)


class KitCompass:
    """UpgradedRingAttractor behind the EPGCompass interface used by fly.FlyNavigator."""

    def __init__(self, data, k_vis=0.5):
        self.net = UpgradedRingAttractor.from_kit()
        ang = data["epg_ring_angle"] % (2 * math.pi)
        self.order = np.argsort(ang)
        self.ang = ang[self.order]
        self.n = len(ang)
        self.cos, self.sin = np.cos(self.ang), np.sin(self.ang)
        self.k_vis = k_vis

    def reset(self, heading):
        self.net.reset(heading)

    def imu(self, gyro, dt):
        g = np.asarray(gyro, float)
        if len(g):
            self.net.step(float(g.mean()), len(g) * dt)

    def visual(self, vis, dur=0.15):
        vp = np.maximum(vis, 0)
        if vp.sum() > 0 and self.k_vis > 0:
            self.net.visual(math.atan2(vp @ self.sin, vp @ self.cos), 0.5 * self.k_vis, dur)

    @property
    def heading(self):
        return self.net.heading

    @property
    def bump(self):
        # the visual map learns against the integrated (cue) heading: steadier than the bump
        return np.exp(3.0 * (np.cos(self.ang - self.net.integrated) - 1.0))

    @property
    def r(self):
        return self.bump
