"""Hybrid navigator: the fly circuit runs every step and decides when to wake a big vision model.

The fly navigator (fly.py: ring neurons -> EPG compass -> path integration) handles every look,
for ~0.035 mJ each on the dog's MCU. It also acts as a *gatekeeper*: only when the fly itself is
uncertain does the hybrid run an expensive visual model (MobileNetV2 place embedding, ~150 mJ per
look on an ESP32-S3, or ORB snapshot matching, ~10 mJ) and use its answer to re-anchor the fly's
compass. Path integration then continues on the corrected heading, so the home vector built
afterwards is corrected too (the big models only estimate heading, not position, so the part of
the home vector integrated before a correction is not rewritten).

Uncertainty triggers (any one wakes the big model):
  * kidnap:     a gyro sample above ``kidnap_dps`` (the dog's own turns are 60 deg/s; a person
                picking it up and spinning it saturates the gyro at 250 deg/s);
  * weak bump:  the fly's visual heading confidence (how one-sided the ring-neuron
                disinhibition of the EPGs is) below ``conf_thr`` for ``n_low`` looks in a row
                ("no known landmark");
  * conflict:   the fly's visual heading estimate disagrees with its compass by > ``conflict_deg``
                for ``n_low`` looks in a row (compass dragged by gyro drift);
  * staleness:  more than ``max_gap`` looks since the last big-model check (optional safety net).

During the "remember home" scan the big model stores one snapshot per scan view (tagged with the
fly compass heading), just as the big-model-only navigators do; those looks are counted in its cost.

Same navigator API as fly.FlyNavigator, so agent.go_home / bench.run_trial use it unchanged.
"""
import math
import time

import numpy as np

from .fly import FlyNavigator, wrap

FOV_H = math.radians(66)
# estimated energy per look on an ESP32-S3-class MCU (homing/report.py, README cost table)
E_FLY_MJ = 0.035
E_BIG_MJ = {"cnn": 150.0, "orb": 10.0}


class _CNNMatcher:
    """MobileNetV2 place embedding against the home-scan snapshots (same net as baselines.CNNPlace)."""

    def __init__(self, min_sim=0.5):
        from .baselines import CNNPlace
        self._net = CNNPlace()
        self.min_sim = min_sim
        self.snaps = []

    def store(self, frame, heading):
        if frame is not None and float(np.std(frame)) >= 0.01:
            self.snaps.append((heading, self._net._embed(frame)))

    def query(self, frame, heading, window):
        """-> heading estimate (rad) or None."""
        if frame is None or float(np.std(frame)) < 0.01 or not self.snaps:
            return None
        e = self._net._embed(frame)
        cand = [(float(s @ e), h) for h, s in self.snaps if abs(wrap(h - heading)) <= window]
        if not cand:
            return None
        sim, h = max(cand)
        return h if sim >= self.min_sim else None


class _ORBMatcher:
    """ORB snapshot matching against the home-scan frames (same matcher as baselines.ORBSnapshot)."""

    def __init__(self, min_matches=8):
        from .baselines import ORBSnapshot
        self._orb = ORBSnapshot()
        self.min_matches = min_matches
        self.snaps = []

    def store(self, frame, heading):
        if frame is None:
            return
        xs, des, _ = self._orb._features(frame)
        if des is not None and len(des) >= self.min_matches:
            self.snaps.append((heading, xs, des))

    def query(self, frame, heading, window):
        if frame is None or not self.snaps:
            return None
        xs, des, W = self._orb._features(frame)
        if des is None:
            return None
        best = (0, None)
        for snap in self.snaps:
            if abs(wrap(snap[0] - heading)) <= window:
                n, dx = self._orb._match(xs, des, snap)
                if n > best[0]:
                    best = (n, wrap(snap[0] + dx * FOV_H / W))
        return best[1] if best[0] >= self.min_matches else None


class _NoMatcher:
    snaps = []

    def store(self, frame, heading):
        pass


class HybridNavigator:
    uses_vision = True
    view_search = False

    def __init__(self, big="cnn", conf_thr=0.35, n_low=3, conflict_deg=45.0, max_gap=None,
                 kidnap_dps=150.0, alpha=0.7, window_deg=90.0, big_enabled=True):
        self.fly = FlyNavigator()
        self.big_kind = big
        self.big = {"cnn": _CNNMatcher, "orb": _ORBMatcher}.get(big, _NoMatcher)()
        self.conf_thr, self.n_low, self.conflict = conf_thr, n_low, math.radians(conflict_deg)
        self.max_gap, self.kidnap_rate = max_gap, math.radians(kidnap_dps)
        self.alpha, self.window = alpha, math.radians(window_deg)
        self.big_enabled = big_enabled
        self.name = "hybrid_" + big
        self.see_ms = []
        self.reset(0.0)

    # ---- navigator API
    def reset(self, heading=0.0):
        self.fly.reset(heading)
        self.big.snaps = []
        self.kidnapped = False
        self.low_streak = 0
        self.since_big = 0
        self.big_calls = 0          # big-model inferences (home scan + run)
        self.big_calls_run = 0
        self.fly_looks = 0
        self.triggers = {"kidnap": 0, "weak": 0, "conflict": 0, "stale": 0}
        self.big_ms = 0.0
        self._low_kind = "weak"

    @property
    def pi(self):
        return self.fly.pi

    @property
    def mem(self):
        return self.fly.mem

    def imu(self, gyro, dt):
        if len(gyro) and np.max(np.abs(gyro)) > self.kidnap_rate:
            self.kidnapped = True
        self.fly.imu(gyro, dt)

    def walked(self, dist):
        self.fly.walked(dist)

    @property
    def heading(self):
        return self.fly.heading

    def home_vector(self):
        return self.fly.home_vector()

    def familiarity(self, view=None):
        return self.fly.familiarity(view)

    def see(self, view, mode="run"):
        t0 = time.perf_counter()
        n_fly = len(self.fly.see_ms)
        self.fly.see(view, mode=mode)
        self.fly_looks += 1
        if mode == "home":
            if self.big_kind in E_BIG_MJ:
                tb = time.perf_counter()
                self.big.store(view.frame, self.fly.heading)
                self.big_ms += 1000 * (time.perf_counter() - tb)
                self.big_calls += 1
        elif mode == "run":
            self._gate(view, len(self.fly.see_ms) > n_fly)
        self.see_ms.append(1000 * (time.perf_counter() - t0))

    # ---- the gatekeeper
    def uncertainty(self):
        """-> name of the trigger that fires now, or None."""
        if self.kidnapped:
            return "kidnap"
        if self.low_streak >= self.n_low:
            return self._low_kind
        if self.max_gap is not None and self.since_big >= self.max_gap:
            return "stale"
        return None

    def _gate(self, view, fly_saw):
        f = self.fly
        conf = getattr(f, "vis_conf", 0.0) if fly_saw else 0.0
        vh = getattr(f, "vis_heading", None)
        if conf < self.conf_thr:
            self.low_streak += 1
            self._low_kind = "weak"
        elif vh is not None and abs(wrap(vh - f.heading)) > self.conflict:
            self.low_streak += 1
            self._low_kind = "conflict"
        else:
            self.low_streak = 0
        self.since_big += 1
        why = self.uncertainty()
        if why is not None and self.big_enabled:
            self._wake(why, view)

    def _wake(self, why, view):
        f = self.fly
        tb = time.perf_counter()
        window = math.pi if self.kidnapped else self.window
        h_big = self.big.query(view.frame, f.heading, window)
        self.big_ms += 1000 * (time.perf_counter() - tb)
        self.big_calls += 1
        self.big_calls_run += 1
        self.triggers[why] += 1
        self.since_big = 0
        self.low_streak = 0
        if h_big is None:
            return                              # big model could not place the view either
        err = wrap(h_big - f.heading)
        if self.kidnapped:
            f.compass.reset(h_big)              # re-anchor the bump outright
        else:
            f.compass.rotate(self.alpha * err)  # pull the bump toward the big model's heading
            f.compass._relax(None, 0.05)
        self.kidnapped = False

    def energy_mj(self):
        """Estimated MCU energy for everything this navigator has looked at so far."""
        return self.fly_looks * E_FLY_MJ + self.big_calls * E_BIG_MJ[self.big_kind]


# ---------------------------------------------------------------- Petoi vision-module variant
TURN_W = 6.0          # Bittle servos while turning (report.py WALK_W)


class SweepHybrid(HybridNavigator):
    """Variant for the real dog's Grove Vision AI V2 module, which outputs only detection boxes
    (class, bearing, width) and no image, so MobileNetV2/ORB cannot run on it. The "expensive"
    fallback is physical instead: when the fly gate fires, the dog turns one full circle in
    30 deg steps, collects the module's landmark detections, and finds the rotation that best
    lines up their compass-frame bearings with the ones it stored during the home scan (circular
    vote over all same-class pairs). The fly compass is re-anchored by that rotation.

    Cost of one sweep: 12 turn skills (~8.6 s of turning x ~6 W servos ~= 50 J) plus 12 fly looks.
    ``min_gap`` limits how often a sweep can happen. Needs ``self.io`` (set by the caller)."""

    def __init__(self, min_gap=15, steps=12, **kw):
        # default: sweep only on kidnap (sweeping on weak/conflict too was tested: more sweeps,
        # lower success; see HYBRID.md "hybrid_sweep_eager")
        kw.setdefault("conf_thr", -1.0)
        kw.setdefault("conflict_deg", 999.0)
        super().__init__(big="none", **kw)
        self.big_kind = "sweep"
        self.name = "hybrid_sweep"
        self.min_gap, self.steps = min_gap, steps
        self.io = None

    def reset(self, heading=0.0):
        super().reset(heading)
        self.home_obs = []            # (class, compass-frame bearing)
        self.sweeps = 0
        self.sweep_s = 0.0
        self.since_sweep = 10 ** 6

    def see(self, view, mode="run"):
        if mode == "home" and view.dets:
            self.home_obs += [(c, wrap(self.fly.heading + b)) for c, b, _ in view.dets]
        super().see(view, mode)

    def _gate(self, view, fly_saw):
        self.since_sweep += 1
        super()._gate(view, fly_saw)

    def _wake(self, why, view):
        if self.io is not None and self.since_sweep >= self.min_gap:
            self._sweep(why)

    def _sweep(self, why):
        from .world import TURN_RATE
        io, f = self.io, self.fly
        kid = self.kidnapped
        obs = []
        step = 2 * math.pi / self.steps
        for _ in range(self.steps):
            gy = io.skill("left", step / TURN_RATE)
            self.sweep_s += step / TURN_RATE + 0.2
            f.imu(gy, io.dt)
            v = io.look()
            f.see(v)
            self.fly_looks += 1
            obs += [(c, wrap(f.heading + b)) for c, b, _ in (v.dets or [])]
        self.sweeps += 1
        self.low_streak = self.since_big = 0
        self.triggers[why] = self.triggers.get(why, 0) + 1
        self.since_sweep = 0
        diffs = [wrap(hb - b) for c, b in obs for hc, hb in self.home_obs if hc == c]
        if not diffs:
            return
        d = np.array(diffs)
        bins = np.linspace(-math.pi, math.pi, 37)
        votes = np.array([np.sum(np.abs(wrap(d - c)) < math.radians(12)) for c in bins[:-1]])
        c0 = bins[int(np.argmax(votes))]
        near = d[np.abs(wrap(d - c0)) < math.radians(20)]
        off = math.atan2(np.sin(near).mean(), np.cos(near).mean())
        if kid:
            f.compass.reset(wrap(f.heading + off))
        else:
            f.compass.rotate(self.alpha * off)
            f.compass._relax(None, 0.05)
        self.kidnapped = False

    def energy_mj(self):
        return self.fly_looks * E_FLY_MJ + 1000 * TURN_W * self.sweep_s
