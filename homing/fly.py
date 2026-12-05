"""The fly navigator: ring neurons -> EPG compass -> path integration -> home memory.

Every stage uses the FlyWire v783 connectome where the connectome says something
(homing/data/ring_epg.npz, built by build_data.py):

1. Ring neurons (ER1, ER2, ER4d, ER4m: the visual ring-neuron types, 107 neurons).
   Each one has a small receptive field on the 32 x 8 "eye strip" (left-hemisphere neurons
   look at the left half of the view, right at the right half; ER2 small fields, ER4d large,
   ER4m the upper "sky" rows) and the population is normalised (ring neurons inhibit each other).
2. Ring neuron -> EPG synapses: GABAergic, so each ring neuron INHIBITS the EPGs it contacts,
   with strength = its FlyWire synapse count onto each of the 47 EPGs. A plastic factor on each
   synapse learns the visual compass (Fisher et al. 2019 / Kim et al. 2019 rule: synapses from
   ring neurons active together with an EPG weaken, so a view disinhibits the EPGs of the heading
   where it was seen). Learning happens during the "remember home" scan and, slowly, all the time.
3. EPG ring attractor: 47 EPGs at their connectivity-inferred ring angles, recurrent weights =
   connectome EPG->EPG plus EPG->PEN->EPG (local excitation) and EPG->Delta7->EPG (opposite-side
   inhibition). The IMU yaw rate shifts the bump (the PEN role); visual disinhibition anchors it.
4. Path integration (PFN / hDelta style): 8 columns with cosine tuning to the EPG heading; each
   walk skill adds its distance x cos(column - heading). The home vector is read out as a
   population vector.
5. Home memory: one-shot store of the ring-neuron pattern at home for each heading seen in the
   scan; familiarity = similarity of the current pattern to the stored one at the same heading.

Control variants (same everything else): ``wiring="rewired"`` shuffles each ring neuron's
synapse counts over the EPGs; ``wiring="uniform"`` gives every ring->EPG synapse the same weight.
"""
import math
import time
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent / "data" / "ring_epg.npz"
VISUAL_TYPES = ("ER1", "ER2", "ER4d", "ER4m")
STRIP = (8, 32)              # rows, cols of the eye strip
TWO_PI = 2 * math.pi


def wrap(a):
    return (a + math.pi) % TWO_PI - math.pi


def load_data():
    d = np.load(DATA)
    return {k: d[k] for k in d.files}


# ---------------------------------------------------------------- 1. ring neurons
class RingNeurons:
    def __init__(self, data, strip=STRIP, seed=0, active_frac=0.1):
        self.active_frac = active_frac
        sel = np.isin(data["er_type"], VISUAL_TYPES) & (data["counts"].sum(0) > 0)
        self.idx = np.flatnonzero(sel)
        self.types = data["er_type"][sel]
        self.sides = data["er_side"][sel]
        self.n = len(self.idx)
        self.set_strip(strip, seed)

    def set_strip(self, strip, seed=0):
        R, C = strip
        self.strip = strip
        rng = np.random.default_rng(seed)
        rows, cols = np.mgrid[0:R, 0:C]
        rfs, pol = [], []
        for t in VISUAL_TYPES:
            for side in ("left", "right"):
                k = np.flatnonzero((self.types == t) & (self.sides == side))
                if len(k) == 0:
                    continue
                # centres tile the ipsilateral half of the view (+ a little overlap)
                c0, c1 = (0, C * 0.6) if side == "left" else (C * 0.4, C)
                cc = c0 + (np.arange(len(k)) + 0.5) / len(k) * (c1 - c0)
                sig_c = {"ER2": 0.06, "ER1": 0.10, "ER4d": 0.18, "ER4m": 0.25}[t] * C
                sig_r = {"ER2": 0.12, "ER1": 0.2, "ER4d": 0.3, "ER4m": 0.25}[t] * R
                for j, i in enumerate(k):
                    rc = R * (0.2 if t == "ER4m" else rng.uniform(0.25, 0.75))
                    g = np.exp(-((cols - cc[j]) ** 2) / (2 * sig_c ** 2) - ((rows - rc) ** 2) / (2 * sig_r ** 2))
                    rfs.append((i, g / g.sum()))
                    pol.append((i, 1.0 if j % 2 == 0 else -1.0))
        order = np.argsort([i for i, _ in rfs])
        self.rf = np.array([rfs[o][1].ravel() for o in order])          # (n, R*C)
        self.pol = np.array([pol[o][1] for o in order])

    def __call__(self, strip):
        """strip: (R, C) array in [0, 1] -> ring-neuron rates (n,), unit norm (zeros if blind)."""
        x = np.asarray(strip, float).ravel()
        if x.size != self.rf.shape[1]:
            raise ValueError("strip shape %s, expected %s" % (np.shape(strip), self.strip))
        x = x - x.mean()
        if x.std() < 0.01:          # covered / uniform view: ring neurons silent
            return np.zeros(self.n)
        r = np.maximum(self.pol * (self.rf @ x), 0.0)
        thr = np.quantile(r, 1.0 - self.active_frac)   # mutual inhibition: only the strongest fire
        r = np.maximum(r - thr, 0.0)
        nrm = np.linalg.norm(r)
        return r / nrm if nrm > 0 else r


# ---------------------------------------------------------------- 3. EPG ring attractor
class EPGCompass:
    """47 EPGs, connectome recurrence, IMU shift, ring-neuron disinhibition."""

    def __init__(self, data, tau=0.05, gain=6.0, inh=12.0, bias=0.0, k_vis=0.5, kernel="profile",
                 seed=0):
        ang = data["epg_ring_angle"] % TWO_PI
        self.order = np.argsort(ang)
        self.ang = ang[self.order]
        self.n = n = len(ang)
        K = data["epg_kernel"][np.ix_(self.order, self.order)]
        K = K / np.abs(K).sum(1).mean()               # one global scale
        rng = np.random.default_rng(seed)
        if kernel == "shuffled":
            # control: same synapse weights per EPG, shuffled partners (same pipeline after)
            K = np.array([rng.permutation(row) for row in K])
        elif kernel == "random_ring":
            # control: true connectome, but the EPGs' ring positions shuffled
            p = rng.permutation(n)
            K = K[np.ix_(p, p)]
        elif kernel == "none":
            K = np.zeros_like(K)
        if kernel in ("profile", "shuffled", "random_ring"):
            # the connectome's recurrence as a function of ring distance, averaged over EPGs
            # (the raw matrix has a few discrete fixed points; the bump drifts to them)
            prof = np.array([np.mean([K[i, (i + k) % n] for i in range(n)]) for k in range(n)])
            K = np.array([[prof[(j - i) % n] for j in range(n)] for i in range(n)])
            K = (K + K.T) / 2
        elif kernel not in ("raw", "none"):
            raise ValueError(kernel)
        self.K = K
        self.tau, self.gain, self.inh, self.bias, self.k_vis = tau, gain, inh, bias, k_vis
        self.cos, self.sin = np.cos(self.ang), np.sin(self.ang)
        self.r = np.zeros(self.n)
        # angle -> fractional ring index (angles are evenly spaced ranks, so a Fourier shift is exact)
        self._k = np.fft.rfftfreq(self.n, d=1.0 / self.n)
        self.reset(0.0)

    def reset(self, heading):
        self.r = np.exp(3.0 * (np.cos(self.ang - heading) - 1.0))
        self._relax(None, 0.5)

    def _relax(self, vis, dur, dt=0.01):
        for _ in range(max(1, int(round(dur / dt)))):
            u = self.gain * (self.K @ self.r) - self.inh * self.r.mean() + self.bias
            if vis is not None:
                u = u + self.k_vis * vis
            self.r += dt / self.tau * (np.tanh(np.maximum(u, 0.0)) - self.r)

    def rotate(self, dtheta):
        """PEN-like shift of the bump by dtheta (rad, + = CCW)."""
        f = np.fft.rfft(self.r)
        f *= np.exp(-1j * self._k * dtheta)
        self.r = np.maximum(np.fft.irfft(f, n=self.n), 0.0)

    def imu(self, gyro, dt):
        self.rotate(float(np.sum(gyro)) * dt)
        self._relax(None, 0.02)

    def visual(self, vis, dur=0.15):
        self._relax(vis, dur)

    @property
    def heading(self):
        s = self.r.sum()
        if s < 1e-6:
            return 0.0
        return math.atan2(self.r @ self.sin, self.r @ self.cos)

    @property
    def bump(self):
        e = np.maximum(self.r, 0)
        return e / (e.max() + 1e-9)


# ---------------------------------------------------------------- 2. ring -> EPG synapses
class RingToEPG:
    def __init__(self, data, ring: RingNeurons, compass: EPGCompass, wiring="connectome", seed=0,
                 floor=1.0):
        W = data["counts"][:, ring.idx].astype(float)[compass.order]      # (47 EPG, n ring)
        # The FlyWire table only lists >= 5 synapses per pair and neuropil; ring neurons wrap the
        # whole ellipsoid body, so sub-threshold contacts exist. ``floor`` (in units of the median
        # listed count) adds them back; floor=0 uses the thresholded table as is.
        W = W + floor * np.median(W[W > 0])
        rng = np.random.default_rng(seed)
        if wiring == "rewired":
            W = np.array([rng.permutation(col) for col in W.T]).T     # same counts, shuffled targets
        elif wiring == "uniform":
            W = np.ones_like(W)
        elif wiring != "connectome":
            raise ValueError(wiring)
        # balance (Sinkhorn): every ring neuron has the same total output and every EPG the same
        # total ring input, keeping which synapses exist and their relative counts
        W = W + 1e-6
        for _ in range(50):
            W = W / W.sum(0, keepdims=True)
            W = W / W.sum(1, keepdims=True) * (W.shape[1] / W.shape[0])
        self.W = W
        self.P = np.ones_like(self.W)                          # plastic factor (1 = naive)
        self.recover = 0.0

    def drive(self, r):
        """Inhibition onto EPGs (negative), mean removed -> disinhibition pattern."""
        # inhibition relative to the naive (unlearned) inhibition each EPG gets from this view:
        # = how much the learned depression disinhibits each EPG
        v = (self.W * (1.0 - self.P)) @ r
        v = v - v.mean()
        s = np.abs(v).max()
        return v / s if s > 1e-9 else np.zeros_like(v)

    def learn(self, r, epg, eta, recover=None):
        """Active ring neuron + active EPG -> synapse weakens; active ring + silent EPG -> recovers."""
        e = epg[:, None]
        rr = r[None, :] / (r.max() + 1e-9)
        rec = self.recover if recover is None else recover
        self.P += eta * rr * (rec * (1 - e) * (1 - self.P) - e * self.P)
        np.clip(self.P, 0.0, 1.0, out=self.P)


# ---------------------------------------------------------------- 4. path integration
class PathIntegrator:
    """8 PFN/hDelta-like columns; activity m_k = sum over steps of d * cos(phi_k - heading)."""

    def __init__(self, n=8):
        self.phi = np.arange(n) * TWO_PI / n
        self.m = np.zeros(n)

    def reset(self):
        self.m[:] = 0

    def step(self, dist, heading):
        self.m += dist * np.cos(self.phi - heading)

    @property
    def position(self):
        k = 2.0 / len(self.phi)
        return k * (self.m @ np.cos(self.phi)), k * (self.m @ np.sin(self.phi))

    def home_vector(self):
        x, y = self.position
        return math.hypot(x, y), math.atan2(-y, -x)


# ---------------------------------------------------------------- 5. home memory
class HomeMemory:
    def __init__(self, n_bins=24):
        self.n_bins = n_bins
        self.snaps = {}

    def clear(self):
        self.snaps = {}

    def _bin(self, h):
        return int(round((h % TWO_PI) / TWO_PI * self.n_bins)) % self.n_bins

    def store(self, r, heading):
        if np.any(r):
            self.snaps[self._bin(heading)] = r.copy()

    def familiarity(self, r, heading):
        if not self.snaps or not np.any(r):
            return None
        b = self._bin(heading)
        best = 0.0
        for k in (b - 1, b, b + 1):
            s = self.snaps.get(k % self.n_bins)
            if s is not None:
                best = max(best, float(s @ r))
        return best


# ---------------------------------------------------------------- the navigator
class FlyNavigator:
    """Common navigator API (also used by the baselines in baselines.py):
       reset(heading) / imu(gyro_samples, dt) / walked(dist) / see(view, mode) /
       heading / home_vector() / familiarity(view)"""
    uses_vision = True
    view_search = False      # the 8x32 view is too coarse to pinpoint home (see RESULTS.md)

    def __init__(self, wiring="connectome", strip=STRIP, eta_home=0.5, eta_run=0.0, seed=0,
                 k_vis=0.5, min_conf=0.0, kernel="profile"):
        self.min_conf = min_conf
        self.vis_radius = 1.0          # m from home within which the learned view map is used
        self.name = "fly" if wiring == "connectome" and kernel == "profile" else \
            "fly_" + (wiring if wiring != "connectome" else "epg_" + kernel)
        data = load_data()
        self.ring = RingNeurons(data, strip, seed)
        if kernel == "kit":           # the starter kit's compass, upgraded (kit_compass.py)
            from .kit_compass import KitCompass
            self.compass = KitCompass(data, k_vis=k_vis)
        else:
            self.compass = EPGCompass(data, k_vis=k_vis, kernel=kernel, seed=seed)
        self.syn = RingToEPG(data, self.ring, self.compass, wiring, seed)
        self.pi = PathIntegrator()
        self.mem = HomeMemory()
        self.eta_home, self.eta_run = eta_home, eta_run
        self.n_neurons = self.ring.n + self.compass.n + len(self.pi.phi)
        self.see_ms = []

    def reset(self, heading=0.0):
        self.compass.reset(heading)
        self.pi.reset()
        self.mem.clear()

    def imu(self, gyro, dt):
        self.compass.imu(gyro, dt)

    def walked(self, dist):
        self.pi.step(dist, self.heading)

    def see(self, view, mode="run"):
        """mode: 'home' (learning scan at home: learn compass + store snapshot) | 'run'."""
        t0 = time.perf_counter()
        r = self.ring(view.strip)
        if np.any(r):
            if mode == "home":
                self.syn.learn(r, self.compass.bump, self.eta_home)
                self.mem.store(r, self.heading)
            else:
                v = self.syn.drive(r)
                c = self.compass
                vp = np.maximum(v, 0)
                vh = math.atan2(vp @ c.sin, vp @ c.cos)
                conf = math.hypot(vp @ c.sin, vp @ c.cos) / (vp.sum() + 1e-9)
                self.vis_heading, self.vis_conf = vh, conf
                # the view->heading map was learned at home: trust it only near home
                if conf >= self.min_conf and self.pi.home_vector()[0] < self.vis_radius:
                    self.compass.visual(v)
                if self.eta_run:
                    self.syn.learn(r, self.compass.bump, self.eta_run, recover=1.0)
        self._last_r = r
        self.see_ms.append(1000 * (time.perf_counter() - t0))

    def familiarity(self, view=None):
        r = self.ring(view.strip) if view is not None else self._last_r
        return self.mem.familiarity(r, self.heading)

    @property
    def heading(self):
        return self.compass.heading

    def home_vector(self):
        return self.pi.home_vector()
