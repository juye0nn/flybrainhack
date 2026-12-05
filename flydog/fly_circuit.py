"""
Fly-inspired looming / motion circuit.

Pipeline (each stage named after the fly neurons it imitates):

  camera frame
    -> Retina / lamina (R1-6, L1, L2): downsample to 64x48 grayscale,
       temporal high-pass, split into ON (brightening) and OFF (darkening)
    -> T4 (ON) and T5 (OFF): Hassenstein-Reichardt elementary motion
       detectors, 4 cardinal directions (right/left/up/down)
       == the 4 layers of the lobula plate (LP1-LP4)
    -> HS/VS-like wide-field cells: estimate whole-field (ego) motion
       (translation + rotation + global expansion) and subtract it
    -> LPLC2 units: a grid of looming detectors. Each one listens to
       OUTWARD motion in its 4 quadrants (right quadrant <- rightward T4/T5,
       up quadrant <- upward, ...) and is inhibited by INWARD motion
       (LPi interneurons). Response is AND-like across quadrants, so a
       translating object (outward on one side only) does NOT fire it.
    -> LC4-like unit: fast growth of dark area (complements LPLC2)
    -> Giant Fiber (GF / DNp01): leaky integrator of LPLC2 + LC4 with a
       threshold -> DANGER + direction (left/center/right)

Weights that the connectome can set (see connectome.py):
  layer_w[4]   relative T4/T5 drive into LPLC2 per lobula-plate layer
  inh_w        LPi -> LPLC2 inhibition relative to T4/T5 excitation
  gf_w_lplc2,  relative LPLC2 vs LC4 synaptic input onto the Giant Fiber
  gf_w_lc4
Everything else (time constants, thresholds) is hand-tuned.
"""
import json
import os
from dataclasses import dataclass, asdict

import numpy as np

try:
    import cv2
except ImportError:  # allow import for docs; cv2 needed at runtime
    cv2 = None

from .base import Detection, Detector, column_to_direction

DIRS = ("right", "left", "up", "down")


@dataclass
class FlyParams:
    width: int = 64            # "ommatidia" grid (downsampled image)
    height: int = 48
    hp_alpha: float = 0.5      # lamina temporal high-pass (0..1, larger = faster)
    delay_alpha: float = 0.5   # Reichardt delay low-pass (0..1)
    shift: int = 1             # spacing between the two EMD arms (pixels)
    motion_blur: float = 1.0   # spatial pooling of EMD output (sigma, px)
    # LPLC2 grid
    lplc2_cols: int = 7
    lplc2_rows: int = 3
    lplc2_radius: float = 8.0  # receptive field sigma-ish (px on 64x48 grid)
    # connectome-settable weights
    layer_w: tuple = (1.0, 1.0, 1.0, 1.0)   # right, left, up, down
    inh_w: float = 0.8
    gf_w_lplc2: float = 0.7
    gf_w_lc4: float = 0.3
    # ego-motion suppression
    ego_subtract: bool = True
    ego_energy_mode: str = "global"  # "global" (translation+rotation) | "median"
    ego_gain: float = 30.0     # divisive gain control by whole-field motion energy
    # Giant fiber
    gf_leak: float = 0.75      # 0..1, fraction of old value kept each frame
    gf_threshold: float = 0.012
    gf_release: float = 0.006  # hysteresis: drop DANGER below this
    baseline_alpha: float = 0.02  # slow adaptation of resting GF input
    weights_source: str = "hand-coded"


class FlyLoomingDetector(Detector):
    name = "fly"

    def __init__(self, params: FlyParams = None, connectome_json: str = None):
        self.p = params or FlyParams()
        if connectome_json is None:
            default = os.path.join(os.path.dirname(__file__), "..", "connectome_weights.json")
            connectome_json = default if os.path.exists(default) else None
        if connectome_json:
            self.load_connectome_weights(connectome_json)
        self._build_lplc2()
        self.reset()

    # ------------------------------------------------------------------ setup
    def load_connectome_weights(self, path):
        with open(path) as f:
            w = json.load(f)
        self.p.layer_w = tuple(w.get("layer_w", self.p.layer_w))
        self.p.inh_w = float(w.get("inh_w", self.p.inh_w))
        self.p.gf_w_lplc2 = float(w.get("gf_w_lplc2", self.p.gf_w_lplc2))
        self.p.gf_w_lc4 = float(w.get("gf_w_lc4", self.p.gf_w_lc4))
        self.p.weights_source = "connectome:" + os.path.basename(path)

    def _build_lplc2(self):
        p = self.p
        H, W = p.height, p.width
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        xs = np.linspace(W * 0.15, W * 0.85, p.lplc2_cols)
        ys = np.linspace(H * 0.25, H * 0.75, p.lplc2_rows) if p.lplc2_rows > 1 else [H / 2]
        centers, weights = [], []
        for cy in ys:
            for cx in xs:
                dx, dy = xx - cx, yy - cy
                r = np.sqrt(dx ** 2 + dy ** 2) + 1e-6
                ux, uy = dx / r, dy / r            # outward unit vector
                g = np.exp(-(r ** 2) / (2 * p.lplc2_radius ** 2))
                g[r < 1.5] = 0                      # center has no defined direction
                # quadrant weights: which lobula-plate layer feeds which part of the RF
                w_right = g * np.clip(ux, 0, None) ** 2   # right side wants rightward motion
                w_left = g * np.clip(-ux, 0, None) ** 2
                w_up = g * np.clip(-uy, 0, None) ** 2     # image y grows downward
                w_down = g * np.clip(uy, 0, None) ** 2
                ws = np.stack([w_right, w_left, w_up, w_down])  # (4,H,W)
                ws /= ws.reshape(4, -1).sum(1)[:, None, None] + 1e-9
                centers.append((cx, cy))
                weights.append(ws)
        self.lplc2_centers = np.array(centers, dtype=np.float32)        # (U,2)
        self.lplc2_w = np.stack(weights).reshape(len(centers), 4, -1)   # (U,4,HW)
        # global radial field for "whole-field expansion" (walking forward)
        dx, dy = xx - W / 2, yy - H / 2
        r = np.sqrt(dx ** 2 + dy ** 2) + 1e-6
        self._gux, self._guy = dx / r, dy / r
        # rotation field (roll) for ego-motion
        self._rotx, self._roty = -dy / r, dx / r

    def reset(self):
        self.prev_hp_in = None
        self.lp = None          # lamina low-pass (for high-pass)
        self.delay_on = None
        self.delay_off = None
        self.on_prev = None
        self.gf_v = 0.0
        self.baseline = 0.0
        self.danger = False
        self.prev_dark = None
        self.frame_i = 0

    def n_params(self):
        # tunable scalars in FlyParams (no learned weight matrices)
        return len(asdict(self.p))

    # ------------------------------------------------------------------ stages
    def _retina(self, frame_bgr):
        g = frame_bgr if frame_bgr.ndim == 2 else cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        g = cv2.resize(g, (self.p.width, self.p.height), interpolation=cv2.INTER_AREA)
        return g.astype(np.float32) / 255.0

    @staticmethod
    def _hr(signal, delayed, axis, s):
        """Hassenstein-Reichardt correlator. Positive = motion toward +axis."""
        a = signal
        ad = delayed
        b = np.roll(signal, -s, axis=axis)
        bd = np.roll(delayed, -s, axis=axis)
        out = ad * b - a * bd
        # zero the wrapped border
        if axis == 1:
            out[:, -s:] = 0
        else:
            out[-s:, :] = 0
        return out

    def process(self, frame_bgr) -> Detection:
        p = self.p
        img = self._retina(frame_bgr)
        if self.lp is None:
            self.lp = img.copy()
            z = np.zeros_like(img)
            self.delay_on, self.delay_off = z.copy(), z.copy()
            self.prev_dark = None
        # lamina: temporal high-pass, ON/OFF split (L1 -> T4, L2 -> T5 pathways)
        hp = img - self.lp
        self.lp += p.hp_alpha * (img - self.lp)
        on = np.clip(hp, 0, None)
        off = np.clip(-hp, 0, None)

        # T4 (ON) and T5 (OFF) Reichardt detectors
        hx = self._hr(on, self.delay_on, 1, p.shift) + self._hr(off, self.delay_off, 1, p.shift)
        hy = self._hr(on, self.delay_on, 0, p.shift) + self._hr(off, self.delay_off, 0, p.shift)
        self.delay_on += p.delay_alpha * (on - self.delay_on)
        self.delay_off += p.delay_alpha * (off - self.delay_off)

        # contrast normalisation (divisive gain control) so thresholds are lighting-independent
        energy = cv2.GaussianBlur(on + off, (0, 0), 2.0) + 1e-3
        vx = hx / energy
        vy = hy / energy
        if p.motion_blur > 0:
            vx = cv2.GaussianBlur(vx, (0, 0), p.motion_blur)
            vy = cv2.GaussianBlur(vy, (0, 0), p.motion_blur)

        # HS/VS-like wide-field cells: estimate ego-motion and subtract it
        ego = {"tx": float(np.median(vx)), "ty": float(np.median(vy)),  # median: robust to the object itself
               "rot": float((vx * self._rotx + vy * self._roty).mean()),
               "exp": float((vx * self._gux + vy * self._guy).mean())}
        if p.ego_subtract:
            vx = vx - ego["tx"] - ego["rot"] * self._rotx - ego["exp"] * self._gux
            vy = vy - ego["ty"] - ego["rot"] * self._roty - ego["exp"] * self._guy
        # wide-field motion energy (median over the field, so a looming object that covers
        # less than half the view does not suppress itself) -> divisive gain control
        if p.ego_energy_mode == "global":
            ego_energy = abs(ego["tx"]) + abs(ego["ty"]) + abs(ego["rot"])
        else:
            ego_energy = float(np.median(np.abs(vx) + np.abs(vy)))
        ego["energy"] = ego_energy

        # lobula plate layers: half-wave rectified direction channels (T4/T5 a-d)
        lp_layers = np.stack([np.clip(vx, 0, None), np.clip(-vx, 0, None),
                              np.clip(-vy, 0, None), np.clip(vy, 0, None)]).reshape(4, -1)
        inward_layers = lp_layers[[1, 0, 3, 2]]  # opposite direction in same quadrant

        # LPLC2: outward excitation per quadrant minus LPi inward inhibition
        lw = np.asarray(p.layer_w, dtype=np.float32)[None, :]
        exc = np.einsum("uqn,qn->uq", self.lplc2_w, lp_layers) * lw
        inh = np.einsum("uqn,qn->uq", self.lplc2_w, inward_layers) * lw
        quad = np.clip(exc - p.inh_w * inh, 0, None)                    # (U,4)
        # AND-like: geometric mean across the 4 quadrants
        lplc2 = np.exp(np.log(quad + 1e-4).mean(1)) - 1e-4
        lplc2 = np.clip(lplc2, 0, None) / (1.0 + p.ego_gain * ego_energy)

        # LC4-like: relative growth of dark area per column
        dark = (img < (cv2.GaussianBlur(img, (0, 0), 8) - 0.08)).astype(np.float32)
        thirds = np.array_split(np.arange(p.width), 3)
        areas = np.array([dark[:, t].mean() for t in thirds])
        if self.prev_dark is None:
            lc4 = np.zeros(3)
        else:
            lc4 = np.clip(areas - self.prev_dark, 0, None) / (self.prev_dark + 0.05)
        self.prev_dark = areas
        lc4 = lc4 / (1.0 + p.ego_gain * ego_energy)

        # Giant fiber: integrate, adapt, threshold
        best_u = int(np.argmax(lplc2))
        drive = p.gf_w_lplc2 * float(lplc2[best_u]) + p.gf_w_lc4 * float(lc4.max()) * 0.2
        if not self.danger and self.frame_i > 3:
            self.baseline += p.baseline_alpha * (drive - self.baseline)
        eff = max(0.0, drive - self.baseline)
        self.gf_v = p.gf_leak * self.gf_v + (1 - p.gf_leak) * eff
        if self.frame_i < 3:        # let the filters settle
            self.gf_v = 0.0
        if self.danger:
            self.danger = self.gf_v > p.gf_release
        else:
            self.danger = self.gf_v > p.gf_threshold
        self.frame_i += 1

        cx = self.lplc2_centers[best_u, 0] / p.width
        direction = column_to_direction(cx) if self.danger else None
        return Detection(
            danger=self.danger, direction=direction, score=float(self.gf_v),
            debug={"vx": vx, "vy": vy, "lplc2": lplc2, "lplc2_centers": self.lplc2_centers,
                   "grid": (p.width, p.height), "ego": ego, "lc4": lc4,
                   "gf": self.gf_v, "threshold": p.gf_threshold, "best_unit": best_u},
        )
