"""Record a run and draw the "map of the way home" (PNG + optional GIF replay).

Wraps any io (sim or real dog): every time the dog looks, it stores the navigator's estimated
position (path integration, home = 0,0), its heading and compass bump, the 8 x 32 view the
ring neurons got, and the true pose (simulator, or the overhead tracker) when there is one.

  logs/runs/<trial>/map.png      top-down: estimated path vs true path, home marker,
                                 view thumbnails where they were taken; compass heatmap
  logs/runs/<trial>/replay.gif   (--gif) the same, step by step
  logs/runs/<trial>/run.npz      all recorded data
"""
import math
from pathlib import Path

import numpy as np

from .fly import wrap


class Recorder:
    def __init__(self, nav, truth=None):
        self.nav, self.truth = nav, truth          # truth(): (x, y, h) or None
        self.rows, self.strips, self.bumps = [], [], []
        self.phase = "start"
        self.home_true = None

    def mark_home(self):
        self.home_true = self.truth() if self.truth else None

    def add(self, view):
        nav = self.nav
        x, y = nav.pi.position
        tp = self.truth() if self.truth else None
        self.rows.append((len(self.rows), self.phase, x, y, nav.heading,
                          *(tp if tp else (np.nan, np.nan, np.nan))))
        self.strips.append(np.asarray(view.strip, np.float32))
        comp = getattr(nav, "compass", None)
        if comp is not None:
            self.bumps.append(np.asarray(comp.bump, np.float32))
        else:                                       # baselines: draw their heading as a bump
            ang = np.linspace(0, 2 * np.pi, 47, endpoint=False)
            self.bumps.append(np.exp(3 * (np.cos(ang - nav.heading) - 1)).astype(np.float32))

    def true_in_home_frame(self):
        """True poses in the navigator's frame (home at 0,0, heading 0 = heading at 'remember')."""
        r = np.array([row[5:8] for row in self.rows], float)
        if self.home_true is None or np.all(np.isnan(r)):
            return None
        hx, hy, hh = self.home_true
        c, s = math.cos(-hh), math.sin(-hh)
        dx, dy = r[:, 0] - hx, r[:, 1] - hy
        return np.c_[c * dx - s * dy, s * dx + c * dy]

    def save(self, out_dir, gif=False):
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out / "run.npz", rows=np.array([r[2:] for r in self.rows], float),
                            phase=np.array([r[1] for r in self.rows]), strips=np.array(self.strips),
                            bumps=np.array(self.bumps),
                            home_true=np.array(self.home_true if self.home_true else [np.nan] * 3))
        self._draw(out / "map.png")
        if gif:
            self._gif(out / "replay.gif")
        return out

    # ------------------------------------------------------------ drawing
    def _fig(self, upto=None):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.offsetbox import AnnotationBbox, OffsetImage
        n = len(self.rows) if upto is None else upto
        est = np.array([r[2:4] for r in self.rows[:n]], float)
        ph = [r[1] for r in self.rows[:n]]
        tru = self.true_in_home_frame()
        tru = None if tru is None else tru[:n]
        fig = plt.figure(figsize=(12, 6.5))
        ax = fig.add_axes([0.04, 0.08, 0.55, 0.85])
        colours = {"home": "tab:green", "out": "tab:orange", "return": "tab:blue", "start": "gray"}
        for p in dict.fromkeys(ph):
            m = np.array([q == p for q in ph])
            ax.plot(est[m, 0], est[m, 1], ".-", color=colours.get(p, "gray"), lw=1.5, ms=4,
                    label=f"estimated ({p})")
        if tru is not None:
            ax.plot(tru[:, 0], tru[:, 1], "-", color="k", lw=1, alpha=0.6, label="true path")
            ax.plot(tru[-1, 0], tru[-1, 1], "kx", ms=10)
            d = math.hypot(*tru[-1])
            ax.set_title(f"way home: true final distance {d:.2f} m", fontsize=11)
        else:
            ax.set_title("way home (estimated path; no ground truth)", fontsize=11)
        ax.plot(0, 0, "*", color="gold", ms=22, mec="k", label="home", zorder=5)
        if len(est):
            ax.plot(est[-1, 0], est[-1, 1], "o", color="tab:blue", ms=9, mec="k", label="dog (estimated)")
            h = self.rows[n - 1][4]
            ax.arrow(est[-1, 0], est[-1, 1], 0.12 * math.cos(h), 0.12 * math.sin(h), width=0.01,
                     color="tab:blue")
        # thumbnails of what it saw
        k = max(1, n // 10)
        for i in range(0, n, k):
            img = OffsetImage(np.clip(self.strips[i], 0, 1), zoom=1.8, cmap="gray", norm=matplotlib.colors.Normalize(0, 1))
            ab = AnnotationBbox(img, est[i], xybox=(0, 22), boxcoords="offset points",
                                frameon=True, pad=0.1, bboxprops=dict(ec=colours.get(ph[i], "gray")))
            ax.add_artist(ab)
        pts = est if tru is None else np.vstack([est, tru])
        lo, hi = pts.min(0) - 0.3, pts.max(0) + 0.3
        c, r = (lo + hi) / 2, max(hi - lo) / 2
        ax.set_xlim(c[0] - r, c[0] + r)
        ax.set_ylim(c[1] - r, c[1] + r)
        ax.set_aspect("equal")
        ax.grid(alpha=0.3)
        ax.set_xlabel("m (x = the direction the dog faced when it remembered home)")
        ax.legend(loc="lower left", fontsize=8)
        # compass heatmap
        ax2 = fig.add_axes([0.66, 0.40, 0.32, 0.53])
        B = np.array(self.bumps[:n]).T if n else np.zeros((47, 1))
        ax2.imshow(B, aspect="auto", origin="lower", cmap="magma", extent=[0, max(n, 1), -180, 180])
        ax2.plot(np.arange(n) + 0.5, [math.degrees(wrap(r[4])) for r in self.rows[:n]], "c.", ms=3,
                 label="decoded heading")
        if tru is not None and self.home_true is not None:
            th = [math.degrees(wrap(r[7] - self.home_true[2])) for r in self.rows[:n]]
            ax2.plot(np.arange(n) + 0.5, th, "w.", ms=2, label="true heading")
        ax2.set_title("compass (EPG bump) over time", fontsize=10)
        ax2.set_ylabel("heading (deg)")
        ax2.set_xlabel("look #")
        ax2.legend(fontsize=7, loc="upper right")
        # latest view
        ax3 = fig.add_axes([0.66, 0.08, 0.32, 0.2])
        if n:
            ax3.imshow(self.strips[n - 1], cmap="gray", vmin=0, vmax=1, aspect="auto")
        ax3.set_title("what the ring neurons see now (8 x 32)", fontsize=9)
        ax3.axis("off")
        return fig, plt

    def _draw(self, path):
        fig, plt = self._fig()
        fig.savefig(path, dpi=110)
        plt.close(fig)

    def _gif(self, path, max_frames=60):
        from PIL import Image
        import io as _io
        n = len(self.rows)
        frames = []
        for i in np.unique(np.linspace(1, n, min(n, max_frames)).astype(int)):
            fig, plt = self._fig(int(i))
            buf = _io.BytesIO()
            fig.savefig(buf, dpi=60)
            plt.close(fig)
            buf.seek(0)
            frames.append(Image.open(buf).convert("P"))
        frames[0].save(path, save_all=True, append_images=frames[1:], duration=200, loop=0)


class RecordingIO:
    """io wrapper: records every look."""

    def __init__(self, io, rec):
        self.io, self.rec = io, rec
        self.dt = io.dt

    def skill(self, name, dur):
        return self.io.skill(name, dur)

    def look(self):
        v = self.io.look()
        self.rec.add(v)
        return v

    def __getattr__(self, k):
        return getattr(self.io, k)
