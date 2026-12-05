"""Side-by-side replay: the same homing trial (same room, dog, outbound walk, noise) run by
each navigator.  python -m homing.sidebyside --seed 3 --scenario nominal
Writes homing/results/sidebyside_<scenario>_s<seed>.gif (+ .png of the last frame)."""
import argparse
import math

import numpy as np

from .bench import RESULTS, run_trial
from .world import ROOM, Room

PANELS = [("fly", "Fly navigator (FlyWire)"), ("orb_snapshot", "ORB snapshot + DR"),
          ("cnn_place", "MobileNetV2 place + DR"), ("dead_reckoning", "Dead reckoning")]
PH_COL = {"home": "tab:green", "out": "tab:orange", "return": "tab:blue"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--scenario", default="nominal")
    ap.add_argument("--frames", type=int, default=70)
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    import io as _io

    runs = [(lab, run_trial(nv, a.scenario, a.seed, trace=True)) for nv, lab in PANELS]
    runs = [(lab, r) for lab, r in runs if r is not None]
    room = Room(a.seed % 5)
    L = 2 * ROOM
    cards = []
    for (sc, cw, z0, z1, g, col) in room.cards:
        k, u = int(sc // L) % 4, sc % L
        cards.append(([(-ROOM + u, -ROOM), (ROOM, -ROOM + u), (ROOM - u, ROOM), (-ROOM, ROOM - u)][k], col))
    n_max = max(len(r["trace"]) for _, r in runs)
    idx = np.unique(np.linspace(1, n_max, a.frames).astype(int))
    hx, hy, _ = runs[0][1]["home"]
    allp = np.array([t[:2] for _, r in runs for t in r["trace"]] + [(hx, hy)])
    lo, hi = allp.min(0) - 0.4, allp.max(0) + 0.4
    c, half = (lo + hi) / 2, max(hi - lo) / 2
    imgs = []
    for fi, n in enumerate(idx):
        fig, axs = plt.subplots(1, len(runs), figsize=(4 * len(runs), 4.4))
        for ax, (lab, r) in zip(np.atleast_1d(axs), runs):
            tr = r["trace"][:n]
            xs = np.array([t[0] for t in tr])
            ys = np.array([t[1] for t in tr])
            ph = [t[3] for t in tr]
            for p in ("home", "out", "return"):
                m = np.array([q == p for q in ph])
                if m.any():
                    ax.plot(xs[m], ys[m], ".-", color=PH_COL[p], ms=3, lw=1.5)
            ax.plot(hx, hy, "*", color="gold", ms=20, mec="k", zorder=5)
            ax.add_patch(plt.Circle((hx, hy), 0.2, fill=False, ls="--", color="gold"))
            x, y, h = tr[-1][:3]
            ax.arrow(x, y, 0.12 * math.cos(h), 0.12 * math.sin(h), width=0.025, color="k", zorder=6)

            ax.set_xlim(c[0] - half, c[0] + half)
            ax.set_ylim(c[1] - half, c[1] + half)
            ax.grid(alpha=0.3)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            done = n >= len(r["trace"])
            sub = (f"stopped {r['final_m']:.2f} m from home " + ("(home)" if r["success"] else "(missed)")
                   if done else tr[-1][3])
            ax.set_title(f"{lab}\n{sub}", fontsize=10, color=("green" if done and r["success"] else
                                                               "red" if done else "black"))
        fig.suptitle(f"Same trial, four brains ({a.scenario}, seed {a.seed}).  green = home scan, "
                     "orange = trip out, blue = way back, star = home (dashed = 0.2 m success zone), "
                     "grid = 0.5 m", fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        buf = _io.BytesIO()
        fig.savefig(buf, dpi=70)
        if fi == len(idx) - 1:
            fig.savefig(RESULTS / f"sidebyside_{a.scenario}_s{a.seed}.png", dpi=100)
        plt.close(fig)
        buf.seek(0)
        imgs.append(Image.open(buf).convert("P", palette=Image.ADAPTIVE))
    out = RESULTS / f"sidebyside_{a.scenario}_s{a.seed}.gif"
    imgs[0].save(out, save_all=True, append_images=imgs[1:] + [imgs[-1]] * 8, duration=150, loop=0)
    for lab, r in runs:
        print(f"{lab:28s} final {r['final_m']:.2f} m  success {r['success']}")
    print("wrote", out)


if __name__ == "__main__":
    main()
