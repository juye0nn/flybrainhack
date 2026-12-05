"""Watch one chase.

  python -m chase.play                                  # fly prey vs fly hunter
  python -m chase.play --prey framediff --hunter stealth --seed 3
  python -m chase.play --save chase.gif                 # write a GIF instead of a window
Prey: fly, fly_rewired, size_rate, framediff, cnn, null.  Hunter: fly, fly_rewired, proportional, stealth.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from .hunter import make_hunter
from .prey import make_prey
from .world import ARENA, PIX_AZ, run_trial

TUNED = Path(__file__).with_name("results") / "bench.json"
DEFAULT_KW = {"fly": {"size_ref": 10}, "fly_rewired": {"size_ref": 10}}


def tuned_kw(kind):
    if TUNED.exists():
        t = json.loads(TUNED.read_text())["tuned"]
        base = "fly" if kind.startswith("fly") else kind
        if base in t:
            return {k: v for k, v in t[base].items() if k != "grid"}
    return DEFAULT_KW.get(kind, {})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prey", default="fly")
    ap.add_argument("--hunter", default="fly")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save", default=None, help="file.gif or file.mp4")
    ap.add_argument("--speed", type=float, default=2.0, help="playback speed-up")
    a = ap.parse_args()

    import matplotlib
    if a.save:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    r = run_trial(make_prey(a.prey, **tuned_kw(a.prey)), make_hunter(a.hunter), a.seed, record=True)
    log = r["log"]
    print(f"{a.prey} vs {a.hunter}, seed {a.seed}: "
          f"{'CAUGHT at %.1f s' % r['survival'] if r['captured'] else 'escaped (30 s)'}, "
          f"{r['n_triggers']} escape triggers")

    fig = plt.figure(figsize=(9, 6.4))
    ax = fig.add_axes([0.05, 0.3, 0.55, 0.65])
    ax.set_xlim(-ARENA, ARENA); ax.set_ylim(-ARENA, ARENA); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f"prey: {a.prey}   hunter: {a.hunter}")
    pt, = ax.plot([], [], "-", color="tab:blue", lw=1, alpha=0.5)
    ht, = ax.plot([], [], "-", color="tab:red", lw=1, alpha=0.5)
    pd_, = ax.plot([], [], "o", color="tab:blue", ms=9)
    hd, = ax.plot([], [], "o", color="tab:red", ms=11)
    pa, = ax.plot([], [], "-", color="k", lw=2)
    ha, = ax.plot([], [], "-", color="k", lw=2)
    txt = ax.text(-ARENA + 0.05, ARENA - 0.12, "", fontsize=10)
    eye = fig.add_axes([0.66, 0.3, 0.31, 0.65])
    eye.set_title("prey's eye over time"); eye.set_xlabel("azimuth (deg, + = left)")
    n_hist = 150
    hist = np.full((n_hist, len(PIX_AZ)), 0.55)
    im = eye.imshow(hist, aspect="auto", cmap="gray", vmin=0, vmax=1,
                    extent=[math.degrees(PIX_AZ[-1]), math.degrees(PIX_AZ[0]), n_hist * 0.02, 0])
    eye.set_ylabel("seconds ago")
    gx = fig.add_axes([0.05, 0.06, 0.92, 0.17])
    ts = [f["t"] for f in log]
    gx.plot(ts, [f["gf"] for f in log], color="tab:purple", lw=1)
    gx.axhline(1.0 if a.prey.startswith("fly") else np.nan, color="k", ls=":", lw=0.8)
    for f in log:
        if f["info"].get("trigger"):
            gx.axvline(f["t"], color="tab:orange", lw=1)
    gx.set_xlim(0, max(ts[-1], 1)); gx.set_ylabel("detector drive")
    gx.set_xlabel("time (s); orange = escape trigger" + ("; dotted = giant-fiber threshold" if a.prey.startswith("fly") else ""))
    cur = gx.axvline(0, color="k", lw=1)

    step = max(1, int(round(a.speed * (4 if a.save else 2))))   # 50 Hz sim; 25 fps live, 12 fps GIF
    frames = range(0, len(log), step)

    def draw(k):
        f = log[k]
        P = np.array([g["prey"] for g in log[:k + 1]]); H = np.array([g["hunter"] for g in log[:k + 1]])
        pt.set_data(P[:, 0], P[:, 1]); ht.set_data(H[:, 0], H[:, 1])
        (px, py, ph), (hx, hy, hh) = f["prey"], f["hunter"]
        pd_.set_data([px], [py]); hd.set_data([hx], [hy])
        pa.set_data([px, px + 0.12 * math.cos(ph)], [py, py + 0.12 * math.sin(ph)])
        ha.set_data([hx, hx + 0.14 * math.cos(hh)], [hy, hy + 0.14 * math.sin(hh)])
        txt.set_text(f"t={f['t']:.1f}s  d={f['dist']:.2f} m  skill: {f['skill']}")
        rows = [g["img"] for g in log[max(0, k - n_hist + 1):k + 1]][::-1]
        hist[:] = 0.55
        hist[:len(rows)] = rows
        im.set_data(hist[:, ::-1])
        cur.set_xdata([f["t"], f["t"]])
        return pt, ht, pd_, hd, pa, ha, txt, im, cur

    anim = FuncAnimation(fig, draw, frames=frames, interval=40, blit=False, repeat=False)
    if a.save:
        if a.save.endswith(".gif"):
            from matplotlib.animation import PillowWriter
            anim.save(a.save, writer=PillowWriter(fps=12), dpi=60)
        else:
            anim.save(a.save, fps=25)
        print("saved", a.save)
    else:
        plt.show()


if __name__ == "__main__":
    main()
