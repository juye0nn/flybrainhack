"""Benchmark: fly-only vs MobileNetV2-only vs fly-gated hybrids, plus a gate-threshold sweep.

  python -m homing.hybrid_bench                  # main table + sweep, 30 trials (~15 min, 4 cores)
  python -m homing.hybrid_bench --trials 10      # quick

Uses bench.run_trial unchanged (same rooms, dogs, outbound walks and noise per seed as the main
benchmark). Writes homing/results/HYBRID.md, hybrid.json, chart_hybrid.png.

Energy per run = every look the navigator made (home scan + outbound + return) x estimated MCU
energy per look: fly 0.035 mJ, ORB 10 mJ, MobileNetV2 150 mJ (homing/report.py method).
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import bench
from .agent import SimIO
from .hybrid import E_BIG_MJ, E_FLY_MJ, HybridNavigator, SweepHybrid

SCEN = ["nominal", "res40", "gyro_drift", "spun", "covered"]
SCEN_DESC = {k: bench.SCENARIOS[k] for k in SCEN}
BASE = {"fly": "Fly only", "cnn_place": "MobileNetV2 only", "orb_snapshot": "ORB only"}
E_PER_LOOK = {"fly": E_FLY_MJ, "cnn_place": E_BIG_MJ["cnn"], "orb_snapshot": E_BIG_MJ["orb"],
              "dead_reckoning": 0.0}

# gate settings: name -> HybridNavigator kwargs (the sweep goes from "rarely wake" to "always wake")
GATES = {
    "kidnap_only": dict(conf_thr=-1, conflict_deg=999),
    "strict": dict(conf_thr=0.2, n_low=5, conflict_deg=60),
    "default": dict(),
    "eager": dict(conf_thr=0.5, n_low=2, conflict_deg=30),
    "eager_gap10": dict(conf_thr=0.5, n_low=2, conflict_deg=30, max_gap=10),
    "gap5": dict(conf_thr=0.5, n_low=1, conflict_deg=30, max_gap=5),
    "gap2": dict(conf_thr=0.5, n_low=1, conflict_deg=20, max_gap=2),
    "always": dict(conf_thr=2.0, n_low=0, max_gap=0),
}

_last = {}
_make_nav = bench.make_nav


class _SimIO(SimIO):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        _last["io"] = self


def make_nav(name, scenario):
    if name in ("hybrid_sweep", "hybrid_sweep_eager"):
        n = SweepHybrid(**({"conf_thr": 0.25, "n_low": 4, "conflict_deg": 45} if name.endswith("eager") else {}))
        n.name = name
        n.io = _last["io"]                # the sweep turns the dog, so it needs the io
    elif name.startswith("hybrid_"):
        _, big, gate = name.split("_", 2)
        n = HybridNavigator(big=big, **GATES[gate])
        n.name = name
    else:
        n = _make_nav(name, scenario)
    _last["nav"] = n
    return n


bench.make_nav = make_nav            # run_trial looks these up in bench at call time
bench.SimIO = _SimIO


def _job(args):
    nv, sc, seed = args
    r = bench.run_trial(nv, sc, seed)
    if r is None:
        return None
    n = _last["nav"]
    r.pop("trace", None)
    # looks after the one-time "remember home" scan (the scan is done once and reused for many trips)
    trip = sum(1 for t in _last["io"].trace if t[3] != "home")
    r["trip_looks"] = trip
    if isinstance(n, HybridNavigator):
        r.update(sweeps=getattr(n, "sweeps", 0), sweep_s=getattr(n, "sweep_s", 0.0),
                 big_calls=n.big_calls, big_calls_run=n.big_calls_run, energy_mj=n.energy_mj(),
                 big_frac=n.big_calls / max(1, n.fly_looks), triggers=n.triggers,
                 trip_big_frac=min(1.0, n.big_calls_run / max(1, trip)),
                 trip_energy_mj=n.energy_mj() if isinstance(n, SweepHybrid) else
                 trip * E_FLY_MJ + n.big_calls_run * E_BIG_MJ[n.big_kind])
    else:
        big = nv in ("cnn_place", "orb_snapshot")
        r.update(big_calls=r["looks"] if big else 0, energy_mj=r["looks"] * E_PER_LOOK[nv],
                 big_frac=1.0 if big else 0.0, trip_big_frac=1.0 if big else 0.0,
                 trip_energy_mj=trip * E_PER_LOOK[nv])
    return r


def summarize(rows):
    g = {}
    for r in rows:
        if r is not None:
            g.setdefault((r["scenario"], r["nav"]), []).append(r)
    out = {}
    for k, rs in g.items():
        out[k] = {
            "n": len(rs),
            "success": float(np.mean([r["success"] for r in rs])),
            "final_med_m": float(np.median([r["final_m"] for r in rs])),
            "big_frac": float(np.mean([r["big_frac"] for r in rs])),
            "big_calls": float(np.mean([r["big_calls"] for r in rs])),
            "energy_j": float(np.mean([r["energy_mj"] for r in rs])) / 1000,
            "trip_big_frac": float(np.mean([r["trip_big_frac"] for r in rs])),
            "trip_energy_j": float(np.mean([r["trip_energy_mj"] for r in rs])) / 1000,
            "compute_ms": float(np.mean([r["compute_ms_run"] for r in rs])),
            "looks": float(np.mean([r["looks"] for r in rs])),
        }
    return out


def label(nv):
    if nv in BASE:
        return BASE[nv]
    _, big, gate = nv.split("_", 2)
    return f"Hybrid fly+{'MobileNetV2' if big == 'cnn' else 'ORB'} ({gate})"


def _mean_over(T, nv, key):
    ts = [T[(sc, nv)][key] for sc in SCEN if (sc, nv) in T]
    return float(np.mean(ts))


def write_md(T, trials, main_navs, sweep_navs, path):
    L = ["# Fly-gated hybrid: fly circuit every step, big vision model only when the fly is unsure", "",
         f"Simulator, {trials} trials per cell, same seeds as `homing.bench`. Success = stops within "
         f"{bench.SUCCESS_M:.2f} m of home. Energy = estimated ESP32-S3 compute energy "
         "(fly 0.035 mJ/look, ORB 10 mJ, MobileNetV2 150 mJ; method in `homing/report.py`).", "",
         "* **Trip** = everything after the one-time \"remember home\" scan (outbound + return). The scan is "
         "done once per home and reused for every trip, so trip energy is the recurring cost.",
         "* **Setup** = the scan: MobileNetV2/ORB embed ~30 home views; the hybrid stores the same snapshots, so "
         "it pays the same one-time cost (MobileNetV2 ~4.4 J, ORB ~0.3 J). Total = setup + one trip.",
         "* **Big model on** = share of trip looks where MobileNetV2/ORB ran. Compute = measured host CPU per run.", ""]
    for sc in SCEN:
        L += [f"## {sc}: {SCEN_DESC[sc]}", "",
              "| Navigator | Success | Final dist median (m) | Big model on (trip) | Energy / trip | Total incl. setup | Compute / run (host) |",
              "|---|---|---|---|---|---|---|"]
        for nv in main_navs:
            t = T.get((sc, nv))
            if t is None:
                continue
            L.append(f"| {label(nv)} | {100 * t['success']:.0f}% | {t['final_med_m']:.2f} | "
                     f"{100 * t['trip_big_frac']:.0f}% | {t['trip_energy_j']:.3g} J | {t['energy_j']:.3g} J | "
                     f"{t['compute_ms']:.0f} ms |")
        L.append("")
    L += ["## Mean over the 5 conditions", "",
          "| Navigator | Success | Big model on (trip) | Energy / trip | Total incl. setup |", "|---|---|---|---|---|"]
    for nv in list(dict.fromkeys(main_navs + sweep_navs)):
        L.append(f"| {label(nv)} | {100 * _mean_over(T, nv, 'success'):.0f}% | "
                 f"{100 * _mean_over(T, nv, 'trip_big_frac'):.0f}% | {_mean_over(T, nv, 'trip_energy_j'):.3g} J | "
                 f"{_mean_over(T, nv, 'energy_j'):.3g} J |")
    L += ["", "Gate settings (`homing/hybrid_bench.py` GATES): kidnap_only = wake only on a gyro spike; strict / "
          "default / eager = wake after a run of looks with weak fly visual confidence or a visual-vs-compass "
          "conflict (looser thresholds = more wakes); gapN = also wake at least every N looks; always = every look.", ""]
    path.write_text("\n".join(L) + "\n")


def chart(T, sweep_navs, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.8))
    ax = axs[0]
    E = lambda nv: max(_mean_over(T, nv, "trip_energy_j"), 1e-3)
    S = lambda nv: 100 * _mean_over(T, nv, "success")
    sw = [nv for nv in sweep_navs if (SCEN[0], nv) in T]
    ax.plot([E(n) for n in sw], [S(n) for n in sw], "-o", color="#d6604d", label="fly + MobileNetV2, gate sweep")
    for nv in sw:
        if nv.endswith(("gap10", "gap2")):
            continue
        ax.annotate(nv.split("_", 2)[2], (E(nv), S(nv)), textcoords="offset points", xytext=(5, -11), fontsize=7)
    pts = [("fly", "#b2182b", "s", "Fly only"), ("cnn_place", "#8073ac", "s", "MobileNetV2 only"),
           ("orb_snapshot", "#4393c3", "s", "ORB only"), ("hybrid_orb_default", "#4393c3", "*", "fly + ORB (default gate)")]
    for nv, c, m, lab in pts:
        ax.scatter([E(nv)], [S(nv)], s=150 if m == "*" else 80, marker=m, color=c, label=lab, zorder=3)
    ax.set_xscale("log")
    ax.set_xlabel("est. compute energy per trip on ESP32-S3 (J, log; excl. one-time home scan)")
    ax.set_ylabel("homing success, mean of 5 conditions (%)")
    ax.set_title("energy vs success")
    ax.legend(fontsize=7, loc="lower right")
    ax = axs[1]
    navs = ["fly", "hybrid_cnn_default", "hybrid_orb_default", "cnn_place", "orb_snapshot"]
    cols = ["#b2182b", "#f4a582", "#92c5de", "#8073ac", "#4393c3"]
    w = 0.16
    for i, (nv, c) in enumerate(zip(navs, cols)):
        ax.bar(np.arange(len(SCEN)) + (i - 2) * w,
               [100 * T[(sc, nv)]["success"] if (sc, nv) in T else 0 for sc in SCEN], w, color=c, label=label(nv))
    ax.set_xticks(range(len(SCEN)))
    ax.set_xticklabels(SCEN)
    ax.set_ylabel("success (%)")
    ax.set_ylim(0, 125)
    ax.set_yticks(range(0, 101, 20))
    ax.set_title("success by condition")
    ax.legend(fontsize=7, ncol=2, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)


CARD_SCEN = {"cards": "vision module, normal", "cards_spun": "vision module, picked up and spun 180 deg",
             "cards_gyro_drift": "vision module, gyro bias 3 deg/s"}
CARD_NAVS = {"fly": "Fly only", "hybrid_sweep": "Fly + 360 deg landmark sweep on kidnap",
             "hybrid_sweep_eager": "Fly + sweep on kidnap / weak / conflict", "dead_reckoning": "Dead reckoning"}


def run_cards(trials, workers):
    """Module-compatible variant: no image, the fallback is a physical 360 deg detection sweep."""
    jobs = [(nv, sc, s) for sc in CARD_SCEN for nv in CARD_NAVS for s in range(trials)]
    with ProcessPoolExecutor(workers) as ex:
        rows = [r for r in ex.map(_job, jobs, chunksize=2) if r]
    L = ["# Vision-module variant: fly gate + 360 deg landmark sweep", "",
         "The real dog's Grove Vision AI V2 module outputs only detection boxes, so MobileNetV2/ORB cannot run "
         "on it. Here the expensive fallback is physical: when the fly gate fires, the dog turns a full circle in "
         "30 deg steps, collects landmark detections and re-anchors the fly compass by the rotation that best "
         "lines its detections up with the home-scan ones. Cost = turning time x 6 W (servos) + fly looks. "
         f"Simulator, {trials} trials per cell, same seeds as `homing.bench`.", "",
         "| Condition | Navigator | Success | Final dist median (m) | Sweeps / run | Extra turning / run | Energy / run (compute + sweeps) |",
         "|---|---|---|---|---|---|---|"]
    out = {}
    for sc, desc in CARD_SCEN.items():
        for nv, lab in CARD_NAVS.items():
            rs = [r for r in rows if r["scenario"] == sc and r["nav"] == nv]
            t = dict(success=float(np.mean([r["success"] for r in rs])),
                     final_med_m=float(np.median([r["final_m"] for r in rs])),
                     sweeps=float(np.mean([r.get("sweeps", 0) for r in rs])),
                     sweep_s=float(np.mean([r.get("sweep_s", 0) for r in rs])),
                     energy_j=float(np.mean([r["energy_mj"] for r in rs])) / 1000)
            out[f"{sc}/{nv}"] = t
            L.append(f"| {desc} | {lab} | {100 * t['success']:.0f}% | {t['final_med_m']:.2f} | {t['sweeps']:.1f} | "
                     f"{t['sweep_s']:.0f} s | {t['energy_j']:.2g} J |")
    (bench.RESULTS / "hybrid_cards.json").write_text(json.dumps({"trials": trials, "table": out}, indent=1))
    (bench.RESULTS / "HYBRID_CARDS.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-sweep", action="store_true")
    ap.add_argument("--cards", action="store_true", help="only the vision-module (detections) variant")
    a = ap.parse_args()
    if a.cards:
        return run_cards(a.trials, a.workers)
    main_navs = ["fly", "cnn_place", "orb_snapshot", "hybrid_cnn_default", "hybrid_orb_default"]
    sweep_navs = [] if a.no_sweep else ["hybrid_cnn_" + g for g in GATES]
    navs = list(dict.fromkeys(main_navs + sweep_navs))
    jobs = [(nv, sc, s) for sc in SCEN for nv in navs for s in range(a.trials)]
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(_job, jobs, chunksize=2))
    T = summarize(rows)
    bench.RESULTS.mkdir(exist_ok=True)
    (bench.RESULTS / "hybrid.json").write_text(json.dumps(
        {"trials": a.trials, "gates": GATES, "rows": [r for r in rows if r],
         "table": {f"{k[0]}/{k[1]}": v for k, v in T.items()}}, indent=1, default=float))
    write_md(T, a.trials, main_navs, sweep_navs, bench.RESULTS / "HYBRID.md")
    if sweep_navs:
        chart(T, sweep_navs, bench.RESULTS / "chart_hybrid.png")
    print((bench.RESULTS / "HYBRID.md").read_text())
    print(f"({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
