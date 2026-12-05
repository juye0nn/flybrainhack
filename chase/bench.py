"""Benchmark: swap the prey brain against a fixed hunter, and swap the hunter against a fixed prey.

  python -m chase.bench                 # full run (40 test trials per condition), ~5-10 min
  python -m chase.bench --trials 10     # quick

Fairness: every prey gets the same image, body and skills. Each prey detector has ONE scalar
tuned on separate calibration seeds (5000+) against the fly hunter, by grid search for the
longest mean survival; the test seeds (0..N-1) are the same for every condition.
  fly: size_ref (input scaling of angular size -> LPLC2/LC4); the circuit's own scalars are
       the kit's, fitted on its escape task, unchanged. fly_rewired uses the fly's values.
  size_rate, framediff, cnn: their trigger threshold.
Results go to chase/results/bench.json and chase/results/RESULTS.md.
"""
import argparse
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from .hunter import make_hunter
from .prey import make_prey
from .world import T_MAX, run_trial

OUT = Path(__file__).with_name("results")

GRIDS = {
    "fly": ("size_ref", [10, 14, 18, 25, 35]),
    "size_rate": ("thr", [0.4, 0.8, 1.2, 2.0, 3.0]),
    "framediff": ("thr", [0.05, 0.08, 0.1, 0.13, 0.17]),
    "cnn": ("thr", [0.5, 0.7, 0.85, 0.95]),
}


def _one(args):
    prey_kind, kw, hunter_kind, seed = args
    r = run_trial(make_prey(prey_kind, **kw), make_hunter(hunter_kind), seed)
    return r


def run_cond(pool, prey_kind, kw, hunter_kind, seeds):
    return pool.map(_one, [(prey_kind, kw, hunter_kind, s) for s in seeds])


def summarize(R):
    surv = np.array([r["survival"] for r in R])
    lat = [r["latency"] for r in R if r["latency"] is not None]
    dist = [r["trigger_dist"] for r in R if r["trigger_dist"] is not None]
    sc = sum([r["side_correct"] for r in R], [])
    minutes = surv.sum() / 60
    return {
        "n": len(R),
        "escape_rate": float(np.mean([not r["captured"] for r in R])),
        "capture_rate": float(np.mean([r["captured"] for r in R])),
        "survival_mean": float(surv.mean()),
        "survival_sem": float(surv.std(ddof=1) / np.sqrt(len(R))) if len(R) > 1 else 0.0,
        "triggers_per_min": float(sum(r["n_triggers"] for r in R) / minutes),
        "false_alarms_per_min": float(sum(r["false_alarms"] for r in R) / minutes),
        "latency_median_s": float(np.median(lat)) if lat else None,
        "detected_frac": len(lat) / len(R),
        "trigger_dist_median_m": float(np.median(dist)) if dist else None,
        "side_accuracy": float(np.mean(sc)) if sc else None,
        "prey_ms_per_step": float(np.mean([r["prey_ms"] for r in R])),
        "hunter_ms_per_step": float(np.mean([r["hunter_ms"] for r in R])),
    }


def info_prey(kind, kw):
    b = make_prey(kind, **kw).det
    return {"neurons": b.n_neurons, "fitted_params": b.n_params}


def info_hunter(kind):
    h = make_hunter(kind)
    return {"neurons": h.n_neurons, "fitted_params": h.n_params}


def fmt(x, f="{:.2f}"):
    return "-" if x is None else f.format(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=40)
    ap.add_argument("--calib", type=int, default=16)
    a = ap.parse_args()
    seeds = list(range(a.trials))
    cal = list(range(5000, 5000 + a.calib))
    t0 = time.time()
    res = {"tuned": {}, "prey": {}, "hunter": {}, "stealth": {}, "info": {}}
    with Pool(os.cpu_count()) as pool:
        # 1. tune one scalar per prey detector on calibration seeds
        for kind, (key, grid) in GRIDS.items():
            scores = {v: summarize(run_cond(pool, kind, {key: v}, "fly", cal))["survival_mean"] for v in grid}
            best = max(scores, key=scores.get)
            res["tuned"][kind] = {key: best, "grid": {str(k): v for k, v in scores.items()}}
            print(f"tuned {kind}: {key}={best}  {scores}  ({time.time() - t0:.0f}s)", flush=True)
        kw = {k: {GRIDS[k][0]: res["tuned"][k][GRIDS[k][0]]} for k in GRIDS}
        kw["fly_rewired"] = dict(kw["fly"])
        kw["null"] = {}
        # 2. prey benchmark against the fly hunter
        for kind in ("fly", "fly_rewired", "size_rate", "framediff", "cnn", "null"):
            res["prey"][kind] = summarize(run_cond(pool, kind, kw[kind], "fly", seeds))
            res["info"]["prey_" + kind] = info_prey(kind, kw[kind])
            print("prey", kind, res["prey"][kind], flush=True)
        # 3. hunter benchmark against the fly prey (and against a prey that never escapes)
        for hk in ("fly", "fly_rewired", "proportional", "stealth"):
            res["hunter"][hk] = {pk: summarize(run_cond(pool, pk, kw[pk], hk, seeds))
                                 for pk in ("fly", "null")}
            res["info"]["hunter_" + hk] = info_hunter(hk)
            print("hunter", hk, res["hunter"][hk]["fly"]["capture_rate"], flush=True)
        # 4. stealth approach vs every prey
        for kind in ("fly", "size_rate", "framediff", "cnn", "null"):
            res["stealth"][kind] = summarize(run_cond(pool, kind, kw[kind], "stealth", seeds))
    res["seconds"] = time.time() - t0
    res["trials"] = a.trials
    OUT.mkdir(exist_ok=True)
    (OUT / "bench.json").write_text(json.dumps(res, indent=1))
    (OUT / "RESULTS.md").write_text(report(res))
    print(report(res))


NAMES = {"fly": "Fly escape circuit (connectome)", "fly_rewired": "Fly circuit, rewired connectome",
         "size_rate": "Looming-rate threshold", "framediff": "Frame-difference threshold",
         "cnn": "Small CNN (651 weights)", "null": "No escape",
         "proportional": "Proportional steering", "stealth": "Stealth (constant bearing, creep + lunge)"}
HNAMES = {"fly": "Fly pursuit circuit (connectome)", "fly_rewired": "Fly pursuit, rewired connectome",
          "proportional": "Proportional steering", "stealth": "Stealth (constant bearing, creep + lunge)"}


def report(res):
    n = res["trials"]
    L = [f"# Fly vs. Hunter: benchmark ({n} test trials per row, {T_MAX:.0f} s each)", "",
         "## A. Prey brains vs the fly-pursuit hunter", "",
         "| Prey brain | Survival (s, mean ± sem) | Escaped all 30 s | False alarms / min | "
         "Threat detected | Latency (s, median) | Distance at first trigger (m) | Side correct | "
         "Neurons | Fitted params | ms / step |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, s in res["prey"].items():
        i = res["info"]["prey_" + k]
        L.append(f"| {NAMES[k]} | {s['survival_mean']:.1f} ± {s['survival_sem']:.1f} | "
                 f"{100 * s['escape_rate']:.0f}% | {s['false_alarms_per_min']:.2f} | "
                 f"{100 * s['detected_frac']:.0f}% | {fmt(s['latency_median_s'])} | "
                 f"{fmt(s['trigger_dist_median_m'])} | {fmt(s['side_accuracy'], '{:.0%}')} | "
                 f"{i['neurons']} | {i['fitted_params']} | {s['prey_ms_per_step']:.3f} |")
    L += ["", "## B. Hunter brains (capture rate within 30 s, mean time to catch)", "",
          "| Hunter brain | vs fly prey: caught | vs fly prey: survival (s) | vs no-escape prey: caught | "
          "vs no-escape prey: survival (s) | Neurons | Fitted params | ms / step |",
          "|---|---|---|---|---|---|---|---|"]
    for k, d in res["hunter"].items():
        i = res["info"]["hunter_" + k]
        L.append(f"| {HNAMES[k]} | {100 * d['fly']['capture_rate']:.0f}% | {d['fly']['survival_mean']:.1f} | "
                 f"{100 * d['null']['capture_rate']:.0f}% | {d['null']['survival_mean']:.1f} | "
                 f"{i['neurons']} | {i['fitted_params']} | {d['fly']['hunter_ms_per_step']:.3f} |")
    L += ["", "## C. Stealth hunter vs every prey (the fly escape's failure mode)", "",
          "| Prey brain | Survival (s) | Escaped all 30 s | Threat detected | Latency (s) |",
          "|---|---|---|---|---|"]
    for k, s in res["stealth"].items():
        L.append(f"| {NAMES[k]} | {s['survival_mean']:.1f} ± {s['survival_sem']:.1f} | "
                 f"{100 * s['escape_rate']:.0f}% | {100 * s['detected_frac']:.0f}% | {fmt(s['latency_median_s'])} |")
    L += ["", "Tuned scalars (calibration seeds, not test seeds): " +
          ", ".join(f"{k} {list(v.items())[0][0]}={list(v.items())[0][1]}" for k, v in res["tuned"].items()), ""]
    return "\n".join(L)


if __name__ == "__main__":
    main()
