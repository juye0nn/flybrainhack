"""Homing benchmark in the simulator. Writes homing/results/RESULTS.md + bench.json.

  python -m homing.bench                 # full table (~10 min on 4 cores)
  python -m homing.bench --trials 10     # quick

One trial: the dog is placed at a random home in the room, does the "remember home" scan,
then a random outbound foraging walk of 40 skills (~1-1.5 m from home), then "go home".
Every navigator gets the same rooms, dogs, outbound skill sequences and noise (same seeds).
The outbound walk is scripted (the navigator only observes it), so differences come only from
how each navigator estimates heading/position and recognises home.
"""
import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .agent import SimIO, do, go_home, remember_home
from .fly import wrap
from .world import ROOM, Dog, DogParams, Room

RESULTS = Path(__file__).resolve().parent / "results"
SUCCESS_M = 0.20                # within one body length of home

NAVS = {
    "fly": "Fly navigator (FlyWire)",
    "orb_snapshot": "ORB snapshot matching + DR",
    "cnn_place": "MobileNetV2 place embedding + DR",
    "dead_reckoning": "Dead reckoning (IMU + steps)",
    "fly_novision": "Fly, camera ignored (PI only)",
    "fly_rewired": "Control: ring->EPG synapses shuffled",
    "fly_epg_shuffled": "Control: EPG recurrence shuffled",
    "fly_epg_random_ring": "Control: EPG ring order shuffled",
    "fly_epg_raw": "Variant: raw (unsymmetrised) EPG matrix",
}

SCENARIOS = {
    "nominal": "160x120 camera, normal",
    "res80": "80x60 camera",
    "res40": "40x30 camera",
    "res20": "20x15 camera",
    "covered": "camera covered after 'remember home'",
    "spun": "picked up and spun 180 deg mid-trip",
    "gyro_drift": "gyro bias 3 deg/s (uncalibrated IMU)",
    "cards": "Petoi vision module (card detections only)",
}


RES = {"res80": (60, 80), "res40": (30, 40), "res20": (15, 20)}


def make_nav(name, scenario):
    from .baselines import DeadReckoning, ORBSnapshot
    from .fly import FlyNavigator
    if name == "fly":
        import os
        kw = json.loads(os.environ.get("FLY_KW", "{}"))
        search = kw.pop("view_search", None)
        n = FlyNavigator(**kw)
        if search is not None:
            n.view_search = search
        return n
    if name in ("fly_rewired", "fly_uniform"):
        return FlyNavigator(wiring=name[4:])
    if name.startswith("fly_epg_"):
        return FlyNavigator(kernel=name[8:])
    if name == "cnn_place":
        from .baselines import CNNPlace
        return CNNPlace()
    if name == "fly_novision":
        n = FlyNavigator()
        n.uses_vision = False
        n.see = lambda view, mode="run": n.see_ms.append(0.0)
        n.familiarity = lambda view=None: None
        n.name = "fly_novision"
        return n
    if name == "dead_reckoning":
        return DeadReckoning()
    if name == "orb_snapshot":
        return ORBSnapshot()
    raise ValueError(name)


def run_trial(nav_name, scenario, seed, n_out=40, trace=False):
    rng = np.random.default_rng(seed)
    room = Room(seed % 5)
    p = DogParams.random(rng)
    if "gyro_drift" in scenario:            # also cards_gyro_drift (hybrid_bench)
        p.gyro_bias = math.radians(3.0) * rng.choice([-1, 1])
    hx, hy = rng.uniform(-1.0, 1.0, 2)
    h0 = rng.uniform(-math.pi, math.pi)
    noise_rng = np.random.default_rng(seed + 10_000)
    dog = Dog(hx, hy, h0, p, noise_rng)
    io = SimIO(room, dog, noise_rng,
               eye="cards" if scenario.startswith("cards") else "frame",
               frame_res=RES.get(scenario, (120, 160)))
    nav = make_nav(nav_name, scenario)
    if scenario.startswith("cards") and nav_name in ("orb_snapshot", "cnn_place"):
        return None                                   # ORB needs an image
    t0 = time.perf_counter()
    io.phase = "home"
    remember_home(io, nav)
    io.phase = "out"
    if scenario == "covered":
        io.blind = True
    # outbound: scripted foraging walk (same skills for every navigator)
    out_rng = np.random.default_rng(seed + 20_000)
    for k in range(n_out):
        x, y, h = dog.pose
        if max(abs(x), abs(y)) > ROOM - 0.8:            # steer back from the walls
            to_c = wrap(math.atan2(-y, -x) - h)
            name, dur = ("left" if to_c > 0 else "right"), min(abs(to_c) / math.radians(60), 1.5)
        else:
            u = out_rng.random()
            name, dur = ("walk", 0.5) if u < 0.7 else (("left" if u < 0.85 else "right"),
                                                        out_rng.uniform(0.2, 1.0))
        do(io, nav, name, dur)
        nav.see(io.look())
        if scenario.endswith("spun") and k == n_out // 2:
            nav.imu(dog.pick_up_and_spin(math.pi * rng.choice([-1, 1])), dog.DT)
    # heading / position error at the end of the outbound trip
    true_rel_h = wrap(dog.h - h0)
    head_err = abs(wrap(nav.heading - true_rel_h))
    c, s = math.cos(-h0), math.sin(-h0)
    tx, ty = dog.x - hx, dog.y - hy
    true_rel = (c * tx - s * ty, s * tx + c * ty)
    ex, ey = nav.pi.position
    pos_err = math.hypot(ex - true_rel[0], ey - true_rel[1])
    out_dist = math.hypot(tx, ty)
    io.phase = "return"
    odo0, t_0, looks0 = dog.odo, dog.t, len(nav.see_ms)
    reason, n_dec = go_home(io, nav)
    final = math.hypot(dog.x - hx, dog.y - hy)
    ret_path = dog.odo - odo0
    ret_ms = float(np.sum(nav.see_ms[looks0:]))
    return {"nav": nav_name, "scenario": scenario, "seed": seed, "success": final < SUCCESS_M,
            "final_m": final, "out_m": out_dist, "heading_err_deg": math.degrees(head_err),
            "pi_err_m": pos_err, "reason": reason, "decisions": n_dec,
            "ms_per_look": float(np.mean(nav.see_ms)) if nav.see_ms else 0.0,
            "trial_s": time.perf_counter() - t0,
            "return_path_m": ret_path, "efficiency": min(1.0, out_dist / ret_path) if ret_path > 0 else 0.0,
            "return_time_s": dog.t - t_0, "looks": len(nav.see_ms), "compute_ms_run": float(np.sum(nav.see_ms)),
            "compute_ms_return": ret_ms,
            "trace": io.trace if trace else None, "home": (hx, hy, h0)}


def _job(args):
    return run_trial(*args)


def summarize(rows):
    out = {}
    for r in rows:
        if r is None:
            continue
        out.setdefault((r["scenario"], r["nav"]), []).append(r)
    table = {}
    for (sc, nv), rs in out.items():
        f = np.array([r["final_m"] for r in rs])
        table[(sc, nv)] = {
            "n": len(rs),
            "success": float(np.mean([r["success"] for r in rs])),
            "final_med_m": float(np.median(f)),
            "final_mean_m": float(np.mean(f)),
            "heading_err_deg": float(np.median([r["heading_err_deg"] for r in rs])),
            "pi_err_m": float(np.median([r["pi_err_m"] for r in rs])),
            "out_m": float(np.mean([r["out_m"] for r in rs])),
            "decisions": float(np.mean([r["decisions"] for r in rs])),
            "ms_per_look": float(np.mean([r["ms_per_look"] for r in rs])),
            "efficiency": float(np.median([r["efficiency"] for r in rs if r["success"]] or [np.nan])),
            "return_time_s": float(np.median([r["return_time_s"] for r in rs])),
            "return_path_m": float(np.median([r["return_path_m"] for r in rs])),
            "compute_ms_run": float(np.median([r["compute_ms_run"] for r in rs])),
            "looks": float(np.mean([r["looks"] for r in rs])),
        }
    return table


def write_md(table, trials, path):
    L = ["# Homing benchmark (simulator)", "",
         f"{trials} trials per cell, same seeds for every navigator. Success = stops within "
         f"{SUCCESS_M:.2f} m of home. Outbound trip: 40 random skills. Heading error and path-"
         "integration (PI) error are measured at the end of the outbound trip (before homing).", ""]
    for sc, desc in SCENARIOS.items():
        rows = [(nv, table[(sc, nv)]) for nv in NAVS if (sc, nv) in table]
        if not rows:
            continue
        L += [f"## {sc}: {desc}", "",
              "| Navigator | Success | Final dist median (m) | Heading err (deg) | PI err (m) | Path efficiency | Return time (s) | ms / look |",
              "|---|---|---|---|---|---|---|---|"]
        for nv, t in rows:
            L.append(f"| {NAVS[nv]} | {100 * t['success']:.0f}% | {t['final_med_m']:.2f} | "
                     f"{t['heading_err_deg']:.1f} | {t['pi_err_m']:.2f} | {t['efficiency']:.2f} | "
                     f"{t['return_time_s']:.0f} | {t['ms_per_look']:.2f} |")
        L.append(f"\nMean outbound distance: {rows[0][1]['out_m']:.2f} m\n")
    path.write_text("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=40)
    ap.add_argument("--navs", default=",".join(NAVS))
    ap.add_argument("--scenarios", default=",".join(SCENARIOS))
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    jobs = [(nv, sc, s) for sc in a.scenarios.split(",") for nv in a.navs.split(",")
            for s in range(a.trials)]
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(_job, jobs, chunksize=2))
    table = summarize(rows)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "bench.json").write_text(json.dumps(
        {"trials": a.trials, "rows": [{k: v for k, v in r.items() if k != "trace"} for r in rows if r],
         "table": {f"{k[0]}/{k[1]}": v for k, v in table.items()}}, indent=1))
    write_md(table, a.trials, RESULTS / "RESULTS.md")
    print((RESULTS / "RESULTS.md").read_text())
    print(f"({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
