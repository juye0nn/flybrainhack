"""Charts + resource / energy table from homing/results/bench.json.

  python -m homing.report

Energy is an ESTIMATE, two ways (both stated in the output):
  (a) measured CPU time per look on this machine x 10 W (one busy laptop/server core);
  (b) an ESP32-S3-class MCU on the dog: multiply-accumulates (MACs) per look x 0.5 nJ
      (~120 mW at 240 MHz, ~1 MAC per cycle); for ORB (no fixed MAC count) the measured CPU
      time is converted to cycles at 3 GHz and run at 240 MHz instead.
Locomotion energy (the dog walking home) is estimated as return time x 6 W (Bittle servos).
"""
import json
import math

import numpy as np

from .bench import NAVS, RESULTS, SCENARIOS, run_trial

CPU_W = 10.0
MCU_J_PER_MAC = 0.5e-9
MCU_HZ, HOST_HZ = 240e6, 3e9
WALK_W = 6.0
MAIN = ["fly", "orb_snapshot", "cnn_place", "dead_reckoning"]
COL = {"fly": "#d6604d", "orb_snapshot": "#4393c3", "cnn_place": "#8073ac", "dead_reckoning": "#878787",
       "fly_novision": "#bababa", "fly_rewired": "#f4a582", "fly_epg_shuffled": "#fddbc7",
       "fly_epg_random_ring": "#e0e0e0", "fly_epg_raw": "#b2182b"}
SHORT = {"fly": "Fly (FlyWire)", "orb_snapshot": "ORB snapshot", "cnn_place": "MobileNetV2",
         "dead_reckoning": "Dead reckoning", "fly_novision": "Fly, no vision",
         "fly_rewired": "ring->EPG shuffled", "fly_epg_shuffled": "EPG recurrence shuffled",
         "fly_epg_random_ring": "EPG ring order shuffled", "fly_epg_raw": "raw EPG matrix"}


def resources():
    """Params, memory, MACs per look, measured on one nominal trial per navigator."""
    from .baselines import CNNPlace, ORBSnapshot  # noqa: F401
    from .bench import make_nav
    out = {}
    for nv in MAIN:
        r = run_trial(nv, "nominal", 0)
        nav = make_nav(nv, "nominal")
        # rebuild state of a learned navigator to measure memory: run the home scan only
        from .agent import SimIO, remember_home
        from .world import Dog, DogParams, Room
        rng = np.random.default_rng(0)
        io = SimIO(Room(0), Dog(0, 0, 0, DogParams(), rng), rng)
        remember_home(io, nav)
        if nv == "fly":
            n = nav.ring.n
            steps = int(round(0.15 / 0.01))
            macs = n * nav.ring.rf.shape[1] + 2 * 47 * n + steps * 47 * 47 + 3 * n
            mem = 4 * (nav.syn.P.size + nav.syn.W.size + nav.ring.rf.size + 47 * 47
                       + sum(s.size for s in nav.mem.snaps.values()))
            params, fitted = int(np.count_nonzero(nav.syn.W > nav.syn.W.min() * 1.01)) + 47 * 47, 6
            training = "none (one 360 deg look-around at home)"
        elif nv == "orb_snapshot":
            macs = None
            mem = sum(s[2].nbytes + s[1].nbytes for s in nav.snaps)
            params, fitted = 0, 0
            training = "none (stores home frames)"
        elif nv == "cnn_place":
            macs = nav.MACS
            mem = 14_000_000 + sum(e.nbytes for _, e in nav.snaps)
            params, fitted = int(nav.PARAMS), int(nav.PARAMS)
            training = "ImageNet (1.28 M labelled images) + home frames"
        else:
            macs, mem, params, fitted = 0, 64, 0, 0
            training = "none"
        out[nv] = {"ms_per_look": r["ms_per_look"], "macs": macs, "memory_bytes": mem,
                   "params": params, "trained_params": fitted, "training": training}
    return out


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    B = json.loads((RESULTS / "bench.json").read_text())
    T = {tuple(k.split("/")): v for k, v in B["table"].items()}
    rows = B["rows"]
    res = resources()

    # ------------- resource / energy table
    L = ["# Fly navigator vs other visual homing models: cost and benchmark", "",
         "Energy figures are estimates (method in `homing/report.py`): host = measured CPU time x 10 W; "
         "MCU = ESP32-S3-class chip on the dog, MACs x 0.5 nJ (ORB: host cycles re-timed at 240 MHz). "
         "Locomotion = return time x 6 W.", "",
         "| Navigator | Params (trained) | Training data | Memory | MACs / look | ms / look (host) | "
         "Host energy / look | MCU time / look | MCU energy / look | Compute energy / homing run (MCU) | "
         "Walking energy / homing run |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    energy = {}
    for nv in MAIN:
        r = res[nv]
        t = T[("nominal", nv)]
        looks_ret = np.median([q["looks"] for q in rows if q["nav"] == nv and q["scenario"] == "nominal"])
        if r["macs"] is None:
            mcu_s = r["ms_per_look"] / 1000 * HOST_HZ / MCU_HZ
            mcu_j = mcu_s * 0.12
        else:
            mcu_s = r["macs"] / MCU_HZ
            mcu_j = r["macs"] * MCU_J_PER_MAC
        host_j = r["ms_per_look"] / 1000 * CPU_W
        run_j = mcu_j * looks_ret
        walk_j = t["return_time_s"] * WALK_W
        energy[nv] = dict(host_j=host_j, mcu_j=mcu_j, mcu_s=mcu_s, run_j=run_j, walk_j=walk_j)
        macs_s = "-" if r["macs"] is None else f"{r['macs']:.2g}"
        mem = r["memory_bytes"]
        mems = f"{mem / 1e6:.1f} MB" if mem > 1e6 else f"{mem / 1e3:.0f} kB" if mem > 1e3 else f"{mem} B"
        L.append(f"| {SHORT[nv]} | {r['params']:,} ({r['trained_params']:,}) | {r['training']} | {mems} | "
                 f"{macs_s} | "
                 f"{r['ms_per_look']:.2f} | {host_j * 1e3:.2f} mJ | {mcu_s * 1e3:.1f} ms | {mcu_j * 1e3:.3g} mJ | "
                 f"{run_j:.3g} J | {walk_j:.0f} J |")
    L += ["", "Fly params: ring->EPG synapse counts and the EPG recurrence come from FlyWire (not trained); "
          "6 hand-set scalars (attractor gain, inhibition, time constant, visual gain, ring sparsity, learning rate).", ""]

    # ------------- benchmark summary
    L += ["## Homing benchmark (30 trials per cell)", "",
          "Success = stops within 0.20 m of home. Path efficiency = straight-line distance / walked "
          "distance on the way back (successful runs).", ""]
    hdr = "| Scenario | " + " | ".join(SHORT[n] for n in MAIN) + " |"
    L += ["### Success rate (median final distance)", "", hdr, "|---" * (len(MAIN) + 1) + "|"]
    for sc, desc in SCENARIOS.items():
        cells = []
        for nv in MAIN:
            v = T.get((sc, nv))
            cells.append("n/a" if v is None else f"{100 * v['success']:.0f}% ({v['final_med_m']:.2f} m)")
        L.append(f"| {desc} | " + " | ".join(cells) + " |")
    L += ["", "### Nominal camera: other measures", "",
          "| Navigator | Heading error after trip (deg) | PI error (m) | Path efficiency | Return time (s) | Looks / run |",
          "|---|---|---|---|---|---|"]
    for nv in MAIN:
        t = T[("nominal", nv)]
        L.append(f"| {SHORT[nv]} | {t['heading_err_deg']:.1f} | {t['pi_err_m']:.2f} | {t['efficiency']:.2f} | "
                 f"{t['return_time_s']:.0f} | {t['looks']:.0f} |")
    ctrl = ["fly", "fly_epg_raw", "fly_rewired", "fly_epg_shuffled", "fly_epg_random_ring", "fly_novision"]
    L += ["", "### Connectome controls (same everything, one change)", "",
          "| Variant | Success nominal | Success gyro drift | Heading error nominal (deg) |", "|---|---|---|---|"]
    for nv in ctrl:
        a, b = T.get(("nominal", nv)), T.get(("gyro_drift", nv))
        if a and b:
            L.append(f"| {NAVS[nv]} | {100 * a['success']:.0f}% | {100 * b['success']:.0f}% | {a['heading_err_deg']:.0f} |")
    (RESULTS / "COMPARISON.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))

    # ------------- charts
    scs = list(SCENARIOS)
    fig, ax = plt.subplots(figsize=(12, 4.2))
    w = 0.2
    for i, nv in enumerate(MAIN):
        v = [100 * T[(s, nv)]["success"] if (s, nv) in T else np.nan for s in scs]
        ax.bar(np.arange(len(scs)) + (i - 1.5) * w, v, w, label=SHORT[nv], color=COL[nv])
    lab = {"nominal": "160x120\ncamera", "res80": "80x60", "res40": "40x30", "res20": "20x15",
           "covered": "camera covered\nafter 'remember'", "spun": "picked up +\nspun 180 deg",
           "gyro_drift": "gyro bias\n3 deg/s", "cards": "Petoi vision\nmodule (cards)"}
    ax.set_xticks(np.arange(len(scs)), [lab.get(s, s) for s in scs], fontsize=8)
    for j, s in enumerate(scs):
        for i, nv in enumerate(MAIN):
            if (s, nv) not in T:
                ax.text(j + (i - 1.5) * w, 2, "n/a", ha="center", fontsize=7, rotation=90)
    ax.set_ylabel("homing success (%)")
    ax.set_ylim(0, 100)
    ax.legend(ncol=4, fontsize=9)
    ax.set_title("Homing success by condition (30 trials each; n/a bars = model cannot run on that input)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS / "chart_success.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    res_sc = [("res20", 20), ("res40", 40), ("res80", 80), ("nominal", 160)]
    for nv in MAIN:
        ax.plot([r for _, r in res_sc], [100 * T[(s, nv)]["success"] for s, _ in res_sc], "o-",
                color=COL[nv], label=SHORT[nv], lw=2)
    ax.set_xscale("log", base=2)
    ax.set_xticks([20, 40, 80, 160], ["20x15", "40x30", "80x60", "160x120"])
    ax.set_xlabel("camera resolution")
    ax.set_ylabel("homing success (%)")
    ax.set_title("Robustness to low resolution")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS / "chart_resolution.png", dpi=130)
    plt.close(fig)

    fig, axs = plt.subplots(1, 3, figsize=(13, 4))
    names = [SHORT[n] for n in MAIN]
    cols = [COL[n] for n in MAIN]
    axs[0].bar(names, [max(res[n]["ms_per_look"], 1e-3) for n in MAIN], color=cols)
    axs[0].set_yscale("log")
    axs[0].set_title("compute per look, measured (ms, log)")
    axs[1].bar(names, [max(energy[n]["mcu_j"] * 1e3, 1e-4) for n in MAIN], color=cols)
    axs[1].set_yscale("log")
    axs[1].set_title("est. energy per look on ESP32-S3 (mJ, log)")
    axs[2].bar(names, [max(res[n]["memory_bytes"] / 1e3, 0.05) for n in MAIN], color=cols)
    axs[2].set_yscale("log")
    axs[2].set_title("memory incl. model (kB, log)")
    for a in axs:
        a.tick_params(axis="x", rotation=25, labelsize=8)
        a.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS / "chart_cost.png", dpi=130)
    plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(12, 4))
    ctrl_ok = [c for c in ctrl if ("nominal", c) in T]
    for k, sc in enumerate(["nominal", "gyro_drift"]):
        axs[k].barh([NAVS[c] for c in ctrl_ok][::-1],
                    [100 * T[(sc, c)]["success"] for c in ctrl_ok][::-1],
                    color=[COL[c] for c in ctrl_ok][::-1])
        axs[k].set_xlim(0, 100)
        axs[k].set_title(f"success (%), {SCENARIOS[sc]}")
        axs[k].tick_params(axis="y", labelsize=8)
    fig.suptitle("Connectome controls: change one part of the fly circuit, keep everything else")
    fig.tight_layout()
    fig.savefig(RESULTS / "chart_controls.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    data = [[q["final_m"] for q in rows if q["nav"] == nv and q["scenario"] == "nominal"] for nv in MAIN]
    bp = ax.boxplot(data, patch_artist=True)
    ax.set_xticks(range(1, len(MAIN) + 1), names, rotation=15, fontsize=8)
    for p, c in zip(bp["boxes"], cols):
        p.set_facecolor(c)
    ax.axhline(0.2, ls="--", color="k", lw=1)
    ax.set_ylabel("final distance from home (m)")
    ax.set_title("Where each dog stopped (nominal, dashed = success)")
    fig.tight_layout()
    fig.savefig(RESULTS / "chart_final_distance.png", dpi=130)
    plt.close(fig)
    print("charts written to", RESULTS)


if __name__ == "__main__":
    main()
