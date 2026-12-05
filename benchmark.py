"""
Benchmark: run every detector on the SAME clips and write numbers to CSV + a markdown table.

  python benchmark.py --synthetic                       # built-in scenes, no camera needed
  python benchmark.py --clips clips                     # your recorded clips (record.py)
  python benchmark.py --synthetic --clips clips --detectors fly,framediff,mobilenet

Per trial (one clip x one detector) we log:
  detected        threat clip: alarm fired (before collision if collision frame is known)
  false_alarm     non-threat clip: any alarm at all
  warning_ms      how long BEFORE collision the first alarm came (bigger = better)
  direction_ok    left/center/right at first alarm matches ground truth
  latency_ms      processing time per frame (mean, p95), fps = 1000/mean latency
"""
import argparse
import csv
import os
import time

import numpy as np
import cv2

from flydog.baselines import make_detector
from flydog.sources import resize_keep
from flydog.synthetic import make_scene, SCENES


def load_clips(folder, width):
    labels = {}
    lp = os.path.join(folder, "labels.csv")
    if os.path.exists(lp):
        for r in csv.DictReader(open(lp)):
            labels[r["clip"]] = r
    out = []
    for fn in sorted(os.listdir(folder)):
        if not fn.lower().endswith((".mp4", ".avi", ".mov", ".mkv")):
            continue
        cap = cv2.VideoCapture(os.path.join(folder, fn))
        fps = cap.get(cv2.CAP_PROP_FPS) or 20
        frames = []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            frames.append(resize_keep(f, width))
        r = labels.get(fn, {})
        threat = bool(int(r["threat"])) if r.get("threat") not in (None, "") else fn.startswith("loom")
        coll = int(r["collision_frame"]) if r.get("collision_frame") else None
        direction = r.get("direction") or (fn.split("_")[1] if fn.startswith("loom_") and
                                           fn.split("_")[1] in ("left", "center", "right") else None)
        out.append((frames, {"name": fn, "threat": threat, "direction": direction,
                             "collision_frame": coll, "onset_frame": None, "fps": fps}))
    return out


def run_trial(det, frames, info):
    det.reset()
    lat, alarms, dirs = [], [], []
    for f in frames:
        t0 = time.perf_counter()
        d = det.process(f)
        lat.append((time.perf_counter() - t0) * 1000)
        alarms.append(d.danger)
        dirs.append(d.direction)
    alarms = np.array(alarms)
    lat = np.array(lat[2:] if len(lat) > 5 else lat)   # skip warm-up frames
    fps = info["fps"]
    onset, coll = info.get("onset_frame"), info.get("collision_frame")
    row = {"clip": info["name"], "threat": int(info["threat"]), "gt_direction": info["direction"] or "",
           "n_frames": len(frames), "alarm_frames": int(alarms.sum()),
           "latency_ms_mean": round(float(lat.mean()), 3),
           "latency_ms_p95": round(float(np.percentile(lat, 95)), 3),
           "fps": round(1000.0 / float(lat.mean()), 1)}
    if info["threat"]:
        start = onset or 0
        end = (coll + 2) if coll is not None else len(frames)
        idx = np.where(alarms[start:end])[0]
        first = int(idx[0] + start) if len(idx) else None
        row["detected"] = int(first is not None)
        row["first_alarm_frame"] = first if first is not None else ""
        row["warning_ms"] = round((coll - first) / fps * 1000, 1) if (first is not None and coll is not None) else ""
        row["pred_direction"] = dirs[first] if first is not None else ""
        row["direction_ok"] = int(first is not None and info["direction"] is not None
                                  and dirs[first] == info["direction"]) if info["direction"] else ""
        row["false_alarm"] = int(onset is not None and alarms[:onset].any())  # alarm before object appeared
    else:
        idx = np.where(alarms)[0]
        row.update({"detected": "", "first_alarm_frame": int(idx[0]) if len(idx) else "",
                    "warning_ms": "", "pred_direction": "", "direction_ok": "",
                    "false_alarm": int(alarms.any())})
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--detectors", default="fly,fly_noego,framediff")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--seeds", type=int, default=3, help="synthetic repeats per scene")
    ap.add_argument("--clips", default=None)
    ap.add_argument("--width", type=int, default=320)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    if not args.synthetic and not args.clips:
        args.synthetic = True

    trials = []
    if args.synthetic:
        for name in SCENES:
            for s in range(args.seeds):
                fr, info = make_scene(name, seed=s)
                info["name"] = f"syn_{name}_s{s}"
                trials.append((fr, info))
    if args.clips:
        trials += load_clips(args.clips, args.width)
    print(f"{len(trials)} clips")

    os.makedirs(args.out, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    rows = []
    params = {}
    for dn in args.detectors.split(","):
        det = make_detector(dn.strip())
        params[dn] = det.n_params()
        for fr, info in trials:
            r = run_trial(det, fr, info)
            r = {"detector": dn, **r}
            rows.append(r)
            print(f"{dn:10s} {r['clip']:28s} threat={r['threat']} det={r['detected']!s:2s} "
                  f"FA={r['false_alarm']} warn={r['warning_ms']!s:6s} dir={r['pred_direction']!s:6s} "
                  f"{r['latency_ms_mean']:.2f}ms")

    keys = list(rows[0].keys())
    tp = os.path.join(args.out, f"trials_{ts}.csv")
    with open(tp, "w", newline="") as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)

    # summary
    summ = []
    for dn in args.detectors.split(","):
        rs = [r for r in rows if r["detector"] == dn]
        th = [r for r in rs if r["threat"]]
        nt = [r for r in rs if not r["threat"]]
        warn = [r["warning_ms"] for r in th if r["warning_ms"] != ""]
        dirs = [r["direction_ok"] for r in th if r["direction_ok"] != ""]
        summ.append({
            "detector": dn,
            "hit_rate": f"{sum(r['detected'] for r in th)}/{len(th)}" if th else "-",
            "false_alarm_rate": f"{sum(r['false_alarm'] for r in nt)}/{len(nt)}" if nt else "-",
            "mean_warning_ms": round(float(np.mean(warn)), 1) if warn else "",
            "direction_acc": f"{sum(dirs)}/{len(dirs)}" if dirs else "",
            "latency_ms": round(float(np.mean([r["latency_ms_mean"] for r in rs])), 2),
            "fps": round(1000 / float(np.mean([r["latency_ms_mean"] for r in rs])), 1),
            "params": params.get(dn, ""),
        })
    sp = os.path.join(args.out, f"summary_{ts}.csv")
    with open(sp, "w", newline="") as f:
        w = csv.DictWriter(f, list(summ[0].keys())); w.writeheader(); w.writerows(summ)
    md = ["| " + " | ".join(summ[0].keys()) + " |", "|" + "---|" * len(summ[0])]
    md += ["| " + " | ".join(str(v) for v in s.values()) + " |" for s in summ]
    open(os.path.join(args.out, f"summary_{ts}.md"), "w").write("\n".join(md) + "\n")
    print("\n" + "\n".join(md))
    print(f"\nsaved {tp}\n      {sp}")


if __name__ == "__main__":
    main()
