"""
Live demo: camera -> fly looming detector -> visualization.

Examples
  python live.py                                   # webcam 0
  python live.py --source synthetic:all            # no camera needed
  python live.py --source http://192.168.4.1:81/stream   # MJPEG camera stream (e.g. ESP32)
  python live.py --source clip.mp4                 # video file

Keys: q = quit, space = toggle "a real threat is happening now" (ground truth for the log),
      p = pause
"""
import argparse
import csv
import os
import time

import cv2

from flydog.sources import open_source, resize_keep
from flydog.fly_circuit import FlyLoomingDetector, FlyParams
from flydog.viz import draw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0")
    ap.add_argument("--threshold", type=float, default=None, help="giant-fiber threshold")
    ap.add_argument("--weights", default=None, help="connectome_weights.json (default: auto)")
    ap.add_argument("--width", type=int, default=320, help="processing width (px)")
    ap.add_argument("--log", default=None, help="CSV log path (default logs/live_<time>.csv)")
    ap.add_argument("--no-window", action="store_true", help="headless (no imshow)")
    ap.add_argument("--save-video", default=None, help="save the visualization to mp4")
    ap.add_argument("--max-frames", type=int, default=0)
    args = ap.parse_args()

    src = open_source(args.source)
    params = FlyParams()
    if args.threshold is not None:
        params.gf_threshold = args.threshold
        params.gf_release = args.threshold / 2
    det = FlyLoomingDetector(params, connectome_json=args.weights)
    print(f"fly detector, weights: {det.p.weights_source}, threshold {det.p.gf_threshold}")

    os.makedirs("logs", exist_ok=True)
    log_path = args.log or f"logs/live_fly_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    f = open(log_path, "w", newline="")
    wr = csv.writer(f)
    wr.writerow(["t", "frame", "detector", "latency_ms", "danger", "direction", "score",
                 "gt_threat"])
    writer = None
    gt, paused, n, last_rx = False, False, 0, -1
    fps_t, fps = time.time(), 0.0
    synthetic = args.source.startswith("synthetic")
    print(f"logging to {log_path}")
    try:
        while True:
            if paused:
                k = cv2.waitKey(30) & 0xFF
                if k == ord("p"):
                    paused = False
                elif k == ord("q"):
                    break
                continue
            ok, frame = src.read()
            if not ok:
                if hasattr(src, "frames_received"):
                    time.sleep(0.01); continue
                break
            if hasattr(src, "frames_received"):       # MJPEG: skip duplicate frames
                if src.frames_received == last_rx:
                    time.sleep(0.003); continue
                last_rx = src.frames_received
            frame = resize_keep(frame, args.width)

            t0 = time.perf_counter()
            d = det.process(frame)
            lat = (time.perf_counter() - t0) * 1000

            n += 1
            now = time.time()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - fps_t, 1e-6)) if n > 1 else 0
            fps_t = now
            wr.writerow([f"{now:.3f}", n, det.name, f"{lat:.2f}", int(d.danger), d.direction or "",
                         f"{d.score:.4f}", int(gt)])

            vis = draw(frame, d, det.name, fps, lat)
            if gt:
                cv2.putText(vis, "GT: THREAT", (8, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            if args.save_video:
                if writer is None:
                    writer = cv2.VideoWriter(args.save_video, cv2.VideoWriter_fourcc(*"mp4v"), 20,
                                             (vis.shape[1], vis.shape[0]))
                writer.write(vis)
            if not args.no_window:
                cv2.imshow("fly looming detector", vis)
                k = cv2.waitKey(1 if not synthetic else 30) & 0xFF
                if k == ord("q"):
                    break
                if k == ord(" "):
                    gt = not gt
                if k == ord("p"):
                    paused = True
            if args.max_frames and n >= args.max_frames:
                break
    finally:
        f.close()
        src.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows() if not args.no_window else None
        print(f"saved {log_path}")


if __name__ == "__main__":
    main()
