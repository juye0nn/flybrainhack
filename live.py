"""
Live demo: camera -> detector -> visualization (+ optional Bittle robot).

Examples
  python live.py                                   # webcam 0, fly circuit, dry-run robot
  python live.py --source synthetic:all            # no camera needed
  python live.py --source http://192.168.4.1:81/stream   # ESP32-S3 camera (tomorrow)
  python live.py --detector framediff              # baseline
  python live.py --robot serial --port /dev/cu.usbserial-1410

Keys: q = quit, space = toggle "a real threat is happening now" (ground truth for the log),
      r = robot on/off, p = pause
"""
import argparse
import csv
import os
import time

import cv2

from flydog.sources import open_source, resize_keep
from flydog.baselines import make_detector
from flydog.bittle import BittleController
from flydog.viz import draw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0")
    ap.add_argument("--detector", default="fly", help="fly | fly_noego | framediff | mobilenet")
    ap.add_argument("--robot", default="dry", help="none | dry | serial | ble")
    ap.add_argument("--port", default=None)
    ap.add_argument("--width", type=int, default=320, help="processing width (px)")
    ap.add_argument("--log", default=None, help="CSV log path (default logs/live_<time>.csv)")
    ap.add_argument("--no-window", action="store_true", help="headless (no imshow)")
    ap.add_argument("--save-video", default=None, help="save the visualization to mp4")
    ap.add_argument("--max-frames", type=int, default=0)
    args = ap.parse_args()

    src = open_source(args.source)
    det = make_detector(args.detector)
    robot = None if args.robot == "none" else BittleController(args.robot, port=args.port)
    robot_on = robot is not None

    os.makedirs("logs", exist_ok=True)
    log_path = args.log or f"logs/live_{args.detector}_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    f = open(log_path, "w", newline="")
    wr = csv.writer(f)
    wr.writerow(["t", "frame", "detector", "latency_ms", "danger", "direction", "score",
                 "gt_threat", "action"])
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
            action = robot.react(d) if (robot and robot_on) else None

            n += 1
            now = time.time()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - fps_t, 1e-6)) if n > 1 else 0
            fps_t = now
            wr.writerow([f"{now:.3f}", n, det.name, f"{lat:.2f}", int(d.danger), d.direction or "",
                         f"{d.score:.4f}", int(gt), action or ""])

            vis = draw(frame, d, det.name, fps, lat, action)
            if gt:
                cv2.putText(vis, "GT: THREAT", (8, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            if args.save_video:
                if writer is None:
                    writer = cv2.VideoWriter(args.save_video, cv2.VideoWriter_fourcc(*"mp4v"), 20,
                                             (vis.shape[1], vis.shape[0]))
                writer.write(vis)
            if not args.no_window:
                cv2.imshow("fly-brain guide dog", vis)
                k = cv2.waitKey(1 if not synthetic else 30) & 0xFF
                if k == ord("q"):
                    break
                if k == ord(" "):
                    gt = not gt
                if k == ord("r") and robot:
                    robot_on = not robot_on
                    print("robot", "ON" if robot_on else "OFF")
                    if not robot_on:
                        robot.stop()
                if k == ord("p"):
                    paused = True
            if args.max_frames and n >= args.max_frames:
                break
    finally:
        f.close()
        src.release()
        if writer:
            writer.release()
        if robot:
            robot.close()
        cv2.destroyAllWindows() if not args.no_window else None
        print(f"saved {log_path}")


if __name__ == "__main__":
    main()
