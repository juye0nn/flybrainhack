"""
Record test clips for the benchmark (so every detector sees the SAME video).

  python record.py --label loom      # ball rolling / person walking toward camera
  python record.py --label none      # nothing approaching (people passing by, camera shaking...)
  python record.py --label loom --source http://192.168.4.1:81/stream

Keys: r = start/stop a clip, c = (while recording) mark the "collision" moment
      (when the object would hit / reaches the dog), q = quit.
Clips go to clips/<label>_<n>.mp4 and are listed in clips/labels.csv.
"""
import argparse
import csv
import os
import time

import cv2

from flydog.sources import open_source, resize_keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0")
    ap.add_argument("--label", required=True, help="loom | none (or loom_left, loom_right...)")
    ap.add_argument("--out", default="clips")
    ap.add_argument("--fps", type=float, default=20)
    ap.add_argument("--width", type=int, default=320)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    labels = os.path.join(args.out, "labels.csv")
    new = not os.path.exists(labels)
    lf = open(labels, "a", newline="")
    lw = csv.writer(lf)
    if new:
        lw.writerow(["clip", "threat", "direction", "collision_frame", "fps"])

    src = open_source(args.source)
    rec, writer, nframes, collision, path = False, None, 0, "", None
    last_rx = -1
    while True:
        ok, frame = src.read()
        if not ok:
            time.sleep(0.01); continue
        if hasattr(src, "frames_received"):
            if src.frames_received == last_rx:
                time.sleep(0.003); continue
            last_rx = src.frames_received
        frame = resize_keep(frame, args.width)
        if rec:
            writer.write(frame)
            nframes += 1
        vis = frame.copy()
        cv2.putText(vis, f"{'REC ' + str(nframes) if rec else 'r=record'} [{args.label}]",
                    (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255) if rec else (255, 255, 255), 2)
        cv2.imshow("record", vis)
        k = cv2.waitKey(max(1, int(1000 / args.fps))) & 0xFF
        if k == ord("q"):
            break
        if k == ord("c") and rec:
            collision = nframes
            print(f"collision marked at frame {collision}")
        if k == ord("r"):
            if not rec:
                i = len([p for p in os.listdir(args.out) if p.startswith(args.label + "_")])
                path = os.path.join(args.out, f"{args.label}_{i:02d}.mp4")
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (w, h))
                rec, nframes, collision = True, 0, ""
                print("recording", path)
            else:
                writer.release()
                rec = False
                threat = int(args.label.startswith("loom"))
                direction = args.label.split("_")[1] if "_" in args.label else ""
                lw.writerow([os.path.basename(path), threat, direction, collision, args.fps])
                lf.flush()
                print(f"saved {path} ({nframes} frames)")
    if writer and rec:
        writer.release()
    lf.close()
    src.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
