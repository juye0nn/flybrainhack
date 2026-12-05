"""Live chase with real dogs: overhead camera -> virtual eye -> fly (or baseline) brain -> Bittle.

  # prey dog only (the hunter is moved by hand or is another toy, only tracked)
  python -m chase.live --prey fly --hunter none --prey-port /dev/cu.usbserial-XXXX --i-have-space
  # both dogs
  python -m chase.live --prey fly --hunter fly --prey-port PORT_A --hunter-port PORT_B --i-have-space
  # same run with a baseline brain in the prey (for the comparison table)
  python -m chase.live --prey framediff --hunter fly --prey-port PORT_A --hunter-port PORT_B --i-have-space
  # no robots: simulated robots (the kit's mock), and a recorded or synthetic video
  python -m chase.tracker synthvideo          # writes logs/synth_chase.mp4 + logs/synth_calib.json
  python -m chase.live --mock-dogs --cam logs/synth_chase.mp4 --calib logs/synth_calib.json

Every run appends one row per trial to logs/trials.csv, and writes logs/<trial>_events.csv
(each command: detect -> queued -> robot echo times) and logs/<trial>_poses.csv.
Keys in the --show window: q = stop, c = mark "caught" now (if the tracker misses it).

The brains run at the simulator's 50 Hz: between two camera frames the poses are interpolated,
so thresholds tuned in the sim stay valid at the camera's ~15-30 fps.
"""
import argparse
import csv
import math
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from . import world
from .robot import DogAdapter, HunterController, PreyController
from .tracker import CALIB, Tracker, open_camera
from .world import DT, wrap

LOGS = Path(__file__).resolve().parent.parent / "logs"
TRIAL_FIELDS = ["trial", "date", "prey_brain", "hunter_brain", "captured", "survival_s", "n_triggers",
                "threat_onset_s", "reaction_latency_s", "dist_at_first_trigger_m", "false_alarms",
                "detect_to_send_ms_median", "send_to_echo_ms_median", "camera_fps", "brain_ms_per_frame",
                "notes"]


def lerp_pose(a, b, f):
    return (a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1]), wrap(a[2] + f * wrap(b[2] - a[2])))


def run_trial(a, tracker, cap, prey_dog, hunt_dog, trial):
    prey_c = PreyController(a.prey)
    hunt_c = HunterController(a.hunter) if a.hunter != "none" else None
    cv2 = tracker.cv2
    poses_log, triggers = [], []
    prev, t_prev = None, None
    onset, prev_d, captured, close_frames = None, None, False, 0
    t_start = None
    frames, brain_s = 0, 0.0
    last_cmd = ""
    is_video = not str(a.cam).isdigit()
    vid_fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
    t_vid0, k_vid = time.monotonic(), 0
    while True:
        ok, frame = cap.read()
        if not ok:
            print("camera/video ended")
            break
        if is_video:        # play a recorded video in real time
            k_vid += 1
            time.sleep(max(0.0, t_vid0 + k_vid / vid_fps - time.monotonic()))
        t_frame = time.monotonic()
        poses = tracker.poses(frame, now=t_frame)
        if "prey" not in poses or "hunter" not in poses:
            if a.show:
                cv2.putText(frame, "waiting for both dogs...", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                cv2.imshow("chase", tracker.draw(frame, poses))
                cv2.waitKey(1)
            prey_dog.tick()
            if hunt_dog:
                hunt_dog.tick()
            continue
        cur = (poses["prey"], poses["hunter"])
        if t_start is None:
            t_start, prev, t_prev = t_frame, cur, t_frame
            print(f"[{trial}] both dogs seen, trial started")
        t = t_frame - t_start
        # --- brains at 50 Hz on interpolated poses
        n = max(1, int(round((t_frame - t_prev) / DT)))
        tb = time.perf_counter()
        prey_cmd = hunt_cmd = None
        info = {"drive": 0.0}
        for i in range(1, n + 1):
            pp = lerp_pose(prev[0], cur[0], i / n)
            hp = lerp_pose(prev[1], cur[1], i / n)
            c, info = prey_c.step(pp, hp, DT)
            if c:
                prey_cmd = c
                if info["trigger"]:
                    bh, dh = world.bearing_dist(world.Body(*pp), world.Body(*hp))
                    triggers.append({"t": t, "dist": dh, "bearing": bh, "side": info["side"]})
            if hunt_c is not None:
                hc, _ = hunt_c.step(hp, pp, DT)
                hunt_cmd = hc or hunt_cmd
        brain_s += time.perf_counter() - tb
        prev, t_prev = cur, t_frame
        frames += 1
        if prey_cmd:
            prey_dog.command(prey_cmd, t_detect=t_frame)
            last_cmd = f"{t:5.1f}s prey: {prey_cmd}"
            print(f"[{trial}] {last_cmd}   drive={info['drive']:.2f}")
        if hunt_cmd and hunt_dog:
            hunt_dog.command(hunt_cmd, t_detect=t_frame)
        prey_dog.tick()
        if hunt_dog:
            hunt_dog.tick()
        # --- measurements (same definitions as the simulator)
        bh, dh = world.bearing_dist(world.Body(*cur[0]), world.Body(*cur[1]))
        closing = 0.0 if prev_d is None else (prev_d - dh) / max(1e-3, (t_frame - t_prev) or DT * n)
        prev_d = dh
        if onset is None and dh < 0.8 and closing > 0.03 and abs(bh) < math.radians(165):
            onset = t
        poses_log.append([round(t, 3), *[round(v, 4) for v in cur[0]], *[round(v, 4) for v in cur[1]],
                          round(dh, 3), round(info.get("drive", 0.0), 3), info.get("skill", "")])
        close_frames = close_frames + 1 if dh < a.capture_dist else 0
        key = -1
        if a.show:
            img = tracker.draw(frame, poses)
            cv2.putText(img, f"{a.prey} vs {a.hunter}  t={t:.1f}s  d={dh:.2f}m  drive={info.get('drive', 0):.2f}",
                        (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
            cv2.putText(img, last_cmd, (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
            cv2.imshow("chase", img)
            key = cv2.waitKey(1) & 0xFF
        if close_frames >= 3 or key == ord("c"):
            captured = True
            print(f"[{trial}] CAUGHT at {t:.1f} s")
            break
        if key == ord("q") or t >= a.seconds:
            break
    # --- trial summary
    t_end = (time.monotonic() - t_start) if t_start else 0.0
    first = next((tr for tr in triggers if onset is not None and tr["t"] >= onset), None)
    evs = prey_dog.events + (hunt_dog.events if hunt_dog else [])
    first_skill = [e for e in evs if e["dog"] == "prey" and e["skill"] != "trF"]   # trF follows on purpose
    d2s = [1000 * (e["t_send"] - e["t_detect"]) for e in first_skill]
    s2e = [1000 * (e["t_echo"] - e["t_send"]) for e in evs if e["dog"] == "prey" and e["t_echo"]]
    row = {
        "trial": trial, "date": datetime.now().isoformat(timespec="seconds"),
        "prey_brain": a.prey, "hunter_brain": a.hunter, "captured": int(captured),
        "survival_s": round(min(t_end, a.seconds), 2), "n_triggers": len(triggers),
        "threat_onset_s": None if onset is None else round(onset, 2),
        "reaction_latency_s": None if first is None else round(first["t"] - onset, 3),
        "dist_at_first_trigger_m": None if first is None else round(first["dist"], 3),
        "false_alarms": sum(1 for tr in triggers if tr["dist"] > 1.2),
        "detect_to_send_ms_median": round(float(np.median(d2s)), 1) if d2s else None,
        "send_to_echo_ms_median": round(float(np.median(s2e)), 1) if s2e else None,
        "camera_fps": round(frames / t_end, 1) if t_end > 0 else None,
        "brain_ms_per_frame": round(1000 * brain_s / max(frames, 1), 3),
        "notes": a.notes,
    }
    LOGS.mkdir(exist_ok=True)
    tf = LOGS / "trials.csv"
    new = not tf.exists()
    with tf.open("a", newline="") as f:
        w = csv.DictWriter(f, TRIAL_FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)
    with (LOGS / f"{trial}_events.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, ["dog", "cmd", "skill", "t_detect", "t_send", "t_echo"])
        w.writeheader()
        for e in evs:
            w.writerow({k: (round(v - t_start, 4) if isinstance(v, float) and t_start else v) for k, v in e.items()})
    with (LOGS / f"{trial}_poses.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "prey_x", "prey_y", "prey_h", "hunter_x", "hunter_y", "hunter_h", "dist", "drive", "skill"])
        w.writerows(poses_log)
    print(f"[{trial}] " + ", ".join(f"{k}={v}" for k, v in row.items() if k not in ("date", "notes")))
    prey_dog.events.clear()
    if hunt_dog:
        hunt_dog.events.clear()
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prey", default="fly", choices=("fly", "fly_rewired", "size_rate", "framediff", "cnn", "null"))
    ap.add_argument("--hunter", default="fly", choices=("fly", "fly_rewired", "proportional", "stealth", "none"),
                    help="none = the hunter is not a robot we drive (moved by hand), only tracked")
    ap.add_argument("--cam", default="0", help="camera index, or a video file")
    ap.add_argument("--calib", default=str(CALIB))
    ap.add_argument("--prey-port"); ap.add_argument("--prey-ble", nargs="?", const="")
    ap.add_argument("--hunter-port"); ap.add_argument("--hunter-ble", nargs="?", const="")
    ap.add_argument("--mock-dogs", action="store_true", help="use the kit's simulated robots")
    ap.add_argument("--print-only", action="store_true", help="no robots: print the skills")
    ap.add_argument("--i-have-space", action="store_true", help="required for real robots: the legs move")
    ap.add_argument("--trials", type=int, default=1)
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--capture-dist", type=float, default=0.18, help="centre distance (m) that counts as caught")
    ap.add_argument("--quick-turn-s", type=float, default=None, help="how long the prey turns before trotting")
    ap.add_argument("--show", action="store_true", help="window with the tracking overlay")
    ap.add_argument("--notes", default="")
    a = ap.parse_args()

    real = not (a.mock_dogs or a.print_only)
    if real and not a.i_have_space:
        raise SystemExit("The legs will move. Put the dogs on the floor with space around them, "
                         "then add --i-have-space.")
    tracker = Tracker(a.calib)
    world.ARENA = max(tracker.calib["width"], tracker.calib["height"]) / 2   # walls of the virtual eye
    mk = dict(dry_run=a.print_only, mock=a.mock_dogs, quick_turn_s=a.quick_turn_s)
    prey_dog = hunt_dog = None
    try:
        prey_dog = DogAdapter("prey", a.prey_port, a.prey_ble, **mk)
        if a.hunter != "none":
            hunt_dog = DogAdapter("hunter", a.hunter_port, a.hunter_ble, **mk)
        cap = open_camera(a.cam)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        for i in range(a.trials):
            if i > 0:
                prey_dog.command("idle")
                if hunt_dog:
                    hunt_dog.command("idle")
                input("Put the dogs back at their start positions, then press Enter for the next trial...")
            run_trial(a, tracker, cap, prey_dog, hunt_dog, f"{stamp}_{a.prey}_vs_{a.hunter}_{i + 1}")
            prey_dog.command("idle")
            if hunt_dog:
                hunt_dog.command("idle")
    except KeyboardInterrupt:
        print("stopped")
    finally:
        for d in (prey_dog, hunt_dog):
            if d is not None:
                d.close()
    print(f"results: {LOGS / 'trials.csv'}   summary: python -m chase.live_report")


if __name__ == "__main__":
    main()
