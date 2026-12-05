"""Visual homing on the real Petoi Bittle: "remember home", carry/walk it away, "go home".

  # no robot, no camera: the simulated dog + room (checks everything end to end)
  python -m homing.live --dry-run
  # kit's mock robot (fake serial link) + laptop webcam as the eye
  python -m homing.live --mock --cam 0
  # real dog over USB, XIAO ESP32S3 camera (CameraWebServer sketch) as the eye
  python -m homing.live --port /dev/cu.usbserial-XXXX --cam http://192.168.1.50/capture
  # real dog over Bluetooth, Petoi AI vision module on the dog (detections, no image)
  python -m homing.live --ble --eye module
  # baseline brain for the comparison table (same commands)
  python -m homing.live --port PORT --cam URL --nav dead_reckoning
  python -m homing.live --port PORT --cam URL --nav orb_snapshot
  # ground truth from the overhead camera tracker (chase/tracker.py; dog = the "prey" stickers)
  python -m homing.live --port PORT --cam URL --track-cam 1

Keys at the prompt:  l = THE MISSION: scan, walk to the landmark (--target), then walk home
                     v = print what the eye sees now (check landmarks + left/right sign)
                     h = remember home (turns one full circle in place)
                     g = go home      w/a/d = walk / turn left / turn right (one skill)
                     m = wander like a fly: walking bouts + sudden random turns, path
                         integration keeps counting the way home (--wander N skills)
                     q = quit (the dog lies down)
--ui: the same commands as buttons in the browser (http://localhost:8000), plus Stop.
Every "go home" appends a row to logs/homing_trials.csv, the per-decision log to
logs/homing_<trial>_steps.csv, and draws the map of the way home to logs/runs/<trial>/map.png
(--gif: also replay.gif). Without the tracker you are asked to type the measured distance.
"""
import argparse
import csv
import math
import random
import re
import time
import urllib.request
from datetime import datetime
from pathlib import Path

import numpy as np

from .agent import ABORT, Aborted, do, explore, go_home, remember_home, visit_landmark
from .eye import FOV_H, View
from .fly import wrap

LOGS = Path(__file__).resolve().parent.parent / "logs"
TRIAL_FIELDS = ["trial", "date", "nav", "eye", "reason", "decisions", "duration_s", "est_home_dist_m",
                "true_final_dist_m", "true_out_dist_m", "home_familiarity", "ms_per_look", "notes"]
SKILL_TOKEN = {"walk": "wkF", "left": "vtL", "right": "vtR"}


# ---------------------------------------------------------------- eyes
class FrameEye:
    """Any OpenCV source (webcam index, video file, MJPEG stream URL) or a JPEG snapshot URL
    (XIAO ESP32S3 CameraWebServer: http://<ip>/capture). Fetches a fresh frame per look."""

    def __init__(self, src, flip=False):
        import cv2
        self.cv2, self.src, self.flip = cv2, src, flip
        self.snapshot = isinstance(src, str) and src.startswith("http") and "capture" in src
        self.cap = None
        if not self.snapshot:
            self.cap = cv2.VideoCapture(int(src) if str(src).isdigit() else src)
            if not self.cap.isOpened():
                raise SystemExit(f"cannot open camera {src!r}")

    def frame(self):
        cv2 = self.cv2
        if self.snapshot:
            data = urllib.request.urlopen(self.src, timeout=3).read()
            img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        else:
            for _ in range(4):                      # drop buffered (old) frames
                self.cap.grab()
            ok, img = self.cap.read()
            if not ok:
                raise RuntimeError("camera read failed")
        if self.flip:
            img = cv2.rotate(img, cv2.ROTATE_180)
        return img

    # coloured-strap detector for a plain camera (HSV hue ranges, OpenCV units 0-179)
    HUES = {"red": [(0, 8), (170, 179)], "orange": [(9, 20)], "yellow": [(21, 34)],
            "green": [(35, 85)], "blue": [(90, 130)], "purple": [(131, 160)], "pink": [(161, 169)]}

    def colour_dets(self, img):
        cv2 = self.cv2
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        W = img.shape[1]
        out = []
        for name, ranges in self.HUES.items():
            m = sum(cv2.inRange(hsv, (lo, 120, 70), (hi, 255, 255)) for lo, hi in ranges)
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            n, _, st, cen = cv2.connectedComponentsWithStats(m)
            if n <= 1:
                continue
            i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
            if st[i, cv2.CC_STAT_AREA] < 0.002 * m.size:
                continue
            bearing = -(cen[i][0] - W / 2) / (W / 2) * FOV_H / 2
            out.append((name, float(bearing), float(st[i, cv2.CC_STAT_WIDTH]) / W * 160))
        return out

    def look(self):
        img = self.frame()
        g = self.cv2.cvtColor(img, self.cv2.COLOR_BGR2GRAY)
        g = self.cv2.resize(g, (160, 120), interpolation=self.cv2.INTER_AREA)
        v = View.from_frame(g)
        v.dets = self.colour_dets(img)
        return v


class ModuleEye:
    """Petoi AI vision module (Grove Vision AI V2: Himax WiseEye2, 240 x 240 inference frame).

    We send 'XCrP~' once: X C = camera module on, r = robot's own camera reaction OFF (otherwise
    the firmware walks toward / turns its head at the target), P = print every frame's boxes:
        Box[0] target=<class id>, score=<0-100>, x=<px>, y=<px>, w=<px>, h=<px>
    (x, y = box centre in the 240 x 240 frame; OpenCatEsp32 src/camera.h read_GroveVision).
    Each look keeps the boxes of the latest frame, optionally only the landmark classes."""
    BOX = re.compile(r"Box\[(\d+)\]\s*target=(\d+),\s*score=(\d+),\s*x=(-?\d+),\s*y=(-?\d+),"
                     r"\s*w=(\d+),\s*h=(\d+)")

    def __init__(self, bot, fov_deg=62.0, classes=None, min_score=40, flip_x=False, wait_s=0.4):
        self.bot, self.fov = bot, math.radians(fov_deg)
        self.classes = None if not classes else {int(c) for c in classes}
        self.min_score, self.flip, self.wait_s = min_score, flip_x, wait_s
        self.buf = ""
        bot.add_rx_listener(self._rx)
        bot.send(b"XCrP~", echo=None, timeout=1.0)

    def _rx(self, data, t):
        self.buf = (self.buf + data.decode(errors="ignore"))[-6000:]

    def detections(self):
        self.buf = ""
        time.sleep(self.wait_s)                   # collect a few frames while standing still
        boxes = [tuple(int(g) for g in m.groups()) for m in self.BOX.finditer(self.buf)]
        last = []                                 # boxes of the latest complete frame
        for bx in boxes:
            if bx[0] == 0:
                last = []
            last.append(bx)
        dets = []
        for _, cls, score, x, y, w, h in last:
            if score < self.min_score or (self.classes is not None and cls not in self.classes):
                continue
            bearing = -(x - 120) / 120.0 * self.fov / 2            # + = left (check with 'v')
            if self.flip:
                bearing = -bearing
            dets.append((cls, bearing, w / 240.0 * 160))         # width in 160-px units
        return dets

    def look(self):
        return View.from_detections(self.detections(), fov=self.fov)


# ---------------------------------------------------------------- robot io
class BittleIO:
    """Skill + yaw interface for agent.py. The dog's IMU only reports fused yaw (~5 Hz, no raw
    gyro), so each skill returns ONE sample = yaw change over the skill, with dt = 1."""
    dt = 1.0

    def __init__(self, eye, port=None, ble=None, mock=False, settle_s=0.35):
        from chase import kit  # noqa: F401
        from flybrain_edge.bittle import Bittle, open_transport
        self.bot = Bittle(open_transport(mock=mock, port=port, ble=ble))
        self.bot.connect()
        self.bot.stand()
        self.bot.poll_imu(10.0)
        print("measuring yaw drift, keep the dog still ...")
        print("  drift %.2f deg/s (subtracted)" % self.bot.measure_yaw_drift(3.0))
        self.eye = eye(self.bot) if callable(eye) and not hasattr(eye, "look") else eye
        self.settle_s = settle_s
        self.events = []

    def yaw(self):
        s = self.bot.latest_sample
        return None if s is None else math.radians(s.yaw_deg)

    def skill(self, name, dur):
        y0 = self.yaw()
        t0 = time.monotonic()
        self.bot.skill(SKILL_TOKEN[name], wait=True)
        time.sleep(max(0.0, dur - (time.monotonic() - t0)))
        self.bot.skill("balance", wait=True)
        time.sleep(self.settle_s)
        y1 = self.yaw()
        dy = 0.0 if (y0 is None or y1 is None) else wrap(y1 - y0)
        self.events.append((time.time(), name, dur, math.degrees(dy)))
        return [dy]

    def look(self):
        return self.eye.look()

    def skill_stop(self):
        self.bot.skill("balance", wait=True)

    def close(self):
        self.bot.close()


class DryIO:
    """The simulator dog + room behind the same interface (no hardware)."""

    def __init__(self, seed=0, eye="frame"):
        from .agent import SimIO
        from .world import Dog, DogParams, Room
        rng = np.random.default_rng(seed)
        self.sim = SimIO(Room(seed), Dog(0.3, -0.4, 1.0, DogParams.random(rng), rng), rng, eye=eye)
        self.dt = self.sim.dt

    def skill(self, name, dur):
        time.sleep(0.02)
        return self.sim.skill(name, dur)

    def look(self):
        return self.sim.look()

    def true_pose(self):
        return self.sim.dog.pose

    def skill_stop(self):
        pass

    def close(self):
        pass


# ---------------------------------------------------------------- ground truth
class TruthTracker:
    def __init__(self, cam, calib=None):
        from chase.tracker import CALIB, Tracker, open_camera
        self.tr = Tracker(calib or CALIB)
        self.cap = open_camera(cam)

    def pose(self, tries=15):
        for _ in range(tries):
            ok, fr = self.cap.read()
            if ok:
                p = self.tr.poses(fr).get("prey")
                if p is not None:
                    return p
        return None


def make_nav(name, compass="ours"):
    from .baselines import CNNPlace, DeadReckoning, ORBSnapshot
    from .fly import FlyNavigator
    if name == "fly":
        return FlyNavigator(kernel="kit" if compass == "kit" else "profile")
    return {"fly": FlyNavigator, "dead_reckoning": DeadReckoning, "orb_snapshot": ORBSnapshot,
            "cnn_place": CNNPlace}[name]()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nav", default="fly", choices=["fly", "dead_reckoning", "orb_snapshot", "cnn_place"])
    ap.add_argument("--compass", default="ours", choices=["ours", "kit"],
                    help="ours = EPG ring built from the starter kit's FlyWire central-complex pack (default); "
                         "kit = the kit's RingAttractor network, upgraded (homing/kit_compass.py)")
    ap.add_argument("--eye", default="frame", choices=["frame", "module"])
    ap.add_argument("--cam", default="0", help="webcam index, stream URL, or http://<xiao-ip>/capture")
    ap.add_argument("--flip", action="store_true", help="camera upside down / vision module left-right swapped")
    ap.add_argument("--fov", type=float, default=62.0, help="vision module horizontal field of view (deg)")
    ap.add_argument("--classes", help="vision module: only these class ids are landmarks, e.g. 39,41,56")
    ap.add_argument("--port")
    ap.add_argument("--ble", nargs="?", const=True, default=None)
    ap.add_argument("--mock", action="store_true", help="kit's simulated serial robot")
    ap.add_argument("--dry-run", action="store_true", help="no hardware at all: simulated dog + room")
    ap.add_argument("--track-cam", help="overhead camera for ground truth (chase/tracker.py)")
    ap.add_argument("--calib", help="tracker calibration json (default chase/calib.json)")
    ap.add_argument("--wander", type=int, default=20, help="skills per wander (fly-like random walk)")
    ap.add_argument("--max-radius", type=float, default=1.5, help="wander stays within this many m of home")
    ap.add_argument("--ui", action="store_true", help="control the dog from buttons in the browser")
    ap.add_argument("--ui-port", type=int, default=8000)
    ap.add_argument("--target", default="red",
                    help="landmark to walk to: vision-module class id (e.g. 2) or strap colour for a camera (red, blue, ...)")
    ap.add_argument("--stop-width", type=float, default=35.0,
                    help="landmark width (160-px units) at which the dog has arrived; bigger = closer")
    ap.add_argument("--notes", default="")
    ap.add_argument("--gif", action="store_true", help="also save a replay GIF of each run")
    ap.add_argument("--script", help="run these keys without prompting, e.g. 'hmg'")
    a = ap.parse_args()

    nav = make_nav(a.nav, a.compass)
    if a.nav == "fly":
        print("compass:", "starter kit RingAttractor, upgraded (homing/kit_compass.py)" if a.compass == "kit"
              else "EPG ring from the starter kit's FlyWire pack (homing/fly.py)")
    if a.dry_run:
        io = DryIO()
        eye_name = "sim"
    else:
        if a.eye == "module":
            io = BittleIO(lambda bot: ModuleEye(bot, a.fov, a.classes.split(",") if a.classes else None,
                                                flip_x=a.flip), a.port, a.ble, a.mock)
        else:
            io = BittleIO(FrameEye(a.cam, a.flip), a.port, a.ble, a.mock)
        eye_name = a.eye
    truth = TruthTracker(a.track_cam, a.calib) if a.track_cam else None
    LOGS.mkdir(exist_ok=True)
    from .runlog import Recorder, RecordingIO
    truth_fn = truth.pose if truth else (io.true_pose if a.dry_run else None)
    rec = Recorder(nav, truth_fn)
    raw_io, io = io, RecordingIO(io, rec)
    st = {"rec": rec, "home_true": None}
    keys = list(a.script) if a.script else None
    ui = None

    def _act(k):
        rec, home_true = st["rec"], st["home_true"]
        try:
            if k == "v":                          # what the eye sees right now
                eye = getattr(raw_io, "eye", None)
                if hasattr(eye, "detections"):
                    for cls, b, w in eye.detections():
                        print(f"  class {cls}: bearing {math.degrees(b):+.0f} deg (+ = left), width {w:.0f}")
                    print("  (nothing)" if not eye.buf else "")
                else:
                    v = io.look()
                    print("  strip mean %.2f, contrast %.2f" % (v.strip.mean(), v.strip.std()))
                return
            if k == "h":
                rec = Recorder(nav, truth_fn)
                io.rec = rec
                rec.phase = "home"
                rec.mark_home()
                f = remember_home(io, nav)
                rec.phase = "out"
                home_true = truth.pose() if truth else (io.true_pose() if a.dry_run else None)
                print(f"home remembered (home-view familiarity {f})" if f is not None else "home remembered")
            elif k in ("w", "a", "d"):
                do(io, nav, {"w": "walk", "a": "left", "d": "right"}[k], 0.5)
                print("estimated home: %.2f m at %+.0f deg" % (nav.home_vector()[0], math.degrees(wrap(nav.home_vector()[1] - nav.heading))))
            elif k == "l":                          # the mission: landmark, then home
                rec.phase = "out"
                res = visit_landmark(io, nav, a.target, a.stop_width)
                print(f"landmark: {res}; estimated home {nav.home_vector()[0]:.2f} m away")
                if res != "arrived":
                    print("  (landmark not reached; going home anyway)")
                k = "g"                                  # and straight back home
            if k == "m":
                rec.phase = "out"
                explore(io, nav, a.wander, a.max_radius)
                print("wandered; estimated home: %.2f m away" % nav.home_vector()[0])
            if k == "g":
                trial = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + a.nav
                steps = []
                out_pose = truth.pose() if truth else (io.true_pose() if a.dry_run else None)

                def log(i, phase, dist, hdir, fam):
                    steps.append([i, round(time.time(), 3), phase, round(dist, 3),
                                  round(math.degrees(wrap(hdir - nav.heading)), 1),
                                  round(math.degrees(nav.heading), 1), fam])
                    print(f"  {i:3d} {phase:6s} home {dist:.2f} m  turn {steps[-1][4]:+.0f} deg")
                t0 = time.time()
                rec.phase = "return"
                reason, n = go_home(io, nav, log=log)
                dur = time.time() - t0
                end_pose = truth.pose() if truth else (io.true_pose() if a.dry_run else None)
                tfin = tout = ""
                if home_true and end_pose:
                    tfin = round(math.hypot(end_pose[0] - home_true[0], end_pose[1] - home_true[1]), 3)
                    if out_pose:
                        tout = round(math.hypot(out_pose[0] - home_true[0], out_pose[1] - home_true[1]), 3)
                elif keys is None and ui is None:
                    tfin = input("measured distance from home (m), Enter to skip: ").strip()
                print(f"stopped: {reason} after {n} decisions, {dur:.0f} s; true distance {tfin or '?'} m")
                with open(LOGS / f"homing_{trial}_steps.csv", "w", newline="") as fh:
                    w = csv.writer(fh)
                    w.writerow(["decision", "time", "phase", "est_home_dist_m", "turn_to_home_deg",
                                "heading_deg", "familiarity"])
                    w.writerows(steps)
                new = not (LOGS / "homing_trials.csv").exists()
                with open(LOGS / "homing_trials.csv", "a", newline="") as fh:
                    w = csv.DictWriter(fh, TRIAL_FIELDS)
                    if new:
                        w.writeheader()
                    w.writerow({"trial": trial, "date": datetime.now().isoformat(timespec="seconds"),
                                "nav": a.nav, "eye": eye_name, "reason": reason, "decisions": n,
                                "duration_s": round(dur, 1),
                                "est_home_dist_m": round(nav.home_vector()[0], 3),
                                "true_final_dist_m": tfin, "true_out_dist_m": tout,
                                "home_familiarity": getattr(nav, "home_familiarity", ""),
                                "ms_per_look": round(float(np.mean(nav.see_ms)), 2) if nav.see_ms else "",
                                "notes": a.notes})
                print("logged to", LOGS / "homing_trials.csv")
                d = rec.save(LOGS / "runs" / trial, gif=a.gif)
                print("map of the way home:", d / "map.png")
                rec.phase = "out"
        finally:
            st["rec"], st["home_true"] = rec, home_true

    if a.ui:
        from .ui import start_ui
        ui = start_ui(a.ui_port, nav)
    try:
        while True:
            if ui is not None:
                k = ui.next_key()
                if k == "q":
                    break
                ABORT.clear()
                try:
                    _act(k)
                except Aborted:
                    print("stopped by the Stop button")
                    try:
                        raw_io.skill_stop()
                    except Exception:
                        pass
                except Exception as e:                # keep the UI alive
                    print("error:", e)
                finally:
                    ABORT.clear()
                    ui.idle()
                continue
            if keys is not None:
                if not keys:
                    break
                k = keys.pop(0)
            else:
                k = input("[h]ome  [l]andmark+back  [g]o home  [m]wander  [w]alk  [a]left  [d]right  [v]iew  [q]uit > ").strip()[:1]
            if k == "q":
                break
            _act(k)
    finally:
        raw_io.close()


if __name__ == "__main__":
    main()
