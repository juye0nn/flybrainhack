"""Overhead camera tracker for the real dogs.

A fixed camera looks down at the arena. Each dog wears two colour stickers: one on the head
(front) and one on the back. Pose = midpoint of the two, heading = back -> front, in metres
in the arena frame (origin at the arena centre, x right, y up, angles counter-clockwise),
the same frame as the simulator.

  # 1. calibrate once per camera position: click the 4 arena corners, then the 4 stickers
  python -m chase.tracker calibrate --cam 0 --width 2.5 --height 2.5
  # 2. check it: live view with the poses drawn on
  python -m chase.tracker view --cam 0
  # self-test on a synthetic frame (no camera needed)
  python -m chase.tracker selftest
  # fake overhead video of a simulated chase (to test chase.live without a camera)
  python -m chase.tracker synthvideo

Calibration is saved to chase/calib.json (corners in pixels, arena size, sticker colours).
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

CALIB = Path(__file__).with_name("calib.json")
DOGS = ("prey", "hunter")
PARTS = ("front", "back")
# default sticker colours, HSV in OpenCV units (H 0..179): prey blue/green, hunter red/yellow
DEFAULT_COLOURS = {
    "prey": {"front": [110, 200, 200], "back": [60, 200, 200]},
    "hunter": {"front": [0, 200, 200], "back": [28, 200, 200]},
}
H_TOL, S_MIN, V_MIN = 10, 90, 70


def _cv2():
    try:
        import cv2
    except ImportError:
        raise SystemExit("needs OpenCV:  pip install opencv-python")
    return cv2


class Tracker:
    def __init__(self, calib=None, min_area=30, hold_s=0.5):
        cv2 = self.cv2 = _cv2()
        c = calib if isinstance(calib, dict) else json.loads(Path(calib or CALIB).read_text())
        self.calib = c
        W, H = c["width"], c["height"]
        world = np.float32([[-W / 2, H / 2], [W / 2, H / 2], [W / 2, -H / 2], [-W / 2, -H / 2]])
        self.Hm = cv2.getPerspectiveTransform(np.float32(c["corners_px"]), world)
        self.Hinv = np.linalg.inv(self.Hm)
        self.colours = c.get("colours", DEFAULT_COLOURS)
        self.min_area, self.hold_s = min_area, hold_s
        self.last = {}            # dog -> (pose, time)
        self.kernel = np.ones((3, 3), np.uint8)

    def _mask(self, hsv, hsv_c):
        cv2 = self.cv2
        h, s, v = hsv_c
        s_lo, v_lo = max(S_MIN, s - 90), max(V_MIN, v - 110)
        lo, hi = h - H_TOL, h + H_TOL
        m = cv2.inRange(hsv, np.array([max(lo, 0), s_lo, v_lo]), np.array([min(hi, 179), 255, 255]))
        if lo < 0:      # red wraps around hue 0
            m |= cv2.inRange(hsv, np.array([180 + lo, s_lo, v_lo]), np.array([179, 255, 255]))
        if hi > 179:
            m |= cv2.inRange(hsv, np.array([0, s_lo, v_lo]), np.array([hi - 180, 255, 255]))
        return cv2.morphologyEx(m, cv2.MORPH_OPEN, self.kernel)

    def _blob(self, mask):
        cv2 = self.cv2
        n, lab, stats, cent = cv2.connectedComponentsWithStats(mask)
        if n <= 1:
            return None
        i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        if stats[i, cv2.CC_STAT_AREA] < self.min_area:
            return None
        return cent[i]

    def px_to_world(self, uv):
        p = self.cv2.perspectiveTransform(np.float32([[uv]]), self.Hm)[0, 0]
        return float(p[0]), float(p[1])

    def world_to_px(self, xy):
        p = self.cv2.perspectiveTransform(np.float32([[xy]]), self.Hinv)[0, 0]
        return int(p[0]), int(p[1])

    def poses(self, frame, now=None):
        """{dog: (x, y, heading)} for the dogs seen in this frame (or seen < hold_s ago)."""
        now = time.monotonic() if now is None else now
        hsv = self.cv2.cvtColor(frame, self.cv2.COLOR_BGR2HSV)
        out = {}
        for dog in DOGS:
            f = self._blob(self._mask(hsv, self.colours[dog]["front"]))
            b = self._blob(self._mask(hsv, self.colours[dog]["back"]))
            if f is not None and b is not None:
                fx, fy = self.px_to_world(f)
                bx, by = self.px_to_world(b)
                pose = ((fx + bx) / 2, (fy + by) / 2, math.atan2(fy - by, fx - bx))
                self.last[dog] = (pose, now)
            if dog in self.last and now - self.last[dog][1] <= self.hold_s:
                out[dog] = self.last[dog][0]
        return out

    def draw(self, frame, poses):
        cv2 = self.cv2
        pts = np.int32(self.calib["corners_px"])
        cv2.polylines(frame, [pts], True, (255, 255, 255), 1)
        for dog, (x, y, h) in poses.items():
            col = (255, 120, 0) if dog == "prey" else (0, 0, 255)
            p = self.world_to_px((x, y))
            q = self.world_to_px((x + 0.15 * math.cos(h), y + 0.15 * math.sin(h)))
            cv2.circle(frame, p, 8, col, 2)
            cv2.arrowedLine(frame, p, q, col, 2)
            cv2.putText(frame, f"{dog} ({x:+.2f},{y:+.2f}) {math.degrees(h):+.0f}deg",
                        (p[0] + 10, p[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
        return frame


def open_camera(cam):
    cv2 = _cv2()
    src = int(cam) if str(cam).isdigit() else cam      # a number, or a video file path
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"cannot open camera/video {cam!r}")
    return cap


# ------------------------------------------------------------------ calibration
def calibrate(cam, width, height, out=CALIB):
    cv2 = _cv2()
    cap = open_camera(cam)
    for _ in range(10):                 # let auto-exposure settle
        ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit("no frame from the camera")
    prompts = ["arena corner: TOP-LEFT", "arena corner: TOP-RIGHT", "arena corner: BOTTOM-RIGHT",
               "arena corner: BOTTOM-LEFT"] + [f"{d} {p} sticker" for d in DOGS for p in PARTS]
    clicks = []

    def on_click(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN and len(clicks) < len(prompts):
            clicks.append((x, y))

    cv2.namedWindow("calibrate")
    cv2.setMouseCallback("calibrate", on_click)
    while len(clicks) < len(prompts):
        img = frame.copy()
        for c in clicks:
            cv2.circle(img, c, 5, (0, 255, 255), 2)
        cv2.putText(img, f"click: {prompts[len(clicks)]}   (Esc = cancel)", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.imshow("calibrate", img)
        if cv2.waitKey(30) == 27:
            raise SystemExit("cancelled")
    cv2.destroyAllWindows()
    hsv = cv2.cvtColor(cv2.GaussianBlur(frame, (5, 5), 0), cv2.COLOR_BGR2HSV)
    colours, k = {}, 4
    for d in DOGS:
        colours[d] = {}
        for p in PARTS:
            x, y = clicks[k]
            colours[d][p] = [int(v) for v in np.median(hsv[y - 2:y + 3, x - 2:x + 3].reshape(-1, 3), 0)]
            k += 1
    c = {"corners_px": [list(map(float, p)) for p in clicks[:4]], "width": width, "height": height,
         "colours": colours, "frame_size": [frame.shape[1], frame.shape[0]]}
    Path(out).write_text(json.dumps(c, indent=1))
    print("saved", out, json.dumps(colours))
    hues = sorted(v[0] for d in colours.values() for v in d.values())
    if min(np.diff(hues)) < 2 * H_TOL:
        print("WARNING: two stickers have similar colours; use 4 clearly different colours")


def view(cam, calib=CALIB):
    cv2 = _cv2()
    tr = Tracker(calib)
    cap = open_camera(cam)
    n, t0 = 0, time.monotonic()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        p = tr.poses(frame)
        n += 1
        fps = n / (time.monotonic() - t0)
        cv2.putText(frame, f"{fps:.1f} fps  (q = quit)", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.imshow("tracker", tr.draw(frame, p))
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break


# ------------------------------------------------------------------ synthetic test
def synth_frame(poses, calib, size=(640, 480), sticker_px=9, rng=None):
    """Draw a fake overhead frame: grey floor, dogs as dark bodies with two colour stickers."""
    cv2 = _cv2()
    tr = Tracker(calib)
    img = np.full((size[1], size[0], 3), 110, np.uint8)
    if rng is not None:
        img = np.clip(img + rng.normal(0, 6, img.shape), 0, 255).astype(np.uint8)
    for dog, (x, y, h) in poses.items():
        col = calib.get("colours", DEFAULT_COLOURS)[dog]
        body = [tr.world_to_px((x + dx * math.cos(h) - dy * math.sin(h), y + dx * math.sin(h) + dy * math.cos(h)))
                for dx, dy in ((0.1, 0.05), (0.1, -0.05), (-0.1, -0.05), (-0.1, 0.05))]
        cv2.fillPoly(img, [np.int32(body)], (40, 40, 40))
        for part, off in (("front", 0.06), ("back", -0.06)):
            hsv = np.uint8([[col[part]]])
            bgr = tuple(int(v) for v in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])
            cv2.circle(img, tr.world_to_px((x + off * math.cos(h), y + off * math.sin(h))), sticker_px, bgr, -1)
    return img


def selftest():
    # a tilted camera: the arena is a trapezoid in the image
    calib = {"corners_px": [[120, 60], [520, 70], [600, 430], [40, 420]], "width": 2.5, "height": 2.5,
             "colours": DEFAULT_COLOURS}
    tr = Tracker(calib)
    rng = np.random.default_rng(0)
    errs, herrs, t = [], [], []
    for _ in range(50):
        truth = {d: (float(rng.uniform(-1, 1)), float(rng.uniform(-1, 1)), float(rng.uniform(-math.pi, math.pi)))
                 for d in DOGS}
        if math.hypot(truth["prey"][0] - truth["hunter"][0], truth["prey"][1] - truth["hunter"][1]) < 0.3:
            continue
        frame = synth_frame(truth, calib, rng=rng)
        t0 = time.perf_counter()
        est = tr.poses(frame, now=0.0)
        t.append(time.perf_counter() - t0)
        for d in DOGS:
            assert d in est, f"{d} not found"
            errs.append(math.hypot(est[d][0] - truth[d][0], est[d][1] - truth[d][1]))
            herrs.append(abs((est[d][2] - truth[d][2] + math.pi) % (2 * math.pi) - math.pi))
    print(f"position error: median {100 * np.median(errs):.1f} cm, max {100 * max(errs):.1f} cm")
    print(f"heading error:  median {math.degrees(np.median(herrs)):.1f} deg, max {math.degrees(max(herrs)):.1f} deg")
    print(f"tracker time:   {1000 * np.mean(t):.1f} ms / frame (640x480)")
    assert np.median(errs) < 0.03 and np.median(herrs) < math.radians(10), "TRACKER SELFTEST FAILED"
    print("TRACKER SELFTEST PASSED")


def synth_video(out_dir, prey="fly", hunter="fly", seed=0, fps=15):
    """A fake overhead video of a simulated chase, to test the live loop without a camera."""
    cv2 = _cv2()
    from .hunter import make_hunter
    from .play import tuned_kw
    from .prey import make_prey
    from .world import run_trial
    out_dir = Path(out_dir)
    out_dir.mkdir(exist_ok=True)
    calib = {"corners_px": [[120, 60], [520, 70], [600, 430], [40, 420]], "width": 2.5, "height": 2.5,
             "colours": DEFAULT_COLOURS}
    (out_dir / "synth_calib.json").write_text(json.dumps(calib, indent=1))
    log = run_trial(make_prey(prey, **tuned_kw(prey)), make_hunter(hunter), seed, record=True)["log"]
    vw = cv2.VideoWriter(str(out_dir / "synth_chase.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (640, 480))
    rng = np.random.default_rng(0)
    for f in log[::max(1, round(50 / fps))]:
        vw.write(synth_frame({"prey": f["prey"], "hunter": f["hunter"]}, calib, rng=rng))
    vw.release()
    print("wrote", out_dir / "synth_chase.mp4", "and", out_dir / "synth_calib.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("calibrate", "view", "selftest", "synthvideo"))
    ap.add_argument("--cam", default="0", help="camera index or a video file")
    ap.add_argument("--width", type=float, default=2.5, help="arena width (m), corner TL->TR")
    ap.add_argument("--height", type=float, default=2.5, help="arena height (m), corner TR->BR")
    ap.add_argument("--calib", default=str(CALIB))
    a = ap.parse_args()
    if a.cmd == "calibrate":
        calibrate(a.cam, a.width, a.height, a.calib)
    elif a.cmd == "view":
        view(a.cam, a.calib)
    elif a.cmd == "synthvideo":
        synth_video(Path(__file__).resolve().parent.parent / "logs")
    else:
        selftest()


if __name__ == "__main__":
    main()
