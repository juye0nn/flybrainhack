"""Bridge from the sim brains to real robot dogs (Petoi Bittle), for the demo.

Pipeline (same brains as the sim, nothing retrained):

  (1) overhead camera tracker  -> poses {dog_id: (x, y, heading)} in metres / radians, ~15 Hz
  (2) virtual eye              -> each dog's view of the other, computed from the poses
                                  (prey: the same 1D panoramic image as in the sim;
                                   hunter: bearing + range)
  (3) prey brain               -> command: quick_turn_run(left|right) | walk_forward | idle
  (4) hunter brain             -> command: turn_left | turn_right | walk_forward | trot_forward
  (5) DogAdapter               -> Bittle serial / Bluetooth skills via the starter kit's link,
                                  logging detect / send times

(1) is a stub here (OverheadTracker, untested on hardware: two colour stickers per dog).
Dry run without robots, poses taken from the simulator:

  python -m chase.robot --dry-run

Real robots (both on USB; or --prey-ble NAME / --hunter-ble NAME). Legs move: give them space.

  python -m chase.robot --prey-port /dev/cu.usbserial-A --hunter-port /dev/cu.usbserial-B --i-have-space
"""
import argparse
import math
import time

import numpy as np

from .hunter import make_hunter
from .prey import make_prey
from .world import ARENA, DT, bearing_dist, render, wall_turn, Body, wrap  # noqa: F401

# ---------------------------------------------------------------- (2) virtual eye
def prey_view(prey_pose, hunter_pose, phase=0.0):
    """The prey's 1D panoramic image, computed from tracked poses (no head camera)."""
    x, y, h = prey_pose
    hx, hy, _ = hunter_pose
    return render(x, y, h, hx, hy, phase, rng=None)


def hunter_view(hunter_pose, prey_pose, fov=math.radians(150)):
    """Prey bearing (rad, + = left, None outside the field of view) and range (m)."""
    a = Body(*hunter_pose)
    b = Body(*prey_pose)
    bear, dist = bearing_dist(a, b)
    return (bear if abs(bear) < fov else None), dist


# ---------------------------------------------------------------- (3)/(4) controllers
class PreyController:
    """Runs a sim prey brain on tracked poses and turns its skill changes into commands."""

    def __init__(self, kind="fly", **kw):
        from .play import tuned_kw
        self.brain = make_prey(kind, **(kw or tuned_kw(kind)))
        self.brain.reset(np.random.default_rng(0))
        self.prev_h, self.skill = None, None

    def step(self, prey_pose, hunter_pose, dt):
        img = prey_view(prey_pose, hunter_pose)
        gyro = 0.0 if self.prev_h is None else wrap(prey_pose[2] - self.prev_h) / dt
        self.prev_h = prey_pose[2]
        turn, speed, info = self.brain.step(img, gyro, dt, wall_turn(Body(*prey_pose)))
        cmd = None
        if info["trigger"]:
            cmd = "quick_turn_run(%s)" % ("left" if info["side"] < 0 else "right")
        elif info["skill"] != self.skill and info["skill"] == "walk":
            cmd = "walk_forward"
        self.skill = info["skill"]
        return cmd, info


class HunterController:
    def __init__(self, kind="fly", turn_deadband=0.35, trot_range=0.6):
        self.brain = make_hunter(kind)
        self.brain.reset(np.random.default_rng(0))
        self.db, self.trot_range, self.last = turn_deadband, trot_range, None

    def step(self, hunter_pose, prey_pose, dt):
        bear, dist = hunter_view(hunter_pose, prey_pose)
        turn, _ = self.brain.step(bear, dist, dt)
        self.brain.applied_turn = turn
        if turn > self.db:
            cmd = "turn_left"
        elif turn < -self.db:
            cmd = "turn_right"
        else:
            cmd = "trot_forward" if dist > self.trot_range else "walk_forward"
        out = cmd if cmd != self.last else None       # only send changes
        self.last = cmd
        return out, {"turn": turn, "bearing": bear, "dist": dist}


# ---------------------------------------------------------------- (5) dog adapter
SKILLS = {                      # command -> Bittle skill tokens (OpenCat names)
    "idle": ["balance"],
    "walk_forward": ["wkF"],
    "trot_forward": ["trF"],
    "turn_left": ["vtL"],       # stepping in place, turning left
    "turn_right": ["vtR"],
}
QUICK_TURN_S = 0.8              # how long to turn in place before running (tune on the robot)


class DogAdapter:
    """Sends commands to one Bittle through the starter kit's link (flybrain_edge.bittle).
    dry_run=True only prints. Every send is logged with its time."""

    def __init__(self, name, port=None, ble=None, dry_run=False):
        self.name, self.dry, self.log = name, dry_run, []
        self.pending = []           # (time to send, skill)
        self.bot = None
        if not dry_run:
            from flybrain_edge.bittle import Bittle, open_transport
            self.bot = Bittle(open_transport(port=port, ble=ble))
            self.bot.connect()
            self.bot.stand()

    def command(self, cmd, t_detect=None):
        now = time.monotonic()
        self.pending.clear()
        if cmd.startswith("quick_turn_run("):
            side = cmd[len("quick_turn_run("):-1]
            self.pending = [(now, "vtL" if side == "left" else "vtR"), (now + QUICK_TURN_S, "trF")]
        else:
            self.pending = [(now, s) for s in SKILLS[cmd]]
        self.log.append({"cmd": cmd, "t_detect": t_detect, "t_cmd": now})
        self.tick()

    def tick(self):
        now = time.monotonic()
        while self.pending and self.pending[0][0] <= now:
            _, skill = self.pending.pop(0)
            t0 = time.monotonic()
            if self.dry:
                print(f"  [{self.name}] k{skill}")
            else:
                self.bot.skill(skill, wait=False)
            self.log.append({"skill": skill, "t_send": t0})

    def close(self):
        if self.bot is not None:
            self.bot.close()


# ---------------------------------------------------------------- (1) tracker stub
class OverheadTracker:
    """STUB, untested on hardware. A fixed camera looks down at the arena. Each dog carries two
    colour stickers (front, back); pose = midpoint and the back->front direction.
    Calibrate px_per_m and the arena centre (cx, cy) in pixels. Colours are HSV ranges."""

    def __init__(self, cam=0, px_per_m=300.0, center=None, colours=None):
        import cv2
        self.cv2 = cv2
        self.cap = cv2.VideoCapture(cam)
        self.ppm, self.center = px_per_m, center
        self.colours = colours or {
            "prey": {"front": ((100, 120, 80), (130, 255, 255)),    # blue
                     "back": ((40, 80, 80), (80, 255, 255))},       # green
            "hunter": {"front": ((0, 140, 100), (10, 255, 255)),    # red
                       "back": ((20, 120, 120), (35, 255, 255))},   # yellow
        }

    def _blob(self, hsv, lo, hi):
        m = self.cv2.inRange(hsv, np.array(lo), np.array(hi))
        M = self.cv2.moments(m)
        return None if M["m00"] < 50 else (M["m10"] / M["m00"], M["m01"] / M["m00"])

    def read(self):
        ok, frame = self.cap.read()
        if not ok:
            return {}
        hsv = self.cv2.cvtColor(frame, self.cv2.COLOR_BGR2HSV)
        H, W = hsv.shape[:2]
        cx, cy = self.center or (W / 2, H / 2)
        out = {}
        for dog, c in self.colours.items():
            f, b = self._blob(hsv, *c["front"]), self._blob(hsv, *c["back"])
            if f is None or b is None:
                continue
            mx, my = (f[0] + b[0]) / 2, (f[1] + b[1]) / 2
            # image y grows downward -> flip it so angles are counter-clockwise
            out[dog] = ((mx - cx) / self.ppm, (cy - my) / self.ppm,
                        math.atan2(-(f[1] - b[1]), f[0] - b[0]))
        return out


# ---------------------------------------------------------------- main loop
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prey", default="fly")
    ap.add_argument("--hunter", default="fly")
    ap.add_argument("--dry-run", action="store_true", help="no robots, poses from the simulator")
    ap.add_argument("--prey-port"); ap.add_argument("--prey-ble")
    ap.add_argument("--hunter-port"); ap.add_argument("--hunter-ble")
    ap.add_argument("--no-hunter-robot", action="store_true", help="hunter is a person / toy; only track it")
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--i-have-space", action="store_true")
    ap.add_argument("--seconds", type=float, default=30)
    a = ap.parse_args()

    prey_c = PreyController(a.prey)
    hunt_c = HunterController(a.hunter)
    if a.dry_run:
        _dry(prey_c, hunt_c, a.seconds)
        return
    if not a.i_have_space:
        raise SystemExit("The legs will move. Put the dogs on the floor with space, then add --i-have-space.")
    prey_dog = DogAdapter("prey", a.prey_port, a.prey_ble)
    hunt_dog = None if a.no_hunter_robot else DogAdapter("hunter", a.hunter_port, a.hunter_ble)
    tracker = OverheadTracker(a.cam)
    t_end, last = time.monotonic() + a.seconds, time.monotonic()
    try:
        while time.monotonic() < t_end:
            poses = tracker.read()
            now = time.monotonic()
            dt, last = max(now - last, 1e-3), now
            if "prey" in poses and "hunter" in poses:
                cmd, info = prey_c.step(poses["prey"], poses["hunter"], dt)
                if cmd:
                    prey_dog.command(cmd, t_detect=now)
                    print(f"{now:.2f} prey {cmd}  drive={info['drive']:.2f}")
                if hunt_dog:
                    hcmd, _ = hunt_c.step(poses["hunter"], poses["prey"], dt)
                    if hcmd:
                        hunt_dog.command(hcmd, t_detect=now)
            prey_dog.tick()
            if hunt_dog:
                hunt_dog.tick()
    finally:
        prey_dog.close()
        if hunt_dog:
            hunt_dog.close()


def _dry(prey_c, hunt_c, seconds):
    """Feed simulated poses through the robot controllers (checks the plumbing, no robots)."""
    from .world import move, start_positions
    rng = np.random.default_rng(3)
    prey, hunter = start_positions(rng)
    pd, hd = DogAdapter("prey", dry_run=True), DogAdapter("hunter", dry_run=True)
    for k in range(int(seconds / DT)):
        t = k * DT
        cmd, info = prey_c.step((prey.x, prey.y, prey.h), (hunter.x, hunter.y, hunter.h), DT)
        if cmd:
            print(f"t={t:5.2f}s prey -> {cmd}   (detector drive {info['drive']:.2f})")
            pd.command(cmd, t)
        hcmd, hinfo = hunt_c.step((hunter.x, hunter.y, hunter.h), (prey.x, prey.y, prey.h), DT)
        if hcmd:
            print(f"t={t:5.2f}s hunter -> {hcmd}   (dist {hinfo['dist']:.2f} m)")
            hd.command(hcmd, t)
        # move the bodies with the sim's own controllers' outputs
        move(hunter, float(np.clip(hinfo["turn"], -1.2, 1.2)), 0.15, DT)
        move(prey, prey_c.brain.last_turn, prey_c.brain.last_speed, DT)
        if math.hypot(prey.x - hunter.x, prey.y - hunter.y) < 0.15:
            print(f"t={t:5.2f}s caught")
            break


if __name__ == "__main__":
    main()
