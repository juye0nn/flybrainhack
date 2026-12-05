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

(1) is chase/tracker.py, the live loop is chase/live.py. Dry run without robots, poses taken
from the simulator:

  python -m chase.robot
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
    dry_run=True only prints. Logs, per skill: when the command was decided, when the skill
    was queued for sending, and when the robot echoed it (= it started)."""

    def __init__(self, name, port=None, ble=None, dry_run=False, quick_turn_s=None, mock=False):
        self.name, self.dry, self.events = name, dry_run, []
        self.quick_turn_s = QUICK_TURN_S if quick_turn_s is None else quick_turn_s
        self.pending = []           # (time to send, skill, t_detect, cmd)
        self.jobs = []              # (event dict, kit job) waiting for the echo
        self.bot = None
        if not dry_run:
            from . import kit  # noqa: F401
            from flybrain_edge.bittle import Bittle, open_transport
            self.bot = Bittle(open_transport(mock=mock, port=port, ble=ble))
            self.bot.connect()
            self.bot.stand()

    def command(self, cmd, t_detect=None):
        now = time.monotonic()
        t_detect = now if t_detect is None else t_detect
        if cmd.startswith("quick_turn_run("):
            side = cmd[len("quick_turn_run("):-1]
            self.pending = [(now, "vtL" if side == "left" else "vtR", t_detect, cmd),
                            (now + self.quick_turn_s, "trF", t_detect, cmd)]
        else:
            self.pending = [(now, s, t_detect, cmd) for s in SKILLS[cmd]]
        self.tick()

    def tick(self):
        now = time.monotonic()
        while self.pending and self.pending[0][0] <= now:
            _, skill, t_detect, cmd = self.pending.pop(0)
            ev = {"dog": self.name, "cmd": cmd, "skill": skill, "t_detect": t_detect,
                  "t_send": time.monotonic(), "t_echo": None}
            if self.dry:
                print(f"  [{self.name}] k{skill}")
                ev["t_echo"] = ev["t_send"]
            else:
                from flybrain_edge.bittle import protocol as P
                self.jobs.append((ev, self.bot.submit(P.encode_skill(skill), echo="k")))
            self.events.append(ev)
        for ev, job in list(self.jobs):
            if job.done.is_set():
                ev["t_echo"] = time.monotonic() if job.result is not None else None
                self.jobs.remove((ev, job))

    def close(self):
        if self.bot is not None:
            self.bot.close()       # always ends lying down (kit safety rule)


# ---------------------------------------------------------------- main loop
def main():
    ap = argparse.ArgumentParser(description="Dry run: simulated poses -> robot commands (no robots). "
                                 "For real dogs use: python -m chase.live")
    ap.add_argument("--prey", default="fly")
    ap.add_argument("--hunter", default="fly")
    ap.add_argument("--seconds", type=float, default=30)
    a = ap.parse_args()
    _dry(PreyController(a.prey), HunterController(a.hunter), a.seconds)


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
