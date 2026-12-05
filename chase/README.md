# Fly vs. Hunter: a robot-dog chase with fly brains

A top-down 2D simulation of two hand-sized robot dogs (Petoi Bittle scale, 2.5 x 2.5 m arena).

- **Prey** escapes with the fruit fly's **looming-escape circuit** (LC4 + LPLC2 -> giant fiber DNp01,
  351 neurons, FlyWire v783 wiring, from the Neuraffica starter kit). It sees through a 1D panoramic
  eye (110 pixels, 330 deg, blind spot behind). The circuit decides *when* to escape and *which side*
  the threat is on; the dog then runs a skill: turn in place away from the threat, then trot.
- **Hunter** chases with the male fly's **courtship-pursuit circuit** (LC10a -> AOTU019/AOTU025 -> DNa02,
  265 neurons, also from the kit), which turns the prey's bearing into a steering command.

The dog moves in discrete skills with a 0.3 s gait-switch delay (walk 0.10 m/s, turn in place,
trot 0.30 m/s; hunter 0.15 m/s), so detection latency is reported separately from movement.

## Run it

```bash
cd flybrainhack
git clone https://github.com/Neuraffica/flybrain starter-kit     # skip if starter-kit/ is already there
pip install numpy matplotlib pillow
python -m chase.play                                   # watch fly prey vs fly hunter
python -m chase.play --prey framediff --hunter stealth --seed 3
python -m chase.play --save chase.gif                  # save a GIF instead
python -m chase.bench                                  # full benchmark, ~2 min on 4 cores
python -m chase.bench --trials 6 --calib 4             # quick check
python -m chase.cnn                                    # retrain the CNN baseline (~40 s)
python -m chase.robot --dry-run                        # robot command stream from simulated poses
```

The kit is found automatically in `flybrainhack/starter-kit`, `../flybrain`, or `$FLYBRAIN_KIT`.
It is not copied into this repo (its license is noncommercial).

Prey brains: `fly`, `fly_rewired`, `size_rate`, `framediff`, `cnn`, `null`.
Hunter brains: `fly`, `fly_rewired`, `proportional`, `stealth`.

## Benchmark (40 test trials per row, 30 s each; full table in [results/RESULTS.md](results/RESULTS.md))

Prey brains against the fly-pursuit hunter (same image, body, skills and test seeds for all;
each detector gets one scalar tuned on separate calibration seeds):

| Prey brain | Survival (s) | False alarms / min | Latency (s) | Side correct | Neurons / params | ms / step |
|---|---|---|---|---|---|---|
| **Fly escape circuit (connectome)** | **17.1 ± 0.5** | 2.3 | **0.47** | 98% | 351 / 12 | 0.12 |
| Fly circuit, rewired connectome | 11.1 ± 0.5 | 0.0 | 2.28 (15% detected) | 40% | 351 / 12 | 0.11 |
| Small CNN (651 weights) | 16.8 ± 0.5 | **0.2** | 0.64 | 100% | 0 / 651 | 0.13 |
| Looming-rate threshold | 14.1 ± 0.4 | 7.2 | 1.14 | 99% | 0 / 1 | 0.03 |
| Frame-difference threshold | 12.6 ± 0.4 | 10.6 | 0.66 | 79% | 0 / 1 | 0.02 |
| No escape | 10.4 ± 0.5 | - | - | - | - | - |

Hunters: the fly pursuit circuit caught the fly prey in 98% of trials (proportional steering 100%,
same mean time). Its rewired control caught only 50%.

What this shows, and what it doesn't:
- The connectome wiring matters: the same circuit with rewired synapses (same neurons, same counts per
  neuron, same scalars) barely detects the hunter and survives no better than not escaping.
- The fly circuit reacts fastest (median 0.47 s from threat onset) and beats the two simple baselines
  clearly; it ties the small trained CNN on survival (17.1 vs 16.8 s), with 12 fitted scalars instead
  of 651 trained weights and no training data, but more false alarms.
- No prey reliably survives 30 s here: the arena is small and the hunter never tires.
- Stealth hunter (constant bearing, slow creep, then lunge): the fly prey still survives longest
  (23.1 s vs 17-19 s for the baselines), but escaping did not beat standing still (no-escape 20.3 s):
  turning in place makes the dog a stationary target for the lunge. That is the failure mode to show.
- The fly pursuit circuit is not better than proportional steering at this task; it is equal.

Honest limits: the eye is 1D and the "dark object" OFF channel is a simplification (the full
camera-based motion pipeline is in `flydog/fly_circuit.py`); the escape circuit's own scalars were
fitted by the kit on an IR-sensor task, not on this one; the kit's connectome compass was tried for
heading but its own benchmark shows it cannot dead-reckon, so all prey hold heading with the gyro
(`fly_compass` prey keeps it as an option).

## Files

| File | What |
|---|---|
| `world.py` | arena, physics, the prey's panoramic eye, one trial + measurements |
| `prey.py` | prey detectors (fly + baselines) and the robot-dog skill controller |
| `hunter.py` | hunter brains |
| `cnn.py` | numpy 1D CNN baseline + training (`cnn_weights.npz`) |
| `bench.py` | the benchmark, writes `results/` |
| `play.py` | animation / GIF |
| `robot.py` | hardware bridge: virtual eye from tracked poses, prey/hunter command strings, Bittle adapter (via the kit's `flybrain_edge`), dry run |
| `tracker.py` | overhead OpenCV tracker: 4-corner calibration, two colour stickers per dog -> (x, y, heading) |
| `live.py` | the live loop with real dogs, latency logging, trial CSV |
| `live_report.py` | table of the real-dog trials from `logs/trials.csv` |

## Run on real dogs

**Setup**
- A webcam fixed above the arena, looking down (the whole floor area in view). Mark the 4 arena
  corners with tape. Default arena 2.5 x 2.5 m; give yours with `--width/--height`.
- Two colour stickers on each dog (about 3 cm, matte paper): one on the head, one on the back.
  Use 4 clearly different colours, none of them on the floor. Defaults: prey blue (head) and green (back),
  hunter red (head) and yellow (back); calibration samples your real colours anyway.
- Install: `pip install numpy matplotlib pillow opencv-python pyserial bleak`, and the starter kit
  in `flybrainhack/starter-kit` as above.

**Steps**
```bash
python -m chase.tracker selftest                        # checks the tracker code (no camera)
python -m chase.tracker calibrate --cam 0 --width 2.5 --height 2.5
#   click: the 4 corners (top-left, top-right, bottom-right, bottom-left as seen in the image),
#   then prey head sticker, prey back sticker, hunter head sticker, hunter back sticker
python -m chase.tracker view --cam 0                    # arrows should follow the dogs; q quits

# dry runs, no legs moving: print the skills / use the kit's simulated robots
python -m chase.live --print-only --show
python -m chase.live --mock-dogs --show

# real dogs (USB; Bluetooth: --prey-ble [NAME] --hunter-ble [NAME])
python -m chase.live --prey fly --hunter fly --prey-port /dev/cu.usbserial-A \
    --hunter-port /dev/cu.usbserial-B --i-have-space --show --trials 5
# only the prey is a robot, the "hunter" is pushed by hand / a toy with stickers
python -m chase.live --prey fly --hunter none --prey-port /dev/cu.usbserial-A --i-have-space --show --trials 5
# the same with a baseline brain in the prey, for the comparison
python -m chase.live --prey framediff --hunter fly ... --trials 5
python -m chase.live_report                             # table -> logs/REAL_RESULTS.md
```
Ports: `ls /dev/cu.*` on Mac. In the window: `q` stops, `c` marks a catch by hand. A trial ends at
30 s (`--seconds`), when the dogs' centres are closer than `--capture-dist` (0.18 m) for 3 frames,
or on `q`/`c`. Between trials the dogs stand still and the program waits for Enter.

**What gets logged** (`logs/`, not committed): `trials.csv` (one row per trial: brains, caught,
survival, threat onset, reaction latency, distance at first trigger, false alarms, detect->send and
send->robot-echo times, camera fps, brain time), `<trial>_events.csv` (every skill sent with its
detect / send / echo times) and `<trial>_poses.csv` (both poses per frame).

**No camera yet?** `python -m chase.tracker synthvideo` renders a fake overhead video of a simulated chase,
then `python -m chase.live --mock-dogs --cam logs/synth_chase.mp4 --calib logs/synth_calib.json --show`
runs the whole loop on it (tested: detect->send about 8 ms, brain about 2 ms per frame).

Notes: the brains run at the simulator's 50 Hz on poses interpolated between camera frames, so
the sim-tuned thresholds still apply. `--quick-turn-s` sets how long the prey turns before trotting
(0.8 s default, about 120 deg in the sim; check on your dog). The kit's safety rule holds: the dogs
always lie down when the program ends.

## On the robot

`robot.py` runs the same brains on poses from a fixed overhead camera (each dog wears two colour
stickers), so no head camera is needed. Commands: prey `quick_turn_run(left|right)`, `walk_forward`;
hunter `turn_left`, `turn_right`, `walk_forward`, `trot_forward`. They map to Bittle skills
`vtL`/`vtR` (turn in place), `wkF` (walk), `trF` (trot). Tested with the kit's simulated
robot and a synthetic video only; not yet on a real dog or camera.
