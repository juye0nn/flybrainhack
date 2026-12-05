# Fly navigator: Bittle visual homing

The robot dog remembers where home is, walks or is carried away, and finds its way back using
a model of the fruit fly's head-direction and path-integration circuits, wired from the
FlyWire connectome (v783). Simulator benchmark first, then the same code on the real Petoi Bittle.

![map of the way home](results/example_map.png)

## Run it

```bash
cd flybrainhack
pip install numpy opencv-python matplotlib pillow
git clone https://github.com/Neuraffica/flybrain starter-kit      # only needed for the real/mock dog

python -m homing.live --dry-run --script hmg --gif   # simulated dog: remember home, wander, go home
python -m homing.bench --trials 10                   # quick benchmark (~40 s)
python -m homing.bench                               # full table, 30 trials (~2 min on 4 cores)
```

Real dog (keys: `h` remember home, `m` wander, `w/a/d` walk/turn, `g` go home, `q` quit):

```bash
# XIAO ESP32S3 camera running the CameraWebServer sketch, dog on USB
python -m homing.live --port /dev/cu.usbserial-XXXX --cam http://<xiao-ip>/capture --gif
# laptop/phone webcam taped to the dog (index or stream URL)
python -m homing.live --port /dev/cu.usbserial-XXXX --cam 0
# Petoi AI vision module on the dog (detections only), Bluetooth
python -m homing.live --ble --eye module
# no robot: the kit's mock robot + webcam
python -m homing.live --mock --cam 0
# baselines with the same commands, for the comparison table
python -m homing.live --port PORT --cam URL --nav dead_reckoning
python -m homing.live --port PORT --cam URL --nav orb_snapshot
# ground truth from the overhead camera (chase/tracker.py; dog wears the "prey" stickers)
python -m chase.tracker calibrate --cam 1 --width 2.5 --height 2.5      # once
python -m homing.live --port PORT --cam URL --track-cam 1
```

Every "go home" writes:
- `logs/homing_trials.csv`: one row per trial (navigator, stop reason, decisions, duration,
  estimated and true final distance from home, ms per look). Without the tracker it asks you to
  type the distance you measured with a tape.
- `logs/homing_<trial>_steps.csv`: every decision (estimated home distance, turn, heading).
- `logs/runs/<trial>/map.png`: **the map of the way home**: estimated path (green = home scan,
  orange = trip out, blue = way back) vs the true path (black, sim or overhead tracker), the
  8 x 32 views the ring neurons got, where they were taken, and the compass bump over time.
  `replay.gif` (with `--gif`) replays it step by step; `run.npz` has all the data.

## The model (`fly.py`)

| Stage | Fly circuit | What the connectome sets |
|---|---|---|
| Eye -> ring neurons | ER1, ER2, ER4d, ER4m (107 visual ring neurons) with small receptive fields on an 8 x 32 view, mutual inhibition (top 10% fire) | which ring-neuron types, how many per side |
| Ring neurons -> EPG | GABAergic (inhibitory) synapses, Hebbian depression learns the visual compass (Fisher et al. 2019) | synapse counts of each ring neuron onto each of 47 EPGs (ring neurons are 53% of EPG input) |
| EPG ring attractor | 47 EPGs; IMU yaw shifts the bump (PEN role), views anchor it | recurrence = EPG->EPG + EPG->PEN->EPG (local excitation) + EPG->Delta7->EPG (opposite-side inhibition), EPG ring angles |
| Path integration | 8 PFN/hDelta-like columns, home vector as population vector | - (structure from the literature) |
| Home memory | ring-neuron pattern stored per heading during the home scan | - |

Controller (`agent.py`, same for all navigators): turn left/right until the home direction is
within 20 deg, walk 0.5 s, look again (only while standing), repeat; stop when the home vector
is under 10 cm. The camera is only used during pauses.

`eye.py` puts both possible eyes behind one interface: a raw frame becomes an 8 x 32 gray strip;
the Petoi vision module's detections are drawn into the same strip, so the fly model runs unchanged.

Data: `data/ring_epg.npz`, built by `build_data.py` from the FlyWire Codex tables
(CC BY 4.0; Dorkenwald et al. 2024, Schlegel et al. 2024, Eckstein et al. 2024).

## Benchmark (simulator, 30 trials per cell, same seeds for all)

6 x 6 m room, home at a random spot, 40 random skills out (~1 m), then go home.
The dog has an unknown stride factor (0.7-1.3), veer and turn-rate error, and a gyro bias.
Success = stops within 0.20 m (one body length). Full table: [results/RESULTS.md](results/RESULTS.md).

| Scenario | Fly navigator | Dead reckoning | ORB snapshot + DR |
|---|---|---|---|
| Normal 160x120 camera | 73% (0.11 m) | 60% (0.17 m) | **83% (0.10 m)** |
| Low-res 32x24 camera | **77% (0.13 m)** | 53% (0.19 m) | 53% (0.19 m), ORB finds no features |
| Petoi vision module (cards only) | **90% (0.08 m)** | 67% (0.16 m) | can't run (no image) |
| Gyro bias 3 deg/s | 30% (0.26 m) | 0% (1.08 m) | **37% (0.28 m)** |
| Camera covered after "remember" | 63% | 63% | 63% (all fall back to dead reckoning) |
| Picked up and spun 180 deg | 10% | 3% | **60%** |
| Compute per look | **0.2-0.4 ms** | 0 | 13.6 ms (~40x more) |

Success rate (median final distance from home).

What this shows, and what it doesn't:
- The fly navigator beats dead reckoning everywhere vision is available (it corrects heading drift:
  124 deg -> 27 deg heading error with a biased gyro), and beats ORB at low resolution and with the
  detection-only vision module, at ~40x less compute (small enough for the ESP32).
- ORB is better with a sharp camera, and much better after the dog is picked up and spun: the fly
  ring attractor does not jump to a far-away visual heading (the bump resists), ORB just re-matches.
- Controls: rewiring or equalising the ring->EPG synapses gives about the same results. So the
  *specific* ring->EPG counts don't matter here; what the connectome contributes is the EPG ring
  attractor (its recurrence profile) and the circuit layout. Honest limit.
- The "view matching near home" search is implemented (`view_search`) but off for the fly: the
  8 x 32 view changes too little within 0.4 m of home to localise better than path integration.
- The sim is a simplification: flat room, walls 2-4 m away, no people moving, no motion blur.
