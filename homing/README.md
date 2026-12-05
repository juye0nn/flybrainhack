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

## Benchmark: fly vs other visual homing models

```bash
python -m homing.bench                    # 9 brains x 8 conditions x 30 trials (~5 min, 4 cores)
python -m homing.report                   # charts + results/COMPARISON.md (cost, energy, controls)
python -m homing.sidebyside --seed 23     # same trial, four brains, side by side (GIF)
python -m homing.sidebyside --seed 27 --scenario gyro_drift
```

The MobileNetV2 baseline downloads the ONNX model-zoo MobileNetV2 (14 MB, Apache-2.0) on first use.

![side by side](results/sidebyside_gyro_drift_s27.gif)

Full tables: [results/COMPARISON.md](results/COMPARISON.md) and [results/RESULTS.md](results/RESULTS.md).
Charts: [success](results/chart_success.png), [resolution](results/chart_resolution.png),
[cost](results/chart_cost.png), [controls](results/chart_controls.png),
[final distance](results/chart_final_distance.png).

6 x 6 m room, home at a random spot, 40 random skills out (~1 m), then go home. The dog has an
unknown stride factor (0.7-1.3), veer and turn-rate error and a gyro bias. Success = stops within
0.20 m (one body length).

| Condition | Fly (FlyWire) | ORB snapshot + DR | MobileNetV2 + DR | Dead reckoning |
|---|---|---|---|---|
| Normal 160x120 camera | 73% | 83% | **90%** | 60% |
| 40x30 camera | 63% | 53% | **93%** | 53% |
| 20x15 camera | 60% | 63% | **73%** | 63% |
| Petoi vision module (cards only) | **90%** | can't run | can't run | 67% |
| Gyro bias 3 deg/s | 30% | 37% | **57%** | 0% |
| Picked up + spun 180 deg | 10% | **60%** | 47% | 3% |
| Camera covered | 63% | 63% | 63% | 63% |

| Cost (per look unless noted) | Fly | ORB | MobileNetV2 |
|---|---|---|---|
| Measured compute (this PC) | **0.4 ms** | 6.5 ms | 5.3 ms |
| Est. on the dog's ESP32-S3 | **0.3 ms, 0.035 mJ** | ~80 ms, ~10 mJ | ~1.25 s, ~150 mJ |
| Compute energy per homing run (ESP32 est.) | **0.003 J** | 1 J | 14 J |
| Memory incl. model | 161 kB | 362 kB | 14 MB |
| Trained parameters / training data | **6 hand-set scalars, none** | 0, none | 3.5 M, ImageNet 1.28 M images |

Energy is an estimate: MACs x 0.5 nJ for an ESP32-S3-class MCU (ORB: measured CPU time re-timed
to 240 MHz); walking home itself costs ~100 J (return time x ~6 W), so on a laptop the compute
energy of any of these is small; on the dog's own chip only the fly model runs in real time.

**Connectome controls** (one change each, everything else equal):

| Variant | Success (normal) | Success (gyro drift) |
|---|---|---|
| Fly, FlyWire EPG recurrence | 73% | 30% |
| EPG recurrence shuffled (same weights, random partners) | 3% | 3% |
| EPG ring order shuffled (true wiring, wrong ring positions) | 7% | 3% |
| Raw unsymmetrised EPG matrix (bump drifts to fixed points) | 0% | 3% |
| Ring neuron -> EPG synapses shuffled | 70% | 40% |
| Camera ignored | 60% | 0% |

What this shows, and what it doesn't:
- The connectome's EPG wiring (EPG->PEN->EPG excitation, EPG->Delta7->EPG inhibition, read along
  the ring) is what makes the compass work: shuffle it and homing collapses (73% -> 3%).
  The specific ring-neuron -> EPG counts do NOT matter here (shuffled: 70%). The ring order itself
  was inferred from connectivity in the starter kit, so that control is partly circular.
- Where the fly wins: compute and energy (~200x less than ORB, ~4000x less than MobileNetV2 on an
  MCU), no training data, and the detection-only Petoi vision module (90% vs 67% dead reckoning;
  the image-based models can't run on it). It beats dead reckoning whenever it can see.
- Where the fly loses: with a good camera MobileNetV2 and ORB home more often; after being picked
  up and spun, the ring attractor does not jump to a far-away visual heading (10% vs 60% ORB);
  with a biased gyro MobileNetV2 is better (57% vs 30%).
- The side-by-side gyro-drift GIF shows a trial where only the fly made it (seed 27); that is one
  picked trial, the table above is the average picture.
- The sim is a simplification: flat room, walls 2-4 m away, no people moving, no motion blur.
