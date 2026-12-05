# Fly-brain robot dog: visual homing with the FlyWire connectome

Berkeley fly connectome hackathon. A Petoi Bittle robot dog remembers where home is, walks
(or is carried) away, and finds its way back with a model of the fruit fly's navigation
circuits wired from the FlyWire connectome (v783). Compared against ORB image matching,
a MobileNetV2 neural net and plain dead reckoning, in simulation, plus code for the real dog.

![same trial, four brains](homing/results/sidebyside_gyro_drift_s27.gif)

## Results in one page

**The fly model** (`homing/fly.py`): 107 visual ring neurons -> 47 EPG compass neurons (FlyWire
synapse counts; ring neurons are 53% of EPG input) -> EPG ring attractor whose recurrence is the
connectome's EPG->PEN->EPG and EPG->Delta7->EPG loops, shifted by the IMU and anchored by vision
-> path integration (PFN/hDelta-style home vector) -> one-shot home view memory.

**Homing success** (sim, 30 trials each, success = stops within 0.20 m of home):

| Condition | Fly (FlyWire) | ORB snapshot | MobileNetV2 | Dead reckoning |
|---|---|---|---|---|
| Normal 160x120 camera | 73% | 83% | **90%** | 60% |
| 40x30 camera | 63% | 53% | **93%** | 53% |
| 20x15 camera | 60% | 63% | **73%** | 63% |
| Petoi vision module (detections only, no image) | **90%** | can't run | can't run | 67% |
| Gyro bias 3 deg/s | 30% | 37% | **57%** | 0% |
| Picked up and spun 180 deg | 10% | **60%** | 47% | 3% |
| Camera covered | 63% | 63% | 63% | 63% |

**Cost** (per look):

| | Fly | ORB | MobileNetV2 |
|---|---|---|---|
| Compute, measured on a PC | **0.4 ms** | 6.5 ms | 5.3 ms |
| Estimated on the dog's ESP32-S3 | **0.3 ms, 0.035 mJ** | ~80 ms, ~10 mJ | ~1.25 s, ~150 mJ |
| Memory incl. model | 161 kB | 362 kB | 14 MB |
| Trained parameters / training data | 6 hand-set scalars, none | 0, none | 3.5 M, 1.28 M ImageNet images |

Energy is an estimate (operation counts x energy per operation; method in `homing/report.py`).

**Does the connectome matter?** Shuffling the EPG compass wiring (same weights, random partners)
drops homing from 73% to 3%; keeping the wiring but shuffling the ring order drops it to 7%.
Shuffling the ring-neuron -> EPG synapses changes nothing (70%), so that part is not what helps.

**Honest summary:** the fly model beats dead reckoning whenever it can see, runs ~300x (vs ORB) to
~4000x (vs MobileNetV2) cheaper with no training, and is the only vision model that works with the
detection-only Petoi vision module. With a good camera, after being spun, or with a badly biased gyro,
MobileNetV2 and ORB home more often. All numbers are from a simplified simulator; the real-dog
script is ready but not yet tested on hardware.

Details: [homing/README.md](homing/README.md), [homing/results/COMPARISON.md](homing/results/COMPARISON.md),
charts in [homing/results/](homing/results/).

## Run it

```bash
pip install -r requirements.txt
git clone https://github.com/Neuraffica/flybrain starter-kit      # only for the real or mock dog

python -m homing.live --dry-run --script hmg --gif   # simulated dog: remember home, wander, go home
python -m homing.bench                               # full benchmark (~5 min)
python -m homing.report                              # charts + cost table
python -m homing.sidebyside --seed 23                # side-by-side GIF

# real dog: h = remember home, m = wander, g = go home, q = quit
python -m homing.live --port /dev/cu.usbserial-XXXX --cam http://<xiao-ip>/capture --gif
```

Each "go home" logs a CSV row and draws a map of the way home (`logs/runs/<time>/map.png`).

## Also in this repo

`chase/`: an earlier idea, fly prey (looming-escape circuit) vs fly hunter (pursuit circuit)
robot-dog chase, with its own benchmark ([chase/README.md](chase/README.md)).

Data: FlyWire connectome v783, CC BY 4.0 (Dorkenwald et al. 2024; Schlegel et al. 2024;
Eckstein et al. 2024). Starter kit: Neuraffica/flybrain (noncommercial license, not copied here).

## Hybrid: the fly circuit as a gatekeeper for a big vision model

`homing/hybrid.py` (separate module, the navigators above are unchanged). The fly navigator runs
on every look (~0.035 mJ) and only wakes MobileNetV2 (~150 mJ/look) or ORB (~10 mJ/look) when the
fly itself is unsure: a gyro spike above 150 deg/s (picked up / spun), a few looks in a row with a
weak visual compass signal, or the fly's visual heading disagreeing with its compass. The big
model's heading estimate then re-anchors the fly's EPG bump, and path integration continues from
the corrected heading. (MobileNetV2 = a small ImageNet-trained image network, here used to turn
each camera frame into a "place fingerprint" compared to the frames stored at home.)

Sim, 30 trials per condition, mean over normal / 40x30 / gyro drift / spun / covered camera.
Energy = estimated ESP32-S3 compute per trip, after the one-time "remember home" scan (which costs
MobileNetV2 and the hybrid the same ~4.4 J once):

| | Success (mean) | Big model runs on | Energy / trip | Spun 180 deg |
|---|---|---|---|---|
| Fly only | 48% | 0% | 0.002 J | 10% |
| MobileNetV2 only | 70% | 100% | 9.4 J | 47% |
| ORB only | 59% | 100% | 0.68 J | 60% |
| **Fly + ORB hybrid** | **71%** | 16% of looks | **0.10 J** | **97%** |
| Fly + MobileNetV2 hybrid (default gate) | 65% | 16% | 1.5 J | 90% |
| Fly + MobileNetV2 hybrid (eager gate) | 71% | 36% | 3.4 J | 93% |

![hybrid energy vs success](homing/results/chart_hybrid.png)

**Honest summary:** the fly-gated ORB hybrid matches MobileNetV2-only's average success at
~1/90 of its compute energy per trip, and the kidnap trigger fixes the fly's worst case (spun:
10% -> 90-97%, better than either big model alone). It does not beat MobileNetV2 everywhere:
with a good camera (MobileNetV2 90% vs hybrids 70-87%) and with a biased gyro (57% vs 33-43%)
the always-on network still homes more often. Getting MobileNetV2-level average success with
MobileNetV2 as the fallback needs the eager gate, which saves ~2/3 of its energy, not 9/10.
Full tables and the gate sweep: [homing/results/HYBRID.md](homing/results/HYBRID.md).

**On the real dog** the Petoi Grove Vision AI V2 module outputs only detection boxes, so
MobileNetV2/ORB cannot run on it. `SweepHybrid` is the module-compatible version: when the fly
gate detects a kidnap, the dog turns a full circle and re-anchors its compass from the
landmark bearings vs. the home scan. Spun 180 deg: fly only 3% -> **93%** with one sweep
(~8 s of turning, ~50 J of servo energy); no change in the normal case (90%, no sweeps).
Sweeping on every weak-compass signal too helps gyro drift (40% -> 63%) but costs ~3.6 sweeps
per run and hurts the spun case. Table: [homing/results/HYBRID_CARDS.md](homing/results/HYBRID_CARDS.md).

```bash
python -m homing.hybrid_bench            # hybrid table + gate sweep + chart (~9 min, 4 cores)
python -m homing.hybrid_bench --cards    # vision-module variant (~3 min)
```
