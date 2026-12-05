# Fly-brain robot dog: visual homing with the FlyWire connectome

Berkeley fly connectome hackathon. A Petoi Bittle robot dog remembers where home is, walks
(or is carried) away, and finds its way back with a model of the fruit fly's navigation
circuits wired from the FlyWire connectome (v783). Compared against ORB image matching,
a MobileNetV2 neural net and plain dead reckoning, in simulation, plus code for the real dog.

![same trial, four brains](homing/results/sidebyside_gyro_drift_s27.gif)

## Run on your computer

Needs Python 3.9+ and git. Once:

```bash
git clone https://github.com/juye0nn/flybrainhack
cd flybrainhack
bash setup.sh            # Mac / Linux   (Windows: setup.bat)
```

Every time (Windows: `.venv\Scripts\activate` instead of `source`):

```bash
source .venv/bin/activate
python run_dog.py --dry-run      # simulated dog, no hardware: should end with "map of the way home"
python run_dog.py                # real Bittle on USB + Petoi AI vision module (port found automatically)
```

**The mission** (home -> scan -> walk to the landmark -> walk back home):

```bash
python run_dog.py --dry-run --auto --target red                 # try it in the simulator first
python run_dog.py --auto --cam http://<xiao-ip>/capture --target red   # camera sees a red strap on a bottle
python run_dog.py --auto --target 39                            # vision module: landmark = class id 39
```

`--target` is the strap colour (red, orange, yellow, green, blue, purple, pink) when the eye is a
camera, or the class id when the eye is the Petoi vision module. `--stop-width 50` makes it walk
closer before turning back (default 35). Without `--auto`: press `h`, then `l`.

At the prompt: `v` = what the camera sees, `h` = remember home, `m` = wander, `g` = go home, `q` = quit.
Maps of each run: `logs/runs/<time>/map.png`.

**Control page in the browser** (buttons instead of keys): add `--ui`, then open http://localhost:8000.

```bash
python run_dog.py --dry-run --ui                       # try the buttons with the simulated dog
python run_dog.py --ui                                 # real dog + vision module
python run_dog.py --ui --cam http://<xiao-ip>/capture  # real dog + camera
```

Buttons: 1. Remember home, 2. Wander, 3. Go home, Landmark + back, Walk / Turn left / Turn right,
What do you see?, Stop (ends the current action after the step in progress), Quit. The page shows
how far the dog thinks home is and the latest map of the way home.

**Wander like a fly** (`m` / Wander): straight walking bouts of random length, then a sudden turn
of random size and side (a "saccade"), like a foraging fly. The PFN/hΔ path integrator counts
every step and turn, so the dog always knows its home vector; if it drifts farther than
`--max-radius` (default 1.5 m) the next turn is biased toward home. `--wander 30` = longer walk.

Compass choice: by default the robot uses the EPG ring built from the starter kit's FlyWire
central-complex pack (`homing/fly.py`); `--compass kit` runs the kit's own RingAttractor network,
upgraded (`homing/kit_compass.py`). In the simulator mission (3 m to the landmark and back) the
default came back to 0.30 m from home, the kit network to 1.3 m.

### What comes from the starter kit, what is ours

| Part | From | File |
|---|---|---|
| Compass network: 151 neurons (EPG, PEN_a, PEN_b, PEG, Delta7), FlyWire weights, fitted scalars | **starter kit** (`flybrain_models.compass.RingAttractor`), unchanged inside | `starter-kit/` (fetched by `setup.sh`) |
| Compass upgrade: integrate IMU yaw rate into a heading and feed it to the kit network as its cue every step; ring-neuron vision nudges that heading | ours, a subclass of the kit class | `homing/kit_compass.py` |
| Bittle serial/Bluetooth link, IMU reading, mock robot | **starter kit** (`flybrain_edge.bittle`) | `starter-kit/` |
| Ring neurons (ER1/ER2/ER4d/ER4m) -> EPG synapses from FlyWire, visual compass learning | ours | `homing/fly.py`, `homing/data/ring_epg.npz` |
| Path integration (home vector), home memory, skill controller | ours | `homing/fly.py`, `homing/agent.py` |
| Default compass: EPG ring whose recurrence is the kit pack's EPG->PEN->EPG and EPG->Delta7->EPG wiring | kit data, our dynamics | `homing/fly.py` |
| Mission: scan for the landmark, walk to it, walk home | ours | `homing/agent.py` (`visit_landmark`) |

Why the upgrade: the kit's own benchmark shows its network cannot keep heading from angular
velocity alone (85 deg error, `compass_benchmark.json`; our check: 65 deg median over 42 s of
turning), but it follows a heading cue to ~11 deg. With the upgrade (yaw rate in, nothing else)
the median error is 13 deg. In the simulator the benchmark tables below were made with our
rewrite (`--compass ours`), which held heading better (1-3 deg drift); the kit-based compass has
not been benchmarked on the full homing task.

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
