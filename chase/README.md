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
| `robot.py` | hardware bridge: virtual eye from tracked poses, prey/hunter command strings, Bittle adapter (via the kit's `flybrain_edge`), overhead-tracker stub |

## On the robot

`robot.py` runs the same brains on poses from a fixed overhead camera (each dog wears two colour
stickers), so no head camera is needed. Commands: prey `quick_turn_run(left|right)`, `walk_forward`;
hunter `turn_left`, `turn_right`, `walk_forward`, `trot_forward`. They map to Bittle skills
`vtL`/`vtR` (turn in place), `wkF` (walk), `trF` (trot). The tracker is a stub, not yet tested.
