# 🪰🐕 Fly-brain Guide Dog: detecting approaching obstacles with a fruit-fly visual circuit

This code copies the visual circuit a fruit fly uses to escape approaching objects (T4/T5 → LPLC2 → Giant Fiber).
It picks out **only things moving toward the camera** and makes a Petoi Bittle robot dog stop or step aside.

- Runs on a laptop webcam right now. On hackathon day, switch the source to the ESP32-S3 camera URL.
- Everything can be tested with **synthetic video**, no camera or robot needed.
- Baselines for comparison: frame differencing and a MobileNet object detector. The benchmark writes a numbers table as CSV/Markdown.

---

## 1. Install (5 minutes)

Requires Python 3.9+. Open Terminal (Mac) or PowerShell (Windows) and go to this folder.

### Mac
```bash
cd flybrainhack
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt          # numpy, opencv, pyserial
python tests/selftest.py                 # OK if it prints SELFTEST PASSED
```
- The first time you use the webcam, allow Terminal (or VS Code) under **System Settings → Privacy & Security → Camera**, then restart the terminal.

### Windows
```powershell
cd flybrainhack
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python tests\selftest.py
```
- If `activate` fails with "running scripts is disabled", run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.

### (Optional) MobileNet baseline + connectome loader
```bash
pip install -r requirements-ml.txt       # torch, torchvision, pandas, bleak (large, 1-2 GB)
```
- Works as-is on Mac (Apple Silicon) and Windows. The first run downloads MobileNet weights (~14 MB), so **run it once before the hackathon**:
  `python benchmark.py --synthetic --seeds 1 --detectors mobilenet`

---

## 2. Try it without hardware

```bash
# 1) Live demo on synthetic video (no camera). q = quit
python live.py --source synthetic:all

# 2) Live demo on the laptop webcam. Move a hand or ball straight toward the camera
python live.py --source 0

# 3) Compare with the baseline
python live.py --source 0 --detector framediff

# 4) Numbers table (45 synthetic clips x 4 detectors)
python benchmark.py --synthetic --detectors fly,fly_noego,fly_noinh,framediff
```

Reading the display:
- **Cyan arrows**: T4/T5 motion detector output (after removing the robot's own body motion)
- **Red circles**: LPLC2 units. Bigger and brighter = expansion detected at that spot
- **Right bar (GF)**: Giant Fiber membrane potential. Crossing the yellow line (threshold) shows `DANGER from left/center/right`
- `robot: ...` at the bottom: the command sent to the robot (default is dry-run, which only prints to the terminal)

Keys: `q` quit, `space` toggle ground truth ("a real threat is happening now", written to the log), `r` robot on/off, `p` pause.
Every frame is saved to `logs/live_*.csv` with latency and detection.

`demo/fly_vs_framediff.mp4` shows the fly circuit (left) and frame differencing (right) side by side.

---

## 3. Circuit structure, and what comes from the real fly

```
camera → [retina/lamina] 64x48 grayscale, split into brightening (ON) / darkening (OFF)
       → [T4 (ON), T5 (OFF)] Reichardt motion detectors, right/left/up/down = the 4 lobula plate layers
       → [HS/VS wide-field cells] estimate whole-field motion (translation, rotation, zoom) and subtract it
                                  = removes the robot's own shaking
       → [LPLC2] each unit collects OUTWARD motion in the 4 quadrants of its receptive field
                 (AND-like: needs all 4 directions to respond)
                 + [LPi] inward motion in the same quadrant inhibits it
                   → ignores objects passing sideways and objects moving away
       → [LC4] dark regions growing quickly
       → [Giant Fiber (DNp01)] integrates LPLC2 + LC4, threshold → DANGER + direction (left/center/right)
       → Bittle: threat on left → step right, threat on right → step left, head-on → stop
```

### Honestly: what comes from the connectome vs. what is hand-set

| Part | Source |
|---|---|
| **Circuit structure** (which cell types connect to which: T4/T5 4 layers → LPLC2 quadrants, LPi inhibition, LPLC2 and LC4 → Giant Fiber) | Wiring from fruit-fly research (Klapoetke et al. 2017 Nature, Ache et al. 2019, FlyWire connectome) |
| **4 weight groups** (`layer_w` per-layer input ratio, `inh_w` inhibition strength, `gf_w_lplc2`/`gf_w_lc4` GF input ratio) | Computed from **real FlyWire synapse counts** if `connectome_weights.json` exists; otherwise hand-set defaults |
| Time constants, thresholds, resolution, receptive field size, ego-motion suppression strength | **Hand-tuned** (on synthetic video) |
| Simulating thousands of individual neurons 1:1 | **Not done**. The model is compressed to the cell-TYPE level |

The defaults currently in the code are **hand-set** (`weights_source: hand-coded`). To use real connectome numbers:

1. Sign in to https://codex.flywire.ai with a Google account → Download (FAFB dataset):
   `consolidated_cell_types.csv.gz` and `connections_princeton.csv.gz` (the connections file is large, allow time)
2. `pip install pandas`, then
   ```bash
   python -m flydog.connectome --types consolidated_cell_types.csv.gz --connections connections_princeton.csv.gz
   ```
3. This writes `connectome_weights.json`, which the `fly` detector then uses automatically. `fly_hand` keeps the hand-set weights.
   → Add `--detectors fly,fly_hand,...` to the benchmark to get a "connectome weights vs hand weights" comparison.
   You may need to re-tune the threshold after the weights change (see section 6).

The loader has only been tested on a fake mini dataset. If the real files use different column names, the error message lists the actual columns; add them to the `_pick(...)` candidates in `flydog/connectome.py`.

---

## 4. Benchmark (numbers table for the presentation)

```bash
python benchmark.py --synthetic                                    # synthetic video
python benchmark.py --clips clips                                   # your own recorded clips
python benchmark.py --synthetic --clips clips --detectors fly,fly_noego,fly_noinh,framediff,mobilenet
```
Output: `results/trials_*.csv` (one row per clip x detector), `results/summary_*.csv`, `results/summary_*.md` (table ready to paste into slides).

| Metric | Meaning |
|---|---|
| hit_rate | share of threat clips where the alarm fired |
| false_alarm_rate | share of safe clips (passing sideways, moving away, body shake, walking forward, static) where the alarm fired |
| mean_warning_ms | how many ms **before** collision the alarm fired (higher is better) |
| direction_acc | share where left/center/right was correct |
| latency_ms, fps | processing time per frame |
| params | number of tunable parameters |

### Current synthetic results (5 seeds, measured on a cloud CPU)

| detector | hit_rate | false_alarm_rate | mean_warning_ms | direction_acc | latency_ms | params |
|---|---|---|---|---|---|---|
| **fly** (full circuit) | 20/20 | **0/25** | 455 | **20/20** | 0.9 | 21 |
| fly_noego (ego-motion suppression off) | 20/20 | 1/25 | 527 | 19/20 | 1.0 | 21 |
| fly_noinh (LPi inhibition off) | 20/20 | 5/25 | 525 | 20/20 | 1.0 | 21 |
| framediff (frame differencing) | 20/20 | 10/25 | 563 | 15/20 | 0.1 | 3 |
| mobilenet (SSDLite-MobileNetV3) | measure on the day | | | | ~45 here | 3,440,060 |

How to read it: the fly circuit alarms about 0.1 s later but with **zero false alarms**. Frame differencing also fires when the robot shakes or an object moves away.
`fly_noinh` false-alarms on receding objects, which shows that **the LPi inhibitory wiring actually does work**.

⚠️ Caveat: thresholds were tuned on this synthetic video, so synthetic results favor the fly circuit. **Include results from real camera clips in the presentation.**
MobileNet pretrained weights could not be downloaded in the test environment, so only its speed was checked (accuracy not measured).

### Recording real clips
```bash
python record.py --label loom --source <camera>        # ball rolling, person walking toward it. r = start/stop, c = mark the moment of impact
python record.py --label loom_left --source <camera>   # approaching from the left (includes direction ground truth)
python record.py --label none --source <camera>        # passing sideways, moving away, robot walking only
```
Ground truth is written to `clips/labels.csv` automatically. About 10 threat clips + 10 safe clips make a convincing table.

---

## 5. Hardware setup

### ESP32-S3 camera (Seeed XIAO ESP32S3 Sense)
1. Arduino IDE → Boards Manager: install **esp32 by Espressif** → board: **XIAO_ESP32S3**, Tools → PSRAM: **OPI PSRAM**
2. Open File → Examples → ESP32 → Camera → **CameraWebServer**
3. Set the camera model to `CAMERA_MODEL_XIAO_ESP32S3` (`#define` in `board_config.h` or at the top of the .ino), and fill in `ssid`/`password`
4. Upload → the Serial Monitor (115200) prints the IP → open `http://<IP>` in a browser and set resolution to **QVGA (320x240)**
5. ```bash
   python live.py --source http://<IP>:81/stream
   ```
- The laptop and ESP32 must be on the **same 2.4 GHz WiFi**. If the venue WiFi blocks device-to-device traffic, use a **phone hotspot**.
- The code always grabs only the newest frame, so latency does not pile up on slow WiFi.
- To test this path without a camera: `python tests/fake_esp32_stream.py`, then `python live.py --source http://127.0.0.1:8081/stream`

### Bittle
```bash
python live.py --source http://<IP>:81/stream --robot dry                # dry-run first: only prints commands
python live.py --source http://<IP>:81/stream --robot serial             # USB cable (port auto-detected)
python live.py --source ... --robot serial --port /dev/cu.usbserial-XXXX # set the port manually on Mac
python live.py --source ... --robot serial --port COM5                   # Windows
```
- Commands sent (Petoi serial protocol, 115200 baud): `kbalance` stand still, `kwkL`/`kwkR` walk left/right (auto-stops after 1.2 s), `kbk` back.
- Policy: threat on left → step right, on right → step left, head-on → stop immediately. 2 s cooldown between reactions. Change it in `react()` in `flydog/bittle.py`.
- If no port shows up, you may need the USB adapter driver (CH340). Check the connection works in the Petoi Desktop App first.
- If a paired Bluetooth dongle shows up as a serial port, pass that port to `--port`. The `--robot ble` mode (bleak) is **untested**. USB is the safest choice on the day.

---

## 6. Tuning (when it's too sensitive or too dull on a real camera)

`FlyParams` in `flydog/fly_circuit.py`:
- `gf_threshold` (default 0.012): raise it if there are many false alarms, lower it if it misses things. Tune while watching the GF bar and the yellow line.
- `ego_gain` (30): raise it if the robot's walking causes false alarms.
- `inh_w` (0.8): raise it if it reacts to people passing sideways.
- `lplc2_radius` (8): lower it to catch small, distant objects earlier.

---

## 7. Suggested hackathon schedule (11 AM - 4 PM)

| Time | Task |
|---|---|
| 11:00-11:45 | Flash ESP32 camera firmware, check the stream with `live.py` |
| 11:45-12:30 | Connect Bittle over USB, check `kbalance`/`kwkL` with `--robot dry` → `--robot serial` |
| 12:30-13:30 | Tape the camera to the head, tune `gf_threshold` and `ego_gain` in the real environment |
| 13:30-14:30 | Record 10+ threat and 10+ safe clips with `record.py` → run `benchmark.py` to build the table |
| 14:30-15:30 | Full demo rehearsal (roll a ball → robot dodges), record video |
| 15:30-16:00 | Slides: circuit diagram + numbers table + honest connectome sourcing |

### About the "runs on a device" requirement
The current setup is **camera (ESP32) → WiFi → compute on laptop → robot**. The fly circuit runs at 64x48 with 21 parameters, about 1 ms per frame on a laptop,
so it is small enough to port to the ESP32-S3 in C (MobileNet has 3.4 million parameters). It has not been ported yet; decide based on the judging criteria.

### If there's time left (optional)
- **CPG gait**: oscillator-based walking instead of Bittle's built-in gait (`m` joint commands)
- **One-shot learning**: show a specific object (e.g. a bicycle) once and react more strongly to it

---

## File layout

```
flydog/
  fly_circuit.py   fly circuit (T4/T5, ego-motion suppression, LPLC2, LPi, LC4, Giant Fiber)
  connectome.py    FlyWire Codex files → connectome_weights.json
  baselines.py     frame differencing, MobileNet, detector selection (make_detector)
  sources.py       webcam / ESP32 MJPEG / video file / synthetic sources
  synthetic.py     synthetic test scenes (approach left/center/right, shake, passing sideways, receding, walking forward ...)
  bittle.py        Bittle controller (dry / serial / ble)
  viz.py           arrows, LPLC2 and GF bar visualization
live.py            live demo + robot + CSV log
record.py          record clips for the benchmark
benchmark.py       compare detectors → CSV + Markdown table
tests/selftest.py  check it works without a camera
tests/fake_esp32_stream.py  fake ESP32 camera server
demo/              synthetic demo video (fly vs frame differencing)
```

Detector names: `fly`, `fly_hand` (force hand weights), `fly_noego` (ego-motion suppression off), `fly_noinh` (LPi inhibition off), `framediff`, `mobilenet`.

## Troubleshooting
- `ModuleNotFoundError: cv2` → make sure the virtual environment is active (`source .venv/bin/activate`), then `pip install -r requirements.txt`
- Black webcam image → try `--source 1`, check Mac camera permission
- ESP32 stream says `no frame` → first check `http://<IP>:81/stream` opens in a browser. Close any other browser tab showing the stream (the ESP32 allows one client at a time)
- No display available → `--no-window --save-video out.mp4`
