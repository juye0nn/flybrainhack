# 🪰 Fly-brain looming detector

A small camera-based detector modeled on the fruit fly's escape circuit (T4/T5 → LPLC2 → Giant Fiber).
It fires only for things **moving toward the camera** (looming), ignores objects passing sideways or moving away,
and suppresses the camera's own shaking. Output per frame: `danger` (yes/no), `direction` (left/center/right) and a score.

Runs on a laptop CPU at about 1 ms per frame (64x48 internal resolution, 21 tunable parameters).

## Install

Requires Python 3.9+.

**Mac**
```bash
cd flybrainhack
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt          # numpy, opencv-python
python tests/selftest.py                 # should print SELFTEST PASSED
```
The first time you use the webcam, allow Terminal (or VS Code) under System Settings → Privacy & Security → Camera, then restart the terminal.

**Windows**
```powershell
cd flybrainhack
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python tests\selftest.py
```
If `activate` fails with "running scripts is disabled", run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.

## Run the live demo

```bash
python live.py --source synthetic:all                    # built-in synthetic scenes, no camera needed
python live.py --source 0                                # laptop webcam (try 1 if 0 is black)
python live.py --source http://<camera-ip>:81/stream     # MJPEG stream over WiFi (e.g. ESP32 CameraWebServer)
python live.py --source clip.mp4                         # video file
python live.py --source 0 --threshold 0.02               # less sensitive
python live.py --source 0 --no-window --save-video out.mp4   # headless
```

On screen:
- **Cyan arrows**: T4/T5 motion after the camera's own motion is removed
- **Red circles**: LPLC2 units; bigger and brighter means expansion is detected there
- **Right bar (GF)**: Giant Fiber activity. Crossing the yellow threshold line shows `DANGER from left/center/right`

Keys: `q` quit, `space` toggle "a real threat is happening now" (ground-truth column in the log), `p` pause.
Every frame is logged to `logs/live_fly_*.csv` (latency, danger, direction, score, ground truth).

## Use it in your own code

```python
import cv2
from flydog.fly_circuit import FlyLoomingDetector, FlyParams

det = FlyLoomingDetector(FlyParams(gf_threshold=0.012))
cap = cv2.VideoCapture(0)
while True:
    ok, frame = cap.read()            # any BGR frame; ~320 px wide works well
    if not ok:
        break
    d = det.process(frame)
    if d.danger:
        print("looming from", d.direction, "score", round(d.score, 3))
```
`d.debug` holds the internals (motion field `vx`/`vy`, LPLC2 activity, ego-motion estimate) if you want to draw or log them.
`flydog.sources.open_source("0" | "http://..." | "file.mp4" | "synthetic:loom_left")` gives you the same sources `live.py` uses.

## How it works

```
camera → [retina/lamina] 64x48 grayscale, split into brightening (ON) / darkening (OFF)
       → [T4 (ON), T5 (OFF)] Reichardt motion detectors, right/left/up/down = the 4 lobula plate layers
       → [HS/VS wide-field cells] estimate whole-field motion (translation, rotation, zoom) and subtract it
       → [LPLC2] each unit sums OUTWARD motion in the 4 quadrants of its receptive field (AND-like)
                 + [LPi] inward motion in the same quadrant inhibits it
       → [LC4] dark regions growing quickly
       → [Giant Fiber (DNp01)] integrates LPLC2 + LC4, threshold → danger + direction
```

### What comes from the fly, and what is hand-set

| Part | Source |
|---|---|
| Circuit structure (T4/T5 layers → LPLC2 quadrants, LPi inhibition, LPLC2 and LC4 → Giant Fiber) | Fruit-fly research (Klapoetke et al. 2017, Ache et al. 2019, FlyWire connectome) |
| 4 weight groups (`layer_w`, `inh_w`, `gf_w_lplc2`, `gf_w_lc4`) | Real FlyWire synapse counts if `connectome_weights.json` exists; otherwise hand-set defaults |
| Time constants, thresholds, resolution, receptive field size, ego-motion suppression | Hand-tuned on the synthetic scenes |
| Individual neurons | Not simulated 1:1; the model works at the cell-type level |

The defaults in the code are hand-set. To use real connectome numbers:
1. Sign in at https://codex.flywire.ai → Download (FAFB): `consolidated_cell_types.csv.gz` and `connections_princeton.csv.gz`
2. ```bash
   pip install pandas
   python -m flydog.connectome --types consolidated_cell_types.csv.gz --connections connections_princeton.csv.gz
   ```
3. This writes `connectome_weights.json`; the detector loads it automatically (the startup line prints which weights are in use).
   Re-check the threshold afterwards.

The loader has only been tested on a fake mini dataset. If the real files use other column names, the error lists the actual columns; add them to the `_pick(...)` candidates in `flydog/connectome.py`.

## Tuning

`FlyParams` in `flydog/fly_circuit.py`:
- `gf_threshold` (0.012): raise for fewer false alarms, lower to catch more. Watch the GF bar against the yellow line.
- `ego_gain` (30): raise if a moving or shaking camera causes false alarms.
- `inh_w` (0.8): raise if it reacts to things passing sideways.
- `lplc2_radius` (8): lower to catch small, distant objects earlier.

## Files

```
flydog/
  fly_circuit.py   the detector (T4/T5, ego-motion suppression, LPLC2, LPi, LC4, Giant Fiber)
  connectome.py    FlyWire Codex files → connectome_weights.json
  sources.py       webcam / MJPEG stream / video file / synthetic sources
  synthetic.py     synthetic test scenes (approach left/center/right, shake, passing, receding, forward motion)
  viz.py           arrows, LPLC2 circles and GF bar
  base.py          Detection result type
live.py            live demo + CSV log
tests/selftest.py  checks the detector on the synthetic scenes
```

## Troubleshooting
- `ModuleNotFoundError: cv2` → activate the virtual environment, then `pip install -r requirements.txt`
- Black webcam image → try `--source 1`, check camera permission
- Stream says `no frame` → check the stream URL opens in a browser, and close other tabs viewing it (ESP32 cameras allow one client)
