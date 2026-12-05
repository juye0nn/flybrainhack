"""Quick self-test of the fly detector, no camera needed:  python tests/selftest.py"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from flydog.fly_circuit import FlyLoomingDetector   # noqa: E402
from flydog.synthetic import make_scene, SCENES     # noqa: E402

ok = True
for name in SCENES:
    frames, info = make_scene(name, seed=0)
    det = FlyLoomingDetector()
    onset = info["onset_frame"] or 0
    end = (info["collision_frame"] + 2) if info["threat"] else len(frames)
    alarms = [det.process(f) for f in frames]
    early = any(a.danger for a in alarms[:onset]) if info["threat"] else False
    hit = next((a for a in alarms[onset:end] if a.danger), None)
    if info["threat"]:
        good = hit is not None and not early
        msg = f"alarm, direction={hit.direction}" if hit else "MISSED"
    else:
        good = not any(a.danger for a in alarms)
        msg = "quiet" if good else "FALSE ALARM"
    ok &= good
    print(f"{name:20s} threat={int(info['threat'])}  {msg}")
print("SELFTEST", "PASSED" if ok else "FAILED")
sys.exit(0 if ok else 1)
