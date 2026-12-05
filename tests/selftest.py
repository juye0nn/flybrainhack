"""Quick self-test, no camera needed:  python tests/selftest.py"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from flydog.baselines import make_detector          # noqa: E402
from flydog.synthetic import make_scene, SCENES     # noqa: E402
from benchmark import run_trial                     # noqa: E402

ok = True
for dn in ("fly", "framediff"):
    det = make_detector(dn)
    hits = fa = n_threat = n_safe = 0
    for name in SCENES:
        fr, info = make_scene(name, seed=0)
        r = run_trial(det, fr, info)
        if info["threat"]:
            n_threat += 1; hits += r["detected"]
        else:
            n_safe += 1; fa += r["false_alarm"]
    print(f"{dn:10s} hits {hits}/{n_threat}  false alarms {fa}/{n_safe}")
    if dn == "fly" and (hits < n_threat or fa > 0):
        ok = False
print("SELFTEST", "PASSED" if ok else "FAILED")
sys.exit(0 if ok else 1)
