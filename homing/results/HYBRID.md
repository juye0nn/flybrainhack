# Fly-gated hybrid: fly circuit every step, big vision model only when the fly is unsure

Simulator, 30 trials per cell, same seeds as `homing.bench`. Success = stops within 0.20 m of home. Energy = estimated ESP32-S3 compute energy (fly 0.035 mJ/look, ORB 10 mJ, MobileNetV2 150 mJ; method in `homing/report.py`).

* **Trip** = everything after the one-time "remember home" scan (outbound + return). The scan is done once per home and reused for every trip, so trip energy is the recurring cost.
* **Setup** = the scan: MobileNetV2/ORB embed ~30 home views; the hybrid stores the same snapshots, so it pays the same one-time cost (MobileNetV2 ~4.4 J, ORB ~0.3 J). Total = setup + one trip.
* **Big model on** = share of trip looks where MobileNetV2/ORB ran. Compute = measured host CPU per run.

## nominal: 160x120 camera, normal

| Navigator | Success | Final dist median (m) | Big model on (trip) | Energy / trip | Total incl. setup | Compute / run (host) |
|---|---|---|---|---|---|---|
| Fly only | 73% | 0.11 | 0% | 0.00227 J | 0.00329 J | 36 ms |
| MobileNetV2 only | 90% | 0.08 | 100% | 9.77 J | 14.3 J | 1603 ms |
| ORB only | 83% | 0.10 | 100% | 0.722 J | 1.02 J | 1612 ms |
| Hybrid fly+MobileNetV2 (default) | 70% | 0.14 | 12% | 1.22 J | 5.43 J | 621 ms |
| Hybrid fly+ORB (default) | 80% | 0.11 | 12% | 0.082 J | 0.364 J | 298 ms |

## res40: 40x30 camera

| Navigator | Success | Final dist median (m) | Big model on (trip) | Energy / trip | Total incl. setup | Compute / run (host) |
|---|---|---|---|---|---|---|
| Fly only | 63% | 0.16 | 0% | 0.00224 J | 0.00326 J | 34 ms |
| MobileNetV2 only | 93% | 0.11 | 100% | 9.66 J | 14.2 J | 1587 ms |
| ORB only | 53% | 0.16 | 100% | 0.659 J | 0.96 J | 48 ms |
| Hybrid fly+MobileNetV2 (default) | 67% | 0.15 | 14% | 1.38 J | 5.59 J | 665 ms |
| Hybrid fly+ORB (default) | 70% | 0.14 | 15% | 0.0986 J | 0.381 J | 51 ms |

## gyro_drift: gyro bias 3 deg/s (uncalibrated IMU)

| Navigator | Success | Final dist median (m) | Big model on (trip) | Energy / trip | Total incl. setup | Compute / run (host) |
|---|---|---|---|---|---|---|
| Fly only | 30% | 0.26 | 0% | 0.00222 J | 0.00328 J | 40 ms |
| MobileNetV2 only | 57% | 0.17 | 100% | 9.59 J | 14.3 J | 1578 ms |
| ORB only | 37% | 0.28 | 100% | 0.751 J | 1.06 J | 1649 ms |
| Hybrid fly+MobileNetV2 (default) | 37% | 0.24 | 13% | 1.28 J | 5.69 J | 632 ms |
| Hybrid fly+ORB (default) | 43% | 0.22 | 14% | 0.0903 J | 0.385 J | 368 ms |

## spun: picked up and spun 180 deg mid-trip

| Navigator | Success | Final dist median (m) | Big model on (trip) | Energy / trip | Total incl. setup | Compute / run (host) |
|---|---|---|---|---|---|---|
| Fly only | 10% | 0.89 | 0% | 0.00206 J | 0.00308 J | 31 ms |
| MobileNetV2 only | 47% | 0.23 | 100% | 8.7 J | 13.2 J | 1336 ms |
| ORB only | 60% | 0.14 | 100% | 0.638 J | 0.939 J | 1331 ms |
| Hybrid fly+MobileNetV2 (default) | 90% | 0.11 | 15% | 1.23 J | 5.44 J | 659 ms |
| Hybrid fly+ORB (default) | 97% | 0.09 | 15% | 0.083 J | 0.365 J | 344 ms |

## covered: camera covered after 'remember home'

| Navigator | Success | Final dist median (m) | Big model on (trip) | Energy / trip | Total incl. setup | Compute / run (host) |
|---|---|---|---|---|---|---|
| Fly only | 63% | 0.16 | 0% | 0.00216 J | 0.00317 J | 9 ms |
| MobileNetV2 only | 63% | 0.16 | 100% | 9.24 J | 13.8 J | 428 ms |
| ORB only | 63% | 0.16 | 100% | 0.616 J | 0.917 J | 82 ms |
| Hybrid fly+MobileNetV2 (default) | 63% | 0.16 | 24% | 2.22 J | 6.43 J | 429 ms |
| Hybrid fly+ORB (default) | 63% | 0.16 | 24% | 0.15 J | 0.432 J | 61 ms |

## Mean over the 5 conditions

| Navigator | Success | Big model on (trip) | Energy / trip | Total incl. setup |
|---|---|---|---|---|
| Fly only | 48% | 0% | 0.00219 J | 0.00322 J |
| MobileNetV2 only | 70% | 100% | 9.39 J | 13.9 J |
| ORB only | 59% | 100% | 0.677 J | 0.98 J |
| Hybrid fly+MobileNetV2 (default) | 65% | 16% | 1.47 J | 5.72 J |
| Hybrid fly+ORB (default) | 71% | 16% | 0.101 J | 0.385 J |
| Hybrid fly+MobileNetV2 (kidnap_only) | 65% | 0% | 0.0322 J | 4.28 J |
| Hybrid fly+MobileNetV2 (strict) | 65% | 6% | 0.516 J | 4.77 J |
| Hybrid fly+MobileNetV2 (eager) | 71% | 36% | 3.36 J | 7.61 J |
| Hybrid fly+MobileNetV2 (eager_gap10) | 71% | 37% | 3.45 J | 7.7 J |
| Hybrid fly+MobileNetV2 (gap5) | 72% | 78% | 7.77 J | 12 J |
| Hybrid fly+MobileNetV2 (gap2) | 69% | 89% | 8.94 J | 13.2 J |
| Hybrid fly+MobileNetV2 (always) | 73% | 100% | 10.2 J | 14.5 J |

Gate settings (`homing/hybrid_bench.py` GATES): kidnap_only = wake only on a gyro spike; strict / default / eager = wake after a run of looks with weak fly visual confidence or a visual-vs-compass conflict (looser thresholds = more wakes); gapN = also wake at least every N looks; always = every look.

