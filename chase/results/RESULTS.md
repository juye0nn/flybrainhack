# Fly vs. Hunter: benchmark (40 test trials per row, 30 s each)

## A. Prey brains vs the fly-pursuit hunter

| Prey brain | Survival (s, mean ± sem) | Escaped all 30 s | False alarms / min | Threat detected | Latency (s, median) | Distance at first trigger (m) | Side correct | Neurons | Fitted params | ms / step |
|---|---|---|---|---|---|---|---|---|---|---|
| Fly escape circuit (connectome) | 17.1 ± 0.5 | 2% | 2.29 | 100% | 0.47 | 0.73 | 98% | 351 | 12 | 0.121 |
| Fly circuit, rewired connectome | 11.1 ± 0.5 | 0% | 0.00 | 15% | 2.28 | 0.30 | 40% | 351 | 12 | 0.110 |
| Looming-rate threshold | 14.1 ± 0.4 | 0% | 7.15 | 100% | 1.14 | 0.63 | 99% | 0 | 1 | 0.026 |
| Frame-difference threshold | 12.6 ± 0.4 | 0% | 10.57 | 100% | 0.66 | 0.72 | 79% | 0 | 1 | 0.018 |
| Small CNN (651 weights) | 16.8 ± 0.5 | 2% | 0.18 | 100% | 0.64 | 0.77 | 100% | 0 | 651 | 0.126 |
| No escape | 10.4 ± 0.5 | 0% | 0.00 | 0% | - | - | - | 0 | 0 | 0.004 |

## B. Hunter brains (capture rate within 30 s, mean time to catch)

| Hunter brain | vs fly prey: caught | vs fly prey: survival (s) | vs no-escape prey: caught | vs no-escape prey: survival (s) | Neurons | Fitted params | ms / step |
|---|---|---|---|---|---|---|---|
| Fly pursuit circuit (connectome) | 98% | 17.1 | 100% | 10.4 | 265 | 1 | 0.131 |
| Fly pursuit, rewired connectome | 50% | 25.5 | 50% | 24.3 | 265 | 1 | 0.153 |
| Proportional steering | 100% | 16.6 | 100% | 10.4 | 0 | 1 | 0.002 |
| Stealth (constant bearing, creep + lunge) | 62% | 23.1 | 57% | 20.3 | 0 | 3 | 0.002 |

## C. Stealth hunter vs every prey (the fly escape's failure mode)

| Prey brain | Survival (s) | Escaped all 30 s | Threat detected | Latency (s) |
|---|---|---|---|---|
| Fly escape circuit (connectome) | 23.1 ± 1.0 | 38% | 95% | 0.61 |
| Looming-rate threshold | 17.9 ± 0.7 | 2% | 100% | 0.90 |
| Frame-difference threshold | 17.3 ± 0.8 | 8% | 100% | 0.71 |
| Small CNN (651 weights) | 19.2 ± 0.9 | 15% | 95% | 0.71 |
| No escape | 20.3 ± 1.5 | 42% | 0% | - |

Tuned scalars (calibration seeds, not test seeds): fly size_ref=14, size_rate thr=2.0, framediff thr=0.1, cnn thr=0.5
