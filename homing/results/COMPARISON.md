# Fly navigator vs other visual homing models: cost and benchmark

Energy figures are estimates (method in `homing/report.py`): host = measured CPU time x 10 W; MCU = ESP32-S3-class chip on the dog, MACs x 0.5 nJ (ORB: host cycles re-timed at 240 MHz). Locomotion = return time x 6 W.

| Navigator | Params (trained) | Training data | Memory | MACs / look | ms / look (host) | Host energy / look | MCU time / look | MCU energy / look | Compute energy / homing run (MCU) | Walking energy / homing run |
|---|---|---|---|---|---|---|---|---|---|---|
| Fly (FlyWire) | 7,002 (6) | none (one 360 deg look-around at home) | 161 kB | 6.9e+04 | 0.32 | 3.17 mJ | 0.3 ms | 0.0346 mJ | 0.0033 J | 112 J |
| ORB snapshot | 0 (0) | none (stores home frames) | 362 kB | - | 6.53 | 65.33 mJ | 81.7 ms | 9.8 mJ | 0.99 J | 127 J |
| MobileNetV2 | 3,500,000 (3,500,000) | ImageNet (1.28 M labelled images) + home frames | 14.1 MB | 3e+08 | 5.10 | 50.97 mJ | 1250.0 ms | 150 mJ | 14.3 J | 105 J |
| Dead reckoning | 0 (0) | none | 64 B | 0 | 0.00 | 0.00 mJ | 0.0 ms | 0 mJ | 0 J | 101 J |

Fly params: ring->EPG synapse counts and the EPG recurrence come from FlyWire (not trained); 6 hand-set scalars (attractor gain, inhibition, time constant, visual gain, ring sparsity, learning rate).

## Homing benchmark (30 trials per cell)

Success = stops within 0.20 m of home. Path efficiency = straight-line distance / walked distance on the way back (successful runs).

### Success rate (median final distance)

| Scenario | Fly (FlyWire) | ORB snapshot | MobileNetV2 | Dead reckoning |
|---|---|---|---|---|
| 160x120 camera, normal | 73% (0.11 m) | 83% (0.10 m) | 90% (0.08 m) | 60% (0.17 m) |
| 80x60 camera | 70% (0.15 m) | 67% (0.12 m) | 90% (0.10 m) | 57% (0.18 m) |
| 40x30 camera | 63% (0.16 m) | 53% (0.16 m) | 93% (0.11 m) | 53% (0.18 m) |
| 20x15 camera | 60% (0.15 m) | 63% (0.16 m) | 73% (0.13 m) | 63% (0.16 m) |
| camera covered after 'remember home' | 63% (0.16 m) | 63% (0.16 m) | 63% (0.16 m) | 63% (0.16 m) |
| picked up and spun 180 deg mid-trip | 10% (0.89 m) | 60% (0.14 m) | 47% (0.23 m) | 3% (0.82 m) |
| gyro bias 3 deg/s (uncalibrated IMU) | 30% (0.26 m) | 37% (0.28 m) | 57% (0.17 m) | 0% (1.08 m) |
| Petoi vision module (card detections only) | 90% (0.08 m) | n/a | n/a | 67% (0.16 m) |

### Nominal camera: other measures

| Navigator | Heading error after trip (deg) | PI error (m) | Path efficiency | Return time (s) | Looks / run |
|---|---|---|---|---|---|
| Fly (FlyWire) | 12.3 | 0.21 | 0.99 | 19 | 94 |
| ORB snapshot | 9.2 | 0.14 | 0.98 | 21 | 102 |
| MobileNetV2 | 8.7 | 0.15 | 0.98 | 18 | 95 |
| Dead reckoning | 14.1 | 0.22 | 1.00 | 17 | 92 |

### Connectome controls (same everything, one change)

| Variant | Success nominal | Success gyro drift | Heading error nominal (deg) |
|---|---|---|---|
| Fly navigator (FlyWire) | 73% | 30% | 12 |
| Variant: raw (unsymmetrised) EPG matrix | 0% | 3% | 72 |
| Control: ring->EPG synapses shuffled | 70% | 40% | 13 |
| Control: EPG recurrence shuffled | 3% | 3% | 61 |
| Control: EPG ring order shuffled | 7% | 3% | 60 |
| Fly, camera ignored (PI only) | 60% | 0% | 14 |
