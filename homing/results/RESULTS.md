# Homing benchmark (simulator)

30 trials per cell, same seeds for every navigator. Success = stops within 0.20 m of home. Outbound trip: 40 random skills. Heading error and path-integration (PI) error are measured at the end of the outbound trip (before homing).

## nominal: 160x120 camera, normal

| Navigator | Success | Final dist median (m) | Heading err (deg) | PI err (m) | Path efficiency | Return time (s) | ms / look |
|---|---|---|---|---|---|---|---|
| Fly navigator (FlyWire) | 73% | 0.11 | 12.3 | 0.21 | 0.99 | 19 | 0.36 |
| ORB snapshot matching + DR | 83% | 0.10 | 9.2 | 0.14 | 0.98 | 21 | 13.81 |
| MobileNetV2 place embedding + DR | 90% | 0.08 | 8.7 | 0.15 | 0.98 | 18 | 14.65 |
| Dead reckoning (IMU + steps) | 60% | 0.17 | 14.1 | 0.22 | 1.00 | 17 | 0.00 |
| Fly, camera ignored (PI only) | 60% | 0.17 | 14.3 | 0.22 | 1.00 | 17 | 0.00 |
| Control: ring->EPG synapses shuffled | 70% | 0.14 | 13.1 | 0.20 | 0.97 | 19 | 0.36 |
| Control: EPG recurrence shuffled | 3% | 0.92 | 61.4 | 0.98 | 0.68 | 243 | 0.34 |
| Control: EPG ring order shuffled | 7% | 0.91 | 59.6 | 0.99 | 0.79 | 242 | 0.35 |
| Variant: raw (unsymmetrised) EPG matrix | 0% | 0.95 | 72.0 | 0.75 | nan | 103 | 0.39 |

Mean outbound distance: 0.97 m

## res80: 80x60 camera

| Navigator | Success | Final dist median (m) | Heading err (deg) | PI err (m) | Path efficiency | Return time (s) | ms / look |
|---|---|---|---|---|---|---|---|
| Fly navigator (FlyWire) | 70% | 0.15 | 10.8 | 0.24 | 1.00 | 18 | 0.34 |
| ORB snapshot matching + DR | 67% | 0.12 | 12.2 | 0.21 | 0.97 | 20 | 4.32 |
| MobileNetV2 place embedding + DR | 90% | 0.10 | 10.8 | 0.19 | 1.00 | 18 | 14.88 |
| Dead reckoning (IMU + steps) | 57% | 0.18 | 13.5 | 0.27 | 1.00 | 15 | 0.00 |
| Fly, camera ignored (PI only) | 53% | 0.19 | 13.6 | 0.27 | 1.00 | 15 | 0.00 |
| Control: ring->EPG synapses shuffled | 67% | 0.16 | 10.0 | 0.20 | 1.00 | 17 | 0.32 |
| Control: EPG recurrence shuffled | 7% | 0.94 | 46.0 | 1.05 | 0.50 | 241 | 0.33 |
| Control: EPG ring order shuffled | 7% | 0.99 | 43.2 | 1.04 | 0.50 | 244 | 0.32 |
| Variant: raw (unsymmetrised) EPG matrix | 0% | 0.93 | 72.6 | 0.72 | nan | 77 | 0.38 |

Mean outbound distance: 0.96 m

## res40: 40x30 camera

| Navigator | Success | Final dist median (m) | Heading err (deg) | PI err (m) | Path efficiency | Return time (s) | ms / look |
|---|---|---|---|---|---|---|---|
| Fly navigator (FlyWire) | 63% | 0.16 | 16.0 | 0.22 | 1.00 | 18 | 0.32 |
| ORB snapshot matching + DR | 53% | 0.16 | 12.4 | 0.24 | 0.96 | 18 | 0.43 |
| MobileNetV2 place embedding + DR | 93% | 0.11 | 8.7 | 0.18 | 1.00 | 18 | 14.81 |
| Dead reckoning (IMU + steps) | 53% | 0.18 | 13.6 | 0.24 | 1.00 | 15 | 0.00 |
| Fly, camera ignored (PI only) | 57% | 0.18 | 13.5 | 0.23 | 1.00 | 16 | 0.00 |
| Control: ring->EPG synapses shuffled | 60% | 0.16 | 13.5 | 0.20 | 1.00 | 18 | 0.33 |
| Control: EPG recurrence shuffled | 3% | 0.87 | 90.9 | 1.24 | 0.00 | 247 | 0.30 |
| Control: EPG ring order shuffled | 7% | 0.89 | 90.5 | 1.25 | 0.50 | 245 | 0.30 |
| Variant: raw (unsymmetrised) EPG matrix | 0% | 0.88 | 72.7 | 0.62 | nan | 100 | 0.30 |

Mean outbound distance: 0.95 m

## res20: 20x15 camera

| Navigator | Success | Final dist median (m) | Heading err (deg) | PI err (m) | Path efficiency | Return time (s) | ms / look |
|---|---|---|---|---|---|---|---|
| Fly navigator (FlyWire) | 60% | 0.15 | 11.2 | 0.23 | 1.00 | 17 | 0.31 |
| ORB snapshot matching + DR | 63% | 0.16 | 13.0 | 0.26 | 1.00 | 16 | 0.08 |
| MobileNetV2 place embedding + DR | 73% | 0.13 | 12.7 | 0.18 | 1.00 | 17 | 14.27 |
| Dead reckoning (IMU + steps) | 63% | 0.16 | 13.0 | 0.26 | 1.00 | 16 | 0.00 |
| Fly, camera ignored (PI only) | 67% | 0.16 | 13.1 | 0.26 | 1.00 | 16 | 0.00 |
| Control: ring->EPG synapses shuffled | 63% | 0.17 | 8.3 | 0.22 | 1.00 | 17 | 0.30 |
| Control: EPG recurrence shuffled | 0% | 0.91 | 62.6 | 0.93 | nan | 244 | 0.32 |
| Control: EPG ring order shuffled | 3% | 0.91 | 62.8 | 0.95 | 1.00 | 245 | 0.32 |
| Variant: raw (unsymmetrised) EPG matrix | 0% | 0.81 | 80.2 | 0.66 | nan | 95 | 0.33 |

Mean outbound distance: 0.97 m

## covered: camera covered after 'remember home'

| Navigator | Success | Final dist median (m) | Heading err (deg) | PI err (m) | Path efficiency | Return time (s) | ms / look |
|---|---|---|---|---|---|---|---|
| Fly navigator (FlyWire) | 63% | 0.16 | 12.1 | 0.18 | 1.00 | 16 | 0.10 |
| ORB snapshot matching + DR | 63% | 0.16 | 11.9 | 0.21 | 1.00 | 16 | 0.86 |
| MobileNetV2 place embedding + DR | 63% | 0.16 | 14.0 | 0.21 | 1.00 | 16 | 5.01 |
| Dead reckoning (IMU + steps) | 63% | 0.16 | 14.0 | 0.25 | 1.00 | 16 | 0.00 |
| Fly, camera ignored (PI only) | 63% | 0.16 | 14.2 | 0.26 | 1.00 | 16 | 0.00 |
| Control: ring->EPG synapses shuffled | 63% | 0.17 | 12.6 | 0.20 | 1.00 | 16 | 0.10 |
| Control: EPG recurrence shuffled | 3% | 1.00 | 79.0 | 0.88 | 0.00 | 255 | 0.08 |
| Control: EPG ring order shuffled | 3% | 1.00 | 79.0 | 0.89 | 0.00 | 255 | 0.09 |
| Variant: raw (unsymmetrised) EPG matrix | 27% | 0.34 | 33.1 | 0.42 | 1.00 | 18 | 0.10 |

Mean outbound distance: 0.93 m

## spun: picked up and spun 180 deg mid-trip

| Navigator | Success | Final dist median (m) | Heading err (deg) | PI err (m) | Path efficiency | Return time (s) | ms / look |
|---|---|---|---|---|---|---|---|
| Fly navigator (FlyWire) | 10% | 0.89 | 99.6 | 0.77 | 0.88 | 14 | 0.35 |
| ORB snapshot matching + DR | 60% | 0.14 | 8.0 | 0.18 | 0.94 | 14 | 14.70 |
| MobileNetV2 place embedding + DR | 47% | 0.23 | 8.4 | 0.28 | 0.89 | 14 | 15.59 |
| Dead reckoning (IMU + steps) | 3% | 0.82 | 83.8 | 0.74 | 1.00 | 13 | 0.00 |
| Fly, camera ignored (PI only) | 3% | 0.82 | 83.6 | 0.74 | 1.00 | 13 | 0.00 |
| Control: ring->EPG synapses shuffled | 17% | 0.81 | 101.7 | 0.76 | 0.88 | 13 | 0.35 |
| Control: EPG recurrence shuffled | 0% | 0.59 | 54.1 | 0.84 | nan | 247 | 0.33 |
| Control: EPG ring order shuffled | 7% | 0.57 | 54.8 | 0.85 | 0.67 | 244 | 0.36 |
| Variant: raw (unsymmetrised) EPG matrix | 7% | 0.71 | 75.2 | 0.74 | 0.94 | 94 | 0.36 |

Mean outbound distance: 0.60 m

## gyro_drift: gyro bias 3 deg/s (uncalibrated IMU)

| Navigator | Success | Final dist median (m) | Heading err (deg) | PI err (m) | Path efficiency | Return time (s) | ms / look |
|---|---|---|---|---|---|---|---|
| Fly navigator (FlyWire) | 30% | 0.26 | 27.2 | 0.49 | 1.00 | 16 | 0.37 |
| ORB snapshot matching + DR | 37% | 0.28 | 19.2 | 0.41 | 0.89 | 22 | 14.46 |
| MobileNetV2 place embedding + DR | 57% | 0.17 | 26.9 | 0.44 | 1.00 | 17 | 16.16 |
| Dead reckoning (IMU + steps) | 0% | 1.08 | 124.5 | 1.20 | nan | 15 | 0.00 |
| Fly, camera ignored (PI only) | 0% | 1.10 | 124.5 | 1.20 | nan | 15 | 0.00 |
| Control: ring->EPG synapses shuffled | 40% | 0.28 | 30.6 | 0.50 | 1.00 | 16 | 0.38 |
| Control: EPG recurrence shuffled | 3% | 0.99 | 64.5 | 0.92 | 0.95 | 248 | 0.34 |
| Control: EPG ring order shuffled | 3% | 0.98 | 65.9 | 0.94 | 1.00 | 242 | 0.36 |
| Variant: raw (unsymmetrised) EPG matrix | 3% | 0.80 | 93.0 | 1.26 | 0.70 | 99 | 0.39 |

Mean outbound distance: 0.96 m

## cards: Petoi vision module (card detections only)

| Navigator | Success | Final dist median (m) | Heading err (deg) | PI err (m) | Path efficiency | Return time (s) | ms / look |
|---|---|---|---|---|---|---|---|
| Fly navigator (FlyWire) | 90% | 0.08 | 8.5 | 0.19 | 1.00 | 18 | 0.24 |
| Dead reckoning (IMU + steps) | 67% | 0.16 | 14.0 | 0.23 | 1.00 | 16 | 0.00 |
| Fly, camera ignored (PI only) | 67% | 0.16 | 14.1 | 0.24 | 1.00 | 17 | 0.00 |
| Control: ring->EPG synapses shuffled | 93% | 0.08 | 9.4 | 0.19 | 1.00 | 17 | 0.22 |
| Control: EPG recurrence shuffled | 0% | 0.91 | 69.4 | 1.18 | nan | 117 | 0.21 |
| Control: EPG ring order shuffled | 3% | 0.93 | 65.8 | 1.19 | 1.00 | 90 | 0.21 |
| Variant: raw (unsymmetrised) EPG matrix | 7% | 0.86 | 49.4 | 0.53 | 0.68 | 26 | 0.21 |

Mean outbound distance: 0.95 m
