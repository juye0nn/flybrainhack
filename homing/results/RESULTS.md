# Homing benchmark (simulator)

30 trials per cell, same seeds for every navigator. Success = stops within 0.20 m of home. Outbound trip: 40 random skills. Heading error and path-integration (PI) error are measured at the end of the outbound trip (before homing).

## nominal: 160x120 camera, normal

| Navigator | Success | Final dist median (m) | Heading err (deg) | PI err (m) | Decisions | ms / look |
|---|---|---|---|---|---|---|
| Fly navigator (FlyWire ring->EPG) | 73% | 0.11 | 12.3 | 0.21 | 24 | 0.41 |
| Fly, ring->EPG rewired (control) | 70% | 0.14 | 13.1 | 0.20 | 24 | 0.43 |
| Fly, ring->EPG all equal (control) | 67% | 0.11 | 14.9 | 0.18 | 25 | 0.41 |
| Fly, camera ignored (PI only) | 60% | 0.17 | 14.3 | 0.22 | 22 | 0.00 |
| Dead reckoning (IMU + steps) | 60% | 0.17 | 14.1 | 0.22 | 22 | 0.00 |
| ORB snapshot matching + DR | 83% | 0.10 | 9.2 | 0.14 | 31 | 13.60 |

Mean outbound distance: 0.97 m

## lowres: 32x24 camera

| Navigator | Success | Final dist median (m) | Heading err (deg) | PI err (m) | Decisions | ms / look |
|---|---|---|---|---|---|---|
| Fly navigator (FlyWire ring->EPG) | 77% | 0.13 | 10.6 | 0.26 | 24 | 0.32 |
| Fly, ring->EPG rewired (control) | 67% | 0.15 | 9.2 | 0.26 | 24 | 0.30 |
| Fly, ring->EPG all equal (control) | 63% | 0.17 | 8.5 | 0.27 | 24 | 0.31 |
| Fly, camera ignored (PI only) | 57% | 0.17 | 13.8 | 0.26 | 22 | 0.00 |
| Dead reckoning (IMU + steps) | 53% | 0.19 | 14.0 | 0.26 | 22 | 0.00 |
| ORB snapshot matching + DR | 53% | 0.19 | 14.0 | 0.26 | 22 | 0.17 |

Mean outbound distance: 0.99 m

## covered: camera covered after 'remember home'

| Navigator | Success | Final dist median (m) | Heading err (deg) | PI err (m) | Decisions | ms / look |
|---|---|---|---|---|---|---|
| Fly navigator (FlyWire ring->EPG) | 63% | 0.16 | 12.1 | 0.18 | 21 | 0.10 |
| Fly, ring->EPG rewired (control) | 63% | 0.17 | 12.6 | 0.20 | 21 | 0.10 |
| Fly, ring->EPG all equal (control) | 63% | 0.17 | 11.7 | 0.19 | 21 | 0.09 |
| Fly, camera ignored (PI only) | 63% | 0.16 | 14.2 | 0.26 | 21 | 0.00 |
| Dead reckoning (IMU + steps) | 63% | 0.16 | 14.0 | 0.25 | 21 | 0.00 |
| ORB snapshot matching + DR | 63% | 0.16 | 11.9 | 0.21 | 21 | 0.82 |

Mean outbound distance: 0.93 m

## spun: picked up and spun 180 deg mid-trip

| Navigator | Success | Final dist median (m) | Heading err (deg) | PI err (m) | Decisions | ms / look |
|---|---|---|---|---|---|---|
| Fly navigator (FlyWire ring->EPG) | 10% | 0.89 | 99.6 | 0.77 | 18 | 0.31 |
| Fly, ring->EPG rewired (control) | 17% | 0.81 | 101.7 | 0.76 | 18 | 0.32 |
| Fly, ring->EPG all equal (control) | 17% | 0.72 | 97.2 | 0.74 | 18 | 0.34 |
| Fly, camera ignored (PI only) | 3% | 0.82 | 83.6 | 0.74 | 17 | 0.00 |
| Dead reckoning (IMU + steps) | 3% | 0.82 | 83.8 | 0.74 | 17 | 0.00 |
| ORB snapshot matching + DR | 60% | 0.14 | 8.0 | 0.18 | 23 | 13.16 |

Mean outbound distance: 0.60 m

## gyro_drift: gyro bias 3 deg/s (uncalibrated IMU)

| Navigator | Success | Final dist median (m) | Heading err (deg) | PI err (m) | Decisions | ms / look |
|---|---|---|---|---|---|---|
| Fly navigator (FlyWire ring->EPG) | 30% | 0.26 | 27.2 | 0.49 | 22 | 0.34 |
| Fly, ring->EPG rewired (control) | 40% | 0.28 | 30.6 | 0.50 | 22 | 0.31 |
| Fly, ring->EPG all equal (control) | 37% | 0.25 | 25.6 | 0.42 | 24 | 0.35 |
| Fly, camera ignored (PI only) | 0% | 1.10 | 124.5 | 1.20 | 20 | 0.00 |
| Dead reckoning (IMU + steps) | 0% | 1.08 | 124.5 | 1.20 | 20 | 0.00 |
| ORB snapshot matching + DR | 37% | 0.28 | 19.2 | 0.41 | 34 | 13.65 |

Mean outbound distance: 0.96 m

## cards: Petoi vision module (card detections only)

| Navigator | Success | Final dist median (m) | Heading err (deg) | PI err (m) | Decisions | ms / look |
|---|---|---|---|---|---|---|
| Fly navigator (FlyWire ring->EPG) | 90% | 0.08 | 8.5 | 0.19 | 23 | 0.23 |
| Fly, ring->EPG rewired (control) | 93% | 0.08 | 9.4 | 0.19 | 23 | 0.22 |
| Fly, ring->EPG all equal (control) | 87% | 0.08 | 8.6 | 0.18 | 23 | 0.22 |
| Fly, camera ignored (PI only) | 67% | 0.16 | 14.1 | 0.24 | 21 | 0.00 |
| Dead reckoning (IMU + steps) | 67% | 0.16 | 14.0 | 0.23 | 21 | 0.00 |

Mean outbound distance: 0.95 m
