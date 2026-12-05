# Vision-module variant: fly gate + 360 deg landmark sweep

The real dog's Grove Vision AI V2 module outputs only detection boxes, so MobileNetV2/ORB cannot run on it. Here the expensive fallback is physical: when the fly gate fires, the dog turns a full circle in 30 deg steps, collects landmark detections and re-anchors the fly compass by the rotation that best lines its detections up with the home-scan ones. Cost = turning time x 6 W (servos) + fly looks. Simulator, 30 trials per cell, same seeds as `homing.bench`.

| Condition | Navigator | Success | Final dist median (m) | Sweeps / run | Extra turning / run | Energy / run (compute + sweeps) |
|---|---|---|---|---|---|---|
| vision module, normal | Fly only | 90% | 0.08 | 0.0 | 0 s | 0.0033 J |
| vision module, normal | Fly + 360 deg landmark sweep on kidnap | 90% | 0.08 | 0.0 | 0 s | 0.0033 J |
| vision module, normal | Fly + sweep on kidnap / weak / conflict | 93% | 0.08 | 3.7 | 31 s | 1.9e+02 J |
| vision module, normal | Dead reckoning | 67% | 0.16 | 0.0 | 0 s | 0 J |
| vision module, picked up and spun 180 deg | Fly only | 3% | 0.85 | 0.0 | 0 s | 0.0031 J |
| vision module, picked up and spun 180 deg | Fly + 360 deg landmark sweep on kidnap | 93% | 0.10 | 1.0 | 8 s | 50 J |
| vision module, picked up and spun 180 deg | Fly + sweep on kidnap / weak / conflict | 50% | 0.22 | 3.4 | 28 s | 1.7e+02 J |
| vision module, picked up and spun 180 deg | Dead reckoning | 7% | 0.81 | 0.0 | 0 s | 0 J |
| vision module, gyro bias 3 deg/s | Fly only | 40% | 0.26 | 0.0 | 0 s | 0.0033 J |
| vision module, gyro bias 3 deg/s | Fly + 360 deg landmark sweep on kidnap | 40% | 0.26 | 0.0 | 0 s | 0.0033 J |
| vision module, gyro bias 3 deg/s | Fly + sweep on kidnap / weak / conflict | 63% | 0.14 | 3.6 | 31 s | 1.8e+02 J |
| vision module, gyro bias 3 deg/s | Dead reckoning | 0% | 1.10 | 0.0 | 0 s | 0 J |
