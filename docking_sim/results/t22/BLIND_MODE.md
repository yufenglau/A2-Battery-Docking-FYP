# G4 fairness test: rule-based blind mode in W2 (marker 23 hidden)

1,000 test runs each, house + 1 cm pad error. Blind mode corrects leg odometry by 1/0.9 when no camera fix. Controllers tuned/trained with odometry scale 0.90; the test world's TRUE scale varies. PPO = the 5 W2 policies from G4, not retrained.

| True odometry scale | Rules | Rules + blind mode | PPO mean ± sd (5 seeds) | PPO per seed | PPO wall hits /5,000 |
|---|---|---|---|---|---|
| 0.85 | 0.0 % | 40.8 % | 27.2 ± 12.9 % | 24.6, 34.3, 33.9, 5.7, 37.5 | 27 |
| 0.90 (as tuned) | 0.9 % | 91.1 % | 85.0 ± 6.8 % | 83.3, 86.1, 88.6, 74.4, 92.6 | 18 |
| 0.94 | 31.0 % | 51.0 % | 71.9 ± 16.5 % | 79.1, 81.8, 57.8, 89.6, 51.1 | 13 |
| 1.00 | 91.1 % | 1.0 % | 8.3 ± 6.2 % | 11.1, 11.6, 1.9, 15.4, 1.6 | 12 |

W0 check (camera works): rules 98.4 %, rules + blind mode 98.4 %.
