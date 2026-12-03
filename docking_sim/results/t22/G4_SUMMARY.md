# G4: PPO + curriculum vs rule-based (simulation)

1,000 test runs per policy from the normal pre-dock start, same seeds for both controllers. PPO: 10 min training per seed, curriculum + stop hint (training only).

| World | Rule-based (best aim) | PPO mean ± sd over seeds | PPO per seed | PPO time | Rule time |
|---|---|---|---|---|---|
| W0 realistic (camera + house + 1 cm pad error) | 98.4 % | **96.6 ± 1.4 %** (n = 5) | 97.2, 95.0, 96.2, 98.8, 96.0 | 22.6 s | 24.2 s |
| W1 no camera (FAST-LIO + house + 1 cm pad error) | 90.3 % | **90.1 ± 0.8 %** (n = 5) | 90.3, 90.9, 90.7, 88.8, 90.0 | 22.8 s | 24.2 s |
| W2 marker 23 hidden (camera + house + 1 cm pad error) | 0.9 % | **85.0 ± 6.8 %** (n = 5) | 83.3, 86.1, 88.6, 74.4, 92.6 | 23.0 s | 26.3 s |

Simulation only. W2's marker model is an approximation (a fix needs >= 2 of the other markers; errors are not increased), see dock_env.py.
