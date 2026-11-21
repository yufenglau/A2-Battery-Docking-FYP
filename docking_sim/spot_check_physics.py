#!/usr/bin/env python3
"""
Optional: spot-check the FAST lie-down lookup against a FRESH full MuJoCo lie-down.
Runs 20 rule-based episodes twice with the same seeds: once with the lookup table,
once with full physics (Unitree's A2 model, real lying joint angles). They should agree.

Run:  ~/unitree_a2/docking_sim/.venv-rl/bin/python spot_check_physics.py
"""
import time
from dock_env import DockEnv
from run_baseline import RuleBasedDocker

N = 20
for full in (False, True):
    env = DockEnv(full_physics=full)
    ctrl = RuleBasedDocker((-env.drift_mean[0], -env.drift_mean[1]))
    t0, res = time.time(), []
    for i in range(N):
        obs, _ = env.reset(seed=i); ctrl.reset()
        while True:
            obs, r, term, trunc, info = env.step(ctrl.act(obs))
            if term or trunc:
                break
        res.append(info["result"])
    print(f"{'full physics' if full else 'lookup table':13}: {res.count('contact')}/{N} contact  ({time.time() - t0:.1f} s)")
    if not full:
        lookup = res
print("episodes where they disagree:", [i for i, (a, b) in enumerate(zip(lookup, res)) if a != b] or "none")
