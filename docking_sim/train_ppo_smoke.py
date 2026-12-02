#!/usr/bin/env python3
"""
Step 5 (bonus): a short PPO training run, to check the RL pipeline works end to end.

This is a SMOKE TEST, not the real training (that is T22 in the break, with hours of
training and tuning). Don't expect it to beat the rule-based baseline yet.

What happens:
  1. 8 copies of DockEnv run side by side (more experience per second).
  2. PPO (Stable-Baselines3) trains a small neural network policy for --minutes.
     Every ~20 s it prints: how many steps so far, and the contact rate of recent episodes.
  3. The trained policy is tested on 1,000 new episodes (same seeds as the baseline)
     and compared with results/baseline_summary_<drift>.json.

Run:  ~/unitree_a2/docking_sim/.venv-rl/bin/python train_ppo_smoke.py --minutes 10
"""
import argparse
import collections
import json
import os
import time

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env

from dock_env import DRIFT_SETS, DockEnv

HERE = os.path.dirname(os.path.abspath(__file__))


class Progress(BaseCallback):
    """Prints progress and stops training when the time budget is used up."""

    def __init__(self, seconds):
        super().__init__()
        self.seconds, self.t0, self.last = seconds, time.time(), 0
        self.recent = collections.deque(maxlen=300)

    def _on_step(self):
        for info, done in zip(self.locals["infos"], self.locals["dones"]):
            if done:
                self.recent.append(info.get("result") == "contact")
        el = time.time() - self.t0
        if el - self.last > 20:
            self.last = el
            rate = 100 * np.mean(self.recent) if self.recent else 0
            print(f"  {el / 60:4.1f} min | {self.num_timesteps:>8,} steps | contact rate (last 300 episodes) {rate:5.1f} %")
        return el < self.seconds


def evaluate(model, env_kw, n=1000):
    env = DockEnv(**env_kw)
    out = collections.Counter(); times = []
    for i in range(n):
        obs, _ = env.reset(seed=i)
        while True:
            act, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, info = env.step(act)
            if term or trunc:
                break
        out[info["result"]] += 1; times.append(info["t"])
    return {"contact_rate": out["contact"] / n, "outcomes": dict(out), "mean_time_s": float(np.mean(times))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=10)
    ap.add_argument("--drift", choices=list(DRIFT_SETS), default="tape")
    ap.add_argument("--tol", choices=["v1", "v2"], default="v2")
    ap.add_argument("--pose", choices=["lio", "aruco"], default="lio")
    ap.add_argument("--house", action="store_true")
    ap.add_argument("--pad-err", type=float, default=0.0)
    a = ap.parse_args()
    env_kw = dict(drift=a.drift, tol=a.tol, pose=a.pose, house=a.house, pad_err=a.pad_err)
    # same naming as run_baseline.py, so the right baseline is found
    tag = f"{a.drift}_{a.tol}" + (f"_{a.pose}" if a.pose != "lio" else "") + ("_house" if a.house else "") \
        + (f"_pad{round(1000 * a.pad_err)}mm" if a.pad_err > 0 else "")

    venv = make_vec_env(lambda: DockEnv(**env_kw), n_envs=8, seed=1234)
    model = PPO("MlpPolicy", venv, n_steps=512, batch_size=1024, learning_rate=3e-4, gamma=0.995,
                ent_coef=0.0, policy_kwargs=dict(net_arch=[64, 64], log_std_init=-1.0), verbose=0, seed=0)
    print(f"Training PPO for {a.minutes} min ({tag}) ...")
    model.learn(total_timesteps=10**9, callback=Progress(60 * a.minutes))
    path = os.path.join(HERE, "results", f"ppo_smoke_{tag}")
    model.save(path)

    print("\nTesting the trained policy on 1,000 new episodes ...")
    ev = evaluate(model, env_kw)
    base_f = os.path.join(HERE, "results", f"baseline_summary_{tag}.json")
    base = None
    if os.path.exists(base_f):          # compare with the better of the two rule-based aims
        b = json.load(open(base_f))
        base = max((b["aim at centre"], b["aim corrected"]), key=lambda s_: s_["contact_rate"])
    print(f"\n{'':22}{'contact':>10}{'time':>8}")
    print(f"{'PPO (smoke test)':22}{100 * ev['contact_rate']:>9.1f} %{ev['mean_time_s']:>7.1f}s   {ev['outcomes']}")
    if base:
        print(f"{'Rule-based (best aim)':22}{100 * base['contact_rate']:>9.1f} %{base['mean_time_s']:>7.1f}s")
    with open(os.path.join(HERE, "results", f"ppo_smoke_{tag}.json"), "w") as f:
        json.dump({"minutes": a.minutes, "env": env_kw, "timesteps": int(model.num_timesteps), **ev}, f, indent=1)
    print(f"\nSaved {path}.zip and results/ppo_smoke_{tag}.json")
    if base is None:
        print(f"(no rule-based result for {tag} yet: run run_baseline.py with the same options to compare)")


if __name__ == "__main__":
    main()
