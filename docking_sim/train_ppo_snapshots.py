#!/usr/bin/env python3
"""
PPO training run for the presentation video (Video 4): same settings as train_ppo_smoke.py,
but it also saves SNAPSHOTS of the policy during training and a learning curve, so the video can
show the AI at 0 min (random), early, and fully trained.

Output: results/video4/ppo_t<sec>.zip, learning_curve.csv, final_eval.json
Run:    ~/unitree_a2/docking_sim/.venv-rl/bin/python train_ppo_snapshots.py --minutes 10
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

from dock_env import DockEnv
from train_ppo_smoke import evaluate

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "video4")
SNAP_S = [30, 60, 90, 120, 180, 300]          # plus 0 (before training) and the final model


class Snapshots(BaseCallback):
    def __init__(self, seconds, curve_f):
        super().__init__()
        self.seconds, self.t0 = seconds, time.time()
        self.recent = collections.deque(maxlen=300)
        self.todo = list(SNAP_S)
        self.last_curve = -1e9
        self.curve = open(curve_f, "w")
        self.curve.write("minutes,timesteps,episodes,contact_rate_last300\n")
        self.episodes = 0

    def _on_step(self):
        for info, done in zip(self.locals["infos"], self.locals["dones"]):
            if done:
                self.episodes += 1
                self.recent.append(info.get("result") == "contact")
        el = time.time() - self.t0
        if el - self.last_curve >= 5 and self.recent:
            self.last_curve = el
            rate = float(np.mean(self.recent))
            self.curve.write(f"{el / 60:.3f},{self.num_timesteps},{self.episodes},{rate:.4f}\n")
            self.curve.flush()
        if self.todo and el >= self.todo[0]:
            s = self.todo.pop(0)
            self.model.save(os.path.join(OUT, f"ppo_t{s:04d}"))
            print(f"  {el / 60:4.1f} min | snapshot saved | contact rate {100 * np.mean(self.recent):5.1f} %", flush=True)
        return el < self.seconds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=10)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    venv = make_vec_env(lambda: DockEnv(drift="tape"), n_envs=8, seed=1234)
    model = PPO("MlpPolicy", venv, n_steps=512, batch_size=1024, learning_rate=3e-4, gamma=0.995,
                ent_coef=0.0, policy_kwargs=dict(net_arch=[64, 64], log_std_init=-1.0), verbose=0, seed=0)
    model.save(os.path.join(OUT, "ppo_t0000"))
    print(f"Training PPO for {a.minutes} min with snapshots ...", flush=True)
    model.learn(total_timesteps=10**9, callback=Snapshots(60 * a.minutes, os.path.join(OUT, "learning_curve.csv")))
    final = int(round(60 * a.minutes))
    model.save(os.path.join(OUT, f"ppo_t{final:04d}"))
    print("Testing the final policy on 1,000 episodes ...", flush=True)
    ev = evaluate(model, "tape")
    ev.update({"minutes": a.minutes, "timesteps": int(model.num_timesteps), "final_snapshot": f"ppo_t{final:04d}"})
    json.dump(ev, open(os.path.join(OUT, "final_eval.json"), "w"), indent=1)
    print(f"Final: {100 * ev['contact_rate']:.1f} % contact, {ev['mean_time_s']:.1f} s", flush=True)


if __name__ == "__main__":
    main()
