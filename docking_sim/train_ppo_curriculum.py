#!/usr/bin/env python3
"""
T22 step 1 (3 Dec 2026): PPO docking with a CURRICULUM and a "stop near the pad" hint.

Why: on 2 Dec the plain PPO smoke test only learned with a lucky seed (78 % with seed 0, 0 % with others,
0 % in the camera/house worlds). The +10 for charging is only paid after a long chain:
walk in -> stop -> lie down in the right spot. Random trying rarely finds the whole chain.

What this script changes (the simulator's physics and the final test are NOT changed):
  1. Curriculum: training starts with the robot 10 cm behind the pad centre (start_scale 0).
     Each time the last 200 episodes reach --promote (70 %) contact, the start moves further back
     by --step (0.1), until it is the normal start (start_scale 1).
  2. Stop hint: a one-off --stop-bonus (+1) the first time the robot stands still within 5 cm of the
     pad centre, so "stop" is rewarded before "lie" is learned.
Final test: 1,000 episodes from the NORMAL start (same seeds as run_baseline.py), no hint, compared
with the rule-based result for the same world (results/baseline_summary_<world>.json).

Run (one training at a time!):
  .venv-rl/bin/python train_ppo_curriculum.py --minutes 15 --pose aruco --house --pad-err 0.01
Outputs in results/t22/: <name>.zip (policy), <name>.json (result), <name>_curve.csv (learning curve)
"""
import argparse
import collections
import csv
import json
import os
import time

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env

from dock_env import DRIFT_SETS, DockEnv

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "t22")


class Curriculum(BaseCallback):
    """Moves the start back when the policy is good enough, logs progress, stops at the time limit."""

    def __init__(self, seconds, start, step, promote, window, curve_rows):
        super().__init__()
        self.seconds, self.t0, self.last_print = seconds, time.time(), -1e9
        self.scale, self.step_, self.promote, self.window = start, step, promote, window
        self.recent = collections.deque(maxlen=window)
        self.rows = curve_rows
        self.reached_full_at = None

    def _set_scale(self):
        # set it on the DockEnv itself: set_attr() would only set it on SB3's Monitor wrapper (bug found 3 Dec)
        for e in self.training_env.envs:
            e.unwrapped.start_scale = self.scale
        assert all(e.unwrapped.start_scale == self.scale for e in self.training_env.envs)

    def _on_training_start(self):
        self._set_scale()

    def _on_step(self):
        for info, done in zip(self.locals["infos"], self.locals["dones"]):
            if done:
                self.recent.append(info.get("result") == "contact")
        rate = float(np.mean(self.recent)) if self.recent else 0.0
        el = time.time() - self.t0
        if len(self.recent) == self.window and rate >= self.promote and self.scale < 1.0:
            self.scale = round(min(1.0, self.scale + self.step_), 2)
            self._set_scale()
            self.recent.clear()
            print(f"  {el / 60:4.1f} min | start moved back -> start_scale {self.scale:.1f}")
            if self.scale >= 1.0 and self.reached_full_at is None:
                self.reached_full_at = round(el / 60, 1)
        if el - self.last_print > 20:
            self.last_print = el
            self.rows.append([round(el / 60, 2), self.num_timesteps, self.scale, round(100 * rate, 1)])
            print(f"  {el / 60:4.1f} min | {self.num_timesteps:>9,} steps | start_scale {self.scale:.1f} | "
                  f"contact (last {len(self.recent)} episodes) {100 * rate:5.1f} %")
        return el < self.seconds


def evaluate(model, env_kw, n=1000):
    env = DockEnv(**env_kw)                      # normal start, no hint: the same test as the rule-based one
    out = collections.Counter(); times = []
    for i in range(n):
        obs, _ = env.reset(seed=i)
        while True:
            act, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, info = env.step(act)
            if term or trunc:
                break
        out[info["result"]] += 1; times.append(info["t"])
    p = out["contact"] / n
    return {"contact_rate": p, "ci95": round(1.96 * float(np.sqrt(p * (1 - p) / n)), 3),
            "outcomes": dict(out), "mean_time_s": round(float(np.mean(times)), 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--drift", choices=list(DRIFT_SETS), default="tape")
    ap.add_argument("--tol", choices=["v1", "v2"], default="v2")
    ap.add_argument("--pose", choices=["lio", "aruco"], default="lio")
    ap.add_argument("--house", action="store_true")
    ap.add_argument("--pad-err", type=float, default=0.0)
    ap.add_argument("--hide", type=int, nargs="*", default=[], help="marker ids covered/missing, e.g. 23")
    ap.add_argument("--stop-bonus", type=float, default=1.0)
    ap.add_argument("--start", type=float, default=0.0, help="first start_scale (1 = no curriculum)")
    ap.add_argument("--step", type=float, default=0.1)
    ap.add_argument("--promote", type=float, default=0.7)
    ap.add_argument("--window", type=int, default=200)
    a = ap.parse_args()

    env_kw = dict(drift=a.drift, tol=a.tol, pose=a.pose, house=a.house, pad_err=a.pad_err, hide=tuple(a.hide))
    world = f"{a.drift}_{a.tol}" + (f"_{a.pose}" if a.pose != "lio" else "") + ("_house" if a.house else "") \
        + (f"_pad{round(1000 * a.pad_err)}mm" if a.pad_err > 0 else "") \
        + ("_hide" + "-".join(map(str, a.hide)) if a.hide else "")
    name = f"ppo_cur_{world}_bonus{a.stop_bonus:g}_start{a.start:g}_seed{a.seed}"
    os.makedirs(OUT, exist_ok=True)

    train_kw = dict(env_kw, start_scale=a.start, stop_bonus=a.stop_bonus)
    venv = make_vec_env(lambda: DockEnv(**train_kw), n_envs=8, seed=1234 + a.seed)
    model = PPO("MlpPolicy", venv, n_steps=512, batch_size=1024, learning_rate=3e-4, gamma=0.995,
                ent_coef=0.0, policy_kwargs=dict(net_arch=[64, 64], log_std_init=-1.0), verbose=0, seed=a.seed)
    rows = []
    cb = Curriculum(60 * a.minutes, a.start, a.step, a.promote, a.window, rows)
    print(f"Training {name} for {a.minutes:g} min ...")
    model.learn(total_timesteps=10**10, callback=cb)
    model.save(os.path.join(OUT, name))
    with open(os.path.join(OUT, name + "_curve.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["minutes", "steps", "start_scale", "contact_pct_recent"]); w.writerows(rows)

    print(f"\nCurriculum reached start_scale {cb.scale:.1f}"
          + (f" (normal start after {cb.reached_full_at} min)" if cb.reached_full_at else " (normal start NOT reached)"))
    print("Testing on 1,000 episodes from the NORMAL start (same seeds as the rule-based test) ...")
    ev = evaluate(model, env_kw)
    base_f = os.path.join(HERE, "results", f"baseline_summary_{world}.json")
    base = None
    if os.path.exists(base_f):
        b = json.load(open(base_f))
        base = max((b["aim at centre"], b["aim corrected"]), key=lambda s_: s_["contact_rate"])
    print(f"\n{'':24}{'contact':>14}{'time':>8}")
    print(f"{'PPO + curriculum':24}{100 * ev['contact_rate']:>7.1f} % ±{100 * ev['ci95']:.1f}{ev['mean_time_s']:>7.1f}s   "
          f"{ev['outcomes']}")
    if base:
        print(f"{'Rule-based (best aim)':24}{100 * base['contact_rate']:>7.1f} % ±{100 * base['ci95']:.1f}"
              f"{base['mean_time_s']:>7.1f}s")
    else:
        print(f"(no rule-based result for {world}: run run_baseline.py with the same options)")
    with open(os.path.join(OUT, name + ".json"), "w") as f:
        json.dump({"name": name, "world": env_kw, "minutes": a.minutes, "seed": a.seed, "stop_bonus": a.stop_bonus,
                   "curriculum": {"start": a.start, "step": a.step, "promote": a.promote, "window": a.window,
                                  "final_start_scale": cb.scale, "normal_start_reached_min": cb.reached_full_at},
                   "timesteps": int(model.num_timesteps), "test": ev,
                   "rule_based_best": base}, f, indent=1)
    print(f"\nSaved results/t22/{name}.zip / .json / _curve.csv")


if __name__ == "__main__":
    main()
