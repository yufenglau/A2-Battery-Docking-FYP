#!/usr/bin/env python3
"""
G4 fairness test (3 Dec 2026): a rule-based "blind mode" for W2 (marker 23 hidden).

Why: in G4, W2 gave rules 0.9 % vs PPO 85 %. But the rules were never told when the camera is blind,
while PPO sees the "markers seen" input. From the pre-dock spot inwards the camera only sees the two
back markers (22, 23), so with one covered it never gets a fix (the simulator needs >= 2 markers):
the robot walks the whole 1.2 m on its start pose + leg odometry, which reads ~10 % short.

Blind mode (only uses what the real robot knows):
  - while markers are seen: same as the normal rules
  - when they are not: take the last camera fix (or the start pose from navigation) as an anchor and
    stretch the odometry distance since then by 1 / K_CAL, the odometry scale measured on the robot (0.9).

Fairness check: the controllers were tuned/trained with odometry scale 0.9. What if the real robot's is
different? (The navigation teammate's wall check gave ~6 % short = 0.94.) Every controller is tested with
the TRUE odometry scale 0.85, 0.90, 0.94 and 1.00. Nothing is retrained.

Run:   .venv-rl/bin/python t22_blind_mode.py
Output: results/t22/blind_mode.json, blind_mode.png, BLIND_MODE.md
"""
import glob
import json
import os
from multiprocessing import Pool

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dock_env import DockEnv
from run_baseline import RuleBasedDocker, run, stats

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "t22")
K_CAL = 0.9                                   # odometry scale as measured on the robot (31 Oct, 14 Nov)
SCALES = [0.85, 0.90, 0.94, 1.00]             # TRUE odometry scale in the test world
W2 = dict(drift="tape", pose="aruco", house=True, pad_err=0.01, hide=(23,))
W0 = dict(drift="tape", pose="aruco", house=True, pad_err=0.01)
N = 1000


class BlindRuleDocker(RuleBasedDocker):
    """Normal rules, but when the camera has no fix, correct the leg odometry by 1 / K_CAL."""

    def __init__(self, aim=(0.0, 0.0), k_cal=K_CAL):
        self.k_cal = k_cal
        super().__init__(aim)

    def reset(self):
        super().reset()
        self.anchor = None

    def act(self, obs):
        obs = np.array(obs, dtype=float)
        if obs[8] > 0.5 or self.anchor is None:
            self.anchor = obs[:2].copy()          # camera fix, or the start pose from navigation
        if obs[8] < 0.5:                          # blind: odometry since the anchor reads short -> stretch it
            obs[:2] = self.anchor + (obs[:2] - self.anchor) / self.k_cal
        return super().act(obs)


def rules_best(kw, cls):
    env = DockEnv(**kw)
    out = {}
    for name, aim in (("aim at centre", (0, 0)), ("aim corrected", (-env.drift_mean[0], -env.drift_mean[1]))):
        out[name] = stats(run(env, cls(aim), N))
    best = max(out, key=lambda k: out[k]["contact_rate"])
    return {"best_aim": best, **out[best]}


def ppo_eval(args):
    import torch
    torch.set_num_threads(1)
    from stable_baselines3 import PPO
    from train_ppo_curriculum import evaluate
    path, kw = args
    return evaluate(PPO.load(path, device="cpu"), kw, N)


def main():
    os.makedirs(OUT, exist_ok=True)
    res = {"k_cal": K_CAL, "scales": SCALES, "episodes": N, "rules": {}, "rules_blind": {}, "ppo": {}}

    print("Sanity check, W0 (camera works): blind mode should change nothing")
    a, b = rules_best(W0, RuleBasedDocker), rules_best(W0, BlindRuleDocker)
    res["w0_check"] = {"rules": a, "rules_blind": b}
    print(f"  rules {100 * a['contact_rate']:.1f} %   rules + blind mode {100 * b['contact_rate']:.1f} %")

    policies = sorted(glob.glob(os.path.join(OUT, "ppo_cur_tape_v2_aruco_house_pad10mm_hide23_bonus1_start0_seed*.zip")))
    print(f"\nW2 (marker 23 hidden), true odometry scale {SCALES}; PPO: {len(policies)} policies")
    jobs = [(p, dict(W2, odom_scale=s)) for s in SCALES for p in policies]
    with Pool(4) as pool:
        ppo_async = pool.map_async(ppo_eval, jobs)
        for s in SCALES:
            kw = dict(W2, odom_scale=s)
            res["rules"][str(s)] = rules_best(kw, RuleBasedDocker)
            res["rules_blind"][str(s)] = rules_best(kw, BlindRuleDocker)
            print(f"  scale {s:.2f}: rules {100 * res['rules'][str(s)]['contact_rate']:5.1f} %   "
                  f"rules + blind mode {100 * res['rules_blind'][str(s)]['contact_rate']:5.1f} %")
        ppo = ppo_async.get()
    n_p = len(policies)
    for j, s in enumerate(SCALES):
        evs = ppo[j * n_p:(j + 1) * n_p]
        rates = [e["contact_rate"] for e in evs]
        res["ppo"][str(s)] = {"per_seed": rates, "mean": float(np.mean(rates)), "sd": float(np.std(rates, ddof=1)),
                              "wall_hits": sum(e["outcomes"].get("hit wall", 0) for e in evs),
                              "mean_time_s": float(np.mean([e["mean_time_s"] for e in evs]))}
    with open(os.path.join(OUT, "blind_mode.json"), "w") as f:
        json.dump(res, f, indent=1)

    # table
    lines = ["# G4 fairness test: rule-based blind mode in W2 (marker 23 hidden)", "",
             f"1,000 test runs each, house + 1 cm pad error. Blind mode corrects leg odometry by 1/{K_CAL} when no "
             "camera fix. Controllers tuned/trained with odometry scale 0.90; the test world's TRUE scale varies. "
             "PPO = the 5 W2 policies from G4, not retrained.", "",
             "| True odometry scale | Rules | Rules + blind mode | PPO mean ± sd (5 seeds) | PPO per seed | PPO wall hits /5,000 |",
             "|---|---|---|---|---|---|"]
    for s in SCALES:
        r, rb, p = res["rules"][str(s)], res["rules_blind"][str(s)], res["ppo"][str(s)]
        lines.append(f"| {s:.2f}{' (as tuned)' if s == K_CAL else ''} | {100 * r['contact_rate']:.1f} % | "
                     f"{100 * rb['contact_rate']:.1f} % | {100 * p['mean']:.1f} ± {100 * p['sd']:.1f} % | "
                     + ", ".join(f"{100 * x:.1f}" for x in p["per_seed"]) + f" | {p['wall_hits']} |")
    lines += ["", f"W0 check (camera works): rules {100 * a['contact_rate']:.1f} %, rules + blind mode "
              f"{100 * b['contact_rate']:.1f} %.", ""]
    open(os.path.join(OUT, "BLIND_MODE.md"), "w").write("\n".join(lines))
    print("\n" + "\n".join(lines))

    fig, ax = plt.subplots(figsize=(7, 4.2))
    xs = np.array(SCALES)
    ax.plot(xs, [100 * res["rules"][str(s)]["contact_rate"] for s in SCALES], "o-", color="0.55", label="rules")
    ax.plot(xs, [100 * res["rules_blind"][str(s)]["contact_rate"] for s in SCALES], "s-", color="tab:green",
            label=f"rules + blind mode (odometry ÷ {K_CAL})")
    m = np.array([100 * res["ppo"][str(s)]["mean"] for s in SCALES])
    sd = np.array([100 * res["ppo"][str(s)]["sd"] for s in SCALES])
    ax.errorbar(xs, m, yerr=sd, fmt="^-", capsize=3, color="tab:blue", label="PPO (mean ± sd, 5 seeds)")
    ax.axvline(K_CAL, ls=":", color="k", lw=1)
    ax.text(K_CAL + 0.003, 3, "tuned / trained here", fontsize=8)
    ax.set_xlabel("true leg-odometry scale in the test world (1.00 = no error)")
    ax.set_ylabel("charged (%), 1,000 test runs")
    ax.set_title("W2 (marker 23 hidden): blind mode and odometry mismatch (simulation)")
    ax.set_ylim(0, 105); ax.grid(alpha=0.3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "blind_mode.png"), dpi=150)
    print("Saved results/t22/blind_mode.json, blind_mode.png, BLIND_MODE.md")


if __name__ == "__main__":
    main()
