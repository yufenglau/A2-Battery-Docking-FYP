#!/usr/bin/env python3
"""
T21 step 1 (3 Dec 2026): what forward aim point works best for the rule-based controller?

Background (1-2 Dec): the robot slides back ~2.5 cm when it lies down, so the controller can aim a bit
forward of the pad centre. But when it brakes from 0.10 m/s it also overshoots forward a little, which
already cancels part of the slide. Inside the house it crawls at 0.05 m/s and hardly overshoots.
So the best forward aim should depend on the approach speed.

This script tries forward aims 0 ... 3 cm (sideways correction kept) in two worlds:
  plain  = FAST-LIO pose, no house, approach at up to 0.10 m/s
  house  = camera pose + house + 1 cm pad error, 0.05 m/s inside (the most realistic world)
1,000 episodes per aim, same seeds as run_baseline.py.

Run:  .venv-rl/bin/python t21_aim_sweep.py
Output: results/t21/aim_sweep.json and results/t21/aim_sweep.png
"""
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dock_env import DockEnv
from run_baseline import RuleBasedDocker, run, stats

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "t21")
AIMS_CM = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
WORLDS = {
    "plain (FAST-LIO, 0.10 m/s)": dict(drift="tape", pose="lio"),
    "house (camera + 1 cm pad error, 0.05 m/s inside)": dict(drift="tape", pose="aruco", house=True, pad_err=0.01),
}
N = 1000


def main():
    os.makedirs(OUT, exist_ok=True)
    result = {}
    for wname, kw in WORLDS.items():
        env = DockEnv(**kw)
        side = -env.drift_mean[1]                      # keep the sideways drift correction
        print(f"\n{wname}")
        print(f"  {'forward aim':>12}{'contact':>14}{'final x (cm)':>16}")
        rows = []
        for a in AIMS_CM:
            s = stats(run(env, RuleBasedDocker((a / 100, side)), N))
            rows.append({"aim_fwd_cm": a, "contact_rate": s["contact_rate"], "ci95": s["ci95"],
                         "final_x_cm": s["final_err_x_cm_mean_sd"], "outcomes": s["outcomes"]})
            print(f"  {a:>9.1f} cm{100 * s['contact_rate']:>9.1f} % ±{100 * s['ci95']:.1f}"
                  f"{s['final_err_x_cm_mean_sd'][0]:>9.1f} ±{s['final_err_x_cm_mean_sd'][1]}")
        best = max(rows, key=lambda r: r["contact_rate"])
        print(f"  -> best forward aim {best['aim_fwd_cm']:.1f} cm ({100 * best['contact_rate']:.1f} %)")
        result[wname] = {"settings": kw, "rows": rows, "best_aim_fwd_cm": best["aim_fwd_cm"]}

    with open(os.path.join(OUT, "aim_sweep.json"), "w") as f:
        json.dump(result, f, indent=1)
    fig, ax = plt.subplots(figsize=(7, 4))
    for wname, r in result.items():
        x = [row["aim_fwd_cm"] for row in r["rows"]]
        y = [100 * row["contact_rate"] for row in r["rows"]]
        e = [100 * row["ci95"] for row in r["rows"]]
        ax.errorbar(x, y, yerr=e, marker="o", capsize=3, label=wname)
    ax.set_xlabel("forward aim point (cm ahead of pad centre)")
    ax.set_ylabel("contact rate (%) over 1,000 runs")
    ax.set_title("Rule-based docking: best aim depends on approach speed")
    ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "aim_sweep.png"), dpi=150)
    print("\nSaved results/t21/aim_sweep.json and results/t21/aim_sweep.png")


if __name__ == "__main__":
    main()
