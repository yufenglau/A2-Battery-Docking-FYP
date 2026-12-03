#!/usr/bin/env python3
"""
Step 4b: the rule-based docking controller (T21 baseline) and a 1,000-episode test.

The controller, in plain words (it only uses the MEASURED pose, like the real robot):
  1. TURN    : turn on the spot until the heading error is < 3 deg
  2. ALIGN   : walk forward and sideways towards the aim point, keeping the heading straight
               (simple proportional control: speed = gain x error, capped at crawl speed)
  3. SETTLE  : stop, and stand still for 1 s  (the 4 Nov tests: drift is smaller after standing still)
  4. LIE     : lie down

Aim point: the pad centre, shifted to cancel the AVERAGE lie-down drift
           (the robot drifts ~2.6 cm backwards when lying, so it stops ~2.6 cm further forward).

It runs 1,000 episodes with and without that aim correction, prints the success rate,
and saves results/baseline_summary.json and results/baseline_runs.png.

Run:  ~/unitree_a2/docking_sim/.venv-rl/bin/python run_baseline.py            (tape drift)
      ~/unitree_a2/docking_sim/.venv-rl/bin/python run_baseline.py --drift lio (FAST-LIO drift)
"""
import argparse
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dock_env import DRIFT_SETS, DockEnv, VX_MAX, VY_MAX, WZ_MAX

HERE = os.path.dirname(os.path.abspath(__file__))
K_X, K_Y, K_YAW = 1.5, 2.0, 2.0          # proportional gains (1/s)
TOL_X, TOL_Y, TOL_YAW = 0.015, 0.010, np.radians(3)


class RuleBasedDocker:
    def __init__(self, aim=(0.0, 0.0)):
        self.aim = np.array(aim)
        self.reset()

    def reset(self):
        self.phase, self.still_steps = "TURN", 0

    def act(self, obs):
        x, y = obs[0], obs[1]
        yaw = np.arctan2(obs[3], obs[2])
        ex, ey = self.aim[0] - x, self.aim[1] - y
        # errors in the robot's own frame
        c, s = np.cos(yaw), np.sin(yaw)
        ex_b, ey_b = c * ex + s * ey, -s * ex + c * ey
        wz = np.clip(-K_YAW * yaw / WZ_MAX, -1, 1)
        if self.phase == "TURN":
            if abs(yaw) < TOL_YAW:
                self.phase = "ALIGN"
            return np.array([0, 0, wz, 0])
        if self.phase == "ALIGN":
            if abs(ex) < TOL_X and abs(ey) < TOL_Y and abs(yaw) < TOL_YAW:
                self.phase = "SETTLE"
            return np.array([np.clip(K_X * ex_b / VX_MAX, -1, 1), np.clip(K_Y * ey_b / VY_MAX, -1, 1), wz, 0])
        if self.phase == "SETTLE":
            self.still_steps += 1
            if self.still_steps >= 10:          # 1 s still
                return np.array([0, 0, 0, 1])   # LIE
            return np.array([0, 0, 0, 0])
        return np.array([0, 0, 0, 1])


def run(env, ctrl, n, seed0=0):
    res = []
    for i in range(n):
        obs, _ = env.reset(seed=seed0 + i)
        ctrl.reset()
        traj = [env.s.copy()]
        while True:
            obs, r, term, trunc, info = env.step(ctrl.act(obs))
            traj.append(env.s.copy())
            if term or trunc:
                break
        res.append({"result": info["result"], "t": info["t"],
                    "final": (info.get("final_x"), info.get("final_y"), info.get("final_yaw_deg")),
                    "traj": np.array(traj)})
    return res


def stats(res):
    ok = np.array([r["result"] == "contact" for r in res])
    lied = [r for r in res if r["final"][0] is not None]
    fx = np.array([r["final"][0] for r in lied]); fy = np.array([r["final"][1] for r in lied])
    n = len(res); p = ok.mean()
    ci = 1.96 * np.sqrt(p * (1 - p) / n)
    return {"episodes": n, "contact_rate": round(float(p), 3), "ci95": round(float(ci), 3),
            "mean_time_s": round(float(np.mean([r["t"] for r in res])), 1),
            "final_err_x_cm_mean_sd": [round(100 * float(fx.mean()), 1), round(100 * float(fx.std()), 1)],
            "final_err_y_cm_mean_sd": [round(100 * float(fy.mean()), 1), round(100 * float(fy.std()), 1)],
            "outcomes": {k: int(sum(r["result"] == k for r in res)) for k in ("contact", "missed", "timeout", "left zone", "hit wall")}}


def plot(results, path, tol):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    ax = axes[0]
    for r in results["aim corrected"][:12]:
        T = r["traj"]
        ax.plot(T[:, 0], T[:, 1], lw=0.9, color="tab:green" if r["result"] == "contact" else "tab:red")
    ax.add_patch(plt.Rectangle((-0.2285, -0.165), 0.457, 0.33, fill=False, lw=1.5))
    ax.set_aspect("equal"); ax.set_xlabel("x (m) – along the pad"); ax.set_ylabel("y (m) – sideways")
    ax.set_title("12 example approaches (green = contact)")
    ax = axes[1]
    ok = tol.ok[:, :, list(tol.yaw).index(0)].T
    ax.imshow(ok, origin="lower", extent=[100 * tol.dx[0], 100 * tol.dx[-1], 100 * tol.dy[0], 100 * tol.dy[-1]],
              cmap="Greens", alpha=0.35, aspect="auto")
    for name, mk in (("aim at centre", "x"), ("aim corrected", ".")):
        F = np.array([r["final"][:2] for r in results[name] if r["final"][0] is not None])
        ax.scatter(100 * F[:, 0], 100 * F[:, 1], s=4, marker=mk, label=name, alpha=0.6)
    ax.set_xlim(-16, 16); ax.set_ylim(-13, 13)
    ax.set_xlabel("final body x (cm)"); ax.set_ylabel("final body y (cm)")
    ax.set_title("Where the body ended up (green band = contact, yaw 0)")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drift", choices=list(DRIFT_SETS), default="tape")
    ap.add_argument("--tol", choices=["v1", "v2"], default="v2", help="tolerance map (v2 = real plate layout)")
    ap.add_argument("--pose", choices=["lio", "aruco"], default="lio", help="where the pose comes from")
    ap.add_argument("--house", action="store_true", help="start at PD, solid house walls, docking mode inside")
    ap.add_argument("--pad-err", type=float, default=0.0, help="pad vs marker placement error (m)")
    ap.add_argument("--hide", type=int, nargs="*", default=[], help="marker ids covered/missing, e.g. 23")
    ap.add_argument("-n", type=int, default=1000)
    a = ap.parse_args()
    env = DockEnv(drift=a.drift, tol=a.tol, pose=a.pose, house=a.house, pad_err=a.pad_err, hide=tuple(a.hide))
    tag = f"{a.drift}_{a.tol}" + (f"_{a.pose}" if a.pose != "lio" else "") + ("_house" if a.house else "") \
        + (f"_pad{round(1000 * a.pad_err)}mm" if a.pad_err > 0 else "") \
        + ("_hide" + "-".join(map(str, a.hide)) if a.hide else "")
    aim = (-env.drift_mean[0], -env.drift_mean[1])        # cancel the average drift
    results, summary = {}, {"drift_data": a.drift, "tolerance_map": a.tol, "pose": a.pose, "house": a.house, "pad_err_m": a.pad_err}
    for name, ctrl in (("aim at centre", RuleBasedDocker((0, 0))), ("aim corrected", RuleBasedDocker(aim))):
        results[name] = run(env, ctrl, a.n)
        summary[name] = stats(results[name])
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    with open(os.path.join(HERE, "results", f"baseline_summary_{tag}.json"), "w") as f:
        json.dump(summary, f, indent=1)
    plot(results, os.path.join(HERE, "results", f"baseline_runs_{tag}.png"), env.tol)

    print(f"Rule-based docking, {a.n} episodes each, drift = {a.drift}, map = {a.tol}, pose = {a.pose}, "
          f"house = {a.house}, pad error = {100 * a.pad_err:.0f} cm")
    print(f"{'':16}{'contact':>14}{'time':>8}{'final x (cm)':>16}{'final y (cm)':>16}")
    for name in ("aim at centre", "aim corrected"):
        s = summary[name]
        print(f"{name:16}{100 * s['contact_rate']:>8.1f} % ±{100 * s['ci95']:.1f}{s['mean_time_s']:>7.1f}s"
              f"{s['final_err_x_cm_mean_sd'][0]:>9.1f} ±{s['final_err_x_cm_mean_sd'][1]:<5}"
              f"{s['final_err_y_cm_mean_sd'][0]:>9.1f} ±{s['final_err_y_cm_mean_sd'][1]:<5}")
        print(f"{'':16}outcomes: {s['outcomes']}")
    print(f"\nSaved results/baseline_summary_{tag}.json and results/baseline_runs_{tag}.png")


if __name__ == "__main__":
    main()
