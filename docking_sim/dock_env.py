#!/usr/bin/env python3
"""
Step 4: the docking simulator as a Gymnasium environment (T20, version 0).

THE SET-UP (top view, pad frame)
  - The pad centre is (0, 0). The pad's long side (457 mm) runs along x.
  - The robot starts about 1 m behind the pad (x = -1.0 m), facing +x, with a random
    sideways offset (+-0.3 m) and heading error (+-20 deg): the "pre-dock pose".
  - Every 0.1 s the controller (rule-based or RL) sends ONE action:
        Move(vx, vy, wz)   capped at 0.10 m/s, 0.08 m/s, 0.30 rad/s
        or "lie down"      (ends the episode; only accepted once the robot has stopped,
                            below 1 cm/s; while still moving it just brakes the robot.
                            require_stop=False gives the old v0 behaviour.)

TWO LAYERS (see the outline, Figure 3)
  1. Approach layer: the body is moved directly, the way the real robot responds to Move():
       - speed follows the command with a lag (tau from sim_params.json, ~0.4 s)
       - plus speed wobble, heading wobble and side slip measured on 14 Nov
     No legs are simulated here, so one episode takes milliseconds.
  2. Lie-down layer: when the controller says "lie down", the body drifts by a random
     amount drawn from the REAL drift tests, then we check if both electrodes land on
     their plates. Fast mode looks the answer up in the MuJoCo tolerance map from 12 Nov
     (results/tolerance_grid.json, 6,975 full-physics lie-downs). full_physics=True runs a
     new MuJoCo lie-down instead (about 1 s each; use it to spot-check).

WHAT THE CONTROLLER SEES (observation, 8 numbers)
  pad pose relative to the robot as MEASURED (with FAST-LIO-like noise):
      x, y (m), cos(yaw), sin(yaw); measured speeds vx, vy, wz; time used (0..1)
  It never sees the true pose: like the real robot, it only knows its noisy estimate.

REWARD (for RL)
  +10  lie down with both electrodes on the plates (charging would start)
  -5   lie down anywhere else
  -5   leave the safe zone, or run out of time (60 s)
  -0.01 per step (be quick)  + small reward for getting closer to the pad centre

DOMAIN RANDOMISATION (each episode draws new values, so a policy can't over-fit one world)
  lag x0.7-1.3, wobble x0.5-1.5, pose noise x0.5-1.5, lie-down drift from the chosen data set.

Quick test:  ~/unitree_a2/docking_sim/.venv-rl/bin/python dock_env.py
"""
import json
import os

import gymnasium as gym
import numpy as np
from gymnasium import spaces

HERE = os.path.dirname(os.path.abspath(__file__))

VX_MAX, VY_MAX, WZ_MAX = 0.10, 0.08, 0.30      # m/s, m/s, rad/s (crawl speed near the pad)
DT = 0.1                                       # control step (s)
T_MAX = 60.0                                   # time limit (s)
STOP_SPEED = 0.01                              # "stopped" = below 1 cm/s before a lie-down is accepted
ZONE_X, ZONE_Y = (-1.6, 0.8), 0.8              # safe zone around the pad (m)
START_X, START_Y, START_YAW = -1.0, 0.30, np.radians(20)

DRIFT_SETS = {   # key in sim_params.json -> short name
    "tape": "2 Nov tape (4 trials)",
    "lio": "4 Nov FAST-LIO, stand-then-lie (11 trials)",
}


def load_params():
    with open(os.path.join(HERE, "sim_params.json")) as f:
        return json.load(f)


class ToleranceMap:
    """Fast lookup of the 12 Nov MuJoCo results: success for (dx, dy, yaw) of the lying body."""

    def __init__(self):
        with open(os.path.join(HERE, "results", "tolerance_grid.json")) as f:
            grid = json.load(f)
        self.dx = np.array(sorted({r["dx"] for r in grid}))
        self.dy = np.array(sorted({r["dy"] for r in grid}))
        self.yaw = np.array(sorted({r["yaw"] for r in grid}))
        self.ok = np.zeros((len(self.dx), len(self.dy), len(self.yaw)), dtype=bool)
        ix = {v: i for i, v in enumerate(self.dx)}
        iy = {v: i for i, v in enumerate(self.dy)}
        iz = {v: i for i, v in enumerate(self.yaw)}
        for r in grid:
            self.ok[ix[r["dx"]], iy[r["dy"]], iz[r["yaw"]]] = r["success"]

    def success(self, x, y, yaw_rad):
        yaw_deg = np.degrees(yaw_rad)
        yaw_deg = (yaw_deg + 90) % 180 - 90           # facing backwards is also allowed (pad is symmetric)
        if not (self.dx[0] <= x <= self.dx[-1] and self.dy[0] <= y <= self.dy[-1]
                and self.yaw[0] <= yaw_deg <= self.yaw[-1]):
            return False
        i = int(np.abs(self.dx - x).argmin())
        j = int(np.abs(self.dy - y).argmin())
        k = int(np.abs(self.yaw - yaw_deg).argmin())
        return bool(self.ok[i, j, k])


def full_physics_success(x, y, yaw_rad):
    """Slow path: a fresh MuJoCo lie-down with the full A2 model (about 1 s)."""
    import dock_tolerance_study as dts
    r = dts.run_one((float(x), float(y), float(np.degrees(yaw_rad))))
    return bool(r["success"])


class DockEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, drift="tape", randomise=True, full_physics=False, seed=None, require_stop=True):
        super().__init__()
        p = load_params()
        self.tau = p["tau_start_s"]["median"]
        self.cv = p["speed_noise_cv"]["median"]
        self.wob = np.radians(p["heading_wobble_deg_s"]["median"])
        self.slip = p["side_slip_ratio"]["median"]
        self.pose_xy_sd = p["pose_noise"]["xy_sd_m"]
        self.pose_yaw_sd = np.radians(p["pose_noise"]["yaw_sd_deg"])
        d = p["lie_down_drift"][DRIFT_SETS[drift]]
        self.drift_mean = np.array(d["mean_fwd_left_twist"])      # (m, m, deg)
        self.drift_sd = np.array(d["sd_fwd_left_twist"])
        self.randomise = randomise
        self.full_physics = full_physics
        # v1 (17 Nov): lie-down only once the robot has STOPPED (real procedure: stop -> stand -> lie).
        # v0 allowed lying while walking, and PPO exploited an untested guess (body slides forward).
        self.require_stop = require_stop
        self.tol = ToleranceMap()
        self.action_space = spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32)   # vx, vy, wz, lie
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(8,), dtype=np.float32)
        self._seed0 = seed

    # ---------------------------------------------------------------- helpers
    def _measure(self):
        """What the robot THINKS: true pose + per-episode bias + per-step noise."""
        x = self.s[0] + self.bias[0] + self.np_random.normal(0, self.k_pose * self.pose_xy_sd * 0.3)
        y = self.s[1] + self.bias[1] + self.np_random.normal(0, self.k_pose * self.pose_xy_sd * 0.3)
        yaw = self.s[2] + self.bias[2] + self.np_random.normal(0, self.k_pose * self.pose_yaw_sd * 0.3)
        return np.array([x, y, yaw])

    def _obs(self):
        m = self._measure()
        self.last_meas = m
        v = self.v
        return np.array([m[0], m[1], np.cos(m[2]), np.sin(m[2]),
                         v[0] / VX_MAX, v[1] / VY_MAX, v[2] / WZ_MAX, self.t / T_MAX], dtype=np.float32)

    def _dist(self):
        return float(np.hypot(self.s[0], self.s[1]) + 0.2 * abs(np.sin(self.s[2])))

    # ---------------------------------------------------------------- gym API
    def reset(self, seed=None, options=None):
        super().reset(seed=seed if seed is not None else self._seed0)
        self._seed0 = None
        r = self.np_random
        self.s = np.array([START_X + r.uniform(-0.1, 0.1), r.uniform(-START_Y, START_Y),
                           r.uniform(-START_YAW, START_YAW)])
        self.v = np.zeros(3)
        self.t = 0.0
        k = (lambda a, b: r.uniform(a, b)) if self.randomise else (lambda a, b: 1.0)
        self.k_tau, self.k_wob, self.k_pose = k(0.7, 1.3), k(0.5, 1.5), k(0.5, 1.5)
        # localisation bias for this episode (FAST-LIO is offset by a few cm, then stays there)
        self.bias = np.array([r.normal(0, self.k_pose * self.pose_xy_sd),
                              r.normal(0, self.k_pose * self.pose_xy_sd),
                              r.normal(0, self.k_pose * self.pose_yaw_sd)])
        self.prev_dist = self._dist()
        self.info_end = {}
        return self._obs(), {}

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=float), -1, 1)
        r_ = self.np_random
        stop_penalty = 0.0
        if a[3] > 0.5:                                   # ---- lie down
            moving = float(np.hypot(self.v[0], self.v[1]) + 0.3 * abs(self.v[2]))
            if not self.require_stop or moving < STOP_SPEED:
                return self._lie_down()
            a[:3] = 0.0                                  # still moving: the lie command only stops the robot
            stop_penalty = -0.05
        cmd = np.array([a[0] * VX_MAX, a[1] * VY_MAX, a[2] * WZ_MAX])
        tau = self.tau * self.k_tau
        self.v += (cmd - self.v) * (1 - np.exp(-DT / tau))           # first-order lag
        sp = np.hypot(self.v[0], self.v[1])
        v_act = self.v.copy()
        v_act[:2] *= 1 + r_.normal(0, self.cv * self.k_wob)          # speed wobble
        v_act[1] += r_.normal(0, self.slip * sp * self.k_wob)        # side slip while walking
        v_act[2] += r_.normal(0, self.wob * self.k_wob) * min(1.0, sp / 0.05 + abs(self.v[2]) / 0.1)
        c, s = np.cos(self.s[2]), np.sin(self.s[2])                  # body -> pad frame
        self.s += DT * np.array([c * v_act[0] - s * v_act[1], s * v_act[0] + c * v_act[1], v_act[2]])
        self.t += DT

        d = self._dist()
        reward = -0.01 + stop_penalty + 2.0 * (self.prev_dist - d)   # time cost + getting closer
        self.prev_dist = d
        out_zone = not (ZONE_X[0] <= self.s[0] <= ZONE_X[1] and abs(self.s[1]) <= ZONE_Y)
        if out_zone:
            self.info_end = {"result": "left zone"}
            return self._obs(), reward - 5.0, True, False, self._info()
        if self.t >= T_MAX:
            self.info_end = {"result": "timeout"}
            return self._obs(), reward - 5.0, False, True, self._info()
        return self._obs(), reward, False, False, self._info()

    def _lie_down(self):
        r_ = self.np_random
        moving = float(np.hypot(self.v[0], self.v[1]) + 0.3 * abs(self.v[2]))
        # drift measured on the real robot, rotated into the pad frame; lying while still moving adds more
        fwd, left, twist = r_.normal(self.drift_mean, self.drift_sd)
        fwd += 1.5 * moving * np.sign(self.v[0] if abs(self.v[0]) > 1e-6 else 1.0)
        c, s = np.cos(self.s[2]), np.sin(self.s[2])
        x = self.s[0] + c * fwd - s * left
        y = self.s[1] + s * fwd + c * left
        yaw = self.s[2] + np.radians(twist)
        ok = full_physics_success(x, y, yaw) if self.full_physics else self.tol.success(x, y, yaw)
        self.final = np.array([x, y, yaw])
        self.info_end = {"result": "contact" if ok else "missed", "final_x": x, "final_y": y,
                         "final_yaw_deg": float(np.degrees(yaw)), "moving_at_lie": moving}
        return self._obs(), (10.0 if ok else -5.0), True, False, self._info()

    def _info(self):
        return {"t": self.t, "true_pose": self.s.copy(), **self.info_end}


if __name__ == "__main__":
    env = DockEnv()
    obs, _ = env.reset(seed=0)
    print("observation:", np.round(obs, 3))
    total = 0.0
    for i in range(30):                      # walk forward for 3 s, then lie down
        obs, r, term, trunc, info = env.step([1, 0, 0, 0])
        total += r
    n_brake = 0
    while True:                              # keep saying "lie": it brakes first, then lies once stopped
        obs, r, term, trunc, info = env.step([0, 0, 0, 1])
        total += r
        if term or trunc:
            break
        n_brake += 1
    print(f"lie command braked the robot for {n_brake * DT:.1f} s before it was accepted")
    print("after 3 s forward + lie down:", info["result"], "| true pose", np.round(info["true_pose"], 3),
          "| total reward", round(total, 2))
    print("(expected 'missed': the robot is still ~0.7 m short of the pad)")
