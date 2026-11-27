#!/usr/bin/env python3
"""
dock_house_sim.py - the full docking sequence inside the dog house, with the robot's CAMERA
reading the ArUco markers (MuJoCo render -> OpenCV -> pose -> controller). Laptop only.

THE SEQUENCE (same 4 stages as the docking plan, 23 Nov 2026)
  Stage 1  website brings the robot near PD. Sim: start anywhere within ARRIVE_M = 0.25 m of PD,
           heading error up to HEAD_TOL = 0.15 rad (the navigation website's own tolerances).
  Stage 2  ALIGN outside the house on the centre line (camera + markers), then ENTER: walk straight
           in, holding the line, and stop when the markers say the body is over the aim point.
  Stage 3  SETTLE: stop, average 1 s of camera poses, nudge if still off; wait; LIE DOWN.
           The lie-down slide is drawn from the REAL drift tests (sim_params.json) and the aim point
           is shifted by the mean slide to cancel it.
  Stage 4  CHECK: are both electrodes on their plates? (12 Nov MuJoCo tolerance map.) If not:
           stand up, back out, try again, max 3 attempts.

WHAT IS MADE IMPERFECT ON PURPOSE (new random values every episode)
  - walking: lag, speed wobble, heading wobble, side slip (14 Nov log, as in dock_env.py)
  - camera image: sensor noise, JPEG (like the real stream), sideways blur while turning,
    room light brightness 50-120 %
  - calibration errors: focal length +-2 %, camera tilt +-1 deg, camera mount +-5 mm
  - building errors: every marker +-5 mm from where the code thinks it is
  - pad placement: pad centre +-PAD_ERR (default 1 cm) from the place the markers say
  - lie-down slide: drawn from the chosen real data set (tape 2 Nov, or FAST-LIO 4 Nov)

--pose lio replaces the camera with a FAST-LIO-like pose (2 cm bias + noise, as dock_env.py),
so the two can be compared on the same starts.

Examples (from ~/unitree_a2/docking_sim):
  MUJOCO_GL=egl .venv-rl/bin/python house/dock_house_sim.py --episodes 200 --workers 6
  MUJOCO_GL=egl .venv-rl/bin/python house/dock_house_sim.py --episodes 200 --pose lio
  MUJOCO_GL=egl .venv-rl/bin/python house/dock_house_sim.py --video 3     # renders 3 episodes to mp4
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import house_scene as hs                      # noqa: E402
from dock_env import DRIFT_SETS, ToleranceMap, load_params   # noqa: E402

DT = 0.1                                      # control step (s) = camera frame used per step
VX_MAX, VY_MAX, WZ_MAX = 0.10, 0.08, 0.30     # crawl caps near the pad (same as dock_env)
ARRIVE_M, HEAD_TOL = 0.25, 0.15               # navigation website tolerances (mission.py)
ALIGN_X = -1.05                               # line-up point outside the entrance (body centre)
T_MAX = 150.0
MAX_ATTEMPTS = 3
WAIT_BEFORE_LIE = 10.0                        # real procedure: stand still >= 10 s, then lie (4 Nov)
TOL_X, TOL_Y, TOL_YAW = 0.02, 0.012, np.radians(1.5)   # "good enough to lie down" (well inside +-11/+-4.5 cm)


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class Episode:
    def __init__(self, seed, pose_src="aruco", drift="tape", pad_err=0.01, render=None, deadband=0.0):
        self.r = np.random.default_rng(seed)
        self.seed = seed
        self.pose_src = pose_src
        self.render = render                   # None, or a dict for video frames
        self.deadband = deadband
        p = load_params()
        r = self.r
        self.tau = p["tau_start_s"]["median"] * r.uniform(0.7, 1.3)
        k_wob = r.uniform(0.5, 1.5)
        self.cv = p["speed_noise_cv"]["median"] * k_wob
        self.wob = np.radians(p["heading_wobble_deg_s"]["median"]) * k_wob
        self.slip = p["side_slip_ratio"]["median"] * k_wob
        dr = p["lie_down_drift"][DRIFT_SETS[drift]]
        self.drift_mean = np.array(dr["mean_fwd_left_twist"])
        self.drift_sd = np.array(dr["sd_fwd_left_twist"])
        # aim point = pad centre minus the average lie-down slide (body frame ~ pad frame when aligned)
        self.aim = np.array([-self.drift_mean[0], -self.drift_mean[1], -np.radians(self.drift_mean[2])])
        # pad placement error: the TRUE pad centre vs the place the markers say it is
        a = r.uniform(0, 2 * np.pi)
        self.pad_off = np.array([np.cos(a), np.sin(a)]) * r.uniform(0, pad_err)
        # start: somewhere within ARRIVE_M of PD, heading within HEAD_TOL
        rr, th = ARRIVE_M * np.sqrt(r.uniform()), r.uniform(0, 2 * np.pi)
        self.s = np.array([hs.HOUSE["pd_x"] + rr * np.cos(th), rr * np.sin(th), r.uniform(-HEAD_TOL, HEAD_TOL)])
        self.v = np.zeros(3)
        self.t = 0.0
        self.est = None                        # filtered pose estimate (x, y, yaw)
        self.lost_steps = 0
        self.raw = []                          # raw (unfiltered) measurements, for 1-s averages
        self.log = []
        self.n_vision = self.n_vision_ok = 0
        # FAST-LIO-like source (for --pose lio): per-episode bias + per-step noise (dock_env values)
        self.lio_bias = np.array([r.normal(0, 0.02), r.normal(0, 0.02), r.normal(0, np.radians(1.0))])

    # ------------------------------------------------------------ world
    def move(self, cmd):
        r = self.r
        cmd = np.array(cmd, float)
        if self.deadband > 0:                  # A2 may not walk at tiny speeds (seen 6 Oct at 0.03-0.05 m/s)
            if np.hypot(cmd[0], cmd[1]) < self.deadband and abs(cmd[2]) < 0.05:
                cmd[:] = 0.0
        self.v += (cmd - self.v) * (1 - np.exp(-DT / self.tau))
        sp = np.hypot(self.v[0], self.v[1])
        va = self.v.copy()
        va[:2] *= 1 + r.normal(0, self.cv)
        va[1] += r.normal(0, self.slip * sp)
        va[2] += r.normal(0, self.wob) * min(1.0, sp / 0.05 + abs(self.v[2]) / 0.1)
        c, s = np.cos(self.s[2]), np.sin(self.s[2])
        self.s += DT * np.array([c * va[0] - s * va[1], s * va[0] + c * va[1], va[2]])
        self.s[2] = wrap(self.s[2])
        self.t += DT
        if self.est is not None:               # dead reckoning between camera fixes (odometry ~10 % short)
            ce, se = np.cos(self.est[2]), np.sin(self.est[2])
            self.est = self.est + DT * 0.9 * np.array([ce * cmd[0] - se * cmd[1], se * cmd[0] + ce * cmd[1],
                                                       cmd[2] / 0.9])

    def hit_wall(self):
        return hs.body_hits_house(*self.s)

    def stopped(self):
        return np.hypot(self.v[0], self.v[1]) + 0.3 * abs(self.v[2]) < 0.01

    # ------------------------------------------------------------ sensing
    def sense(self, legs=1.0):
        """One pose measurement (camera or LiDAR-like), merged into self.est."""
        if self.pose_src == "lio":
            n = np.array([self.r.normal(0, 0.006), self.r.normal(0, 0.006), self.r.normal(0, np.radians(0.3))])
            meas = self.s + self.lio_bias + n
            info = {"n": 0}
        else:
            meas, info = self.render.see(self, legs)
            self.n_vision += 1
            if meas is not None:
                self.n_vision_ok += 1
        if meas is None:
            self.lost_steps += 1
            return None
        self.lost_steps = 0
        self.raw.append(np.array(meas, float))
        if self.est is None:
            self.est = np.array(meas, float)
        else:                                  # light smoothing: camera noise vs walking wobble
            a = 0.6
            d = np.array(meas) - self.est
            d[2] = wrap(d[2])
            self.est = self.est + a * d
            self.est[2] = wrap(self.est[2])
        return info

    # ------------------------------------------------------------ control helpers
    def body_cmd(self, target, kx=0.8, ky=1.0, kw=1.5, vx_min=0.0):
        e = self.est
        ex, ey = target[0] - e[0], target[1] - e[1]
        c, s = np.cos(e[2]), np.sin(e[2])
        bx, by = c * ex + s * ey, -s * ex + c * ey
        vx = np.clip(kx * bx, -VX_MAX, VX_MAX)
        if vx_min and 0 <= vx < vx_min and bx > 0.004:
            vx = vx_min
        return [vx, np.clip(ky * by, -VY_MAX, VY_MAX), np.clip(kw * wrap(target[2] - e[2]), -WZ_MAX, WZ_MAX)]

    def step(self, cmd, stage, legs=1.0):
        self.move(cmd)
        info = self.sense(legs)
        self.log.append((self.t, stage, *self.s, *(self.est if self.est is not None else (np.nan,) * 3)))
        if self.render is not None and self.render.recording:
            self.render.frame(self, stage, legs)
        return info

    # ------------------------------------------------------------ the sequence
    def run(self, tol_map):
        out = {"seed": int(self.seed), "pose": self.pose_src, "start": self.s.round(3).tolist(), "attempts": []}
        self.sense()
        if self.est is None:                    # nothing seen at the start: turn slowly to find markers
            for _ in range(60):
                self.step([0, 0, 0.2 * np.sign(-self.s[1] or 1)], "search")
                if self.est is not None:
                    break
        if self.est is None:
            out.update(result="no markers at start", t=self.t)
            return out
        for attempt in range(1, MAX_ATTEMPTS + 1):
            res = self.attempt(tol_map)
            out["attempts"].append(res)
            if res["result"] in ("charging", "hit wall", "timeout", "lost markers"):
                break
            if attempt < MAX_ATTEMPTS:
                self.back_out()
        last = out["attempts"][-1]
        out.update(result=last["result"], t=round(self.t, 1), n_attempts=len(out["attempts"]),
                   vision_ok=round(self.n_vision_ok / max(1, self.n_vision), 3))
        return out

    def _phase(self, target, stage, done, vx_min=0.0, t_lim=40.0):
        t0 = self.t
        while self.t - t0 < t_lim:
            if self.t > T_MAX:
                return "timeout"
            if self.lost_steps > 15:
                return "lost markers"
            cmd = self.body_cmd(target, vx_min=vx_min)
            self.step(cmd, stage)
            if self.hit_wall():
                return "hit wall"
            if done():
                return None
        return "timeout"

    def attempt(self, tol_map):
        # ALIGN outside on the centre line - COARSE on purpose (first run, 23 Nov: a strict 1.5 cm rule
        # timed out in 10/300 runs, because from 1.9 m the two back markers only give y to ~+-4 cm per
        # frame). The fine correction happens while walking in, where the camera gets sharper.
        n0 = len(self.raw)

        def aligned():
            if len(self.raw) - n0 < 10:
                return False
            e = np.mean(self.raw[-10:], axis=0)            # 1 s average of raw camera poses
            return (abs(e[0] - ALIGN_X) < 0.06 and abs(e[1] - self.aim[1]) < 0.03
                    and abs(wrap(e[2] - self.aim[2])) < np.radians(3))
        why = self._phase([ALIGN_X, self.aim[1], self.aim[2]], "align", aligned)
        if why:
            return {"result": why, "t": round(self.t, 1)}

        # ENTER: straight in along the line; stop early by the lag distance (v * tau)
        def arrived():
            return self.est[0] >= self.aim[0] - max(0.0, self.v[0]) * self.tau
        why = self._phase(list(self.aim), "enter", arrived, vx_min=0.04)
        if why:
            return {"result": why, "t": round(self.t, 1)}

        # SETTLE: stop, average the camera, nudge if needed (max 4 nudges)
        for nudge in range(5):
            while not self.stopped():
                self.step([0, 0, 0], "settle")
            poses = []
            for _ in range(10):
                self.step([0, 0, 0], "settle")
                poses.append(self.est.copy())
            e = np.mean(poses, axis=0)
            err = e - self.aim
            if abs(err[0]) < TOL_X and abs(err[1]) < TOL_Y and abs(wrap(err[2])) < TOL_YAW:
                break
            if nudge == 4:
                break
            for _ in range(8):                 # 0.8 s nudge towards the aim point, then re-check
                self.step(self.body_cmd(list(self.aim), kx=1.0, ky=1.2, kw=2.0, vx_min=0.0), "nudge")
                if self.hit_wall():
                    return {"result": "hit wall", "t": round(self.t, 1)}

        # WAIT (stand still), then LIE DOWN with a real-data slide
        for _ in range(int(WAIT_BEFORE_LIE / DT)):
            self.step([0, 0, 0], "wait")
        fwd, left, twist = self.r.normal(self.drift_mean, self.drift_sd)
        c, s = np.cos(self.s[2]), np.sin(self.s[2])
        start = self.s.copy()
        final = self.s + np.array([c * fwd - s * left, s * fwd + c * left, np.radians(twist)])
        if self.render is not None and self.render.recording:
            for k in range(1, 16):              # 1.5 s lie-down animation
                f = k / 15
                self.s = start + f * (final - start)
                self.t += DT
                self.render.frame(self, "lie down", legs=1 - f)
        self.s = final
        # CHECK: electrodes on plates? (position relative to the TRUE pad)
        rel = self.s[:2] - self.pad_off
        ok = tol_map.success(rel[0], rel[1], self.s[2])
        res = {"result": "charging" if ok else "missed", "t": round(self.t, 1),
               "final_rel_pad_cm": (rel * 100).round(1).tolist(), "final_yaw_deg": round(float(np.degrees(self.s[2])), 1)}
        if self.render is not None and self.render.recording:
            for _ in range(20):
                self.t += DT
                self.render.frame(self, "CHARGING" if ok else "no contact -> retry", legs=0.0)
        return res

    def back_out(self):
        """Stand up and walk backwards to the line-up point (markers 22/23 stay in view)."""
        for _ in range(20):
            self.t += DT
            if self.render is not None and self.render.recording:
                self.render.frame(self, "stand up", legs=min(1.0, (_ + 1) / 15))
        self.sense()
        t0 = self.t
        while self.est[0] > ALIGN_X + 0.05 and self.t - t0 < 30:
            self.step([-VX_MAX, *self.body_cmd([self.est[0], self.aim[1], self.aim[2]])[1:]], "back out")


# ---------------------------------------------------------------- camera / video worker state
class Vision:
    """Owns the MuJoCo model + renderer in this process. One per worker."""

    def __init__(self, record=False, size=None):
        import mujoco
        from aruco_pose import PoseFromMarkers, degrade
        self.mj = mujoco
        self.degrade = degrade
        self.m, self.d = hs.build()
        self.ren = mujoco.Renderer(self.m, hs.CAMERA["height"], hs.CAMERA["width"])
        self.opt = hs.robot_cam_option()
        self.PoseFromMarkers = PoseFromMarkers
        self.recording = record
        self.frames = []
        if record:
            self.vid = mujoco.Renderer(self.m, 540, 960)
        self.light_ids = [mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_LIGHT, n) for n in ("room", "house")]
        self.light0 = {i: self.m.light_diffuse[i].copy() for i in self.light_ids}

    def new_episode(self, ep):
        r = ep.r
        for i in self.light_ids:
            self.m.light_diffuse[i] = self.light0[i] * r.uniform(0.5, 1.2)
        K = hs.intrinsics().copy()
        K[0, 0] *= 1 + r.normal(0, 0.02 / 2)         # calibration error (sd so ~95 % within +-2 %)
        K[1, 1] = K[0, 0]
        pos = np.array(hs.CAMERA["pos"]) + r.normal(0, 0.005 / 2, 3)
        pitch = hs.CAMERA["pitch_deg"] + r.normal(0, 1.0 / 2)
        corners = {k: v + r.normal(0, 0.005 / 2, 3) for k, v in hs.marker_corners_world().items()}  # shifts each corner
        # move each marker as one piece (a real marker is rigid): use the mean shift per marker
        for k in corners:
            nominal = hs.marker_corners_world()[k]
            corners[k] = nominal + (corners[k] - nominal).mean(axis=0)
        self.est = self.PoseFromMarkers(K, corners, pos, pitch)
        self.frames = []
        self.traj = []
        self.last_img = None
        self.last_found = None

    def see(self, ep, legs=1.0):
        hs.set_pose(self.m, self.d, *ep.s, legs=legs)
        self.ren.update_scene(self.d, camera="front_cam", scene_option=self.opt)
        img = self.ren.render()
        blur = abs(ep.v[2]) * hs.intrinsics()[0, 0] * 0.02 + 2.0 * np.hypot(*ep.v[:2])
        img = self.degrade(img, ep.r, noise_sd=3.0, jpeg_q=70, blur_px=blur)
        e = self.est.estimate(img)
        self.last_img, self.last_est = img, e
        if e is None:
            return None, {"n": 0}
        return np.array([e["x"], e["y"], e["yaw"]]), e

    def frame(self, ep, stage, legs=1.0):
        """One video frame: overview (roof hidden) | robot camera with detections."""
        import cv2
        from aruco_pose import draw
        hs.set_pose(self.m, self.d, *ep.s, legs=legs)
        cam = self.mj.MjvCamera()
        cam.lookat[:] = [-0.35, 0, 0.25]
        cam.distance, cam.azimuth, cam.elevation = 3.0, 25, -45
        self.vid.update_scene(self.d, camera=cam, scene_option=hs.overview_option(roof=False))
        over = self.vid.render().copy()
        if self.last_img is not None and legs > 0.99:
            camimg = draw(self.last_img, self.last_est, self.est.detect(self.last_img))
        else:
            self.ren.update_scene(self.d, camera="front_cam", scene_option=self.opt)
            camimg = self.ren.render().copy()
        camimg = cv2.resize(camimg, (960, 540))
        e = ep.est if ep.est is not None else (np.nan,) * 3
        lines = [f"t {ep.t:5.1f} s   stage: {stage}",
                 f"true  x {ep.s[0]:+.3f}  y {ep.s[1]:+.3f}  yaw {np.degrees(ep.s[2]):+5.1f}",
                 f"est   x {e[0]:+.3f}  y {e[1]:+.3f}  yaw {np.degrees(e[2]):+5.1f}"]
        for i, t in enumerate(lines):
            cv2.putText(over, t, (14, 30 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        cv2.putText(camimg, "robot front camera (sim)", (14, 520), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        self.frames.append(np.concatenate([over, camimg], axis=1))
        self.traj.append([round(ep.t, 2), stage, *np.round(ep.s, 4).tolist(), round(float(legs), 3)])

    def close(self):
        self.ren.close()
        if self.recording:
            self.vid.close()


# ---------------------------------------------------------------- workers
_V = None
_TOL = None


def _init(record):
    global _V, _TOL
    _TOL = ToleranceMap()
    _V = Vision(record=record)


def _run(args):
    seed, pose_src, drift, pad_err, deadband = args
    ep = Episode(seed, pose_src=pose_src, drift=drift, pad_err=pad_err, render=_V, deadband=deadband)
    _V.new_episode(ep)
    out = ep.run(_TOL)
    return out


def summarise(rows):
    n = len(rows)
    res = {}
    for r in rows:
        res[r["result"]] = res.get(r["result"], 0) + 1
    first = sum(1 for r in rows if r["attempts"] and r["attempts"][0]["result"] == "charging")
    ok = [r for r in rows if r["result"] == "charging"]
    t_ok = [r["t"] for r in ok]
    fe = np.array([r["attempts"][-1]["final_rel_pad_cm"] for r in rows if r["attempts"] and
                   "final_rel_pad_cm" in r["attempts"][-1]])
    return {"episodes": n,
            "charging_within_3_attempts_pct": round(100 * len(ok) / n, 1),
            "charging_first_attempt_pct": round(100 * first / n, 1),
            "results": res,
            "time_to_charge_s_median": round(float(np.median(t_ok)), 1) if t_ok else None,
            "time_to_charge_s_p90": round(float(np.percentile(t_ok, 90)), 1) if t_ok else None,
            "final_offset_cm_mean_fwd_left": fe.mean(axis=0).round(2).tolist() if len(fe) else None,
            "final_offset_cm_sd_fwd_left": fe.std(axis=0).round(2).tolist() if len(fe) else None,
            "camera_frames_with_markers_pct": round(100 * float(np.mean([r.get("vision_ok", 1) for r in rows])), 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--workers", type=int, default=max(1, min(6, os.cpu_count() - 2)))
    ap.add_argument("--pose", choices=["aruco", "lio"], default="aruco")
    ap.add_argument("--drift", choices=list(DRIFT_SETS), default="tape")
    ap.add_argument("--pad-err", type=float, default=0.01, help="pad placement error vs markers (m)")
    ap.add_argument("--deadband", type=float, default=0.0, help="ignore walking commands below this (m/s)")
    ap.add_argument("--seed0", type=int, default=1000)
    ap.add_argument("--video", type=int, default=0, help="render this many episodes to mp4 instead")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    out_dir = os.path.join(HERE, "results")
    os.makedirs(out_dir, exist_ok=True)
    tag = a.tag or f"{a.pose}_{a.drift}_pad{int(a.pad_err * 1000)}mm" + (f"_db{a.deadband}" if a.deadband else "")

    if a.video:
        import imageio.v2 as imageio
        _init(record=True)
        for k in range(a.video):
            seed = a.seed0 + k
            ep = Episode(seed, pose_src=a.pose, drift=a.drift, pad_err=a.pad_err, render=_V, deadband=a.deadband)
            _V.new_episode(ep)
            res = ep.run(_TOL)
            path = os.path.join(out_dir, f"dock_house_{tag}_seed{seed}.mp4")
            w = imageio.get_writer(path, fps=10, codec="libx264", quality=7, macro_block_size=1)
            for f in _V.frames:
                w.append_data(f)
            w.close()
            with open(path.replace(".mp4", ".json"), "w") as f:     # for: house/view_house.py --replay
                json.dump({"result": res, "traj": _V.traj}, f)
            print(f"seed {seed}: {res['result']} after {res.get('n_attempts')} attempt(s), {res['t']} s -> {path}")
        _V.close()
        return

    jobs = [(a.seed0 + i, a.pose, a.drift, a.pad_err, a.deadband) for i in range(a.episodes)]
    t0 = time.time()
    rows = []
    with mp.get_context("spawn").Pool(a.workers, initializer=_init, initargs=(False,)) as pool:
        for i, r in enumerate(pool.imap_unordered(_run, jobs)):
            rows.append(r)
            if (i + 1) % 20 == 0:
                print(f"  {i + 1}/{a.episodes} done ({time.time() - t0:.0f} s)", flush=True)
    rows.sort(key=lambda r: r["seed"])
    s = summarise(rows)
    s.update(settings=vars(a), camera=hs.CAMERA, house=hs.HOUSE, wall_clock_s=round(time.time() - t0, 1))
    with open(os.path.join(out_dir, f"runs_{tag}.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    with open(os.path.join(out_dir, f"summary_{tag}.json"), "w") as f:
        json.dump(s, f, indent=1)
    print(json.dumps({k: v for k, v in s.items() if k not in ("camera", "house", "settings")}, indent=1))


if __name__ == "__main__":
    main()
