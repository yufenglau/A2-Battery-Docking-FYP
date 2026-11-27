#!/usr/bin/env python3
"""
marker_check.py - where is the robot's camera relative to the wall markers? (real photos)

Wall frame (looking AT the wall from the room):
    x = along the wall, + to the RIGHT (= the robot's right when it faces the wall)
    y = up from the floor
    z = out of the wall into the room (distance from the wall)
Markers (printed 25 Nov 2026, measured 144 mm black square):
    22 centre (-0.12, 0.505, 0)   23 centre (+0.12, 0.505, 0)
    26 Nov: 20 (robot's left) and 21 (robot's right) added; pass real positions with --layout file.json

For every photo it prints the camera's distance from the wall, its sideways offset from the
pad centre line and its yaw (+ = camera turned to the right), using both markers together
(8 corners) and, as a check, each marker alone.

Run on the laptop:
    ~/unitree_a2/docking_sim/.venv-rl/bin/python marker_check.py <folder or .jpg ...> \
        --calib ~/a2_session_2026-11-25/camera_calib_2026-11-25.json [--annotate outdir]
"""
import argparse
import glob
import json
import math
import os

import cv2
import numpy as np

SIZE = 0.144
CENTRES = {22: (-0.12, 0.505), 23: (0.12, 0.505)}


def marker_corners_world(mid):
    cx, cy = CENTRES[mid]
    h = SIZE / 2
    # ArUco corner order: top-left, top-right, bottom-right, bottom-left (as seen from the room)
    return np.array([[cx - h, cy + h, 0], [cx + h, cy + h, 0], [cx + h, cy - h, 0], [cx - h, cy - h, 0]],
                    dtype=np.float64)


def pose(obj, img, K, dist):
    # SQPnP (global), then Levenberg-Marquardt refine. (IPPE gave wrong answers for 2 markers, 25 Nov test.)
    ok, rvec, tvec = cv2.solvePnP(obj, img, K, dist, flags=cv2.SOLVEPNP_SQPNP)
    if not ok:
        return None
    rvec, tvec = cv2.solvePnPRefineLM(obj, img, K, dist, rvec, tvec)
    R, _ = cv2.Rodrigues(rvec)
    cam = (-R.T @ tvec).ravel()              # camera position in the wall frame
    axis = R.T @ np.array([0.0, 0.0, 1.0])   # camera viewing direction in the wall frame
    yaw = math.degrees(math.atan2(axis[0], -axis[2]))
    p, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
    err = float(np.sqrt(np.mean(np.sum((p.reshape(-1, 2) - img.reshape(-1, 2)) ** 2, 1))))
    return dict(dist=cam[2], side=cam[0], height=cam[1], yaw=yaw, reproj_px=err, rvec=rvec, tvec=tvec)


def pose_fixed_height(obj, img, K, dist, h, start):
    """Camera height known (robot always docks at normal height): fit yaw, pitch, roll, side, distance.
    Two markers side by side cannot separate 'camera lower + tilted up' from 'camera higher + tilted down'
    (25 Nov 2026, stop A: 0.74 vs 1.02 px), so the height is fixed from the tape measurement."""
    def resid(p):
        yaw, pitch, roll, x, z = p
        cam = np.array([x, h, z])
        f = np.array([math.sin(yaw) * math.cos(pitch), math.sin(pitch), -math.cos(yaw) * math.cos(pitch)])
        r = np.cross(f, [0.0, 1.0, 0.0]); r /= np.linalg.norm(r); u = np.cross(r, f)
        cr, sr = math.cos(roll), math.sin(roll)
        R = np.vstack([cr * r + sr * u, -(-sr * r + cr * u), f])
        rv, _ = cv2.Rodrigues(R)
        pr, _ = cv2.projectPoints(obj, rv, -R @ cam, K, dist)
        return (pr.reshape(-1, 2) - img).ravel(), rv, -R @ cam
    p = np.array(start, float); lam = 1e-2
    for _ in range(100):
        r = resid(p)[0]; J = np.zeros((len(r), 5))
        for k in range(5):
            d = np.zeros(5); d[k] = 1e-6; J[:, k] = (resid(p + d)[0] - r) / 1e-6
        A = J.T @ J
        step = np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-9), -J.T @ r)
        if np.sum(resid(p + step)[0] ** 2) < np.sum(r ** 2):
            p = p + step; lam *= 0.5
        else:
            lam *= 4
    r, rv, tv = resid(p)
    return dict(dist=p[4], side=p[3], height=h, yaw=math.degrees(p[0]), pitch=math.degrees(p[1]),
                reproj_px=float(np.sqrt(np.mean(r ** 2) * 2)), rvec=rv, tvec=tv.reshape(3, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--calib", required=True)
    ap.add_argument("--annotate", default=None)
    ap.add_argument("--csv", default=None)
    ap.add_argument("--spacing", type=float, default=0.24, help="centre-to-centre of 22 and 23 (m)")
    ap.add_argument("--h22", type=float, default=0.505, help="floor to centre of marker 22 (m)")
    ap.add_argument("--h23", type=float, default=0.505, help="floor to centre of marker 23 (m)")
    ap.add_argument("--size", type=float, default=0.144, help="black square side (m)")
    ap.add_argument("--cam-height", type=float, default=0.505,
                    help="known camera height (m); 0 = solve it freely (ambiguous with two markers)")
    ap.add_argument("--layout", default=None,
                    help='JSON with measured marker centres, e.g. {"size": 0.144, "markers": {"20": [-0.28, 0.505], ...}} '
                         '(x = m to the RIGHT of the centre line, y = m above the floor). Overrides --spacing/--h22/--h23.')
    ap.add_argument("--ids", default=None, help="use only these marker IDs, e.g. 22,23 (for 2- vs 4-marker comparison)")
    args = ap.parse_args()
    global SIZE
    SIZE = args.size
    CENTRES[22] = (-args.spacing / 2, args.h22)
    CENTRES[23] = (args.spacing / 2, args.h23)
    if args.layout:                       # 26 Nov 2026: four markers 20/22/23/21 at measured positions
        lay = json.load(open(args.layout))
        SIZE = float(lay.get("size", SIZE))
        CENTRES.clear()
        for k, v in lay["markers"].items():
            CENTRES[int(k)] = (float(v[0]), float(v[1]))
    if args.ids:
        keep = {int(i) for i in args.ids.split(",")}
        for k in list(CENTRES):
            if k not in keep:
                CENTRES.pop(k)

    c = json.load(open(args.calib))
    K = np.array(c["K"], dtype=np.float64)
    dist = np.array(c["dist"], dtype=np.float64)
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50),
                                  cv2.aruco.DetectorParameters())

    files = []
    for i in args.inputs:
        files += sorted(glob.glob(os.path.join(i, "*.jpg"))) if os.path.isdir(i) else [i]
    if args.annotate:
        os.makedirs(args.annotate, exist_ok=True)
    rows = []
    print(f"{'photo':28s} seen   dist_m  side_cm  height_m  yaw_deg  err_px | 22 alone (dist, side) | 23 alone")
    for f in files:
        img = cv2.imread(f)
        if img is None:
            continue
        corners, ids, _ = det.detectMarkers(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        found = {}
        if ids is not None:
            for cn, i in zip(corners, ids.ravel()):
                if int(i) in CENTRES:
                    found[int(i)] = cn.reshape(4, 2).astype(np.float64)
        name = os.path.basename(f)
        if not found:
            print(f"{name:28s} none")
            rows.append(dict(photo=name, seen=""))
            continue
        obj = np.vstack([marker_corners_world(m) for m in sorted(found)])
        im = np.vstack([found[m] for m in sorted(found)])
        both = pose(obj, im, K, dist)
        if args.cam_height > 0 and both is not None:
            both = pose_fixed_height(obj, im, K, dist, args.cam_height,
                                     [math.radians(both["yaw"]), 0.0, 0.0, both["side"], both["dist"]])
        single = {m: pose(marker_corners_world(m), found[m], K, dist) for m in found}
        s = lambda m: (f"{single[m]['dist']:.3f}, {100 * single[m]['side']:+.1f}" if m in single and single[m]
                       else "  -  ")
        seen = "+".join(str(m) for m in sorted(found))
        print(f"{name:28s} {seen:5s} {both['dist']:7.3f} {100 * both['side']:+8.1f} {both['height']:9.3f} "
              f"{both['yaw']:+8.1f} {both['reproj_px']:7.2f} | {s(22):>14s} | {s(23)}")
        rows.append(dict(photo=name, seen=seen, dist_m=round(both['dist'], 4), side_cm=round(100 * both['side'], 2),
                         height_m=round(both['height'], 4), yaw_deg=round(both['yaw'], 2),
                         err_px=round(both['reproj_px'], 3)))
        if args.annotate:
            cv2.aruco.drawDetectedMarkers(img, [found[m].reshape(1, 4, 2).astype(np.float32) for m in sorted(found)],
                                          np.array(sorted(found)))
            cv2.drawFrameAxes(img, K, dist, both["rvec"], both["tvec"], 0.1)
            txt = f"dist {both['dist']:.3f} m  side {100 * both['side']:+.1f} cm  yaw {both['yaw']:+.1f} deg"
            cv2.putText(img, txt, (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 8)
            cv2.putText(img, txt, (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 3)
            cv2.imwrite(os.path.join(args.annotate, name), img)
    if args.csv and rows:
        import csv
        keys = ["photo", "seen", "dist_m", "side_cm", "height_m", "yaw_deg", "err_px"]
        with open(args.csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, keys)
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k, "") for k in keys})


if __name__ == "__main__":
    main()
