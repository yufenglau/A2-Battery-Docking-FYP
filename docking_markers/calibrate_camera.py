#!/usr/bin/env python3
"""
calibrate_camera.py - measure the A2 front camera's lens (focal length + distortion)
from photos of the printed ChArUco board.

Board (printed 25 Nov 2026, school printer shrank it to ~96 %):
    7 x 5 squares, DICT_4X4_50, IDs 0-16, square 30.7 mm, marker 23.0 mm (measured).

Run on the laptop (uses the sim venv, OpenCV 5.x):
    ~/unitree_a2/docking_sim/.venv-rl/bin/python calibrate_camera.py <folder with .jpg> \
        --out camera_calib_2026-11-25.json

What it does:
  1. finds the board corners in every photo,
  2. drops blurry photos and near-duplicates (the board held still gives many copies),
  3. calibrates (pinhole + 5 distortion terms), then removes photos with a big error and
     calibrates again,
  4. saves K, dist, image size, RMS error and the horizontal field of view to JSON,
  5. writes one undistorted example image so you can see straight lines become straight.
"""
import argparse
import glob
import json
import math
import os

import cv2
import numpy as np

SQUARE_M = 0.0307
MARKER_M = 0.0230
COLS, ROWS = 7, 5


def sharpness(gray):
    return cv2.Laplacian(gray, cv2.CV_64F).var()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--out", default="camera_calib.json")
    ap.add_argument("--min-corners", type=int, default=10)
    ap.add_argument("--max-views", type=int, default=45)
    args = ap.parse_args()

    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    board = cv2.aruco.CharucoBoard((COLS, ROWS), SQUARE_M, MARKER_M, dictionary)
    detector = cv2.aruco.CharucoDetector(board)

    files = sorted(glob.glob(os.path.join(args.folder, "*.jpg")))
    print(f"{len(files)} photos")
    views, size = [], None
    for f in files:
        img = cv2.imread(f)
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        size = gray.shape[::-1]
        ch_corners, ch_ids, _, _ = detector.detectBoard(gray)
        if ch_ids is None or len(ch_ids) < args.min_corners:
            continue
        views.append(dict(file=f, corners=ch_corners, ids=ch_ids, sharp=sharpness(gray),
                          centre=ch_corners.reshape(-1, 2).mean(0), n=len(ch_ids)))
    print(f"{len(views)} photos show the board with >= {args.min_corners} corners")
    if len(views) < 8:
        raise SystemExit("Too few usable photos - take more, with the whole board visible.")

    # drop the blurriest third, then near-duplicates (same place in the image, similar corner count)
    thr = np.percentile([v["sharp"] for v in views], 33)
    views = [v for v in views if v["sharp"] >= thr] if len(views) > 20 else views
    kept = []
    for v in sorted(views, key=lambda v: -v["sharp"]):
        if all(np.linalg.norm(v["centre"] - k["centre"]) > 40 or abs(v["n"] - k["n"]) > 4 for k in kept):
            kept.append(v)
        if len(kept) >= args.max_views:
            break
    print(f"{len(kept)} sharp, different views kept")

    def calib(vs):
        obj, img = [], []
        for v in vs:
            o, i = board.matchImagePoints(v["corners"], v["ids"])
            obj.append(o)
            img.append(i)
        rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(obj, img, size, None, None)
        per = []
        for o, i, r, t in zip(obj, img, rvecs, tvecs):
            p, _ = cv2.projectPoints(o, r, t, K, dist)
            per.append(float(np.sqrt(np.mean(np.sum((p.reshape(-1, 2) - i.reshape(-1, 2)) ** 2, 1)))))
        return rms, K, dist, per, tvecs

    rms, K, dist, per, tvecs = calib(kept)
    print(f"first pass RMS {rms:.3f} px")
    lim = max(1.0, 3 * np.median(per))
    kept2 = [v for v, e in zip(kept, per) if e <= lim]
    if len(kept2) >= 8 and len(kept2) < len(kept):
        rms, K, dist, per, tvecs = calib(kept2)
        kept = kept2
        print(f"second pass RMS {rms:.3f} px on {len(kept)} views")

    w, h = size
    hfov = 2 * math.degrees(math.atan(w / (2 * K[0, 0])))
    vfov = 2 * math.degrees(math.atan(h / (2 * K[1, 1])))
    dists = [float(np.linalg.norm(t)) for t in tvecs]
    res = dict(image_size=[w, h], K=K.tolist(), dist=dist.ravel().tolist(), rms_px=float(rms),
               hfov_deg=hfov, vfov_deg=vfov, n_views=len(kept),
               board_distance_m=[min(dists), max(dists)],
               board=dict(cols=COLS, rows=ROWS, square_m=SQUARE_M, marker_m=MARKER_M, dict="DICT_4X4_50"),
               views=[os.path.basename(v["file"]) for v in kept])
    with open(args.out, "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps({k: res[k] for k in ("image_size", "rms_px", "hfov_deg", "vfov_deg", "n_views",
                                          "board_distance_m")}, indent=1))
    print("K =", np.round(K, 1).tolist())
    print("dist =", np.round(dist.ravel(), 4).tolist())

    ex = cv2.imread(kept[0]["file"])
    und = cv2.undistort(ex, K, dist)
    both = np.hstack([cv2.resize(ex, (w // 2, h // 2)), cv2.resize(und, (w // 2, h // 2))])
    out_img = os.path.splitext(args.out)[0] + "_before_after.jpg"
    cv2.imwrite(out_img, both)
    print("example (left = raw, right = undistorted):", out_img)


if __name__ == "__main__":
    main()
