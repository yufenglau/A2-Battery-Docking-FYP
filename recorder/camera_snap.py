#!/usr/bin/env python3
"""
A2 PRO front-camera snapshots for a recording session.

Saves one JPEG every 1/--fps seconds into <session>/camera/, named by the
wall-clock time (same clock as the CSVs), plus camera_index.csv. Uses the
same camera call as the teleop server (Go2 VideoClient.GetImageSample, which
works on the A2), so it needs the Unitree SDK copy in ~/a2_wireless on PC2.

Snapshots, not video: 1 fps at full size is about 0.1-0.2 MB per frame, so a
2-minute session is about 15-25 MB. The camera keeps working for the teleop
at the same time (it is a request/reply service, not a stream we take over).

Run on PC2 (no ROS env needed):
    PYTHONPATH=~/a2_wireless python3 camera_snap.py --session-dir <folder> --duration 120
"""

import argparse
import csv
import os
import sys
import time
from datetime import datetime


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session-dir", required=True, help="folder made by sensor_recorder.py")
    ap.add_argument("--duration", type=float, default=0, help="seconds (0 = until Ctrl+C)")
    ap.add_argument("--fps", type=float, default=1.0)
    ap.add_argument("--iface", default="eth0", help="PC2's wired port to the robot network")
    args = ap.parse_args()

    try:
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize
        from unitree_sdk2py.go2.video.video_client import VideoClient  # no A2 video client; this one works on the A2
    except ImportError as e:
        print(f"ERROR: {e}\nRun with PYTHONPATH=~/a2_wireless so the copied SDK is found.")
        sys.exit(1)

    folder = os.path.join(args.session_dir, "camera")
    os.makedirs(folder, exist_ok=True)
    ChannelFactoryInitialize(0, args.iface)
    video = VideoClient()
    video.SetTimeout(3.0)
    video.Init()

    period, t0 = 1.0 / args.fps, time.monotonic()
    saved = failed = 0
    with open(os.path.join(folder, "camera_index.csv"), "w", newline="", buffering=1) as f:
        w = csv.writer(f)
        w.writerow(["time_iso", "t_s", "file", "bytes"])
        try:
            while not args.duration or time.monotonic() - t0 < args.duration:
                t = time.monotonic()
                code, data = video.GetImageSample()
                if code == 0 and data:
                    now = datetime.now()
                    name = now.strftime("%H%M%S_%f")[:-3] + ".jpg"
                    with open(os.path.join(folder, name), "wb") as img:
                        img.write(bytes(data))
                    w.writerow([now.isoformat(timespec="milliseconds"), round(t - t0, 3), name, len(data)])
                    saved += 1
                else:
                    failed += 1
                    if failed in (1, 10, 100):
                        print(f"[camera] no frame (code {code}), {failed} so far")
                time.sleep(max(0.0, period - (time.monotonic() - t)))
        except KeyboardInterrupt:
            pass
    print(f"[camera] {saved} frames saved to {folder}, {failed} failed")


if __name__ == "__main__":
    main()
