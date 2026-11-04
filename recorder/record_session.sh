#!/bin/bash
# One recording session on PC2: all body sensors (CSV), optional camera snapshots,
# optional short LiDAR point-cloud clip (rosbag). Read-only: it never moves the robot.
#
#   bash record_session.sh LABEL SECONDS [--camera FPS] [--lidar SECONDS]
#   bash record_session.sh lying 120
#   bash record_session.sh walking 120 --camera 1 --lidar 10
#
# Output: ~/a2_recorder/sessions/<date>_<time>_<LABEL>/  (joints.csv, imu.csv, sport.csv, ...,
#         summary.txt, camera/, lidar_bag/)
# LiDAR clouds are big: about 3.4 GB per minute for both LiDARs (29 Oct bags on PC2), so keep
# --lidar short. The LiDAR driver must already be running for the clip and the LiDAR IMUs.
# Run the battery logger separately (it normally runs for the whole robot session).
set -u
LABEL=${1:?label, e.g. lying}; SECS=${2:?seconds}; shift 2
CAM_FPS=""; LIDAR_SECS=""
while [ $# -gt 0 ]; do
  case "$1" in
    --camera) CAM_FPS=$2; shift 2 ;;
    --lidar)  LIDAR_SECS=$2; shift 2 ;;
    *) echo "unknown option $1"; exit 1 ;;
  esac
done
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=~/a2_recorder/sessions
set +u                                # ROS setup files use unset variables
source ~/a2_battery/env.sh            # ROS + unitree_go/unitree_hg messages
set -u

python3 -u "$HERE/sensor_recorder.py" --label "$LABEL" --duration "$SECS" --out-dir "$OUT" &
REC=$!
sleep 2                               # let the recorder make the session folder
SESSION=$(ls -td "$OUT"/*_"$LABEL" | head -1)
echo "[session] $SESSION"

if [ -n "$CAM_FPS" ]; then
  PYTHONPATH=~/a2_wireless python3 -u "$HERE/camera_snap.py" --session-dir "$SESSION" \
    --duration "$((SECS - 2))" --fps "$CAM_FPS" &
fi
if [ -n "$LIDAR_SECS" ]; then
  timeout -s INT "$LIDAR_SECS" ros2 bag record -o "$SESSION/lidar_bag" /lidar_a/points /lidar_b/points \
    > "$SESSION/lidar_bag.log" 2>&1 &
fi

trap 'kill -INT $(jobs -p) 2>/dev/null' INT
wait
echo "[session] done: $SESSION"
du -sh "$SESSION"
