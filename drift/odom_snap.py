# Read-only: average /Odometry (FAST-LIO, REP-103, point = front LiDAR IMU) over N s, print one JSON line.
import json, math, sys, time
import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
DUR = float(sys.argv[1]) if len(sys.argv) > 1 else 2.0
rclpy.init(); n = Node("odom_snap_yufeng"); buf = []
n.create_subscription(Odometry, "/Odometry", lambda m: buf.append(m), 50)
t0 = time.time()
while time.time() - t0 < DUR: rclpy.spin_once(n, timeout_sec=0.1)
if not buf: print(json.dumps({"ok": False, "err": "no /Odometry"})); sys.exit(1)
P = [sum(getattr(m.pose.pose.position, k) for m in buf) / len(buf) for k in "xyz"]
q = [sum(getattr(m.pose.pose.orientation, k) for m in buf) for k in "wxyz"]; s = math.sqrt(sum(v * v for v in q)); w, x, y, z = [v / s for v in q]
yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)); pitch = math.asin(max(-1, min(1, 2 * (w * y - z * x)))); roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
sx = max(m.pose.pose.position.x for m in buf) - min(m.pose.pose.position.x for m in buf)
print(json.dumps({"ok": True, "n": len(buf), "t": time.strftime("%H:%M:%S"), "x": P[0], "y": P[1], "z": P[2], "q": [w, x, y, z],
                  "yaw_deg": math.degrees(yaw), "pitch_deg": math.degrees(pitch), "roll_deg": math.degrees(roll), "x_spread_m": sx}))
