#!/usr/bin/env python3
"""
Pretend A2 for testing sensor_recorder.py on the laptop (no robot).

Publishes the same topics and message types as the real robot, at similar
rates, with slowly changing made-up values:
    /lowstate           unitree_hg/LowState        1000 Hz (12 motors + IMU)
    /lf/sportmodestate  unitree_go/SportModeState  20 Hz
    /lf/secondary_imu   unitree_hg/IMUState        100 Hz
    /lidar_a/imu        sensor_msgs/Imu            200 Hz (only with --lidar)
    /lidar_b/imu        sensor_msgs/Imu            200 Hz (only with --lidar)
    /uwbstate           unitree_go/UwbState        2 Hz

Run (after `a2local`):
    python3 fake_sensors.py
    python3 fake_sensors.py --lidar
"""

import argparse
import math
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu
from unitree_go.msg import SportModeState, UwbState
from unitree_hg.msg import IMUState, LowState


class FakeSensors(Node):
    def __init__(self, lidar):
        super().__init__("a2_fake_sensors")
        q = qos_profile_sensor_data
        self.low = self.create_publisher(LowState, "/lowstate", q)
        self.sport = self.create_publisher(SportModeState, "/lf/sportmodestate", q)
        self.imu2 = self.create_publisher(IMUState, "/lf/secondary_imu", q)
        self.uwb = self.create_publisher(UwbState, "/uwbstate", q)
        self.t0, self.tick = time.monotonic(), 0
        self.create_timer(0.001, self.pub_low)
        self.create_timer(0.05, self.pub_sport)
        self.create_timer(0.01, self.pub_imu2)
        self.create_timer(0.5, self.pub_uwb)
        if lidar:
            self.lidar = [self.create_publisher(Imu, t, q) for t in ("/lidar_a/imu", "/lidar_b/imu")]
            self.create_timer(0.005, self.pub_lidar)
        self.get_logger().info("publishing fake A2 sensor topics")

    def t(self):
        return time.monotonic() - self.t0

    def fill_imu(self, s):
        t = self.t()
        s.quaternion = [1.0, 0.0, 0.0, 0.0]
        s.gyroscope = [0.0, 0.0, 0.05 * math.sin(t)]
        s.accelerometer = [0.0, 0.0, 9.7]
        s.rpy = [0.0, 0.0, 0.0]
        s.temperature = 35

    def pub_low(self):
        m, t = LowState(), self.t()
        self.tick += 1
        m.tick = self.tick
        self.fill_imu(m.imu_state)
        for i in range(12):                      # a slow "walking" swing on every joint
            ms = m.motor_state[i]
            ms.mode = 1
            ms.q = 0.3 * math.sin(2.0 * t + i)
            ms.dq = 0.6 * math.cos(2.0 * t + i)
            ms.tau_est = 5.0 * math.cos(2.0 * t + i)
            ms.temperature = [40, 40]
        self.low.publish(m)

    def pub_sport(self):
        m, t = SportModeState(), self.t()
        m.mode = 3
        self.fill_imu(m.imu_state)
        m.velocity = [0.1, 0.0, 0.0]
        m.position = [0.1 * t, 0.0, 0.3]
        m.foot_force = [100, 120, 110, 105]
        self.sport.publish(m)

    def pub_imu2(self):
        s = IMUState()
        self.fill_imu(s)
        self.imu2.publish(s)

    def pub_uwb(self):
        u = UwbState()
        u.distance_est = 2.0
        self.uwb.publish(u)

    def pub_lidar(self):
        m = Imu()
        m.orientation.w = 1.0
        m.linear_acceleration.z = 9.7
        for p in self.lidar:
            p.publish(m)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lidar", action="store_true", help="also publish the two LiDAR IMUs")
    args = ap.parse_args()
    rclpy.init()
    node = FakeSensors(args.lidar)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
