"""Check the camera + marker pipeline: render the robot camera at known poses, estimate the pose
from the markers, compare with the truth. Saves the camera views to results/vision_check/."""
import os
import cv2
import mujoco
import numpy as np
import house_scene as hs
from aruco_pose import PoseFromMarkers, degrade, draw

OUT = os.path.join(hs.HERE, "results", "vision_check")
os.makedirs(OUT, exist_ok=True)
m, d = hs.build()
ren = mujoco.Renderer(m, hs.CAMERA["height"], hs.CAMERA["width"])
est = PoseFromMarkers(hs.intrinsics(), hs.marker_corners_world(), hs.CAMERA["pos"], hs.CAMERA["pitch_deg"])
rng = np.random.default_rng(0)
poses = [("PD", -1.20, 0.00, 0.0), ("PD_off", -1.10, 0.20, 8.0), ("PD_off2", -1.30, -0.22, -10.0),
         ("entrance", -0.70, 0.03, 3.0), ("halfway", -0.35, -0.02, -2.0), ("docked", 0.0, 0.0, 0.0),
         ("docked_off", 0.03, -0.04, 4.0)]
print(f"{'pose':12s} {'true x,y,yaw':>24s} {'est x,y,yaw':>24s}  ids        err(cm,cm,deg)  reproj")
for name, x, y, yaw in poses:
    hs.set_pose(m, d, x, y, np.radians(yaw))
    ren.update_scene(d, camera="front_cam", scene_option=hs.robot_cam_option())
    img = ren.render()
    for tag, im in (("clean", img), ("real", degrade(img, rng))):
        e = est.estimate(im)
        if e is None:
            print(f"{name:12s} {tag}: no marker"); continue
        dx, dy, dyaw = (e['x'] - x) * 100, (e['y'] - y) * 100, np.degrees(e['yaw']) - yaw
        print(f"{name+'/'+tag:12s} {x:+.3f},{y:+.3f},{yaw:+5.1f}   {e['x']:+.3f},{e['y']:+.3f},{np.degrees(e['yaw']):+5.1f}"
              f"  {str(e['ids']):10s} {dx:+5.1f},{dy:+5.1f},{dyaw:+4.1f}   {e['err_px']:.2f}")
        if tag == "real":
            cv2.imwrite(os.path.join(OUT, f"cam_{name}.jpg"),
                        cv2.cvtColor(draw(im, e, est.detect(im)), cv2.COLOR_RGB2BGR))
