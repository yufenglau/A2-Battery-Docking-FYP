"""
aruco_pose.py - "where am I relative to the pad?" from ONE front-camera image.

Works the same on a MuJoCo render and on a real A2 camera frame: it only needs
  - the image,
  - the camera matrix K (+ lens distortion, from the ChArUco calibration on the real robot),
  - where the camera sits on the body (mount position + tilt),
  - where each marker is in the pad frame (from house_scene.marker_corners_world()).

Method
  1. OpenCV finds all DICT_4X4_50 markers; only our docking IDs (20-23) are kept.
  2. All their corners (4 per marker) go into ONE solvePnP: more markers = steadier answer.
     One marker alone uses IPPE_SQUARE (made for a single square).
  3. Camera pose -> body pose with the known camera mount. Output: x, y (m), yaw (rad)
     of base_link in the pad frame, plus how many markers and the reprojection error (px).

No MuJoCo import here on purpose, so this file can be copied to PC2 as it is.
"""
import cv2
import numpy as np

DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)


def _detector():
    p = cv2.aruco.DetectorParameters()
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX   # sub-pixel corners = better distance
    return cv2.aruco.ArucoDetector(DICT, p)


_DET = _detector()


def body_from_cv_rotation(pitch_deg):
    """3x3: columns = OpenCV camera axes (x right, y down, z forward) in the base_link frame."""
    th = np.radians(pitch_deg)
    R0 = np.array([[0, 0, 1],      # cv x = body -y ; cv y = body -z ; cv z = body +x
                   [-1, 0, 0],
                   [0, -1, 0]], dtype=float)
    c, s = np.cos(th), np.sin(th)
    Ry = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return Ry @ R0


class PoseFromMarkers:
    def __init__(self, K, corners_world, cam_pos, cam_pitch_deg, dist=None, ids=(20, 21, 22, 23)):
        self.K = np.asarray(K, float)
        self.dist = np.zeros(5) if dist is None else np.asarray(dist, float)
        self.world = {int(k): np.asarray(v, float) for k, v in corners_world.items() if int(k) in ids}
        self.R_b_c = body_from_cv_rotation(cam_pitch_deg)       # camera -> body rotation
        self.p_b_c = np.asarray(cam_pos, float)                 # camera position in the body

    def detect(self, img):
        gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        corners, ids, _ = _DET.detectMarkers(gray)
        found = {}
        if ids is not None:
            for c, i in zip(corners, ids.ravel()):
                if int(i) in self.world:
                    found[int(i)] = c.reshape(4, 2)
        return found

    def estimate(self, img):
        """Returns dict(x, y, yaw, n, ids, err_px) or None if no docking marker is seen."""
        found = self.detect(img)
        if not found:
            return None
        obj = np.concatenate([self.world[i] for i in found])
        pix = np.concatenate([found[i] for i in found]).astype(np.float64)
        if len(found) == 1:
            # IPPE_SQUARE wants the corners in the marker's own frame
            (i, c), = found.items()
            s = np.linalg.norm(self.world[i][1] - self.world[i][0]) / 2
            local = np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], float)
            ok, rvec, tvec = cv2.solvePnP(local, c.astype(np.float64), self.K, self.dist,
                                          flags=cv2.SOLVEPNP_IPPE_SQUARE)
            if not ok:
                return None
            # marker frame -> world: x_m = viewer's right (-y world), y_m = up (+z), z_m = towards viewer (-x)
            R_w_m = np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]], float)
            centre = self.world[i].mean(axis=0)
            R_c_m, _ = cv2.Rodrigues(rvec)
            R_w_c = R_w_m @ R_c_m.T
            p_w_c = centre - R_w_c @ tvec.ravel()
            proj, _ = cv2.projectPoints(local, rvec, tvec, self.K, self.dist)
        else:
            ok, rvec, tvec = cv2.solvePnP(obj, pix, self.K, self.dist, flags=cv2.SOLVEPNP_SQPNP)
            if not ok:
                return None
            rvec, tvec = cv2.solvePnPRefineLM(obj, pix, self.K, self.dist, rvec, tvec)
            R_c_w, _ = cv2.Rodrigues(rvec)
            R_w_c = R_c_w.T
            p_w_c = -R_w_c @ tvec.ravel()
            proj, _ = cv2.projectPoints(obj, rvec, tvec, self.K, self.dist)
        err = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - pix) ** 2, axis=1))))
        # camera pose -> body pose
        R_w_b = R_w_c @ self.R_b_c.T
        p_w_b = p_w_c - R_w_b @ self.p_b_c
        yaw = float(np.arctan2(R_w_b[1, 0], R_w_b[0, 0]))
        return {"x": float(p_w_b[0]), "y": float(p_w_b[1]), "z": float(p_w_b[2]), "yaw": yaw,
                "n": len(found), "ids": sorted(found), "err_px": err}


def degrade(img, rng, noise_sd=3.0, jpeg_q=70, blur_px=0.0):
    """Make a clean render look more like the real stream: sensor noise, JPEG, motion blur."""
    out = img.astype(np.float32)
    if blur_px >= 1.0:
        k = int(round(blur_px)) | 1
        kernel = np.zeros((k, k), np.float32)
        kernel[k // 2, :] = 1.0 / k                   # sideways blur (turning / walking sway)
        out = cv2.filter2D(out, -1, kernel)
    if noise_sd > 0:
        out = out + rng.normal(0, noise_sd, out.shape)
    out = np.clip(out, 0, 255).astype(np.uint8)
    if jpeg_q:
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(out, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, jpeg_q])
        out = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return out


def draw(img, est, found=None):
    """Debug overlay: marker outlines + the pose estimate as text."""
    out = img.copy()
    if found:
        for i, c in found.items():
            cv2.polylines(out, [c.astype(np.int32)], True, (0, 255, 0), 2)
            cv2.putText(out, str(i), tuple(c[0].astype(int)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    if est:
        txt = f"x {est['x']:+.3f}  y {est['y']:+.3f}  yaw {np.degrees(est['yaw']):+.1f}  n={est['n']}"
        cv2.putText(out, txt, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    return out
