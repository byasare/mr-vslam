"""Stereo visual odometry front end.

For every new stereo pair at time t+1:
  1. detect ORB features in the new left image
  2. match them against the previous left image's features that have 3D points
  3. solve PnP:  3D points (in camera t)  <->  2D pixels (in camera t+1)
     -> gives T_{t+1, t}, the motion between the two frames
  4. chain:  T_w_{t+1} = T_w_t @ inv(T_{t+1, t})
  5. triangulate the new frame's stereo matches so it can be the reference next time
"""
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

from .datasets import StereoCalib
from .features import FeatureConfig, OrbFeatures
from .geometry import invert_T, rvec_tvec_to_T
from .stereo import StereoConfig, triangulate


@dataclass
class VOConfig:
    features: FeatureConfig = field(default_factory=FeatureConfig)
    stereo: StereoConfig = field(default_factory=StereoConfig)
    pnp_reproj_err: float = 2.0     # pixels; RANSAC inlier threshold
    pnp_iterations: int = 300
    min_inliers: int = 20           # below this the frame is treated as a tracking failure


@dataclass
class Frame:
    """What we keep from a processed frame (for the next VO step and for loop closure)."""
    desc: np.ndarray        # descriptors of features WITH a 3D point
    pts3d: np.ndarray       # (N, 3) in this camera's frame
    uv: np.ndarray          # (N, 2) pixel coords of those features
    desc_all: np.ndarray    # descriptors of ALL left-image features
    uv_all: np.ndarray      # (M, 2) pixel coords of all left-image features
    K: Optional[np.ndarray] = None  # this frame's intrinsics if they vary (iPhone autofocus)


def pnp_motion(feat, ref: "Frame", cur: "Frame", K, cfg: "VOConfig"):
    """Relative pose T_cur_ref from ref's 3D points and cur's 2D features (PnP + RANSAC).

    Returns (T or None, n_matches, inlier index arrays into ref.pts3d / cur.uv_all).
    Used both for frame-to-frame odometry and to verify loop closures.
    """
    ip, ic = feat.match(ref.desc, cur.desc_all)
    if len(ip) < 6:
        return None, len(ip), None
    obj = ref.pts3d[ip].astype(np.float64)
    img = cur.uv_all[ic].astype(np.float64)
    if cur.K is not None:
        K = cur.K
    ok, rvec, tvec, inliers = cv2.solvePnPRansac(
        obj, img, K, None,
        iterationsCount=cfg.pnp_iterations,
        reprojectionError=cfg.pnp_reproj_err,
        confidence=0.999,
        flags=cv2.SOLVEPNP_EPNP,
    )
    if not ok or inliers is None or len(inliers) < cfg.min_inliers:
        return None, len(ip), None
    inl = inliers.ravel()
    # refine on inliers only with Levenberg-Marquardt
    rvec, tvec = cv2.solvePnPRefineLM(obj[inl], img[inl], K, None, rvec, tvec)
    return rvec_tvec_to_T(rvec, tvec), len(ip), (ip[inl], ic[inl])


@dataclass
class StepInfo:
    n_features: int = 0
    n_stereo: int = 0
    n_matches: int = 0
    n_inliers: int = 0
    ok: bool = True                 # PnP succeeded
    mode: str = "pnp"               # "pnp", "essential" (2D-2D fallback) or "constant" (velocity)
    # pixel coordinates of inlier tracks (prev -> curr), handy for drawing
    prev_uv: Optional[np.ndarray] = None
    curr_uv: Optional[np.ndarray] = None


class StereoVO:
    def __init__(self, calib: StereoCalib, cfg: VOConfig = VOConfig()):
        self.calib = calib
        self.cfg = cfg
        self.feat = OrbFeatures(cfg.features)
        self.K = calib.K.astype(np.float64)
        self.prev: Optional[Frame] = None
        self.T_w_c = np.eye(4)                 # current camera pose in world
        self.last_motion = np.eye(4)           # T_{t+1,t} used as a fallback on failure
        self.poses = []                         # list of 4x4 poses, one per frame
        self.last_frame: Optional[Frame] = None  # exposed so SLAM can keep keyframes

    # ------------------------------------------------------------------ #
    def _make_frame(self, left, right, *_):
        kps_l, desc_l = self.feat.detect(left)
        kps_r, desc_r = self.feat.detect(right)
        il, ir = self.feat.match(desc_l, desc_r)
        keep, pts3d = triangulate(kps_l, kps_r, il, ir, self.calib, self.cfg.stereo)
        uv_all = np.array([k.pt for k in kps_l], dtype=np.float32).reshape(-1, 2)
        return Frame(desc=desc_l[keep], pts3d=pts3d, uv=uv_all[keep],
                     desc_all=desc_l, uv_all=uv_all)

    def process(self, left: np.ndarray, right: np.ndarray, *extra) -> StepInfo:
        """Add one stereo pair. Returns diagnostics for this step.

        (RGBDVO calls this as process(gray, depth, K): `extra` carries the per-frame K.)
        """
        frame = self._make_frame(left, right, *extra)
        self.last_frame = frame
        info = StepInfo(n_features=len(frame.uv_all), n_stereo=len(frame.pts3d))

        if self.prev is None:                  # first frame defines the world origin
            self.prev = frame
            self.poses.append(self.T_w_c.copy())
            return info

        # 2-3. temporal matching + PnP: previous 3D features -> current left features
        motion, info.n_matches, inl = self._motion(self.prev, frame)
        if motion is not None and inl is not None:   # motion = T_{t+1, t}
            ip, ic = inl
            info.n_inliers = len(ip)
            info.prev_uv = self.prev.uv[ip]
            info.curr_uv = frame.uv_all[ic]

        if motion is None:
            info.ok = False
            motion = self._fallback_motion(self.prev, frame)
            info.mode = "essential"
            if motion is None:
                # tracking failure: assume constant velocity rather than stopping dead
                motion = self.last_motion
                info.mode = "constant"

        # 4. chain the motion onto the world pose
        self.T_w_c = self.T_w_c @ invert_T(motion)
        self.last_motion = motion
        self.poses.append(self.T_w_c.copy())
        self.prev = frame
        return info

    def _motion(self, ref: Frame, cur: Frame):
        """Frame-to-frame PnP. Overridden by RGBDVO to prefer metric (LiDAR) points."""
        return pnp_motion(self.feat, ref, cur, self.K, self.cfg)

    def _fallback_motion(self, ref: Frame, cur: Frame):
        """Motion estimate when PnP fails. None here; RGBDVO uses the essential matrix."""
        return None

    def trajectory(self) -> np.ndarray:
        return np.array(self.poses)


# --------------------------------------------------------------------------- #
# RGB-D variant (iPhone LiDAR): depth comes from the sensor instead of a stereo pair
# --------------------------------------------------------------------------- #
@dataclass
class DepthConfig:
    max_depth: float = 3.5      # metres; the phone clips LiDAR depth at ~3.6 m
    min_depth: float = 0.3
    max_rel_range: float = 0.05 # reject features on depth edges: (max-min)/depth in a 3x3 patch
    # Triangulation of features the LiDAR can't reach (buildings, cars, trees further away):
    tri_gap: int = 5            # frames back to triangulate against (~0.5 s, ~40 cm of walking)
    tri_min_parallax: float = 1.0   # degrees between the two viewing rays
    tri_max_reproj: float = 1.5     # pixels, in both views
    tri_max_depth: float = 40.0     # metres
    rotation: str = "essential"     # where frame-to-frame rotation comes from: "essential" or "pnp"


def rgbd_vo_config() -> VOConfig:
    """Defaults tuned for 960x720 iPhone frames (KITTI defaults are for 1241x376)."""
    return VOConfig(features=FeatureConfig(n_features=10000, grid_rows=8, grid_cols=10, per_cell=80,
                                           fast_threshold=5),
                    pnp_reproj_err=2.0, min_inliers=15)


def depth_at(depth: np.ndarray, uv: np.ndarray, img_shape, cfg: DepthConfig) -> np.ndarray:
    """Look up LiDAR depth for pixel coordinates of the colour image.

    The depth map is a low-resolution version of the same view, so pixel (u, v) maps to
    (u * dw / W, v * dh / H). Returns depths with NaN where there is no reliable value.
    """
    dh, dw = depth.shape
    H, W = img_shape[:2]
    x = np.clip(np.round(uv[:, 0] * dw / W).astype(int), 1, dw - 2)
    y = np.clip(np.round(uv[:, 1] * dh / H).astype(int), 1, dh - 2)
    patch = np.stack([depth[y + dy, x + dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1)], axis=1)
    z = depth[y, x]
    with np.errstate(invalid="ignore"):
        rng = np.nanmax(patch, axis=1) - np.nanmin(patch, axis=1)
        ok = np.isfinite(patch).all(axis=1) & (rng < cfg.max_rel_range * z) \
            & (z > cfg.min_depth) & (z < cfg.max_depth)
    return np.where(ok, z, np.nan)


def solve_translation(R, X, uv, K, thresh=2.0, min_inliers=8, iters=100, seed=0):
    """Camera translation t given a known rotation R, from 3D points X and their pixels uv.

    With Y = R X, the pinhole model u = fx (Y1+t1)/(Y3+t3) + cx is linear in t:
        t1 - x t3 = x Y3 - Y1,   t2 - y t3 = y Y3 - Y2   (x, y normalised coordinates)
    Solved with RANSAC (2 points per hypothesis) and refined on the inliers.
    Returns t (3,) or None.
    """
    if len(X) < min_inliers:
        return None
    Y = X @ R.T
    x = (uv[:, 0] - K[0, 2]) / K[0, 0]
    y = (uv[:, 1] - K[1, 2]) / K[1, 1]
    zeros, ones = np.zeros_like(x), np.ones_like(x)
    A = np.stack([np.column_stack([ones, zeros, -x]), np.column_stack([zeros, ones, -y])], 1)  # (N,2,3)
    b = np.column_stack([x * Y[:, 2] - Y[:, 0], y * Y[:, 2] - Y[:, 1]])                          # (N,2)

    def pix_err(t):
        Z = Y + t
        with np.errstate(divide="ignore", invalid="ignore"):
            du = K[0, 0] * (Z[:, 0] / Z[:, 2] - x)
            dv = K[1, 1] * (Z[:, 1] / Z[:, 2] - y)
            e = np.hypot(du, dv)
        return np.where(Z[:, 2] > 0, e, np.inf)

    rng = np.random.default_rng(seed)
    best = None
    for _ in range(iters):
        idx = rng.choice(len(X), 2, replace=False)
        t, *_ = np.linalg.lstsq(A[idx].reshape(-1, 3), b[idx].ravel(), rcond=None)
        inl = pix_err(t) < thresh
        if best is None or inl.sum() > best.sum():
            best = inl
    if best is None or best.sum() < min_inliers:
        return None
    for _ in range(2):                                   # refine on inliers
        t, *_ = np.linalg.lstsq(A[best].reshape(-1, 3), b[best].ravel(), rcond=None)
        best = pix_err(t) < thresh
        if best.sum() < min_inliers:
            return None
    return t


class RGBDVO(StereoVO):
    """Same front end as StereoVO, but each frame's 3D points come from a depth sensor
    (and from triangulation over time). Called as process(gray, depth, K).

    Walking with a phone, the LiDAR (max ~3.6 m) often sees only smooth pavement, so depth
    alone leaves too few 3D points. After each frame's pose is known we therefore also
    triangulate its other features against a frame `tri_gap` steps back. LiDAR points fix the
    metric scale; triangulated points (which inherit that scale from the poses) keep PnP
    well constrained, especially in rotation.
    """

    def __init__(self, calib: StereoCalib, cfg: VOConfig = None, depth_cfg: DepthConfig = DepthConfig()):
        super().__init__(calib, cfg or rgbd_vo_config())
        self.depth_cfg = depth_cfg
        self.history = deque(maxlen=depth_cfg.tri_gap + 1)   # (frame, T_w_c, tracked ok)
        self.n_lidar = self.n_tri = 0                         # 3D points of the last frame
        self.n_metric_steps = 0                               # steps solved from LiDAR points only
        self.n_speed_steps = 0                                # steps scaled by the walking-speed prior
        self.metric_steps = deque(maxlen=50)                  # recent LiDAR-solved step lengths

    def _make_frame(self, gray, depth, K=None):
        K = self.K if K is None else np.asarray(K, np.float64)
        kps, desc = self.feat.detect(gray)
        uv_all = np.array([k.pt for k in kps], dtype=np.float32).reshape(-1, 2)
        z = depth_at(depth, uv_all, gray.shape, self.depth_cfg) if len(uv_all) else np.zeros(0)
        keep = np.flatnonzero(np.isfinite(z))
        u, v, Z = uv_all[keep, 0], uv_all[keep, 1], z[keep]
        pts3d = np.column_stack([(u - K[0, 2]) * Z / K[0, 0], (v - K[1, 2]) * Z / K[1, 1], Z])
        frame = Frame(desc=desc[keep], pts3d=pts3d, uv=uv_all[keep],
                      desc_all=desc, uv_all=uv_all, K=K)
        frame.has3d = np.zeros(len(uv_all), bool)
        frame.has3d[keep] = True
        frame.n_metric = len(keep)          # the first n_metric 3D points come from LiDAR
        return frame

    def _motion(self, ref: Frame, cur: Frame):
        """Rotation from the essential matrix, metric translation from LiDAR points.

        1. Essential matrix on ALL matched features (no depth needed): an accurate rotation.
        2. Translation from the LiDAR 3D points with that rotation held fixed (linear least
           squares + RANSAC). This is metric, and its length updates the walking-speed estimate.
        3. If too few LiDAR points match, the direction of travel comes from all 3D points
           (LiDAR + triangulated) but the step LENGTH from the recent walking speed: the
           triangulated points alone make the scale shrink (~20% per segment on our walk).
        """
        if self.depth_cfg.rotation == "pnp":
            return self._motion_pnp(ref, cur)
        E = self._essential(ref, cur)
        n = getattr(ref, "n_metric", len(ref.pts3d))
        if E is None:
            return pnp_motion(self.feat, ref, cur, self.K, self.cfg)
        R = E[:3, :3]
        if n >= 6:
            il, ic = self.feat.match(ref.desc[:n], cur.desc_all)
            t = solve_translation(R, ref.pts3d[il], cur.uv_all[ic], cur.K,
                                  thresh=self.cfg.pnp_reproj_err, min_inliers=8)
            if t is not None:
                self.n_metric_steps += 1
                self.metric_steps.append(float(np.linalg.norm(t)))
                T = np.eye(4); T[:3, :3], T[:3, 3] = R, t
                return T, len(il), None
        # no metric solution: direction from all 3D points (or the essential matrix)
        ia, ic = self.feat.match(ref.desc, cur.desc_all)
        t = solve_translation(R, ref.pts3d[ia], cur.uv_all[ic], cur.K,
                              thresh=self.cfg.pnp_reproj_err, min_inliers=self.cfg.min_inliers)
        if t is None:
            return pnp_motion(self.feat, ref, cur, self.K, self.cfg)
        T = np.eye(4); T[:3, :3], T[:3, 3] = R, t
        return self._apply_speed(T), len(ia), None

    def _speed_prior(self):
        """Typical step length (m per frame) from recent LiDAR-solved steps, or None."""
        return float(np.median(self.metric_steps)) if len(self.metric_steps) >= 10 else None

    def _apply_speed(self, T, min_frac: float = 0.3, min_forward: float = 0.8):
        """Rescale T's translation to the walking-speed prior, keeping its direction.

        Only when the estimate already shows clear forward walking (step at least min_frac of
        the usual step, mostly along the viewing direction). Otherwise standing still or
        sidestepping would be blown up to a full step in a meaningless direction.
        """
        step = self._speed_prior()
        norm = np.linalg.norm(T[:3, 3])
        if step is None or norm < min_frac * step:
            return T
        C = -T[:3, :3].T @ T[:3, 3]           # where the new camera is, in the old camera frame
        if C[2] < min_forward * norm:
            return T
        T[:3, 3] *= step / norm
        self.n_speed_steps += 1
        return T

    def _motion_pnp(self, ref: Frame, cur: Frame):
        """Alternative: rotation from PnP on all 3D points, translation from LiDAR points."""
        res = pnp_motion(self.feat, ref, cur, self.K, self.cfg)
        if res[0] is None:
            return res
        T = res[0].copy()
        n = getattr(ref, "n_metric", len(ref.pts3d))
        if n >= 6:
            il, ic = self.feat.match(ref.desc[:n], cur.desc_all)
            t = solve_translation(T[:3, :3], ref.pts3d[il], cur.uv_all[ic], cur.K,
                                  thresh=self.cfg.pnp_reproj_err, min_inliers=8)
            if t is not None:
                T[:3, 3] = t
                self.n_metric_steps += 1
        return T, res[1], res[2]

    def process(self, gray, depth, K=None) -> StepInfo:
        info = super().process(gray, depth, K)
        frame = self.prev                                  # the frame just added
        self.n_lidar = len(frame.pts3d)
        if info.mode != "constant" and len(self.history) and self.history[-1][2]:
            ref, T_w_r, _ = self.history[0]
            self._triangulate(frame, self.T_w_c, ref, T_w_r)
        self.n_tri = len(frame.pts3d) - self.n_lidar
        self.history.append((frame, self.T_w_c.copy(), info.mode != "constant"))
        info.n_stereo = len(frame.pts3d)
        return info

    def _fallback_motion(self, ref: Frame, cur: Frame):
        """Essential-matrix motion when nothing metric is available. Gives the rotation and
        the direction of travel but not the distance, so the step length is taken from the
        previous frame (walking speed is roughly constant)."""
        T = self._essential(ref, cur)
        if T is not None:
            before = self.n_speed_steps
            T = self._apply_speed(T)              # unit translation -> walking-speed step
            if self.n_speed_steps == before:      # no prior yet / not walking forward
                T[:3, 3] *= np.linalg.norm(self.last_motion[:3, 3])
        return T

    def _essential(self, ref: Frame, cur: Frame, min_inliers: int = 30):
        """T_cur_ref from all matched features (essential matrix + RANSAC), unit translation."""
        ir, ic = self.feat.match(ref.desc_all, cur.desc_all)
        if len(ir) < min_inliers:
            return None
        # normalised image coordinates, so each frame can have its own K
        pr = cv2.undistortPoints(ref.uv_all[ir].reshape(-1, 1, 2).astype(np.float64), ref.K, None)
        pc = cv2.undistortPoints(cur.uv_all[ic].reshape(-1, 1, 2).astype(np.float64), cur.K, None)
        thr = 1.0 / cur.K[0, 0]                                 # ~1 pixel
        E, mask = cv2.findEssentialMat(pr, pc, np.eye(3), cv2.RANSAC, 0.999, thr)
        if E is None or E.shape != (3, 3) or mask.sum() < min_inliers:
            return None
        n, R, t, mask = cv2.recoverPose(E, pr, pc, np.eye(3), mask=mask)
        if n < min_inliers:
            return None
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, t.ravel()                    # T_cur_ref, |t| = 1
        return T

    def _triangulate(self, cur: Frame, T_w_c, ref: Frame, T_w_r):
        """Add 3D points for cur's depth-less features by triangulating against ref."""
        c = self.depth_cfg
        T_c_r = np.linalg.inv(T_w_c) @ T_w_r
        if np.linalg.norm(T_c_r[:3, 3]) < 0.05:            # standing still: no baseline
            return
        todo = np.flatnonzero(~cur.has3d)
        if len(todo) == 0:
            return
        ic, ir = self.feat.match(cur.desc_all[todo], ref.desc_all)
        if len(ic) < 8:
            return
        ic = todo[ic]
        Kc, Kr = cur.K, ref.K
        P_r = Kr @ np.hstack([np.eye(3), np.zeros((3, 1))])
        P_c = Kc @ T_c_r[:3, :]
        uv_c, uv_r = cur.uv_all[ic].astype(np.float64), ref.uv_all[ir].astype(np.float64)
        Xh = cv2.triangulatePoints(P_r, P_c, uv_r.T, uv_c.T)
        X_r = (Xh[:3] / Xh[3]).T                              # in ref camera
        X_c = X_r @ T_c_r[:3, :3].T + T_c_r[:3, 3]            # in cur camera

        def reproj(K, X, uv):
            p = X @ K.T
            return np.linalg.norm(p[:, :2] / p[:, 2:3] - uv, axis=1)

        with np.errstate(invalid="ignore", divide="ignore"):
            ray_r = X_r / np.linalg.norm(X_r, axis=1, keepdims=True)
            C_r = -T_c_r[:3, :3].T @ T_c_r[:3, 3]                 # cur camera centre, in ref frame
            ray_c = X_r - C_r
            ray_c /= np.linalg.norm(ray_c, axis=1, keepdims=True)
            parallax = np.degrees(np.arccos(np.clip(np.sum(ray_r * ray_c, axis=1), -1, 1)))
            ok = (X_r[:, 2] > c.min_depth) & (X_c[:, 2] > c.min_depth) & (X_c[:, 2] < c.tri_max_depth) \
                & (parallax > c.tri_min_parallax) \
                & (reproj(Kr, X_r, uv_r) < c.tri_max_reproj) & (reproj(Kc, X_c, uv_c) < c.tri_max_reproj)
        if not ok.any():
            return
        ic, X_c = ic[ok], X_c[ok]
        cur.desc = np.vstack([cur.desc, cur.desc_all[ic]])
        cur.pts3d = np.vstack([cur.pts3d, X_c])
        cur.uv = np.vstack([cur.uv, cur.uv_all[ic]])
        cur.has3d[ic] = True
