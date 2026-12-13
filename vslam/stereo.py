"""Stereo triangulation: left/right feature matches -> 3D points in the left camera frame.

KITTI images are rectified, so a point in the left image appears on the same row in the
right image, shifted left by the disparity d. Depth follows from similar triangles:

    Z = fx * baseline / d,   X = (u - cx) * Z / fx,   Y = (v - cy) * Z / fy
"""
from dataclasses import dataclass

import numpy as np

from .datasets import StereoCalib


@dataclass
class StereoConfig:
    max_row_diff: float = 2.0   # pixels; rectified matches must lie on (almost) the same row
    min_disparity: float = 1.0  # pixels; tiny disparities give huge, unreliable depths
    max_depth: float = 80.0     # metres; far points barely move and add noise


def triangulate(kps_l, kps_r, idx_l, idx_r, calib: StereoCalib, cfg: StereoConfig = StereoConfig()):
    """Triangulate matched keypoints.

    Returns:
        keep_l: indices into kps_l of the features that got a valid 3D point
        pts3d:  (N, 3) points in the left camera frame
    """
    if len(idx_l) == 0:
        return np.empty(0, int), np.zeros((0, 3))

    uv_l = np.array([kps_l[i].pt for i in idx_l])
    uv_r = np.array([kps_r[i].pt for i in idx_r])

    disparity = uv_l[:, 0] - uv_r[:, 0]
    row_diff = np.abs(uv_l[:, 1] - uv_r[:, 1])
    ok = (row_diff < cfg.max_row_diff) & (disparity > cfg.min_disparity)

    Z = np.zeros_like(disparity)
    Z[ok] = calib.fx * calib.baseline / disparity[ok]
    ok &= Z < cfg.max_depth

    u, v, Z = uv_l[ok, 0], uv_l[ok, 1], Z[ok]
    X = (u - calib.cx) * Z / calib.fx
    Y = (v - calib.cy) * Z / calib.fy
    return idx_l[ok], np.column_stack([X, Y, Z])
