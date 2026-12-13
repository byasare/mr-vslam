"""Checks for the iPhone RGB-D additions: translation-with-known-rotation and depth lookup."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vslam.frontend import DepthConfig, depth_at, solve_translation
from vslam.geometry import se3_exp


def test_solve_translation_with_outliers():
    rng = np.random.default_rng(1)
    K = np.array([[660.0, 0, 480], [0, 660.0, 360], [0, 0, 1]])
    T = se3_exp(np.array([0.02, -0.01, -0.08, 0.01, -0.02, 0.005]))     # T_cur_ref
    X = np.column_stack([rng.uniform(-2, 2, 200), rng.uniform(0, 1.5, 200), rng.uniform(1, 3.5, 200)])
    Y = X @ T[:3, :3].T + T[:3, 3]
    uv = (Y @ K.T)[:, :2] / Y[:, 2:3] + rng.normal(0, 0.5, (200, 2))
    uv[:40] += rng.uniform(-80, 80, (40, 2))                              # 20% outliers
    t = solve_translation(T[:3, :3], X, uv, K)
    assert t is not None
    assert np.linalg.norm(t - T[:3, 3]) < 0.005                           # < 5 mm


def test_depth_at_rejects_edges_and_holes():
    depth = np.full((192, 256), 2.0, np.float32)
    depth[:, 128:] = 3.0                      # depth edge at column 128
    depth[50:60, 50:60] = np.nan              # hole
    uv = np.array([[100 * 960 / 256, 100 * 720 / 192],    # flat region -> 2.0
                   [128 * 960 / 256, 100 * 720 / 192],    # on the edge -> rejected
                   [55 * 960 / 256, 55 * 720 / 192]])     # in the hole -> rejected
    z = depth_at(depth, uv, (720, 960), DepthConfig())
    assert np.isclose(z[0], 2.0) and np.isnan(z[1]) and np.isnan(z[2])
