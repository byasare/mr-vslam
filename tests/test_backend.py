"""Pose-graph back end tests: drift correction, outlier robustness, and agreement with GTSAM."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vslam.backend import build_pose_graph
from vslam.geometry import invert_T, make_T, se3_exp


def circle(n=200, radius=20.0):
    """Ground-truth poses driving one lap of a circle (camera looks along +z, y down)."""
    poses = []
    for k in range(n):
        a = 2 * np.pi * k / n
        R = se3_exp(np.array([0, 0, 0, 0, a, 0]))[:3, :3]          # yaw about y
        poses.append(make_T(R, [radius * (1 - np.cos(a)), 0, radius * np.sin(a)]))
    return np.array(poses)


def drifting_odometry(gt, seed=0, noise=(0.01, 0.002), bias=0.002):
    rng = np.random.default_rng(seed)
    est = [gt[0]]
    for k in range(len(gt) - 1):
        Z = invert_T(gt[k]) @ gt[k + 1]
        xi = np.concatenate([rng.normal(0, noise[0], 3), rng.normal(0, noise[1], 3)])
        xi[4] += bias                                               # systematic yaw drift
        est.append(est[-1] @ Z @ se3_exp(xi))
    return np.array(est)


def ate(a, b):
    return float(np.sqrt(np.mean(np.sum((a[:, :3, 3] - b[:, :3, 3]) ** 2, axis=1))))


def true_loops(gt, pairs):
    return [(i, j, invert_T(gt[i]) @ gt[j]) for i, j in pairs]


def test_loop_closure_removes_drift():
    gt = circle()
    odo = drifting_odometry(gt)
    loops = true_loops(gt, [(0, 199), (2, 197), (5, 195)])
    g = build_pose_graph(odo, loops)
    g.optimize(verbose=False)
    before, after = ate(odo, gt), ate(g.trajectory(), gt)
    print(f"ATE before {before:.2f} m, after {after:.2f} m")
    assert after < 0.2 * before


def test_robust_kernel_rejects_bad_loop():
    gt = circle()
    odo = drifting_odometry(gt)
    loops = true_loops(gt, [(0, 199), (2, 197), (5, 195)])
    loops.append((50, 150, make_T(np.eye(3), [0, 0, 0])))          # wrong: these are 40 m apart
    g = build_pose_graph(odo, loops)
    g.optimize(verbose=False)
    assert ate(g.trajectory(), gt) < 0.3 * ate(odo, gt)


def test_matches_gtsam():
    gtsam = pytest.importorskip("gtsam")
    gt = circle(n=120)
    odo = drifting_odometry(gt, seed=3)
    loops = true_loops(gt, [(0, 119), (3, 116)])
    sig_o, sig_l = (0.02, 0.002), (0.1, 0.01)

    ours = build_pose_graph(odo, loops, sig_o, sig_l)
    ours.optimize(iterations=50, verbose=False, tol=1e-10)

    graph, init = gtsam.NonlinearFactorGraph(), gtsam.Values()
    # GTSAM's Pose3 tangent order is [rotation, translation]
    n_odo = gtsam.noiseModel.Diagonal.Sigmas(np.array([sig_o[1]] * 3 + [sig_o[0]] * 3))
    n_loop = gtsam.noiseModel.Robust.Create(
        gtsam.noiseModel.mEstimator.Cauchy.Create(3.0),
        gtsam.noiseModel.Diagonal.Sigmas(np.array([sig_l[1]] * 3 + [sig_l[0]] * 3)))
    graph.add(gtsam.PriorFactorPose3(0, gtsam.Pose3(odo[0]), gtsam.noiseModel.Isotropic.Sigma(6, 1e-6)))
    for k in range(len(odo) - 1):
        graph.add(gtsam.BetweenFactorPose3(k, k + 1, gtsam.Pose3(invert_T(odo[k]) @ odo[k + 1]), n_odo))
    for i, j, T in loops:
        graph.add(gtsam.BetweenFactorPose3(i, j, gtsam.Pose3(T), n_loop))
    for k, T in enumerate(odo):
        init.insert(k, gtsam.Pose3(T))
    params = gtsam.LevenbergMarquardtParams()
    params.setRelativeErrorTol(1e-10)
    res = gtsam.LevenbergMarquardtOptimizer(graph, init, params).optimize()
    theirs = np.array([res.atPose3(k).matrix() for k in range(len(odo))])

    diff = np.max(np.linalg.norm(ours.trajectory()[:, :3, 3] - theirs[:, :3, 3], axis=1))
    print(f"max position difference vs GTSAM: {diff * 1000:.2f} mm")
    assert diff < 0.01
