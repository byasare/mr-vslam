"""Quick trajectory metrics and plots. For report-quality numbers use `evo` (see README)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def ate_rmse(est: np.ndarray, gt: np.ndarray) -> float:
    """Absolute trajectory error (translation RMSE, metres), no alignment.

    Both trajectories start at the identity, so for stereo (metric scale) VO a plain
    comparison is meaningful. `evo_ape ... -a` additionally aligns them.
    """
    n = min(len(est), len(gt))
    d = est[:n, :3, 3] - gt[:n, :3, 3]
    return float(np.sqrt(np.mean(np.sum(d ** 2, axis=1))))


def umeyama_align(est: np.ndarray, gt: np.ndarray):
    """Best rigid (SE(3), no scale) alignment of est positions onto gt. Same as `evo -a`."""
    n = min(len(est), len(gt))
    X, Y = est[:n, :3, 3], gt[:n, :3, 3]
    mx, my = X.mean(0), Y.mean(0)
    U, _, Vt = np.linalg.svd((Y - my).T @ (X - mx) / n)
    D = np.diag([1, 1, np.sign(np.linalg.det(U) * np.linalg.det(Vt))])
    R = U @ D @ Vt
    return R, my - R @ mx


def ate_aligned(est: np.ndarray, gt: np.ndarray) -> dict:
    """ATE after Umeyama alignment: rmse / mean / median / max in metres (matches evo_ape -a)."""
    n = min(len(est), len(gt))
    R, t = umeyama_align(est, gt)
    err = np.linalg.norm(est[:n, :3, 3] @ R.T + t - gt[:n, :3, 3], axis=1)
    return dict(rmse=float(np.sqrt(np.mean(err ** 2))), mean=float(err.mean()),
                median=float(np.median(err)), max=float(err.max()))


def kitti_errors(est: np.ndarray, gt: np.ndarray, step: int = 10,
                 lengths=(100, 200, 300, 400, 500, 600, 700, 800)):
    """Official KITTI odometry metric: average relative error over 100-800 m segments.

    Returns (translation error in %, rotation error in deg per 100 m), the numbers the KITTI
    leaderboard and most papers report, so results can be compared with published methods.
    """
    n = min(len(est), len(gt))
    est, gt = est[:n], gt[:n]
    dist = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(gt[:, :3, 3], axis=0), axis=1))])
    t_errs, r_errs = [], []
    for s in range(0, n, step):
        for L in lengths:
            e = np.searchsorted(dist, dist[s] + L)
            if e >= n:
                continue
            d_gt = np.linalg.inv(gt[s]) @ gt[e]
            d_est = np.linalg.inv(est[s]) @ est[e]
            E = np.linalg.inv(d_est) @ d_gt
            t_errs.append(np.linalg.norm(E[:3, 3]) / L)
            ang = np.arccos(np.clip((np.trace(E[:3, :3]) - 1) / 2, -1, 1))
            r_errs.append(ang / L)
    if not t_errs:
        return float("nan"), float("nan")
    return 100 * float(np.mean(t_errs)), float(np.degrees(np.mean(r_errs)) * 100)


def final_drift_percent(est: np.ndarray, gt: np.ndarray) -> float:
    """End-point error as a percentage of the distance travelled."""
    n = min(len(est), len(gt))
    steps = np.linalg.norm(np.diff(gt[:n, :3, 3], axis=0), axis=1)
    dist = steps.sum()
    err = np.linalg.norm(est[n - 1, :3, 3] - gt[n - 1, :3, 3])
    return float(100 * err / dist) if dist > 0 else 0.0


def plot_slam(gt, vo, slam, loops, out: Path, title: str = "", gt_label: str = "Ground truth") -> None:
    """Ground truth vs VO vs optimised trajectory, with loop closures drawn in blue."""
    fig, ax = plt.subplots(figsize=(8, 8))
    if gt is not None:
        n = min(len(slam), len(gt))
        ax.plot(gt[:n, 0, 3], gt[:n, 2, 3], "k-", lw=2.5, label=gt_label)
    ax.plot(vo[:, 0, 3], vo[:, 2, 3], "-", color="tab:red", lw=1.2, alpha=0.8,
            label="Visual odometry (before)")
    ax.plot(slam[:, 0, 3], slam[:, 2, 3], "-", color="tab:green", lw=1.8,
            label="After loop closure")
    for k, (i, j, _) in enumerate(loops):
        ax.plot([slam[i, 0, 3], slam[j, 0, 3]], [slam[i, 2, 3], slam[j, 2, 3]],
                "-", color="tab:blue", lw=0.8, alpha=0.6,
                label="Loop closures" if k == 0 else None)
    ax.plot(slam[0, 0, 3], slam[0, 2, 3], "o", color="gold", mec="k", ms=9, label="Start")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("z (m)")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(alpha=0.3)
    ax.legend(loc="best")
    ax.set_title(title)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_topdown(est: np.ndarray, gt, out: Path, title: str = "") -> None:
    """Bird's-eye view (x vs z). The camera looks along +z, so x-z is the ground plane."""
    fig, ax = plt.subplots(figsize=(7, 7))
    if gt is not None:
        n = min(len(est), len(gt))
        ax.plot(gt[:n, 0, 3], gt[:n, 2, 3], "k-", lw=2, label="Ground truth")
    ax.plot(est[:, 0, 3], est[:, 2, 3], "-", color="tab:red", lw=1.5, label="Visual odometry")
    ax.plot(est[0, 0, 3], est[0, 2, 3], "go", ms=8, label="Start")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("z (m)")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(alpha=0.3)
    ax.legend()
    ax.set_title(title)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
