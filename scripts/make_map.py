"""Build a coloured 3D point-cloud map of an iPhone recording from the optimised trajectory.

    python scripts/make_map.py --data ..\\campus_parts --poses results\\campus_slam.txt
    python scripts/make_map.py --data ..\\campus_parts --poses results\\campus_vo.txt --out results\\campus_map_vo.ply

Writes a .ply (open it in CloudCompare or MeshLab) and a top-down + perspective preview .png.
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vslam.datasets import Record3D, load_poses_kitti
import cv2

from vslam.mapping import build_map, chase_camera, render_view, save_ply, to_ground_frame


def topdown(g_pts, rgb, g_traj, out: Path, title: str, n_max=600_000):
    """Bird's-eye view, long side horizontal."""
    rng = np.random.default_rng(0)
    idx = rng.choice(len(g_pts), min(n_max, len(g_pts)), replace=False)
    p, c = g_pts[idx], rgb[idx] / 255.0
    swap = np.ptp(p[:, 1]) > np.ptp(p[:, 0])        # put the long axis along x
    x, y = (p[:, 1], -p[:, 0]) if swap else (p[:, 0], p[:, 1])
    tx, ty = (g_traj[:, 1], -g_traj[:, 0]) if swap else (g_traj[:, 0], g_traj[:, 1])
    order = np.argsort(p[:, 2])
    fig, ax = plt.subplots(figsize=(16, 5))
    ax.scatter(x[order], y[order], c=c[order], s=0.4, linewidths=0)
    ax.plot(tx, ty, "r-", lw=1, label="camera path (after loop closure)")
    ax.plot(tx[0], ty[0], "o", color="gold", mec="k", ms=8, label="start / end")
    ax.set_aspect("equal"); ax.set_xlabel("m"); ax.set_ylabel("m"); ax.legend(loc="upper right")
    ax.set_title(title)
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)


def street_views(pts, rgb, poses, out: Path, frames):
    """Render the map from virtual cameras following the walk (one tile per frame)."""
    W, H = 960, 540
    K = np.array([[420.0, 0, W / 2], [0, 420.0, H * 0.4], [0, 0, 1]])
    tiles = [render_view(pts, rgb, chase_camera(poses[i]), K, (W, H)) for i in frames]
    rows = [np.hstack(tiles[k:k + 2]) for k in range(0, len(tiles), 2)]
    cv2.imwrite(str(out), cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--poses", default="results/campus_slam.txt")
    ap.add_argument("--out", default=None, help="output .ply (default: next to the poses file)")
    ap.add_argument("--every", type=int, default=3, help="use every n-th frame")
    ap.add_argument("--voxel", type=float, default=0.05, help="voxel size in metres")
    a = ap.parse_args()

    ds = Record3D(a.data)
    poses = load_poses_kitti(Path(a.poses))
    out = Path(a.out) if a.out else Path(a.poses).with_name(Path(a.poses).stem + "_map.ply")
    pts, rgb = build_map(ds, poses, every=a.every, voxel=a.voxel)
    g_pts, g_traj = to_ground_frame(pts, poses)
    save_ply(out, g_pts, rgb)
    top = out.with_name(out.stem + "_topdown.png")
    views = out.with_name(out.stem + "_views.jpg")
    topdown(g_pts, rgb, g_traj, top, f"{len(pts):,} points, {len(poses)} camera poses")
    n = min(len(ds), len(poses))
    street_views(pts, rgb, poses, views, [int(f * n) for f in (0.1, 0.3, 0.55, 0.8)])
    print(f"{len(pts):,} points -> {out}\nPreviews: {top}, {views}")


if __name__ == "__main__":
    main()
