"""Sparse 3D map of a KITTI sequence from the optimised trajectory (Level 2 deliverable).

    python scripts/make_kitti_map.py --seq 00
    python scripts/make_kitti_map.py --seq 00 --poses results/00_vo.txt --out results/00_map_vo.ply

Each keyframe's stereo-triangulated points (stored in the VO cache) are moved into the world
frame with that keyframe's pose from the trajectory file, thinned on a voxel grid, and
coloured by height. Comparing the VO and SLAM versions shows drift as doubled streets.
Writes a .ply (CloudCompare / MeshLab) and a top-down preview .png.
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vslam.datasets import load_poses_kitti
from vslam.mapping import save_ply, voxel_downsample
from vslam.slam import load_vo_cache


def build(kfs, kf_ids, poses, max_depth=25.0, voxel=0.2, min_count=1):
    pts = []
    for kf, i in zip(kfs, kf_ids):
        if i >= len(poses) or len(kf.pts3d) == 0:
            continue
        P = kf.pts3d[kf.pts3d[:, 2] < max_depth]
        T = poses[i]
        pts.append(P @ T[:3, :3].T + T[:3, 3])
    pts = np.concatenate(pts)
    dummy = np.zeros((len(pts), 3), np.uint8)
    p, _, counts = voxel_downsample(pts, dummy, voxel)
    return p[counts >= min_count]


def height_colors(p, poses):
    """Colour by height above the road: the camera is ~1.65 m above it and y points down,
    so height = camera_y - point_y + 1.65, using the nearest camera position (in x, z).
    Road dark, building fronts and trees bright, whatever the terrain does."""
    from scipy.spatial import cKDTree
    cam = poses[:, :3, 3]
    _, idx = cKDTree(cam[:, [0, 2]]).query(p[:, [0, 2]])
    h = cam[idx, 1] - p[:, 1] + 1.65
    t = np.clip(h / 8.0, 0, 1)
    return (plt.get_cmap("viridis")(t)[:, :3] * 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="00")
    ap.add_argument("--results", default="results")
    ap.add_argument("--poses", default=None, help="trajectory (default results/<seq>_slam.txt)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--voxel", type=float, default=0.2)
    ap.add_argument("--max-depth", type=float, default=25.0)
    a = ap.parse_args()
    res = Path(a.results)
    poses_file = Path(a.poses) if a.poses else res / f"{a.seq}_slam.txt"
    out = Path(a.out) if a.out else res / f"{a.seq}_map.ply"

    _, kfs, kf_ids = load_vo_cache(res / f"{a.seq}_vo_cache.pkl")
    poses = load_poses_kitti(poses_file)
    p = build(kfs, kf_ids, poses, a.max_depth, a.voxel)
    rgb = height_colors(p, poses)
    save_ply(out, p, rgb)

    fig, ax = plt.subplots(figsize=(12, 12))
    order = np.argsort(rgb[:, 1].astype(int))           # low points first, high on top
    ax.set_facecolor("#0E1525")
    ax.scatter(p[order, 0], p[order, 2], c=rgb[order] / 255, s=0.25, linewidths=0)
    ax.plot(poses[:, 0, 3], poses[:, 2, 3], "-", color="#F25C3B", lw=0.9, label="camera path")
    ax.set_aspect("equal"); ax.set_xlabel("x (m)"); ax.set_ylabel("z (m)")
    ax.set_title(f"KITTI {a.seq}: {len(p):,} map points from {poses_file.name}")
    ax.legend(loc="upper left")
    fig.tight_layout(); fig.savefig(out.with_suffix(".png"), dpi=150); plt.close(fig)
    print(f"{len(p):,} points -> {out}\nPreview: {out.with_suffix('.png')}")


if __name__ == "__main__":
    main()
