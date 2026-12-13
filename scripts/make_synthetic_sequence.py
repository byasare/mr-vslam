"""Render a small synthetic stereo sequence in KITTI format.

Scenes:
  corridor  a textured corridor with a gentle S-curve (tests visual odometry)
  loop      a textured room the camera circles 1.15 times (tests loop closure)

    python scripts/make_synthetic_sequence.py --out synthetic
    python scripts/run_vo.py --data synthetic --seq 00
    python scripts/make_synthetic_sequence.py --scene loop --frames 130 --out synthetic_loop
    python scripts/run_slam.py --data synthetic_loop --min-gap 60 --kf-every 1
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

H, W = 376, 1241
K = np.array([[718.856, 0, 607.19], [0, 718.856, 185.22], [0, 0, 1]])
BASELINE = 0.537
PX_PER_M = 40           # texture resolution
TEX = 4096


def make_texture(seed):
    rng = np.random.default_rng(seed)
    tex = np.zeros((TEX, TEX), np.float32)
    # multi-scale blobs -> lots of corners; no very fine noise, which aliases at a distance
    for k, w in [(6, 0.5), (15, 0.3), (41, 0.2)]:
        tex += w * cv2.GaussianBlur(rng.random((TEX, TEX), dtype=np.float32), (0, 0), k / 3)
    tex = (tex - tex.min()) / (tex.max() - tex.min())
    return (cv2.equalizeHist((tex * 255).astype(np.uint8))).astype(np.float32)


# planes: (normal, offset, texture-coordinate function), camera frame y points down
CORRIDOR = [
    (np.array([1.0, 0, 0]), -4.0, lambda p: (p[..., 2], p[..., 1])),   # left wall  x = -4
    (np.array([1.0, 0, 0]), 4.0, lambda p: (p[..., 2], p[..., 1])),    # right wall x = +4
    (np.array([0, 1.0, 0]), 1.6, lambda p: (p[..., 0], p[..., 2])),    # floor      y = +1.6
    (np.array([0, 1.0, 0]), -3.0, lambda p: (p[..., 0], p[..., 2])),   # ceiling    y = -3
    (np.array([0, 0, 1.0]), 80.0, lambda p: (p[..., 0], p[..., 1])),   # end wall   z = 80
]

ROOM = [
    (np.array([1.0, 0, 0]), -12.0, lambda p: (p[..., 2], p[..., 1])),
    (np.array([1.0, 0, 0]), 12.0, lambda p: (p[..., 2], p[..., 1])),
    (np.array([0, 0, 1.0]), -12.0, lambda p: (p[..., 0], p[..., 1])),
    (np.array([0, 0, 1.0]), 12.0, lambda p: (p[..., 0], p[..., 1])),
    (np.array([0, 1.0, 0]), 1.6, lambda p: (p[..., 0], p[..., 2])),
    (np.array([0, 1.0, 0]), -3.0, lambda p: (p[..., 0], p[..., 2])),
]


def render(T_w_c, textures, planes):
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    rays_c = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u, float)], -1)
    R, o = T_w_c[:3, :3], T_w_c[:3, 3]
    rays_w = rays_c @ R.T
    best_depth = np.full((H, W), np.inf)
    img = np.zeros((H, W), np.float32)
    for (n, c, uvfun), tex in zip(planes, textures):
        denom = rays_w @ n
        with np.errstate(divide="ignore", invalid="ignore"):
            s = (c - n @ o) / denom
        valid = (s > 0.1) & (s < best_depth)
        if not valid.any():
            continue
        p = o + s[..., None] * rays_w
        a, b = uvfun(p)
        mx = (a * PX_PER_M + TEX / 2).astype(np.float32)
        my = (b * PX_PER_M + TEX / 2).astype(np.float32)
        sample = cv2.remap(tex, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        img[valid] = sample[valid]
        best_depth[valid] = s[valid]
    return np.clip(img, 0, 255).astype(np.uint8)


def loop_trajectory(n, radius=6.0, laps=1.15):
    """Drive 1.15 laps of a circle so the end of the run revisits the start."""
    poses = []
    for i in range(n):
        a = 2 * np.pi * laps * i / n
        R = cv2.Rodrigues(np.array([0, a, 0]))[0]
        T = np.eye(4); T[:3, :3] = R; T[:3, 3] = [-radius * np.cos(a), 0, radius * np.sin(a)]
        poses.append(T)
    return poses


def trajectory(n):
    """Gentle S-curve down the corridor, ~0.6 m per frame, with matching yaw."""
    poses = []
    for i in range(n):
        z = 0.6 * i
        x = 1.2 * np.sin(z / 12.0)
        yaw = np.arctan(1.2 / 12.0 * np.cos(z / 12.0))        # face along the path
        R = cv2.Rodrigues(np.array([0, yaw, 0]))[0]
        T = np.eye(4); T[:3, :3] = R; T[:3, 3] = [x, 0, z]
        poses.append(T)
    return poses                                               # in the scene's world frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="synthetic")
    ap.add_argument("--frames", type=int, default=80)
    ap.add_argument("--scene", choices=["corridor", "loop"], default="corridor")
    ap.add_argument("--seq", default="00", help="sequence number to write")
    args = ap.parse_args()

    root = Path(args.out)
    seq = root / "sequences" / f"{int(args.seq):02d}"
    (seq / "image_0").mkdir(parents=True, exist_ok=True)
    (seq / "image_1").mkdir(parents=True, exist_ok=True)
    (root / "poses").mkdir(parents=True, exist_ok=True)

    planes = CORRIDOR if args.scene == "corridor" else ROOM
    textures = [make_texture(s) for s in range(len(planes))]
    poses = trajectory(args.frames) if args.scene == "corridor" else loop_trajectory(args.frames)
    T_l_r = np.eye(4); T_l_r[0, 3] = BASELINE                 # right camera sits +b along x

    for i, T in enumerate(poses):
        cv2.imwrite(str(seq / "image_0" / f"{i:06d}.png"), render(T, textures, planes))
        cv2.imwrite(str(seq / "image_1" / f"{i:06d}.png"), render(T @ T_l_r, textures, planes))

    P0 = np.hstack([K, np.zeros((3, 1))])
    P1 = np.hstack([K, np.array([[-K[0, 0] * BASELINE], [0], [0]])])
    with open(seq / "calib.txt", "w") as f:
        for name, P in [("P0", P0), ("P1", P1), ("P2", P0), ("P3", P1)]:
            f.write(f"{name}: " + " ".join(f"{x:.12e}" for x in P.ravel()) + "\n")
    # KITTI convention: ground truth is expressed relative to the first camera (pose 0 = identity)
    T0_inv = np.linalg.inv(poses[0])
    gt = [T0_inv @ T for T in poses]
    np.savetxt(root / "poses" / f"{int(args.seq):02d}.txt", np.array([T[:3, :].ravel() for T in gt]), fmt="%.9e")
    print(f"Wrote {args.frames} stereo frames to {seq}")


if __name__ == "__main__":
    main()
