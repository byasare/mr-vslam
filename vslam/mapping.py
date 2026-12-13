"""Dense coloured point-cloud map from an RGB-D sequence and a trajectory.

Each LiDAR depth pixel is back-projected with the colour camera's intrinsics, coloured from
the image, moved into the world frame with that frame's pose (T_w_c), and the result is
thinned on a voxel grid so overlapping views don't pile up duplicate points.
"""
from pathlib import Path

import cv2
import numpy as np


def frame_points(ds, i, T_w_c, max_depth=3.5, min_conf=2, stride=1):
    """World-frame points (N,3) and RGB colours (N,3 uint8) for frame i of a Record3D dataset."""
    old = ds.min_conf
    ds.min_conf = min_conf
    depth = ds.depth(i)
    ds.min_conf = old
    dh, dw = depth.shape
    color = cv2.resize(ds.color(i), (dw, dh), interpolation=cv2.INTER_AREA)
    K = ds.K(i).copy()
    H, W = ds.h * ds.scale, ds.w * ds.scale
    K[0] *= dw / W                                  # intrinsics at depth-map resolution
    K[1] *= dh / H
    v, u = np.mgrid[0:dh:stride, 0:dw:stride]
    z = depth[v, u]
    ok = np.isfinite(z) & (z < max_depth)
    u, v, z = u[ok], v[ok], z[ok]
    pc = np.column_stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z])
    pw = pc @ T_w_c[:3, :3].T + T_w_c[:3, 3]
    rgb = color[v, u][:, ::-1]                      # BGR -> RGB
    return pw, rgb


def voxel_downsample(pts, rgb, voxel=0.05):
    """Keep one averaged point per voxel."""
    keys = np.floor(pts / voxel).astype(np.int64)
    _, inv, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    n = len(counts)
    p = np.zeros((n, 3)); c = np.zeros((n, 3))
    np.add.at(p, inv, pts); np.add.at(c, inv, rgb.astype(float))
    return p / counts[:, None], (c / counts[:, None]).astype(np.uint8), counts


def build_map(ds, poses, every=3, voxel=0.05, max_depth=3.5, min_conf=2, min_count=2, verbose=True):
    """Fuse every `every`-th frame. Voxels seen fewer than `min_count` times are dropped
    (removes most single-frame noise and passing objects)."""
    P, C = [], []
    for k, i in enumerate(range(0, min(len(ds), len(poses)), every)):
        p, c = frame_points(ds, i, poses[i], max_depth, min_conf)
        P.append(p); C.append(c)
        if verbose and k % 200 == 0:
            print(f"  map: frame {i}/{len(poses)}")
    pts, rgb, counts = voxel_downsample(np.concatenate(P), np.concatenate(C), voxel)
    keep = counts >= min_count
    return pts[keep], rgb[keep]


def up_vector(poses):
    """'Up' direction in the world frame, from the trajectory alone.

    A walk on (nearly) level ground keeps the camera in a plane, so the plane's normal (the
    direction of least spread of camera positions) is vertical. The sign is chosen opposite
    to the camera's y axis, which points down in the OpenCV convention.
    """
    X = poses[:, :3, 3] - poses[:, :3, 3].mean(0)
    n = np.linalg.svd(X, full_matrices=False)[2][2]
    cam_down = poses[:, :3, 1].mean(0)
    return -n if np.dot(n, cam_down) > 0 else n


def save_ply(path: Path, pts, rgb):
    """Binary little-endian PLY (opens in CloudCompare, MeshLab, Blender)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rec = np.empty(len(pts), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                                    ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    rec["x"], rec["y"], rec["z"] = pts[:, 0], pts[:, 1], pts[:, 2]
    rec["red"], rec["green"], rec["blue"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    header = ("ply\nformat binary_little_endian 1.0\n"
              f"element vertex {len(pts)}\n"
              "property float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    with open(path, "wb") as f:
        f.write(header.encode())
        f.write(rec.tobytes())


def to_ground_frame(pts, poses):
    """Rotate so z is up and x,y lie on the ground (handy for plotting)."""
    up = up_vector(poses)
    fwd = poses[min(30, len(poses) - 1), :3, 3] - poses[0, :3, 3]
    fwd = fwd - up * np.dot(fwd, up)
    fwd /= np.linalg.norm(fwd) + 1e-12
    side = np.cross(up, fwd)
    R = np.stack([side, fwd, up])            # rows: new x, y, z
    o = poses[0, :3, 3]
    return (pts - o) @ R.T, (poses[:, :3, 3] - o) @ R.T


def render_view(pts, rgb, T_w_v, K, size=(1280, 720), point_size=0.06, bg=255):
    """Render the point cloud from a virtual pinhole camera T_w_v.

    Each point is drawn as a square about `point_size` metres wide (so a map thinned on a
    5 cm grid looks solid), nearest point wins (z-buffer).
    """
    W, H = size
    T_v_w = np.linalg.inv(T_w_v)
    pc = pts @ T_v_w[:3, :3].T + T_v_w[:3, 3]
    ok = pc[:, 2] > 0.2
    pc, col = pc[ok], rgb[ok]
    u = (K[0, 0] * pc[:, 0] / pc[:, 2] + K[0, 2]).astype(int)
    v = (K[1, 1] * pc[:, 1] / pc[:, 2] + K[1, 2]).astype(int)
    ok = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    u, v, z, col = u[ok], v[ok], pc[ok, 2], col[ok]
    img = np.full((H, W, 3), bg, np.uint8)
    zbuf = np.full((H, W), np.inf)
    order = np.argsort(-z)                          # far first, near overwrite
    u, v, z, col = u[order], v[order], z[order], col[order]
    r = np.clip(np.ceil(point_size * K[0, 0] / z).astype(int), 1, 16)   # square size in pixels
    for dy in range(int(r.max())):
        for dx in range(int(r.max())):
            m = r > max(dx, dy)
            if not m.any():
                continue
            off = r[m] // 2
            uu, vv = np.clip(u[m] + dx - off, 0, W - 1), np.clip(v[m] + dy - off, 0, H - 1)
            zm = z[m]
            closer = zm <= zbuf[vv, uu]
            img[vv[closer], uu[closer]] = col[m][closer]
            zbuf[vv[closer], uu[closer]] = zm[closer]
    return img


def chase_camera(T_w_c, back=2.5, up=1.2, pitch_deg=25.0):
    """A virtual camera behind and above a trajectory pose, tilted down a little."""
    a = -np.radians(pitch_deg)                      # negative: OpenCV y points down, so this tilts down
    R_tilt = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    T = np.eye(4)
    T[:3, :3] = R_tilt
    T[:3, 3] = (0.0, -up, -back)                    # camera frame: y down, z forward
    return T_w_c @ T
