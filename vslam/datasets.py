"""Dataset loaders.

KITTI Odometry layout (after unzipping the grayscale images, calibration and poses):

    <root>/
        sequences/00/image_0/000000.png   left grayscale camera
        sequences/00/image_1/000000.png   right grayscale camera
        sequences/00/calib.txt            P0..P3 projection matrices
        sequences/00/times.txt
        poses/00.txt                      ground truth (sequences 00-10 only)

Record3D (iPhone LiDAR) exports are read by `Record3D` below: either the original .r3d,
a folder of part_XX.zip files made by scripts/prep_r3d.py, or an extracted folder.
"""
import json
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np


@dataclass
class StereoCalib:
    K: np.ndarray          # 3x3 intrinsics of the (rectified) left camera
    baseline: float        # distance between left and right cameras, metres

    @property
    def fx(self): return self.K[0, 0]
    @property
    def fy(self): return self.K[1, 1]
    @property
    def cx(self): return self.K[0, 2]
    @property
    def cy(self): return self.K[1, 2]


def load_poses_kitti(path: Path) -> np.ndarray:
    """Read a KITTI pose file (12 numbers per line, row-major 3x4) into an (N, 4, 4) array."""
    rows = np.loadtxt(path).reshape(-1, 3, 4)
    poses = np.tile(np.eye(4), (len(rows), 1, 1))
    poses[:, :3, :] = rows
    return poses


def save_poses_kitti(path: Path, poses: np.ndarray) -> None:
    """Write (N, 4, 4) poses in KITTI format so tools like `evo` can read them."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, poses[:, :3, :].reshape(len(poses), 12), fmt="%.9e")


def read_kitti_calib(root: str, sequence: str) -> "StereoCalib":
    """Calibration of one KITTI sequence, without needing its images."""
    return KittiOdometry._read_calib(Path(root) / "sequences" / f"{int(sequence):02d}" / "calib.txt")


class KittiOdometry:
    """Iterates over rectified stereo pairs of one KITTI odometry sequence."""

    def __init__(self, root: str, sequence: str = "00"):
        self.root = Path(root)
        self.sequence = f"{int(sequence):02d}"
        self.seq_dir = self.root / "sequences" / self.sequence
        if not self.seq_dir.exists():
            raise FileNotFoundError(
                f"{self.seq_dir} not found. --data should point at the folder that contains "
                "'sequences/' (and 'poses/')."
            )

        self.left_paths = sorted((self.seq_dir / "image_0").glob("*.png"))
        self.right_paths = sorted((self.seq_dir / "image_1").glob("*.png"))
        if not self.left_paths or len(self.left_paths) != len(self.right_paths):
            raise RuntimeError(f"Missing or mismatched images in {self.seq_dir}")

        self.calib = self._read_calib(self.seq_dir / "calib.txt")

        gt_file = self.root / "poses" / f"{self.sequence}.txt"
        self.gt_poses: Optional[np.ndarray] = load_poses_kitti(gt_file) if gt_file.exists() else None

    @staticmethod
    def _read_calib(path: Path) -> StereoCalib:
        P = {}
        for line in path.read_text().splitlines():
            if ":" not in line:
                continue
            key, vals = line.split(":", 1)
            P[key.strip()] = np.array(vals.split(), dtype=float).reshape(3, 4)
        P0, P1 = P["P0"], P["P1"]
        K = P0[:, :3].copy()
        # For rectified cameras P1 = K [I | -b*e_x], so P1[0,3] = -fx * b
        baseline = -P1[0, 3] / P1[0, 0]
        return StereoCalib(K=K, baseline=float(baseline))

    def __len__(self):
        return len(self.left_paths)

    def __getitem__(self, i):
        left = cv2.imread(str(self.left_paths[i]), cv2.IMREAD_GRAYSCALE)
        right = cv2.imread(str(self.right_paths[i]), cv2.IMREAD_GRAYSCALE)
        if left is None or right is None:
            raise IOError(f"Could not read frame {i}")
        return left, right


# --------------------------------------------------------------------------- #
# iPhone LiDAR recordings from the Record3D app
# --------------------------------------------------------------------------- #
# ARKit cameras use the OpenGL convention (x right, y up, z backwards); this project uses
# OpenCV (x right, y down, z forwards). Right-multiplying by this flips the camera axes.
GL_TO_CV = np.diag([1.0, -1.0, -1.0, 1.0])

_FRAME_RE = re.compile(r"^rgbd/(\d+)\.jpg$")


def _quat_to_R(qx, qy, qz, qw):
    n = np.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    x, y, z, w = qx / n, qy / n, qz / n, qw / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class _Files:
    """Read files by name from a folder, a single zip (.r3d) or several part_XX.zip files."""

    def __init__(self, path: Path):
        self.dir, self.index = None, {}
        if path.is_dir() and (path / "metadata").exists():
            self.dir = path
            return
        zips = [path] if path.is_file() else sorted(path.glob("part_*.zip")) + sorted(path.glob("*.r3d"))
        if not zips:
            raise FileNotFoundError(f"No Record3D data (.r3d, part_XX.zip or 'metadata') in {path}")
        for z in zips:
            zf = zipfile.ZipFile(z)
            for n in zf.namelist():
                self.index[n] = zf

    def names(self):
        if self.dir is not None:
            return [f"rgbd/{p.name}" for p in (self.dir / "rgbd").iterdir()] + \
                   [p.name for p in self.dir.iterdir() if p.is_file()]
        return list(self.index)

    def exists(self, name):
        return (self.dir / name).exists() if self.dir is not None else name in self.index

    def read(self, name) -> bytes:
        if self.dir is not None:
            return (self.dir / name).read_bytes()
        return self.index[name].read(name)


class Record3D:
    """iPhone RGB-D sequence (Record3D LiDAR export).

    dataset[i] -> (gray image, depth map in metres with NaN = no depth, 3x3 K of the gray image)

    * Colour is 1920x1440; it is downscaled by `scale` (default 0.5 -> 960x720) for speed.
    * Depth is the 256x192 LiDAR map, aligned with the colour image; values are clipped by
      the phone at about 3.6 m.
    * K is per frame: autofocus changes the focal length by a few percent during a walk.
    * `gt_poses` holds ARKit's own visual-inertial poses (converted to the OpenCV camera
      convention). They are NOT ground truth, just an independent reference trajectory.
    """

    def __init__(self, path: str, scale: float = 0.5, min_conf: int = 1):
        self.files = _Files(Path(path))
        self.meta = json.loads(self.files.read("metadata"))
        self.scale, self.min_conf = scale, min_conf
        self.sequence = "campus"
        self.frame_ids = sorted(int(m.group(1)) for n in self.files.names() if (m := _FRAME_RE.match(n)))
        self.fps = float(self.meta.get("fps", 30))
        self.w, self.h = int(self.meta["w"]), int(self.meta["h"])
        self.dw, self.dh = int(self.meta["dw"]), int(self.meta["dh"])

        K0 = np.array(self.meta["K"], float).reshape(3, 3).T      # stored column-major
        coeffs = self.meta.get("perFrameIntrinsicCoeffs")
        self._K = []
        for fid in self.frame_ids:
            K = K0.copy()
            if coeffs:
                fx, fy, cx, cy = coeffs[fid]
                K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
            K[:2] *= scale
            self._K.append(K)
        # a single "average" calibration for code that wants one (baseline unused for RGB-D)
        self.calib = StereoCalib(K=np.mean(self._K, axis=0), baseline=0.0)

        poses = self.meta.get("poses")
        self.gt_poses: Optional[np.ndarray] = None
        if poses:
            T = []
            for fid in self.frame_ids:
                qx, qy, qz, qw, x, y, z = poses[fid]
                Tw = np.eye(4)
                Tw[:3, :3] = _quat_to_R(qx, qy, qz, qw)
                Tw[:3, 3] = (x, y, z)
                T.append(Tw @ GL_TO_CV)
            T = np.array(T)
            self.gt_poses = np.linalg.inv(T[0]) @ T          # start at the identity, like VO

        stamps = self.meta.get("frameTimestamps")
        self.times = np.array([stamps[f] for f in self.frame_ids]) if stamps else \
            np.array(self.frame_ids) / self.fps

    def __len__(self):
        return len(self.frame_ids)

    def K(self, i):
        return self._K[i]

    def color(self, i) -> np.ndarray:
        """BGR colour image at the working resolution."""
        buf = np.frombuffer(self.files.read(f"rgbd/{self.frame_ids[i]}.jpg"), np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if self.scale != 1.0:
            img = cv2.resize(img, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
        return img

    def depth(self, i) -> np.ndarray:
        """LiDAR depth (dh x dw, metres); NaN where missing or below `min_conf`."""
        import liblzfse   # pip install pyliblzfse
        fid = self.frame_ids[i]
        d = np.frombuffer(liblzfse.decompress(self.files.read(f"rgbd/{fid}.depth")), np.float32)
        d = d.reshape(self.dh, self.dw).copy()
        if self.min_conf > 0 and self.files.exists(f"rgbd/{fid}.conf"):
            c = np.frombuffer(liblzfse.decompress(self.files.read(f"rgbd/{fid}.conf")), np.uint8)
            d[c.reshape(self.dh, self.dw) < self.min_conf] = np.nan
        d[~(d > 0)] = np.nan
        return d

    def __getitem__(self, i):
        return cv2.cvtColor(self.color(i), cv2.COLOR_BGR2GRAY), self.depth(i), self._K[i]
