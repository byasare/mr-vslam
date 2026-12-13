"""Feature detection and matching (ORB + brute-force Hamming matching)."""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class FeatureConfig:
    n_features: int = 4000      # keypoints ORB proposes before bucketing
    grid_rows: int = 4          # image is split into a grid so features are spread out
    grid_cols: int = 12
    per_cell: int = 40          # strongest keypoints kept per grid cell
    ratio: float = 0.8          # Lowe ratio test threshold
    fast_threshold: int = 10    # lower = more corners on low-contrast texture (e.g. pavement)


class OrbFeatures:
    def __init__(self, cfg: FeatureConfig = FeatureConfig()):
        self.cfg = cfg
        self.orb = cv2.ORB_create(nfeatures=cfg.n_features, fastThreshold=cfg.fast_threshold)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

    def detect(self, img: np.ndarray):
        """Detect ORB keypoints spread evenly over the image.

        Without bucketing, ORB clusters on the most textured region (e.g. one tree),
        which makes the motion estimate poorly conditioned.
        """
        kps = self.orb.detect(img, None)
        kps = self._bucket(kps, img.shape)
        kps, desc = self.orb.compute(img, kps)
        if desc is None:
            return [], np.zeros((0, 32), np.uint8)
        return kps, desc

    def _bucket(self, kps, shape):
        h, w = shape[:2]
        cells = {}
        for kp in kps:
            r = min(int(kp.pt[1] * self.cfg.grid_rows / h), self.cfg.grid_rows - 1)
            c = min(int(kp.pt[0] * self.cfg.grid_cols / w), self.cfg.grid_cols - 1)
            cells.setdefault((r, c), []).append(kp)
        kept = []
        for cell in cells.values():
            cell.sort(key=lambda k: k.response, reverse=True)
            kept.extend(cell[: self.cfg.per_cell])
        return kept

    def match(self, desc_a: np.ndarray, desc_b: np.ndarray):
        """Return (idx_a, idx_b) arrays of matches that pass the ratio test."""
        if len(desc_a) < 2 or len(desc_b) < 2:
            return np.empty(0, int), np.empty(0, int)
        knn = self.matcher.knnMatch(desc_a, desc_b, k=2)
        ia, ib = [], []
        for pair in knn:
            if len(pair) == 2 and pair[0].distance < self.cfg.ratio * pair[1].distance:
                ia.append(pair[0].queryIdx)
                ib.append(pair[0].trainIdx)
        return np.array(ia, int), np.array(ib, int)
