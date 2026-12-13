"""End-to-end SLAM check on a synthetic loop: loops are found, correct, and reduce drift."""
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vslam.datasets import KittiOdometry
from vslam.evaluation import final_drift_percent
from vslam.features import OrbFeatures
from vslam.frontend import VOConfig
from vslam.geometry import invert_T
from vslam.loop_closure import LoopConfig, detect_loops
from vslam.slam import optimize_with_loops, run_vo


def test_slam_on_synthetic_loop():
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([sys.executable, str(ROOT / "scripts" / "make_synthetic_sequence.py"),
                        "--scene", "loop", "--frames", "100", "--out", tmp], check=True)
        ds = KittiOdometry(tmp, "00")
        gt = ds.gt_poses
        cfg = VOConfig()
        _, vo_poses, kfs, ids = run_vo(ds, len(ds), kf_every=1, cfg=cfg, verbose=False)
        loops, stats = detect_loops(kfs, ids, OrbFeatures(cfg.features), ds.calib.K, cfg,
                                    LoopConfig(min_gap=50), verbose=False)
        print(stats)
        assert len(loops) >= 5
        for i, j, T in loops:                       # every accepted loop must be real
            err = np.linalg.norm((invert_T(invert_T(gt[i]) @ gt[j]) @ T)[:3, 3])
            assert err < 0.5, f"loop {i}-{j} off by {err:.2f} m"
        slam = optimize_with_loops(vo_poses, loops, verbose=False).trajectory()
        before, after = final_drift_percent(vo_poses, gt), final_drift_percent(slam, gt)
        print(f"end drift {before:.2f}% -> {after:.2f}%")
        assert after < before
