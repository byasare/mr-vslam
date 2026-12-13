"""End-to-end check: render a synthetic sequence, run VO, compare with ground truth.

Run from the project root:   python -m pytest tests -q     (or: python tests/test_synthetic.py)
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vslam.datasets import KittiOdometry
from vslam.evaluation import ate_rmse
from vslam.frontend import StereoVO


def test_vo_on_synthetic_corridor():
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([sys.executable, str(ROOT / "scripts" / "make_synthetic_sequence.py"),
                        "--out", tmp, "--frames", "40"], check=True)
        ds = KittiOdometry(tmp, "00")
        vo = StereoVO(ds.calib)
        fails = sum(not vo.process(*ds[i]).ok for i in range(len(ds)))
        est = vo.trajectory()
        err = ate_rmse(est, ds.gt_poses)
        travelled = np.linalg.norm(np.diff(ds.gt_poses[:, :3, 3], axis=0), axis=1).sum()
        print(f"failures={fails}  ATE={err:.3f} m over {travelled:.1f} m")
        assert fails == 0
        assert err < 0.02 * travelled          # under 2% of distance travelled


if __name__ == "__main__":
    test_vo_on_synthetic_corridor()
    print("OK")
