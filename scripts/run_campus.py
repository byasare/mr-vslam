"""Full SLAM on an iPhone (Record3D) recording: RGB-D VO -> loop closure -> optimisation.

    python scripts/run_campus.py --data ..\campus_parts
    python scripts/run_campus.py --data ..\campus_parts --reuse-vo     # skip the VO pass

--data can be the folder of part_XX.zip files from prep_r3d.py, the original .r3d, or an
extracted folder. Needs `pip install pyliblzfse` (decodes the LiDAR depth).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vslam.slam import print_rgbd_metrics, run_rgbd_pipeline


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--name", default="campus")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--kf-every", type=int, default=2)
    ap.add_argument("--min-gap", type=int, default=300, help="frames (at 10 Hz) before a place can be a loop")
    ap.add_argument("--min-inliers", type=int, default=25)
    ap.add_argument("--reuse-vo", action="store_true")
    a = ap.parse_args()
    m = run_rgbd_pipeline(a.data, Path(a.out), a.name, a.max_frames, a.kf_every, a.min_gap,
                          a.min_inliers, reuse_vo=a.reuse_vo)
    print_rgbd_metrics(m)
    print(f"\nPlot: {Path(a.out) / (a.name + '_slam.png')}")


if __name__ == "__main__":
    main()
