"""Full SLAM on one KITTI-format sequence: VO -> loop closure -> pose-graph optimisation.

Example:
    python scripts/run_slam.py --data C:/kitti/dataset --seq 00
    python scripts/run_slam.py --data C:/kitti/dataset --seq 00 --reuse-vo   # skip the VO pass
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vslam.slam import print_metrics, run_pipeline


def add_common_args(ap):
    ap.add_argument("--data", required=True, help="folder containing sequences/ and poses/")
    ap.add_argument("--out", default="results")
    ap.add_argument("--max-frames", type=int, default=0, help="0 = whole sequence")
    ap.add_argument("--kf-every", type=int, default=2, help="keyframe spacing for loop search")
    ap.add_argument("--min-gap", type=int, default=300, help="frames before a place can be a loop")
    ap.add_argument("--min-inliers", type=int, default=40, help="PnP inliers to accept a loop")
    ap.add_argument("--words", type=int, default=1000, help="visual vocabulary size")
    ap.add_argument("--reuse-vo", action="store_true", help="load VO results cached by a previous run")


def pipeline_kwargs(args):
    return dict(max_frames=args.max_frames, kf_every=args.kf_every, min_gap=args.min_gap,
                min_inliers=args.min_inliers, words=args.words, reuse_vo=args.reuse_vo)


def main():
    ap = argparse.ArgumentParser()
    add_common_args(ap)
    ap.add_argument("--seq", default="00")
    args = ap.parse_args()
    m = run_pipeline(args.data, args.seq, Path(args.out), **pipeline_kwargs(args))
    print_metrics(m)
    s = m["sequence"]
    print(f"\nPlot: {Path(args.out) / (s + '_slam.png')}")
    print(f"Trajectories: {Path(args.out) / (s + '_vo.txt')}, {Path(args.out) / (s + '_slam.txt')}")


if __name__ == "__main__":
    main()
