"""Run stereo visual odometry on a KITTI odometry sequence.

Example:
    python scripts/run_vo.py --data D:/kitti/dataset --seq 00 --max-frames 500 --show
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make `vslam` importable

from vslam.datasets import KittiOdometry, save_poses_kitti
from vslam.evaluation import ate_rmse, final_drift_percent, plot_topdown
from vslam.frontend import StereoVO


def draw_tracks(left, info):
    vis = cv2.cvtColor(left, cv2.COLOR_GRAY2BGR)
    if info.prev_uv is not None:
        for (u0, v0), (u1, v1) in zip(info.prev_uv, info.curr_uv):
            cv2.line(vis, (int(u0), int(v0)), (int(u1), int(v1)), (0, 255, 0), 1)
            cv2.circle(vis, (int(u1), int(v1)), 2, (0, 0, 255), -1)
    txt = f"matches {info.n_matches}  inliers {info.n_inliers}"
    cv2.putText(vis, txt, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    return vis


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder containing sequences/ and poses/")
    ap.add_argument("--seq", default="00")
    ap.add_argument("--max-frames", type=int, default=0, help="0 = whole sequence")
    ap.add_argument("--out", default="results")
    ap.add_argument("--show", action="store_true", help="live window with feature tracks (q to quit)")
    ap.add_argument("--save-tracks", type=int, default=-1,
                    help="save the feature-track image of this frame index")
    args = ap.parse_args()

    ds = KittiOdometry(args.data, args.seq)
    n = len(ds) if args.max_frames <= 0 else min(args.max_frames, len(ds))
    print(f"Sequence {ds.sequence}: {n} frames, fx={ds.calib.fx:.1f}, baseline={ds.calib.baseline:.3f} m")

    vo = StereoVO(ds.calib)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    failures, t0 = 0, time.time()

    for i in range(n):
        left, right = ds[i]
        info = vo.process(left, right)
        failures += (not info.ok)

        if i % 50 == 0 or not info.ok:
            p = vo.T_w_c[:3, 3]
            flag = "" if info.ok else "  <-- tracking failed, used constant velocity"
            print(f"[{i:5d}] feats {info.n_features:4d} stereo {info.n_stereo:4d} "
                  f"matches {info.n_matches:4d} inliers {info.n_inliers:4d} "
                  f"pos ({p[0]:7.1f},{p[1]:6.1f},{p[2]:7.1f}){flag}")

        if args.show or i == args.save_tracks:
            vis = draw_tracks(left, info)
            if i == args.save_tracks:
                cv2.imwrite(str(out / f"tracks_{ds.sequence}_{i:06d}.png"), vis)
            if args.show:
                cv2.imshow("VO feature tracks", vis)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    n = i + 1
                    break

    if args.show:
        cv2.destroyAllWindows()

    est = vo.trajectory()
    fps = len(est) / (time.time() - t0)
    traj_file = out / f"{ds.sequence}_vo.txt"
    save_poses_kitti(traj_file, est)
    print(f"\nProcessed {len(est)} frames at {fps:.1f} fps, {failures} tracking failures")
    print(f"Trajectory saved to {traj_file}")

    gt = ds.gt_poses
    if gt is not None:
        print(f"ATE RMSE (no alignment): {ate_rmse(est, gt):.2f} m")
        print(f"End-point drift:         {final_drift_percent(est, gt):.2f} % of distance travelled")
    plot_file = out / f"{ds.sequence}_topdown.png"
    plot_topdown(est, gt, plot_file, title=f"Sequence {ds.sequence}: stereo VO ({len(est)} frames)")
    print(f"Plot saved to {plot_file}")


if __name__ == "__main__":
    main()
