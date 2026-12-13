"""Front-end parameter sweep: accuracy vs. runtime (Level 1 analysis).

    python scripts/sweep_vo.py --data C:/kitti/dataset --seq 00 --frames 1500

Changes ONE setting at a time around the defaults (feature count, grid bucketing, RANSAC
threshold) and runs VO on the first --frames frames of the sequence for each. Reports
aligned ATE, the KITTI relative errors, tracking failures and time per frame.
With the defaults below that's 9 runs; 1500 frames of sequence 00 is ~1.2 km.

Outputs: results/vo_sweep.md / .csv / .png
"""
import argparse
import csv
import sys
import time
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vslam.datasets import KittiOdometry
from vslam.evaluation import ate_aligned, final_drift_percent, kitti_errors
from vslam.features import FeatureConfig
from vslam.frontend import StereoVO, VOConfig


def configs():
    """(group, label, VOConfig). The first entry is the default."""
    d = VOConfig()
    f = d.features
    out = [("default", "default (4000 ORB, 4x12 grid, 2 px)", d)]
    for n in (1000, 2000, 8000):
        per = max(10, f.per_cell * n // f.n_features)
        out.append(("features", f"{n} ORB features",
                    replace(d, features=replace(f, n_features=n, per_cell=per))))
    # same number of kept features as the default grid (4x12 cells x 40 = 1920), but chosen
    # as the strongest over the whole image instead of per cell
    kept = f.grid_rows * f.grid_cols * f.per_cell
    out.append(("bucketing", "no grid bucketing",
                replace(d, features=replace(f, n_features=kept, grid_rows=1, grid_cols=1, per_cell=kept))))
    out.append(("bucketing", "finer grid 8x24",
                replace(d, features=replace(f, grid_rows=8, grid_cols=24, per_cell=max(5, f.per_cell // 4)))))
    for px in (1.0, 3.0, 5.0):
        out.append(("ransac", f"RANSAC threshold {px:g} px", replace(d, pnp_reproj_err=px)))
    return out


def run(ds, n, cfg):
    vo = StereoVO(ds.calib, cfg)
    fails, times, inl = 0, [], []
    for i in range(n):
        left, right = ds[i]                    # image loading is not timed
        t0 = time.perf_counter()
        info = vo.process(left, right)
        times.append(time.perf_counter() - t0)
        fails += not info.ok
        if i:
            inl.append(info.n_inliers)
    P = vo.trajectory()
    gt = ds.gt_poses[:n]
    t_err, r_err = kitti_errors(P, gt)
    return dict(ate=ate_aligned(P, gt)["rmse"], t_err=t_err, r_err=r_err,
                drift=final_drift_percent(P, gt), fails=fails,
                ms=1000 * float(np.median(times)), inliers=float(np.median(inl)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--seq", default="00")
    ap.add_argument("--frames", type=int, default=1500)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    ds = KittiOdometry(a.data, a.seq)
    if ds.gt_poses is None:
        raise SystemExit("Ground truth poses needed")
    n = min(a.frames, len(ds))
    length = float(np.sum(np.linalg.norm(np.diff(ds.gt_poses[:n, :3, 3], axis=0), axis=1)))
    print(f"Sequence {ds.sequence}: first {n} frames ({length:.0f} m)")

    rows = []
    for group, label, cfg in configs():
        t0 = time.time()
        m = run(ds, n, cfg)
        rows.append(dict(group=group, setting=label, **m))
        print(f"  {label:38s} ATE {m['ate']:6.2f} m  t-err {m['t_err']:5.2f} %  "
              f"fails {m['fails']:3d}  {m['ms']:5.1f} ms/frame   ({time.time() - t0:.0f} s)")

    with open(out / "vo_sweep.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    with open(out / "vo_sweep.md", "w") as f:
        f.write(f"VO on the first {n} frames of KITTI {ds.sequence} ({length:.0f} m), one setting "
                f"changed at a time. Time = median per frame, excluding image loading.\n\n")
        f.write("| Setting | ATE (m) | KITTI t-err (%) | KITTI r-err (deg/100m) | End drift (%) | "
                "Tracking failures | Median PnP inliers | Time (ms/frame) |\n")
        f.write("|---|---|---|---|---|---|---|---|\n")
        for r in rows:
            f.write(f"| {r['setting']} | {r['ate']:.2f} | {r['t_err']:.2f} | {r['r_err']:.2f} | "
                    f"{r['drift']:.2f} | {r['fails']} | {r['inliers']:.0f} | {r['ms']:.1f} |\n")

    fig, ax = plt.subplots(figsize=(7, 5))
    marker = {"default": "*", "features": "o", "bucketing": "s", "ransac": "^"}
    for r in rows:
        ax.scatter(r["ms"], r["t_err"], marker=marker[r["group"]], s=160 if r["group"] == "default" else 60)
        ax.annotate(r["setting"].replace("default ", "default\n"), (r["ms"], r["t_err"]),
                    textcoords="offset points", xytext=(6, 4), fontsize=7)
    ax.set_xlabel("time per frame (ms)"); ax.set_ylabel("KITTI translational error (%)")
    ax.set_title(f"Front-end accuracy vs. runtime, KITTI {ds.sequence} (first {n} frames)")
    ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(out / "vo_sweep.png", dpi=130); plt.close(fig)
    print("\n" + (out / "vo_sweep.md").read_text())


if __name__ == "__main__":
    main()
