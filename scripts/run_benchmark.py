"""Run the full pipeline on several KITTI sequences and write a results table for the report.

Example:
    python scripts/run_benchmark.py --data C:/kitti/dataset --seqs 00 05 06 07

Writes results/summary.csv and results/summary.md (a Markdown table ready to paste),
plus a <seq>_slam.png plot per sequence. Sequences already processed can be re-run quickly
with --reuse-vo.
"""
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_slam import add_common_args, pipeline_kwargs
from vslam.slam import print_metrics, run_pipeline


def main():
    ap = argparse.ArgumentParser()
    add_common_args(ap)
    ap.add_argument("--seqs", nargs="+", default=["00", "05", "06", "07"])
    args = ap.parse_args()
    out = Path(args.out)

    results = []
    for seq in args.seqs:
        print(f"\n######## Sequence {seq} ########")
        try:
            m = run_pipeline(args.data, seq, out, **pipeline_kwargs(args))
        except (FileNotFoundError, RuntimeError) as e:
            print(f"  skipped: {e}")
            continue
        print_metrics(m)
        results.append(m)
    if not results:
        print("No sequences processed.")
        return

    keys = list(results[0].keys())
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(results)

    with open(out / "summary.md", "w") as f:
        f.write("| Seq | Length (m) | Loops | ATE VO (m) | ATE SLAM (m) | Improvement | "
                "KITTI t-err VO (%) | KITTI t-err SLAM (%) | KITTI r-err VO (deg/100m) | "
                "KITTI r-err SLAM (deg/100m) |\n")
        f.write("|---|---|---|---|---|---|---|---|---|---|\n")
        for m in results:
            if "vo_ate_rmse" not in m:
                continue
            f.write(f"| {m['sequence']} | {m['length_m']:.0f} | {m['loops']} | "
                    f"{m['vo_ate_rmse']:.2f} | {m['slam_ate_rmse']:.2f} | "
                    f"{m['vo_ate_rmse'] / max(m['slam_ate_rmse'], 1e-9):.1f}x | "
                    f"{m['vo_kitti_t_pct']:.2f} | {m['slam_kitti_t_pct']:.2f} | "
                    f"{m['vo_kitti_r_deg100m']:.2f} | {m['slam_kitti_r_deg100m']:.2f} |\n")
        f.write("\n| Seq | VO (ms/frame, median) | Loop detection (s) | Optimisation (s) |\n|---|---|---|---|\n")
        for m in results:
            f.write(f"| {m['sequence']} | {m['vo_ms_per_frame']} | {m['loop_detection_s']} | "
                    f"{m['optimisation_s']} |\n")
    print("\n" + (out / "summary.md").read_text())
    print(f"Saved {out / 'summary.csv'} and {out / 'summary.md'}")


if __name__ == "__main__":
    main()
