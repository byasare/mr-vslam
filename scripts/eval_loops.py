"""Loop-closure precision / recall against KITTI ground truth (Level 2 evaluation).

    python scripts/eval_loops.py --data C:/kitti/dataset --seqs 00 05 06 07

Needs the VO caches from run_slam.py / run_benchmark.py (results/<seq>_vo_cache.pkl), so VO
is not re-run. Ground truth is used ONLY to label detections afterwards.

Definitions (as in the proposal):
  * A detected loop (i, j) is correct if the ground-truth positions of frames i and j are
    within --dist metres (default 5 m).
  * Precision = correct detections / all detections.
  * Recall = revisit keyframes that got a correct loop / all revisit keyframes, where a
    revisit keyframe is one with an older keyframe (>= --min-gap frames back) within --dist.
    "Recall (same dir.)" only counts revisits made facing the same way (< 45 deg apart):
    an appearance-based detector can't recognise a street seen from the other direction.

PnP verification runs once with a low inlier floor; the acceptance threshold is then swept
offline. Outputs: results/loop_pr.md, results/loop_pr.csv, results/loop_pr.png.
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vslam.datasets import load_poses_kitti, read_kitti_calib
from vslam.features import OrbFeatures
from vslam.frontend import VOConfig
from vslam.geometry import rotation_angle_deg
from vslam.loop_closure import LoopConfig, Vocabulary, loop_candidates, select_loops
from vslam.slam import load_vo_cache

THRESHOLDS = [12, 15, 20, 25, 30, 40, 50, 60, 80, 100, 150, 200]


def revisits(gt, ids, min_gap, dist, same_dir_deg=45.0):
    """Keyframe indices that revisit a place (any direction / same direction)."""
    P = gt[ids, :3, 3]
    any_dir, same_dir = set(), set()
    for q in range(len(ids)):
        old = np.flatnonzero(ids <= ids[q] - min_gap)
        if len(old) == 0:
            continue
        near = old[np.linalg.norm(P[old] - P[q], axis=1) <= dist]
        if len(near) == 0:
            continue
        any_dir.add(int(ids[q]))
        Rq = gt[ids[q], :3, :3]
        if any(rotation_angle_deg(Rq.T @ gt[ids[c], :3, :3]) < same_dir_deg for c in near):
            same_dir.add(int(ids[q]))
    return any_dir, same_dir


def score(pairs, gt, dist, rev_any, rev_same):
    """pairs: [(older_frame, newer_frame)] -> precision, recalls, counts, false-positive errors."""
    if not pairs:
        return dict(n=0, correct=0, precision=float("nan"), recall=0.0, recall_same=0.0, fp_dist=[])
    d = np.array([np.linalg.norm(gt[i, :3, 3] - gt[j, :3, 3]) for i, j in pairs])
    ok = d <= dist
    hit = {j for (i, j), o in zip(pairs, ok) if o}
    return dict(n=len(pairs), correct=int(ok.sum()), precision=float(ok.mean()),
                recall=len(hit & rev_any) / max(len(rev_any), 1),
                recall_same=len(hit & rev_same) / max(len(rev_same), 1),
                fp_dist=sorted(d[~ok].round(1).tolist(), reverse=True))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder containing sequences/ and poses/")
    ap.add_argument("--seqs", nargs="+", default=["00", "05", "06", "07"])
    ap.add_argument("--results", default="results", help="where the VO caches are")
    ap.add_argument("--dist", type=float, default=5.0, help="metres; ground-truth loop radius")
    ap.add_argument("--min-gap", type=int, default=300)
    ap.add_argument("--min-inliers", type=int, default=40, help="the pipeline's setting")
    ap.add_argument("--words", type=int, default=1000)
    a = ap.parse_args()
    res = Path(a.results)

    vo_cfg = VOConfig()
    rows, curves, defaults = [], {}, []
    for seq in a.seqs:
        cache = res / f"{seq}_vo_cache.pkl"
        gt_file = Path(a.data) / "poses" / f"{seq}.txt"
        if not cache.exists() or not gt_file.exists():
            print(f"[{seq}] skipped: need {cache} and {gt_file}")
            continue
        print(f"\n######## Sequence {seq} ########")
        _, kfs, kf_ids = load_vo_cache(cache)
        ids = np.asarray(kf_ids)
        gt = load_poses_kitti(gt_file)
        K = read_kitti_calib(a.data, seq).K.astype(np.float64)
        rev_any, rev_same = revisits(gt, ids, a.min_gap, a.dist)
        print(f"  {len(kfs)} keyframes, {len(rev_any)} revisit keyframes "
              f"({len(rev_same)} facing the same way)")

        t0 = time.time()
        vocab = Vocabulary(a.words).fit([kf.desc_all for kf in kfs])
        base = LoopConfig(min_gap=a.min_gap)
        verified, top1, _ = loop_candidates(kfs, kf_ids, OrbFeatures(vo_cfg.features), K, vo_cfg,
                                            base, vocab, floor_inliers=min(THRESHOLDS), verbose=False)
        print(f"  retrieval + verification: {time.time() - t0:.0f} s")

        # Full detector: inlier threshold sweep, with temporal consistency
        curve = []
        for thr in THRESHOLDS:
            for support in (1, 0):
                cfg = LoopConfig(min_gap=a.min_gap, min_inliers=thr, min_support=support)
                pairs = [(i, j) for i, j, _ in select_loops(verified, kf_ids, cfg)]
                s = score(pairs, gt, a.dist, rev_any, rev_same)
                rows.append(dict(seq=seq, method="BoW+PnP" + ("+temporal" if support else ""),
                                 threshold=thr, **{k: v for k, v in s.items() if k != "fp_dist"}))
                if support:
                    curve.append((s["recall_same"], s["precision"], thr))
                if support and thr == a.min_inliers:
                    defaults.append((seq, len(rev_any), len(rev_same), s))
        # Retrieval alone: accept the top-1 BoW match if its score passes a threshold
        bow_curve = []
        for sthr in np.linspace(0.05, 0.6, 12):
            pairs = [(int(ids[c]), int(ids[q])) for q, c, sc in top1 if sc >= sthr]
            s = score(pairs, gt, a.dist, rev_any, rev_same)
            rows.append(dict(seq=seq, method="BoW only", threshold=round(float(sthr), 3),
                             **{k: v for k, v in s.items() if k != "fp_dist"}))
            bow_curve.append((s["recall_same"], s["precision"]))
        curves[seq] = (curve, bow_curve)

    if not rows:
        print("Nothing evaluated.")
        return

    with open(res / "loop_pr.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    fig, axes = plt.subplots(1, len(curves), figsize=(4.2 * len(curves), 4), squeeze=False)
    for ax, (seq, (curve, bow)) in zip(axes[0], curves.items()):
        r, p, t = zip(*curve)
        ax.plot(r, p, "o-", label="BoW + PnP + temporal")
        for ri, pi, ti in zip(r, p, t):
            if ti in (20, a.min_inliers, 100):
                ax.annotate(str(ti), (ri, pi), textcoords="offset points", xytext=(4, -10), fontsize=8)
        br, bp = zip(*bow)
        ax.plot(br, bp, "s--", color="gray", label="BoW retrieval only")
        ax.set_title(f"KITTI {seq}"); ax.set_xlabel("recall (same-direction revisits)")
        ax.set_ylabel("precision"); ax.set_xlim(0, 1); ax.set_ylim(0, 1.02); ax.grid(alpha=.3)
    axes[0][0].legend(loc="lower left", fontsize=8)
    fig.suptitle(f"Loop closure precision/recall (correct = within {a.dist:g} m; labels = min PnP inliers)")
    fig.tight_layout(); fig.savefig(res / "loop_pr.png", dpi=130); plt.close(fig)

    with open(res / "loop_pr.md", "w") as f:
        f.write(f"Loop closure at the pipeline setting (min {a.min_inliers} PnP inliers + temporal "
                f"consistency). Correct = ground truth within {a.dist:g} m.\n\n")
        f.write("| Seq | Detected | Correct | Precision | Recall (all revisits) | Recall (same dir.) | "
                "Revisit keyframes (all / same dir.) | False positives: GT distance (m) |\n")
        f.write("|---|---|---|---|---|---|---|---|\n")
        for seq, na, ns, s in defaults:
            fp = ", ".join(f"{d:g}" for d in s["fp_dist"][:5]) or "none"
            f.write(f"| {seq} | {s['n']} | {s['correct']} | {100 * s['precision']:.1f}% | "
                    f"{100 * s['recall']:.1f}% | {100 * s['recall_same']:.1f}% | {na} / {ns} | {fp} |\n")
        f.write("\nThreshold sweep (BoW + PnP + temporal):\n\n| Seq | Min inliers | Detected | "
                "Precision | Recall (same dir.) |\n|---|---|---|---|---|\n")
        for r in rows:
            if r["method"] == "BoW+PnP+temporal":
                f.write(f"| {r['seq']} | {r['threshold']} | {r['n']} | {100 * r['precision']:.1f}% | "
                        f"{100 * r['recall_same']:.1f}% |\n")
    print("\n" + (res / "loop_pr.md").read_text())
    print(f"Saved {res / 'loop_pr.md'}, {res / 'loop_pr.csv'}, {res / 'loop_pr.png'}")


if __name__ == "__main__":
    main()
