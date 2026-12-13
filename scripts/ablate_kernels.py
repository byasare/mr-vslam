"""Back-end ablation: VO only vs. loop closure with Gaussian (L2), Huber and Cauchy kernels.

    python scripts/ablate_kernels.py --data C:/kitti/dataset --seqs 00

Uses the cached VO (results/<seq>_vo_cache.pkl) and re-detects loops with the pipeline's
settings. Then, to show what the robust kernel is for, it also injects FALSE loop closures:
bursts of 5 consecutive wrong constraints between places that are > 50 m apart, each
claiming the two frames are a few metres apart (what a look-alike street would produce;
bursts pass the temporal-consistency check, so the back end has to deal with them).
Ground truth is used only to choose where the fake loops go and to score the results.

Outputs: results/kernel_ablation.md / .csv / .png and kernel_example_<seq>.png.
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
from vslam.evaluation import ate_aligned, kitti_errors
from vslam.features import OrbFeatures
from vslam.frontend import VOConfig
from vslam.geometry import se3_exp
from vslam.loop_closure import LoopConfig, Vocabulary, detect_loops
from vslam.slam import load_vo_cache, optimize_with_loops

KERNELS = ["l2", "huber", "cauchy"]
LABEL = {"vo": "VO only", "l2": "Gaussian (L2)", "huber": "Huber", "cauchy": "Cauchy (ours)"}


def false_loops(gt, n_bursts, burst=5, step=2, min_gap=300, min_dist=50.0, seed=0):
    """n_bursts bursts of `burst` wrong loop constraints (i, j, T_i_j), frames > min_dist apart."""
    rng = np.random.default_rng(seed)
    n, out, tries = len(gt), [], 0
    while len(out) < n_bursts * burst and tries < 100_000:
        tries += 1
        j = int(rng.integers(min_gap, n - burst * step))
        i = int(rng.integers(0, j - min_gap + 1))
        if any(np.linalg.norm(gt[i + k * step, :3, 3] - gt[j + k * step, :3, 3]) < min_dist
               for k in range(burst)):
            continue
        # a plausible-looking but wrong measurement: "a few metres apart, slightly rotated"
        T = se3_exp(np.concatenate([rng.uniform(-3, 3, 3) * [1, 0.1, 1],
                                    rng.uniform(-0.15, 0.15, 3) * [0.1, 1, 0.1]]))
        out += [(i + k * step, j + k * step, T) for k in range(burst)]
    return out


def evaluate(P, gt):
    a = ate_aligned(P, gt)
    t, r = kitti_errors(P, gt)
    return a["rmse"], t, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--seqs", nargs="+", default=["00"])
    ap.add_argument("--results", default="results")
    ap.add_argument("--bursts", nargs="+", type=int, default=[0, 1, 3, 10],
                    help="numbers of false-loop bursts (5 wrong edges each)")
    ap.add_argument("--seeds", type=int, default=3, help="random placements per burst count")
    ap.add_argument("--min-inliers", type=int, default=40)
    a = ap.parse_args()
    res = Path(a.results)
    vo_cfg = VOConfig()
    rows = []

    for seq in a.seqs:
        cache, gt_file = res / f"{seq}_vo_cache.pkl", Path(a.data) / "poses" / f"{seq}.txt"
        if not cache.exists() or not gt_file.exists():
            print(f"[{seq}] skipped: need {cache} and {gt_file}")
            continue
        print(f"\n######## Sequence {seq} ########")
        vo_poses, kfs, kf_ids = load_vo_cache(cache)
        gt = load_poses_kitti(gt_file)[:len(vo_poses)]
        K = read_kitti_calib(a.data, seq).K.astype(np.float64)
        vocab = Vocabulary(1000).fit([kf.desc_all for kf in kfs])
        loops, _ = detect_loops(kfs, kf_ids, OrbFeatures(vo_cfg.features), K, vo_cfg,
                                LoopConfig(min_inliers=a.min_inliers), vocab, verbose=False)
        print(f"  {len(loops)} detected loops")
        ate, t, r = evaluate(vo_poses, gt)
        rows.append(dict(seq=seq, kernel="vo", false_edges=0, seed=0, ate=ate, t_err=t, r_err=r,
                         false_rejected=float("nan"), true_rejected=0, time_s=0.0))
        example = {}
        for nb in a.bursts:
            for seed in range(a.seeds if nb > 0 else 1):
                fake = false_loops(gt, nb, seed=seed)
                for k in KERNELS:
                    t0 = time.time()
                    g = optimize_with_loops(vo_poses, loops + fake, verbose=False, kernel=k)
                    dt = time.time() - t0
                    P = g.trajectory()
                    ate, terr, rerr = evaluate(P, gt)
                    rep = g.loop_report()                    # in edge order: real loops, then fake
                    true_rej = sum(not ok for *_, ok in rep[:len(loops)])
                    false_rej = sum(not ok for *_, ok in rep[len(loops):])
                    rows.append(dict(seq=seq, kernel=k, false_edges=len(fake), seed=seed, ate=ate,
                                     t_err=terr, r_err=rerr,
                                     false_rejected=false_rej / len(fake) if fake else float("nan"),
                                     true_rejected=true_rej, time_s=dt))
                    print(f"  {len(fake):3d} false edges, seed {seed}, {k:6s}: ATE {ate:7.2f} m  "
                          f"({dt:.0f} s)")
                    if nb == 1 and seed == 0:
                        example[k] = P
        if example:
            fig, axs = plt.subplots(1, len(KERNELS), figsize=(5 * len(KERNELS), 5))
            for ax, k in zip(axs, KERNELS):
                ax.plot(gt[:, 0, 3], gt[:, 2, 3], "k-", lw=2, label="ground truth")
                al = example[k]
                ax.plot(al[:, 0, 3], al[:, 2, 3], "-", color="tab:green", lw=1.2, label="optimised")
                ax.set_title(f"{LABEL[k]} with 5 false loops"); ax.set_aspect("equal")
                ax.legend(fontsize=8)
            fig.tight_layout(); fig.savefig(res / f"kernel_example_{seq}.png", dpi=120); plt.close(fig)

    if not rows:
        return
    with open(res / "kernel_ablation.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    # summary: mean over seeds
    def agg(seq, k, nf):
        sel = [r for r in rows if r["seq"] == seq and r["kernel"] == k and r["false_edges"] == nf]
        return sel
    with open(res / "kernel_ablation.md", "w") as f:
        for seq in dict.fromkeys(r["seq"] for r in rows):
            vo = agg(seq, "vo", 0)[0]
            levels = sorted({r["false_edges"] for r in rows if r["seq"] == seq and r["kernel"] != "vo"})
            f.write(f"KITTI {seq}: ATE RMSE (m), mean over {a.seeds} random placements of the false "
                    f"loops (worst in brackets). VO only: {vo['ate']:.2f} m.\n\n")
            f.write("| Back end | " + " | ".join(f"{n} false edges" for n in levels) + " |\n")
            f.write("|---|" + "---|" * len(levels) + "\n")
            for k in KERNELS:
                cells = []
                for n in levels:
                    v = [r["ate"] for r in agg(seq, k, n)]
                    cells.append(f"{np.mean(v):.2f}" + (f" ({max(v):.2f})" if len(v) > 1 else ""))
                f.write(f"| {LABEL[k]} | " + " | ".join(cells) + " |\n")
            f.write("\nLoop edges left unsatisfied after optimisation (residual > 6σ, i.e. treated as "
                    "outliers). Ideal: 100% of the false edges and 0 correct loops.\n\n| Back end | " +
                    " | ".join(f"{n} false: share rejected" for n in levels if n) +
                    " | correct loops broken (worst run) |\n")
            f.write("|---|" + "---|" * (len([n for n in levels if n]) + 1) + "\n")
            for k in KERNELS:
                cells = [f"{100 * np.mean([r['false_rejected'] for r in agg(seq, k, n)]):.0f}%"
                         for n in levels if n]
                tr = max(r["true_rejected"] for r in rows if r["seq"] == seq and r["kernel"] == k)
                f.write(f"| {LABEL[k]} | " + " | ".join(cells) + f" | {tr} |\n")
            f.write("\n")

        # bar chart
    seqs = list(dict.fromkeys(r["seq"] for r in rows))
    fig, axs = plt.subplots(1, len(seqs), figsize=(6 * len(seqs), 4), squeeze=False)
    for ax, seq in zip(axs[0], seqs):
        levels = sorted({r["false_edges"] for r in rows if r["seq"] == seq and r["kernel"] != "vo"})
        x = np.arange(len(levels)); wdt = 0.27
        for n, k in enumerate(KERNELS):
            v = [np.mean([r["ate"] for r in agg(seq, k, l)]) for l in levels]
            ax.bar(x + (n - 1) * wdt, v, wdt, label=LABEL[k])
        ax.axhline(agg(seq, "vo", 0)[0]["ate"], color="k", ls="--", lw=1, label="VO only")
        ax.set_xticks(x); ax.set_xticklabels([str(l) for l in levels])
        ax.set_xlabel("false loop edges injected"); ax.set_ylabel("ATE RMSE (m)")
        ax.set_yscale("log"); ax.set_title(f"KITTI {seq}"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(res / "kernel_ablation.png", dpi=130); plt.close(fig)
    print("\n" + (res / "kernel_ablation.md").read_text())


if __name__ == "__main__":
    main()
