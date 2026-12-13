"""Recognition stress test: bag of words vs. a PCA baseline, on a ladder of difficulty.

    python scripts/stress_test.py --data C:/kitti/dataset                # 00 05 06 07 pooled
    python scripts/stress_test.py --data C:/kitti/dataset --quick        # fast check

Answers the professor's notes: how far can place recognition be pushed before it degrades,
and why bag of words rather than a global method like PCA?

Queries are keyframes with a real revisit (an older keyframe >= --min-gap frames back within
--dist m, by ground truth). Ground truth only LABELS queries and scores answers.

Difficulty, all on real revisits:
  viewpoint (real)        revisits binned by the heading difference to the best-aligned
                          true match: <15, 15-45, 45-90, >=90 deg. (KITTI 00-07 has almost no
                          opposite-direction revisits, so the last bin is tiny.)
  viewpoint (controlled)  same-heading revisits with the query image rolled 5-30 deg about
                          the principal point, or slid sideways by 10-40% of the width.
  occlusion               same-heading revisits with one random grey rectangle covering
                          10-70% of the query image (--seeds placements per level), and a
                          "truck" blocking the left or right third.
For a degraded query, ORB is re-extracted and keypoints within --margin px of the artificial
edge are dropped. The database keyframes are never degraded.

Methods:
  BoW  the pipeline's place recognition (TF-IDF bag of visual words).
  PCA  each image -> 64x20 thumbnail -> principal components -> cosine similarity.
Both are trained on a DIFFERENT sequence than the one tested (05 for 00/06/07; 00 for 05),
and both get the same geometric check: PnP on the top --top-k candidates, accepted at
>= --min-inliers inliers plus temporal consistency (as in the pipeline).

Metrics per step: top-1 / top-5 retrieval recall (correct = within --dist m), verified recall
(accepted AND correct), mean PnP inliers of the best candidate, false accepts. Breaking
point = first ladder step where verified recall < 80% of step 1.

Outputs in results/: stress_test.md, stress_test.csv, stress_ladder.png, stress_curves.png,
stress_examples.jpg, pr_bow_vs_pca.png
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vslam.datasets import KittiOdometry, load_poses_kitti
from vslam.features import OrbFeatures
from vslam.frontend import VOConfig, pnp_motion
from vslam.geometry import invert_T, rotation_angle_deg
from vslam.loop_closure import LoopConfig, Vocabulary, select_loops
from vslam.place_recognition import BowIndex, PCAIndex, occlude, query_frame, rotate, shift, truck
from vslam.slam import load_vo_cache

METHODS = ("BoW", "PCA")
HEAD_BINS = [(0, 15), (15, 45), (45, 90), (90, 181)]
COLORS = {"BoW": "tab:blue", "PCA": "tab:orange"}


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def gray(ds, frame_id):
    return cv2.imread(str(ds.left_paths[frame_id]), cv2.IMREAD_GRAYSCALE)


def label_queries(gt, ids, min_gap, dist):
    """Revisit keyframes with the heading difference / lateral offset to the best-aligned
    true match. Returns {q: dict(heading, lateral)}."""
    P = gt[ids, :3, 3]
    out = {}
    for q in range(len(ids)):
        old = np.flatnonzero(ids <= ids[q] - min_gap)
        if len(old) == 0:
            continue
        near = old[np.linalg.norm(P[old] - P[q], axis=1) <= dist]
        if len(near) == 0:
            continue
        Rq = gt[ids[q], :3, :3]
        heads = np.array([rotation_angle_deg(Rq.T @ gt[ids[c], :3, :3]) for c in near])
        c = near[np.argmin(heads)]
        lateral = abs((Rq.T @ (P[c] - P[q]))[0])        # sideways offset in the query camera
        out[q] = dict(heading=float(heads.min()), lateral=float(lateral))
    return out


def train_models(data, train_seq, results, n_words, pca_dim, every=4):
    """Vocabulary (from the cached keyframes) and PCA (from images) of the training sequence."""
    _, kfs, _ = load_vo_cache(Path(results) / f"{train_seq}_vo_cache.pkl")
    vocab = Vocabulary(n_words).fit([kf.desc_all for kf in kfs])
    ds = KittiOdometry(data, train_seq)
    pca = PCAIndex(n_components=pca_dim).fit([gray(ds, i) for i in range(0, len(ds), every)])
    print(f"  trained on {train_seq}: {vocab.n_words} words, PCA {len(pca.components)} components "
          f"({100 * pca.explained:.0f}% of variance)")
    return vocab, pca


# --------------------------------------------------------------------------- #
# One condition: retrieve + verify every query with both methods
# --------------------------------------------------------------------------- #
def run_condition(cond, queries, ctx, a):
    """cond = (kind, param, seed). Returns {method: list of per-query dicts}."""
    kind, param, seed = cond
    ids, kfs, gt, K, ds, feat = ctx["ids"], ctx["kfs"], ctx["gt"], ctx["K"], ctx["ds"], ctx["feat"]
    verify_cfg = VOConfig(**{**VOConfig().__dict__, "min_inliers": 12})
    out = {m: [] for m in METHODS}
    for q in queries:
        Kq = K
        if kind == "clean":
            qf, nfeat = kfs[q], len(kfs[q].desc_all)
            pca_vec = ctx["pca_db"][q]
            img = None
        else:
            img0 = gray(ds, ids[q])
            rng = np.random.default_rng(1000 * seed + q)
            if kind == "occ":
                img, valid = occlude(img0, param / 100, rng)
            elif kind == "truck":
                img, valid = truck(img0, param)
            elif kind == "rot":
                img, valid = rotate(img0, param, K)
            elif kind == "shift":
                img, valid = shift(img0, param / 100)
                Kq = K.copy(); Kq[0, 2] += round(param / 100 * img0.shape[1])   # exact for a slide
            qf, nfeat = query_frame(feat, img, valid, a.margin, K=Kq)
            pca_vec = ctx["pca"].describe([img])[0]
        older = ids <= ids[q] - a.min_gap
        sims = {"BoW": ctx["bow"].similarity(qf.desc_all), "PCA": ctx["pca_db"] @ pca_vec}
        for m in METHODS:
            s = np.where(older, sims[m], -np.inf)
            top = np.argsort(s)[::-1][:max(5, a.top_k)]
            ok = [np.linalg.norm(gt[ids[c], :3, 3] - gt[ids[q], :3, 3]) <= a.dist for c in top]
            best = None
            for c in top[:a.top_k]:
                T_q_c, _, inl = pnp_motion(feat, kfs[c], qf, Kq, verify_cfg)
                if T_q_c is None or np.linalg.norm(T_q_c[:3, 3]) > 20:
                    continue
                if best is None or len(inl[0]) > best[3]:
                    best = (q, int(c), invert_T(T_q_c), len(inl[0]), float(s[c]))
            out[m].append(dict(q=q, top1=bool(ok[0]), top5=bool(any(ok[:5])), best=best,
                               nfeat=nfeat, top1_c=int(top[0]), score1=float(s[top[0]])))
    # stage 3: inlier threshold + temporal consistency, as in the pipeline
    loop_cfg = LoopConfig(min_gap=a.min_gap, min_inliers=a.min_inliers)
    for m in METHODS:
        verified = [r["best"] for r in out[m] if r["best"] is not None]
        accepted = {ids_j: ids_i for ids_i, ids_j, _ in select_loops(verified, list(ids), loop_cfg)}
        for r in out[m]:
            j = int(ids[r["q"]])
            r["accepted"] = j in accepted
            r["correct"] = r["accepted"] and np.linalg.norm(
                gt[accepted[j], :3, 3] - gt[j, :3, 3]) <= a.dist
            r["inliers"] = r["best"][3] if r["best"] else 0
    return out


def summarise(rows):
    if not rows:
        return dict(n=0, top1=np.nan, top5=np.nan, verified=np.nan, inliers=np.nan, false_acc=0, nfeat=np.nan)
    f = lambda k: float(np.mean([r[k] for r in rows]))
    return dict(n=len(rows), top1=f("top1"), top5=f("top5"), verified=f("correct"),
                inliers=f("inliers"), false_acc=int(sum(r["accepted"] and not r["correct"] for r in rows)),
                nfeat=f("nfeat"))


# --------------------------------------------------------------------------- #
# Clean precision/recall over ALL keyframes (for the report)
# --------------------------------------------------------------------------- #
def pr_curves(res_all, ids_all, gt_all, revisit_all, a):
    """Retrieval-only (top-1 score threshold) and verified (inlier threshold) PR curves."""
    curves = {}
    for m in METHODS:
        # retrieval only: top-1 correctness vs. its similarity score
        recs = [(r["score1"], r["top1"], seq, r["q"]) for seq in res_all for r in res_all[seq][m]]
        n_rev = sum(len(v) for v in revisit_all.values())
        pts = []
        for thr in np.quantile([x[0] for x in recs], np.linspace(0, 0.995, 40)):
            acc = [x for x in recs if x[0] >= thr]
            if not acc:
                continue
            prec = np.mean([x[1] for x in acc])
            rec = len({(x[2], x[3]) for x in acc if x[1] and x[3] in revisit_all[x[2]]}) / n_rev
            pts.append((rec, prec))
        curves[(m, "retrieval")] = pts
        # verified: sweep the inlier threshold
        pts = []
        for thr in (15, 20, 25, 30, 40, 50, 60, 80, 100, 150):
            correct = total = hit = 0
            for seq in res_all:
                ids = ids_all[seq]; gt = gt_all[seq]
                verified = [r["best"] for r in res_all[seq][m] if r["best"] is not None]
                for i, j, _ in select_loops(verified, list(ids), LoopConfig(min_gap=a.min_gap, min_inliers=thr)):
                    ok = np.linalg.norm(gt[i, :3, 3] - gt[j, :3, 3]) <= a.dist
                    total += 1; correct += ok
                    q = int(np.searchsorted(ids, j))
                    hit += ok and q in revisit_all[seq]
            if total:
                pts.append((hit / n_rev, correct / total, thr))
        curves[(m, "verified")] = pts
    return curves


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--seqs", nargs="+", default=["00", "05", "06", "07"])
    ap.add_argument("--results", default="results")
    ap.add_argument("--dist", type=float, default=5.0)
    ap.add_argument("--min-gap", type=int, default=300)
    ap.add_argument("--min-inliers", type=int, default=40)
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--occ", nargs="+", type=int, default=[10, 20, 30, 40, 50, 60, 70])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--rot", nargs="+", type=float, default=[5, 10, 20, 30])
    ap.add_argument("--shift", nargs="+", type=int, default=[10, 20, 30, 40])
    ap.add_argument("--margin", type=int, default=8, help="px; drop keypoints this close to a mask edge")
    ap.add_argument("--pca-dim", type=int, default=64)
    ap.add_argument("--words", type=int, default=1000)
    ap.add_argument("--quick", action="store_true", help="00 only, 1 seed, fewer levels")
    a = ap.parse_args()
    if a.quick:
        a.seqs, a.seeds, a.occ, a.rot, a.shift = ["00"], 1, [10, 30, 50, 70], [10, 30], [20, 40]
    res = Path(a.results)
    t_start = time.time()

    conds = [("clean", None, 0)]
    conds += [("rot", d, 0) for d in a.rot] + [("shift", s, 0) for s in a.shift]
    conds += [("occ", f, s) for f in a.occ for s in range(a.seeds)]
    conds += [("truck", "left", 0), ("truck", "right", 0)]

    models, per_seq, ids_all, gt_all, revisit_all, labels_all, examples_ctx = {}, {}, {}, {}, {}, {}, {}
    for seq in a.seqs:
        cache = res / f"{seq}_vo_cache.pkl"
        if not cache.exists():
            print(f"[{seq}] skipped: no {cache}")
            continue
        train = "05" if seq != "05" else "00"
        print(f"\n######## Sequence {seq} (models trained on {train}) ########")
        if train not in models:
            models[train] = train_models(a.data, train, res, a.words, a.pca_dim)
        vocab, pca = models[train]
        _, kfs, kf_ids = load_vo_cache(cache)
        ids = np.asarray(kf_ids)
        ds = KittiOdometry(a.data, seq)
        gt = ds.gt_poses
        K = ds.calib.K.astype(np.float64)
        labels = label_queries(gt, ids, a.min_gap, a.dist)
        base = [q for q, l in labels.items() if l["heading"] < 15]
        print(f"  {len(kfs)} keyframes, {len(labels)} revisit queries ({len(base)} same heading)")
        t0 = time.time()
        ctx = dict(ids=ids, kfs=kfs, gt=gt, K=K, ds=ds, feat=OrbFeatures(VOConfig().features),
                   bow=BowIndex(vocab, [kf.desc_all for kf in kfs]),
                   pca=pca, pca_db=pca.describe([gray(ds, i) for i in ids]))
        print(f"  database descriptors: {time.time() - t0:.0f} s")

        results = {}
        all_q = [q for q in range(len(ids)) if (ids <= ids[q] - a.min_gap).any()]
        for cond in conds:
            t0 = time.time()
            # clean: every keyframe with a database (precision needs the non-revisits too);
            # degraded: the same-heading revisits
            qs = all_q if cond[0] == "clean" else base
            r = run_condition(cond, qs, ctx, a)
            results[cond] = r
            s = {m: summarise([x for x in r[m] if x["q"] in labels]) for m in METHODS}
            print(f"  {str(cond):28s} " + "  ".join(
                f"{m}: top1 {s[m]['top1']:.2f} verified {s[m]['verified']:.2f}" for m in METHODS)
                + f"  ({time.time() - t0:.0f} s)")
        per_seq[seq] = results
        ids_all[seq], gt_all[seq], labels_all[seq] = ids, gt, labels
        revisit_all[seq] = set(labels)
        if not examples_ctx:                   # images for the example strip come from the first sequence
            examples_ctx[seq] = ctx

    if not per_seq:
        raise SystemExit("Nothing evaluated: need results/<seq>_vo_cache.pkl (run run_benchmark.py first)")

    # ------------------------------------------------------------------ pool + tables
    def pooled(cond, method, pick):
        rows = []
        for seq, results in per_seq.items():
            if cond in results:
                rows += [r for r in results[cond][method] if pick(seq, r["q"])]
        return rows

    lab = lambda seq, q: labels_all[seq].get(q)
    same = lambda seq, q: lab(seq, q) is not None and lab(seq, q)["heading"] < 15
    table = []      # (group, step label, method, summary)

    for lo, hi in HEAD_BINS:
        pick = lambda seq, q, lo=lo, hi=hi: lab(seq, q) is not None and lo <= lab(seq, q)["heading"] < hi
        for m in METHODS:
            table.append(("viewpoint (real)", f"heading {lo}-{min(hi, 180)} deg", m,
                          summarise(pooled(("clean", None, 0), m, pick))))
    for lo, hi in ((0, 2), (2, 5)):
        pick = lambda seq, q, lo=lo, hi=hi: same(seq, q) and lo <= lab(seq, q)["lateral"] < hi
        for m in METHODS:
            table.append(("viewpoint (real)", f"same heading, lateral {lo}-{hi} m", m,
                          summarise(pooled(("clean", None, 0), m, pick))))
    for d in a.rot:
        for m in METHODS:
            table.append(("viewpoint (controlled)", f"roll {d:g} deg", m, summarise(pooled(("rot", d, 0), m, same))))
    for sh in a.shift:
        for m in METHODS:
            table.append(("viewpoint (controlled)", f"sideways shift {sh}%", m, summarise(pooled(("shift", sh, 0), m, same))))
    for f in a.occ:
        for m in METHODS:
            rows = sum((pooled(("occ", f, s), m, same) for s in range(a.seeds)), [])
            table.append(("occlusion", f"{f}% occluded", m, summarise(rows)))
    for side in ("left", "right"):
        for m in METHODS:
            table.append(("occlusion", f"truck, {side} third", m, summarise(pooled(("truck", side, 0), m, same))))

    # the five-step ladder for slide 8
    def occ_rows(levels, m):
        return sum((pooled(("occ", f, s), m, same) for f in levels if f in a.occ for s in range(a.seeds)), [])
    ladder_def = [
        ("1. Same place, same heading", lambda m: pooled(("clean", None, 0), m, same)),
        ("2. Different angle (15-90 deg)", lambda m: pooled(("clean", None, 0), m,
            lambda seq, q: lab(seq, q) is not None and 15 <= lab(seq, q)["heading"] < 90)),
        ("3. Opposite direction (>=90 deg)", lambda m: pooled(("clean", None, 0), m,
            lambda seq, q: lab(seq, q) is not None and lab(seq, q)["heading"] >= 90)),
        ("4. Minor occlusion (10-30%)", lambda m: occ_rows((10, 20, 30), m)),
        ("5. Major occlusion (40-70%)", lambda m: occ_rows((40, 50, 60, 70), m)),
    ]
    ladder = {m: [(name, summarise(fn(m))) for name, fn in ladder_def] for m in METHODS}
    breaking = {}
    for m in METHODS:
        ref = ladder[m][0][1]["verified"]
        breaking[m] = next((name for name, s in ladder[m][1:]
                            if s["n"] >= 5 and s["verified"] < 0.8 * ref), None)

    with open(res / "stress_test.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "condition", "method", "n", "top1_recall", "top5_recall",
                    "verified_recall", "mean_inliers", "false_accepts", "mean_features"])
        for g, name, m, s in table + [("ladder", n, m, s) for m in METHODS for n, s in ladder[m]]:
            w.writerow([g, name, m, s["n"], s["top1"], s["top5"], s["verified"], s["inliers"],
                        s["false_acc"], s["nfeat"]])

    pct = lambda x: "-" if np.isnan(x) else f"{100 * x:.0f}%"
    with open(res / "stress_test.md", "w") as f:
        f.write(f"Recognition stress test on KITTI {', '.join(per_seq)} (pooled). Correct = ground "
                f"truth within {a.dist:g} m. Verified = passes >= {a.min_inliers} PnP inliers + temporal "
                f"consistency. BoW vocabulary and PCA trained on a different sequence (05; 00 when "
                f"testing 05). Occlusion: mean over {a.seeds} placements.\n\n")
        f.write("n = query trials (occlusion steps: queries x levels x placements).\n\n")
        f.write("## Ladder (slide 8)\n\n| Step | n | BoW top-1 | BoW verified | PCA top-1 | PCA verified |\n"
                "|---|---|---|---|---|---|\n")
        for k in range(len(ladder_def)):
            b, p = ladder["BoW"][k][1], ladder["PCA"][k][1]
            f.write(f"| {ladder['BoW'][k][0]} | {b['n']} | {pct(b['top1'])} | {pct(b['verified'])} | "
                    f"{pct(p['top1'])} | {pct(p['verified'])} |\n")
        f.write("\nBreaking point (first step with verified recall < 80% of step 1, steps with n >= 5): "
                + "; ".join(f"{m}: {breaking[m] or 'none'}" for m in METHODS) + "\n\n")
        f.write("## All conditions\n\n| Group | Condition | Method | n | Top-1 | Top-5 | Verified | "
                "Mean inliers | False accepts | Features kept |\n|---|---|---|---|---|---|---|---|---|---|\n")
        for g, name, m, s in table:
            f.write(f"| {g} | {name} | {m} | {s['n']} | {pct(s['top1'])} | {pct(s['top5'])} | "
                    f"{pct(s['verified'])} | {s['inliers']:.0f} | {s['false_acc']} | {s['nfeat']:.0f} |\n")
        f.write(f"\nRuntime {time.time() - t_start:.0f} s.\n")

    # ------------------------------------------------------------------ figures
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(ladder_def))
    for m in METHODS:
        v = [s["verified"] for _, s in ladder[m]]
        t1 = [s["top1"] for _, s in ladder[m]]
        ax.plot(x, v, "o-", color=COLORS[m], lw=2, label=f"{m}: verified")
        ax.plot(x, t1, "s--", color=COLORS[m], alpha=.5, label=f"{m}: top-1 retrieval")
        if breaking[m]:
            k = [n for n, _ in ladder_def].index(breaking[m])
            ax.annotate("breaks", (k, v[k]), xytext=(k + 0.15, v[k] + 0.12), color=COLORS[m],
                        arrowprops=dict(arrowstyle="->", color=COLORS[m]))
    ax.set_xticks(x)
    ax.set_xticklabels([f"{n}\n(n={ladder['BoW'][k][1]['n']})" for k, (n, _) in enumerate(ladder_def)], fontsize=8)
    ax.set_ylim(0, 1.05); ax.set_ylabel("recall"); ax.grid(alpha=.3); ax.legend(fontsize=8, loc="lower left")
    ax.set_title("Place recognition under increasing difficulty (KITTI, real revisits)")
    fig.tight_layout(); fig.savefig(res / "stress_ladder.png", dpi=140); plt.close(fig)

    fig, axs = plt.subplots(1, 3, figsize=(15, 4))
    for ax, (grp, xs, key, xl) in zip(axs, [
            ("occlusion", a.occ, lambda v: f"{v}% occluded", "share of query image occluded (%)"),
            ("viewpoint (controlled)", a.rot, lambda v: f"roll {v:g} deg", "in-plane rotation (deg)"),
            ("viewpoint (controlled)", a.shift, lambda v: f"sideways shift {v}%", "sideways shift (% of width)")]):
        for m in METHODS:
            base_v = ladder[m][0][1]["verified"]
            vals = [next(s for g, n, mm, s in table if g == grp and n == key(v) and mm == m) for v in xs]
            ax.plot([0] + list(xs), [base_v] + [s["verified"] for s in vals], "o-", color=COLORS[m], label=f"{m} verified")
            ax.plot([0] + list(xs), [ladder[m][0][1]["top1"]] + [s["top1"] for s in vals], "s--",
                    color=COLORS[m], alpha=.5, label=f"{m} top-1")
        ax.set_xlabel(xl); ax.set_ylabel("recall"); ax.set_ylim(0, 1.05); ax.grid(alpha=.3)
    axs[0].legend(fontsize=8)
    fig.suptitle("Same-heading revisits, query image degraded (database untouched)")
    fig.tight_layout(); fig.savefig(res / "stress_curves.png", dpi=130); plt.close(fig)

    curves = pr_curves({s: per_seq[s][("clean", None, 0)] for s in per_seq}, ids_all, gt_all, revisit_all, a)
    fig, ax = plt.subplots(figsize=(6, 5))
    for m in METHODS:
        r, p = zip(*curves[(m, "retrieval")]) if curves[(m, "retrieval")] else ([], [])
        ax.plot(r, p, "--", color=COLORS[m], label=f"{m} retrieval only")
        if curves[(m, "verified")]:
            r, p, _ = zip(*curves[(m, "verified")])
            ax.plot(r, p, "o-", color=COLORS[m], label=f"{m} + PnP + temporal")
    ax.set_xlabel("recall (all revisits)"); ax.set_ylabel("precision"); ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    ax.grid(alpha=.3); ax.legend(fontsize=8, loc="lower left")
    ax.set_title(f"Clean KITTI {', '.join(per_seq)}: bag of words vs PCA")
    fig.tight_layout(); fig.savefig(res / "pr_bow_vs_pca.png", dpi=130); plt.close(fig)

    write_examples(per_seq, labels_all, examples_ctx, ladder_def, a, res / "stress_examples.jpg")
    print("\n" + (res / "stress_test.md").read_text().split("## All conditions")[0])
    print(f"Saved stress_test.md/.csv, stress_ladder.png, stress_curves.png, pr_bow_vs_pca.png, "
          f"stress_examples.jpg in {res}  ({time.time() - t_start:.0f} s)")


def write_examples(per_seq, labels_all, ctxs, ladder_def, a, out):
    """One row per ladder step: query (as degraded) | BoW top-1 | PCA top-1 (green = correct)."""
    seq = next(iter(ctxs))
    ctx, labels, results = ctxs[seq], labels_all[seq], per_seq[seq]
    ids, gt, ds = ctx["ids"], ctx["gt"], ctx["ds"]
    picks = [("clean", None, 0, lambda l: l["heading"] < 15),
             ("clean", None, 0, lambda l: 15 <= l["heading"] < 90),
             ("clean", None, 0, lambda l: l["heading"] >= 90),
             ("occ", 20 if 20 in a.occ else a.occ[0], 0, lambda l: l["heading"] < 15),
             ("occ", 60 if 60 in a.occ else a.occ[-1], 0, lambda l: l["heading"] < 15)]
    W, H = 560, 170
    rows = []
    for (kind, param, seed, cond), (name, _) in zip(picks, ladder_def):
        key = (kind, param, seed)
        if key not in results:
            continue
        cands = [r for r in results[key]["BoW"] if r["q"] in labels and cond(labels[r["q"]])]
        if not cands:
            continue
        r_b = cands[len(cands) // 2]
        r_p = next(r for r in results[key]["PCA"] if r["q"] == r_b["q"])
        q = r_b["q"]
        img = gray(ds, ids[q])
        if kind == "occ":
            img, _ = occlude(img, param / 100, np.random.default_rng(1000 * seed + q))
        tiles = [img, gray(ds, ids[r_b["top1_c"]]), gray(ds, ids[r_p["top1_c"]])]
        oks = [None, r_b["top1"], r_p["top1"]]
        cells = []
        for t, ok, lbl in zip(tiles, oks, ["query", "BoW top-1", "PCA top-1"]):
            c = cv2.cvtColor(cv2.resize(t, (W, H)), cv2.COLOR_GRAY2BGR)
            if ok is not None:
                cv2.rectangle(c, (0, 0), (W - 1, H - 1), (0, 170, 0) if ok else (0, 0, 220), 6)
            cv2.putText(c, lbl, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cells.append(c)
        band = np.full((26, 3 * W, 3), 255, np.uint8)
        cv2.putText(band, name, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
        rows.append(np.vstack([band, np.hstack(cells)]))
    if rows:
        cv2.imwrite(str(out), np.vstack(rows))


if __name__ == "__main__":
    main()
