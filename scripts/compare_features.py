"""Level 3: ORB vs SuperPoint + LightGlue, in the same pipeline.

    python scripts/compare_features.py --data C:/kitti/dataset                 # both parts
    python scripts/compare_features.py --data C:/kitti/dataset --part vo       # odometry only
    python scripts/compare_features.py --data C:/kitti/dataset --part verify   # matching only

Part A, odometry (KITTI --seq, default 00, all frames): the same stereo VO with each feature
type. Then the SAME loop closures (detected with ORB bag of words, results/<seq>_loops.txt)
are added on top of each trajectory and optimised, so only the front end differs.
Reports aligned ATE, KITTI t-err / r-err, tracking failures and front-end time per frame.

Part B, verification (KITTI --verify-seqs, default 00 05 06 07): for every real revisit the
TRUE earlier place is given (oracle retrieval, from ground truth), and each feature type has to
pass the pipeline's geometric check: >= 40 PnP inliers and a pose within 2 m of ground truth.
Run on the clean revisits binned by viewing-angle difference, and on same-heading revisits
with the query rolled, slid sideways or partly blocked (as in stress_test.py). This isolates
the features themselves from place retrieval.

Outputs in results/: features.md, features.csv, features_vo.png, features_verify.png,
<seq>_vo_splg.txt, <seq>_slam_splg.txt (and _orb versions from this run).
GPU strongly recommended: SuperPoint + LightGlue is ~10x slower on a CPU.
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

from vslam.datasets import KittiOdometry, load_poses_kitti, save_poses_kitti
from vslam.evaluation import ate_aligned, final_drift_percent, kitti_errors
from vslam.features import OrbFeatures
from vslam.frontend import StereoVO, VOConfig, pnp_motion
from vslam.geometry import invert_T, rotation_angle_deg
from vslam.place_recognition import occlude, query_frame, rotate, shift
from vslam.slam import load_vo_cache, optimize_with_loops

BINS = [(0, 15), (15, 45), (45, 90), (90, 181)]
COL = {"ORB": "#E08A1E", "SuperPoint+LightGlue": "#2F6FD6"}


def make_features(name, n_kp):
    if name == "ORB":
        return OrbFeatures(VOConfig().features)
    from vslam.learned import SuperPointLightGlue
    return SuperPointLightGlue(max_keypoints=n_kp)


def sync(feat):
    """Wait for the GPU so timings are honest."""
    t = getattr(feat, "torch", None)
    if t is not None and t.cuda.is_available():
        t.cuda.synchronize()


# --------------------------------------------------------------------------- #
# Part A: odometry
# --------------------------------------------------------------------------- #
def run_vo(ds, n, feat):
    vo = StereoVO(ds.calib, VOConfig())
    vo.feat = feat
    times, fails, inl = [], 0, []
    for i in range(n):
        L, R = ds[i]
        sync(feat); t0 = time.perf_counter()
        info = vo.process(L, R)
        sync(feat); times.append(1000 * (time.perf_counter() - t0))
        fails += not info.ok
        if i:
            inl.append(info.n_inliers)
        if i % 500 == 0:
            print(f"    frame {i}/{n}  {np.median(times):.0f} ms/frame")
    return vo.trajectory(), dict(ms=float(np.median(times)), fails=fails, inliers=float(np.median(inl)))


def loop_constraints(res, seq, K):
    """The pipeline's ORB loop closures as (i, j, T_i_j), recomputed from the ORB VO cache."""
    pairs = [tuple(map(int, l.split())) for l in open(res / f"{seq}_loops.txt") if l.strip() and l[0] != "#"]
    _, kfs, kf_ids = load_vo_cache(res / f"{seq}_vo_cache.pkl")
    kf = {f: k for k, f in enumerate(kf_ids)}
    feat, out = OrbFeatures(VOConfig().features), []
    for i, j in pairs:
        T_j_i, _, _ = pnp_motion(feat, kfs[kf[i]], kfs[kf[j]], K, VOConfig(min_inliers=12))
        if T_j_i is not None:
            out.append((i, j, invert_T(T_j_i)))
    return out


def part_vo(a, res):
    ds = KittiOdometry(a.data, a.seq)
    n = len(ds) if a.frames <= 0 else min(a.frames, len(ds))
    gt = ds.gt_poses[:n]
    loops = []
    if (res / f"{a.seq}_loops.txt").exists() and (res / f"{a.seq}_vo_cache.pkl").exists():
        loops = [l for l in loop_constraints(res, a.seq, ds.calib.K.astype(np.float64)) if l[1] < n]
    rows, trajs = [], {}
    for name in ("ORB", "SuperPoint+LightGlue"):
        print(f"  [A] {name} VO on KITTI {a.seq}, {n} frames")
        feat = make_features(name, a.keypoints)
        P, st = run_vo(ds, n, feat)
        tag = "orb" if name == "ORB" else "splg"
        save_poses_kitti(res / f"{a.seq}_vo_{tag}.txt", P)
        t, r = kitti_errors(P, gt)
        row = dict(method=name, ate_vo=ate_aligned(P, gt)["rmse"], t_err=t, r_err=r,
                   drift=final_drift_percent(P, gt), **st)
        if loops:
            S = optimize_with_loops(P, loops, verbose=False).trajectory()
            save_poses_kitti(res / f"{a.seq}_slam_{tag}.txt", S)
            row["ate_slam"] = ate_aligned(S, gt)["rmse"]
            trajs[name] = (P, S)
        else:
            trajs[name] = (P, None)
        rows.append(row)
        print(f"      ATE {row['ate_vo']:.2f} m (SLAM {row.get('ate_slam', float('nan')):.2f}), "
              f"t-err {t:.2f}%, {st['fails']} failures, {st['ms']:.0f} ms/frame")

    fig, axs = plt.subplots(1, 2, figsize=(14, 7))
    for ax, k, title in zip(axs, (0, 1), ("Visual odometry only", f"With the same {len(loops)} loop closures")):
        ax.plot(gt[:, 0, 3], gt[:, 2, 3], "k-", lw=2.5, label="ground truth")
        for name, (P, S) in trajs.items():
            Q = P if k == 0 else S
            if Q is not None:
                ax.plot(Q[:, 0, 3], Q[:, 2, 3], "-", color=COL[name], lw=1.5, label=name)
        ax.set_aspect("equal"); ax.set_title(title); ax.legend(fontsize=9); ax.grid(alpha=.3)
    fig.suptitle(f"KITTI {a.seq}: ORB vs SuperPoint + LightGlue front end")
    fig.tight_layout(); fig.savefig(res / "features_vo.png", dpi=130); plt.close(fig)
    return rows, n, len(loops)


# --------------------------------------------------------------------------- #
# Part B: verification with the true place given
# --------------------------------------------------------------------------- #
def revisits(gt, ids, min_gap, dist):
    """{q: (c, heading)} with c the best-aligned true match (an older keyframe within dist)."""
    P = gt[ids, :3, 3]
    out = {}
    for q in range(len(ids)):
        old = np.flatnonzero(ids <= ids[q] - min_gap)
        near = old[np.linalg.norm(P[old] - P[q], axis=1) <= dist] if len(old) else old
        if len(near) == 0:
            continue
        heads = np.array([rotation_angle_deg(gt[ids[q], :3, :3].T @ gt[ids[c], :3, :3]) for c in near])
        out[q] = (int(near[np.argmin(heads)]), float(heads.min()))
    return out


def conditions(a):
    c = [("clean", None)]
    c += [("roll", d) for d in a.roll] + [("shift", s) for s in a.shift] + [("occ", o) for o in a.occ]
    return c


def degrade(img, kind, param, K, rng):
    if kind == "roll":
        return rotate(img, param, K)
    if kind == "shift":
        return shift(img, param / 100)
    if kind == "occ":
        return occlude(img, param / 100, rng)
    return img, None


def part_verify(a, res):
    names = ("ORB", "SuperPoint+LightGlue")
    feats = {n: make_features(n, a.keypoints) for n in names}
    cfg = VOConfig(min_inliers=12)
    rows = []                                     # one per (query, condition, method)
    rng0 = np.random.default_rng(0)
    for seq in a.verify_seqs:
        cache = res / f"{seq}_vo_cache.pkl"
        if not cache.exists():
            print(f"  [B] {seq}: skipped, no {cache}")
            continue
        ds = KittiOdometry(a.data, seq)
        _, _, kf_ids = load_vo_cache(cache)
        ids = np.asarray(kf_ids)
        gt = ds.gt_poses
        K = ds.calib.K.astype(np.float64)
        rev = revisits(gt, ids, a.min_gap, a.dist)
        same = [q for q, (_, h) in rev.items() if h < 15]
        angled = [q for q, (_, h) in rev.items() if h >= 15]
        if a.max_same and len(same) > a.max_same:
            same = sorted(rng0.choice(same, a.max_same, replace=False).tolist())
        print(f"  [B] KITTI {seq}: {len(same)} same-heading and {len(angled)} angled revisits")
        t_seq = time.time()
        for q in sorted(same + angled):
            c, head = rev[q]
            fq, fc = int(ids[q]), int(ids[c])
            T_gt = invert_T(gt[fq]) @ gt[fc]                      # T_q_c
            Lc, Rc = ds[fc]
            Lq = cv2.imread(str(ds.left_paths[fq]), cv2.IMREAD_GRAYSCALE)
            for name in names:
                feat = feats[name]
                vo = StereoVO(ds.calib, VOConfig()); vo.feat = feat
                ref = vo._make_frame(Lc, Rc)                       # the true earlier place
                for kind, param in conditions(a):
                    if kind != "clean" and head >= 15:
                        continue                                   # degradations: same heading only
                    img, valid = degrade(Lq, kind, param, K, np.random.default_rng(q))
                    Kq = K.copy()
                    if kind == "shift":
                        Kq[0, 2] += round(param / 100 * Lq.shape[1])
                    sync(feat); t0 = time.perf_counter()
                    qf, nfeat = query_frame(feat, img, valid, a.margin, K=Kq)
                    T, nm, inl = pnp_motion(feat, ref, qf, Kq, cfg)
                    sync(feat); ms = 1000 * (time.perf_counter() - t0)
                    n_in = len(inl[0]) if T is not None else 0
                    if T is not None and kind == "roll":           # undo the synthetic roll for the pose check
                        Rr = cv2.Rodrigues(np.array([0, 0, -np.radians(param)]))[0]
                        T = T.copy(); T[:3, :3] = Rr @ T[:3, :3]; T[:3, 3] = Rr @ T[:3, 3]
                    pose_ok = T is not None and np.linalg.norm(T[:3, 3] - T_gt[:3, 3]) < 2.0
                    rows.append(dict(seq=seq, q=q, heading=head, cond=kind, param=param, method=name,
                                     inliers=n_in, matches=nm, ok=bool(n_in >= a.min_inliers and pose_ok),
                                     ms=ms, nfeat=nfeat))
        print(f"      done in {time.time() - t_seq:.0f} s")
    return rows


def summarise_verify(rows, a):
    def pick(fn):
        out = {}
        for n in ("ORB", "SuperPoint+LightGlue"):
            r = [x for x in rows if x["method"] == n and fn(x)]
            out[n] = (len(r), np.mean([x["ok"] for x in r]) if r else np.nan,
                      np.median([x["inliers"] for x in r]) if r else np.nan)
        return out
    table = []
    for lo, hi in BINS:
        table.append((f"heading {lo}–{min(hi, 180)}°", pick(lambda x, lo=lo, hi=hi: x["cond"] == "clean" and lo <= x["heading"] < hi)))
    for kind, label, vals in (("roll", "roll {:g}°", a.roll), ("shift", "slid sideways {}%", a.shift), ("occ", "{}% occluded", a.occ)):
        for v in vals:
            table.append((label.format(v), pick(lambda x, kind=kind, v=v: x["cond"] == kind and x["param"] == v)))
    return table


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--part", choices=["vo", "verify", "both"], default="both")
    ap.add_argument("--seq", default="00", help="sequence for the odometry part")
    ap.add_argument("--frames", type=int, default=0, help="0 = the whole sequence")
    ap.add_argument("--verify-seqs", nargs="+", default=["00", "05", "06", "07"])
    ap.add_argument("--max-same", type=int, default=150, help="same-heading revisits sampled per sequence")
    ap.add_argument("--keypoints", type=int, default=2048, help="SuperPoint keypoint budget")
    ap.add_argument("--results", default="results")
    ap.add_argument("--dist", type=float, default=5.0)
    ap.add_argument("--min-gap", type=int, default=300)
    ap.add_argument("--min-inliers", type=int, default=40)
    ap.add_argument("--roll", nargs="+", type=float, default=[10, 20, 30])
    ap.add_argument("--shift", nargs="+", type=int, default=[20, 40])
    ap.add_argument("--occ", nargs="+", type=int, default=[30, 50, 70])
    ap.add_argument("--margin", type=int, default=8)
    a = ap.parse_args()
    res = Path(a.results)
    t_all = time.time()
    md = [f"# ORB vs SuperPoint + LightGlue\n"]

    if a.part in ("vo", "both"):
        rows, n, nloops = part_vo(a, res)
        md.append(f"## Odometry, KITTI {a.seq} ({n} frames)\n\nSame pipeline, only the features change. "
                  f"'With loops' adds the same {nloops} ORB-detected loop closures to each trajectory.\n\n"
                  "| Features | ATE VO (m) | ATE with loops (m) | KITTI t-err (%) | r-err (deg/100m) | "
                  "End drift (%) | Failures | Median PnP inliers | Front end (ms/frame) |\n|---|---|---|---|---|---|---|---|---|\n")
        for r in rows:
            md.append(f"| {r['method']} | {r['ate_vo']:.2f} | {r.get('ate_slam', float('nan')):.2f} | {r['t_err']:.2f} | "
                      f"{r['r_err']:.2f} | {r['drift']:.2f} | {r['fails']} | {r['inliers']:.0f} | {r['ms']:.0f} |\n")
        md.append("\n")

    if a.part in ("verify", "both"):
        vrows = part_verify(a, res)
        if vrows:
            with open(res / "features.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(vrows[0].keys())); w.writeheader(); w.writerows(vrows)
            table = summarise_verify(vrows, a)
            md.append(f"## Verification with the true place given (KITTI {', '.join(a.verify_seqs)})\n\n"
                      f"Pass = >= {a.min_inliers} PnP inliers and pose within 2 m of ground truth. "
                      "Degradations applied to same-heading revisits only.\n\n"
                      "| Condition | n | ORB pass | SP+LG pass | ORB median inliers | SP+LG median inliers |\n"
                      "|---|---|---|---|---|---|\n")
            for label, d in table:
                o, s = d["ORB"], d["SuperPoint+LightGlue"]
                f = lambda v: "-" if np.isnan(v) else f"{100 * v:.0f}%"
                g = lambda v: "-" if np.isnan(v) else f"{v:.0f}"
                md.append(f"| {label} | {o[0]} | {f(o[1])} | {f(s[1])} | {g(o[2])} | {g(s[2])} |\n")
            ms = {n: np.median([x["ms"] for x in vrows if x["method"] == n]) for n in ("ORB", "SuperPoint+LightGlue")}
            md.append(f"\nTime per verification (query features + matching + PnP): ORB {ms['ORB']:.0f} ms, "
                      f"SuperPoint+LightGlue {ms['SuperPoint+LightGlue']:.0f} ms.\n")
            fig, ax = plt.subplots(figsize=(13, 5))
            x = np.arange(len(table)); w = 0.4
            for k, n in enumerate(("ORB", "SuperPoint+LightGlue")):
                ax.bar(x + (k - 0.5) * w, [100 * d[n][1] for _, d in table], w, color=COL[n], label=n)
            ax.set_xticks(x); ax.set_xticklabels([l for l, _ in table], rotation=30, ha="right")
            ax.set_ylabel("passes the geometric check (%)"); ax.set_ylim(0, 105); ax.grid(axis="y", alpha=.3)
            ax.legend(); ax.set_title("True place given: does each feature type still verify the loop?")
            fig.tight_layout(); fig.savefig(res / "features_verify.png", dpi=130); plt.close(fig)

    md.append(f"\nTotal runtime {time.time() - t_all:.0f} s.\n")
    (res / "features.md").write_text("".join(md), encoding="utf-8")
    print("\n" + "".join(md))


if __name__ == "__main__":
    main()
