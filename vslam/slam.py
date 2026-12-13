"""Full pipeline: visual odometry -> loop closure -> pose-graph optimisation."""
import pickle
import time
from pathlib import Path

import numpy as np

from .backend import build_pose_graph
from .frontend import StereoVO, VOConfig
from .loop_closure import LoopConfig, detect_loops


def run_vo(dataset, n_frames: int, kf_every: int = 2, cfg: VOConfig = VOConfig(),
           verbose: bool = True, vo=None):
    """Run VO; keep every kf_every-th frame as a keyframe for loop closure.

    `vo` defaults to StereoVO (KITTI); pass an RGBDVO for iPhone data.
    """
    vo = vo or StereoVO(dataset.calib, cfg)
    keyframes, kf_ids, failures = [], [], 0
    vo.step_ms = []                            # front-end time per frame, image loading excluded
    t0 = time.time()
    for i in range(n_frames):
        data = dataset[i]
        t1 = time.perf_counter()
        info = vo.process(*data)
        vo.step_ms.append(1000 * (time.perf_counter() - t1))
        failures += not info.ok
        if i % kf_every == 0:
            keyframes.append(vo.last_frame)
            kf_ids.append(i)
        if verbose and i % 250 == 0:
            p = vo.T_w_c[:3, 3]
            print(f"  [VO {i:5d}/{n_frames}] inliers {info.n_inliers:4d}  "
                  f"pos ({p[0]:7.1f},{p[1]:6.1f},{p[2]:7.1f})")
    if verbose:
        print(f"  VO done: {n_frames} frames in {time.time() - t0:.0f} s, {failures} tracking failures, "
              f"median {np.median(vo.step_ms):.0f} ms/frame")
    return vo, vo.trajectory(), keyframes, kf_ids


def save_vo_cache(path: Path, poses, keyframes, kf_ids, step_ms=None):
    with open(path, "wb") as f:
        pickle.dump(dict(poses=poses, keyframes=keyframes, kf_ids=kf_ids, step_ms=step_ms), f)


def cached_step_ms(path: Path):
    """Per-frame VO times stored in a cache (None for caches made before timing was added)."""
    with open(path, "rb") as f:
        return pickle.load(f).get("step_ms")


def load_vo_cache(path: Path):
    with open(path, "rb") as f:
        d = pickle.load(f)
    return d["poses"], d["keyframes"], d["kf_ids"]


def optimize_with_loops(vo_poses, loops, verbose=True, **graph_kwargs):
    graph = build_pose_graph(vo_poses, loops, **graph_kwargs)
    t0 = time.time()
    graph.optimize(verbose=verbose)
    if verbose:
        print(f"  optimised {len(vo_poses)} poses, {len(loops)} loop edges "
              f"in {time.time() - t0:.1f} s")
    return graph


def run_pipeline(data: str, seq: str, out: Path, max_frames: int = 0, kf_every: int = 2,
                 min_gap: int = 300, min_inliers: int = 40, words: int = 1000,
                 reuse_vo: bool = False, verbose: bool = True) -> dict:
    """VO -> loop closure -> optimisation on one KITTI-format sequence.

    Saves trajectories, loops and a plot to `out`; returns a dict of metrics.
    """
    from .datasets import KittiOdometry, save_poses_kitti
    from .evaluation import ate_aligned, ate_rmse, final_drift_percent, kitti_errors, plot_slam
    from .features import OrbFeatures
    from .loop_closure import Vocabulary

    ds = KittiOdometry(data, seq)
    n = len(ds) if max_frames <= 0 else min(max_frames, len(ds))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    s = ds.sequence
    cache = out / f"{s}_vo_cache.pkl"
    vo_cfg = VOConfig()
    t_start = time.time()

    # 1. front end
    if reuse_vo and cache.exists():
        print(f"[1/3] Loading cached VO from {cache}")
        vo_poses, keyframes, kf_ids = load_vo_cache(cache)
    else:
        print(f"[1/3] Visual odometry on sequence {s} ({n} frames)")
        vo, vo_poses, keyframes, kf_ids = run_vo(ds, n, kf_every, vo_cfg, verbose)
        save_vo_cache(cache, vo_poses, keyframes, kf_ids, vo.step_ms)
    save_poses_kitti(out / f"{s}_vo.txt", vo_poses)
    step_ms = cached_step_ms(cache)

    # 2. loop closure
    print(f"[2/3] Loop closure detection over {len(keyframes)} keyframes")
    t_loop = time.time()
    vocab = Vocabulary(words).fit([kf.desc_all for kf in keyframes])
    loops, stats = detect_loops(keyframes, kf_ids, OrbFeatures(vo_cfg.features),
                                ds.calib.K.astype(np.float64), vo_cfg,
                                LoopConfig(min_gap=min_gap, min_inliers=min_inliers), vocab,
                                verbose=verbose)
    t_loop = time.time() - t_loop
    print(f"  {stats}")
    with open(out / f"{s}_loops.txt", "w") as f:
        f.write("# older_frame newer_frame\n")
        for i, j, _ in loops:
            f.write(f"{i} {j}\n")

    # 3. back end
    print("[3/3] Pose-graph optimisation")
    t_opt = time.time()
    graph = optimize_with_loops(vo_poses, loops, verbose=verbose)
    t_opt = time.time() - t_opt
    slam_poses = graph.trajectory()
    save_poses_kitti(out / f"{s}_slam.txt", slam_poses)
    downweighted = [r for r in graph.loop_report() if not r[3]]

    # metrics + plot
    gt = ds.gt_poses
    m = dict(sequence=s, frames=len(vo_poses), loops=len(loops),
             loops_downweighted=len(downweighted), runtime_s=round(time.time() - t_start, 1),
             vo_ms_per_frame=round(float(np.median(step_ms)), 1) if step_ms else float("nan"),
             loop_detection_s=round(t_loop, 1), optimisation_s=round(t_opt, 1))
    if gt is not None:
        m["length_m"] = round(float(np.sum(np.linalg.norm(
            np.diff(gt[:len(vo_poses), :3, 3], axis=0), axis=1))), 1)
        for tag, P in (("vo", vo_poses), ("slam", slam_poses)):
            a = ate_aligned(P, gt)
            t_err, r_err = kitti_errors(P, gt)
            m.update({f"{tag}_ate_rmse": a["rmse"], f"{tag}_ate_max": a["max"],
                      f"{tag}_ate_noalign": ate_rmse(P, gt),
                      f"{tag}_end_drift_pct": final_drift_percent(P, gt),
                      f"{tag}_kitti_t_pct": t_err, f"{tag}_kitti_r_deg100m": r_err})
    plot_slam(gt, vo_poses, slam_poses, loops, out / f"{s}_slam.png",
              title=f"KITTI {s}: {len(loops)} loop closures")
    return m


def print_metrics(m: dict) -> None:
    print("\n================ RESULTS ================")
    print(f"Sequence {m['sequence']}: {m['frames']} frames, {m.get('length_m', '?')} m, "
          f"{m['loops']} loop closures ({m['loops_downweighted']} down-weighted)")
    print(f"Runtime: VO {m['vo_ms_per_frame']} ms/frame (median), loop detection "
          f"{m['loop_detection_s']} s, optimisation {m['optimisation_s']} s")
    if "vo_ate_rmse" not in m:
        return
    rows = [("ATE RMSE, aligned (m)", "ate_rmse"), ("ATE max, aligned (m)", "ate_max"),
            ("End-point drift (%)", "end_drift_pct"),
            ("KITTI transl. error (%)", "kitti_t_pct"), ("KITTI rot. error (deg/100m)", "kitti_r_deg100m")]
    print(f"{'':30s}{'VO':>10s}{'SLAM':>10s}")
    for name, k in rows:
        print(f"{name:30s}{m['vo_' + k]:10.2f}{m['slam_' + k]:10.2f}")


# --------------------------------------------------------------------------- #
# iPhone (Record3D) campus recordings
# --------------------------------------------------------------------------- #
def run_rgbd_pipeline(data: str, out: Path, name: str = "campus", max_frames: int = 0,
                      kf_every: int = 2, min_gap: int = 300, min_inliers: int = 25,
                      words: int = 1000, reuse_vo: bool = False, verbose: bool = True) -> dict:
    """RGB-D VO -> loop closure -> pose-graph optimisation on a Record3D recording.

    There is no ground truth, so results are compared with ARKit's own visual-inertial
    trajectory (a reference, not the truth). Returns a dict of metrics.
    """
    from .datasets import Record3D, save_poses_kitti
    from .evaluation import ate_aligned, plot_slam
    from .features import OrbFeatures
    from .frontend import RGBDVO
    from .loop_closure import Vocabulary

    ds = Record3D(data)
    n = len(ds) if max_frames <= 0 else min(max_frames, len(ds))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cache = out / f"{name}_vo_cache.pkl"
    t_start = time.time()
    vo = RGBDVO(ds.calib)

    if reuse_vo and cache.exists():
        print(f"[1/3] Loading cached VO from {cache}")
        vo_poses, keyframes, kf_ids = load_vo_cache(cache)
    else:
        print(f"[1/3] RGB-D visual odometry ({n} frames)")
        _, vo_poses, keyframes, kf_ids = run_vo(ds, n, kf_every, vo.cfg, verbose, vo=vo)
        save_vo_cache(cache, vo_poses, keyframes, kf_ids, vo.step_ms)
    save_poses_kitti(out / f"{name}_vo.txt", vo_poses)

    print(f"[2/3] Loop closure detection over {len(keyframes)} keyframes")
    vocab = Vocabulary(words).fit([kf.desc_all for kf in keyframes])
    loops, stats = detect_loops(keyframes, kf_ids, OrbFeatures(vo.cfg.features),
                                ds.calib.K.astype(np.float64), vo.cfg,
                                LoopConfig(min_gap=min_gap, min_inliers=min_inliers), vocab,
                                verbose=verbose)
    print(f"  {stats}")
    with open(out / f"{name}_loops.txt", "w") as f:
        f.write("# older_frame newer_frame\n")
        for i, j, _ in loops:
            f.write(f"{i} {j}\n")

    print("[3/3] Pose-graph optimisation")
    graph = optimize_with_loops(vo_poses, loops, verbose=verbose)
    slam_poses = graph.trajectory()
    save_poses_kitti(out / f"{name}_slam.txt", slam_poses)
    downweighted = [r for r in graph.loop_report() if not r[3]]

    ref = ds.gt_poses[:len(vo_poses)] if ds.gt_poses is not None else None
    m = dict(sequence=name, frames=len(vo_poses), loops=len(loops),
             loops_downweighted=len(downweighted), runtime_s=round(time.time() - t_start, 1))
    if ref is not None:
        save_poses_kitti(out / f"{name}_arkit.txt", ref)
        m["length_m"] = round(float(np.sum(np.linalg.norm(np.diff(ref[:, :3, 3], axis=0), axis=1))), 1)
        for tag, P in (("vo", vo_poses), ("slam", slam_poses)):
            a = ate_aligned(P, ref)
            m[f"{tag}_ate_rmse"], m[f"{tag}_ate_max"] = a["rmse"], a["max"]
            m[f"{tag}_end_err"] = float(np.linalg.norm(P[-1, :3, 3] - ref[-1, :3, 3]))
            m[f"{tag}_length_m"] = float(np.sum(np.linalg.norm(np.diff(P[:, :3, 3], axis=0), axis=1)))
    ref_plot = None
    if ref is not None:                    # draw ARKit in our frame (best rigid fit) for comparison
        from .evaluation import umeyama_align
        R, t = umeyama_align(ref, slam_poses)
        ref_plot = ref.copy()
        ref_plot[:, :3, 3] = ref[:, :3, 3] @ R.T + t
    plot_slam(ref_plot, vo_poses, slam_poses, loops, out / f"{name}_slam.png",
              title=f"Campus walk (iPhone): {len(loops)} loop closures", gt_label="ARKit (reference)")
    return m


def print_rgbd_metrics(m: dict) -> None:
    print("\n================ RESULTS (vs ARKit reference) ================")
    print(f"{m['frames']} frames, {m.get('length_m', '?')} m walked, "
          f"{m['loops']} loop closures ({m['loops_downweighted']} down-weighted)")
    if "vo_ate_rmse" not in m:
        return
    rows = [("ATE RMSE, aligned (m)", "ate_rmse"), ("ATE max, aligned (m)", "ate_max"),
            ("End-point error (m)", "end_err"), ("Path length (m)", "length_m")]
    print(f"{'':30s}{'VO':>10s}{'SLAM':>10s}")
    for label, k in rows:
        print(f"{label:30s}{m['vo_' + k]:10.2f}{m['slam_' + k]:10.2f}")
