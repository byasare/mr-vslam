"""Demo video: the whole pipeline in about a minute (1920x1080, 30 fps).

    pip install imageio-ffmpeg        # once: H.264 output that LinkedIn and PowerPoint play
    python scripts/make_demo_video.py --data C:/kitti/dataset --seq 00 --campus ..\\campus_parts

Uses results already on disk (run run_slam.py / run_campus.py and make_kitti_map.py first):
  results/<seq>_vo.txt, <seq>_slam.txt, <seq>_loops.txt, <seq>_vo_cache.pkl, <seq>_map.png
  results/campus_vo.txt, campus_slam.txt, campus_arkit.txt (with --campus)

Scenes: title -> drive with live feature tracks and the drifting VO path -> detected loop
closures (with an example match) -> optimisation pulling the path onto ground truth -> the
3D map -> the campus walk corrected -> a flythrough of the campus point cloud -> numbers.
Output: results/demo_<seq>.mp4 (H.264 with imageio-ffmpeg; otherwise OpenCV's mp4v).
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vslam.datasets import KittiOdometry, load_poses_kitti
from vslam.evaluation import ate_aligned, umeyama_align
from vslam.features import OrbFeatures
from vslam.frontend import VOConfig, pnp_motion
from vslam.slam import load_vo_cache

W, H, FPS = 1920, 1080, 30
BG = (20, 33, 61)            # RGB, deck navy
TXT = (247, 246, 242)
MUTED = (169, 183, 204)
GT_C = (150, 160, 178)
VO_C = (228, 87, 46)
SLAM_C = (27, 190, 168)
LOOP_C = (242, 193, 78)
TRACK_C = (120, 230, 140)


# --------------------------------------------------------------------------- #
def font(size, bold=False):
    names = (["Inter-SemiBold.otf", "Inter-Bold.otf", "arialbd.ttf", "DejaVuSans-Bold.ttf"] if bold else
             ["Inter-Regular.otf", "arial.ttf", "DejaVuSans.ttf"])
    dirs = ["", "/usr/share/fonts/opentype/inter/", "C:/Windows/Fonts/", "/usr/share/fonts/truetype/dejavu/"]
    for n in names:
        for d in dirs:
            try:
                return ImageFont.truetype(d + n, size)
            except OSError:
                pass
    return ImageFont.load_default()


F_BIG, F_H, F_B, F_S = font(84, True), font(52, True), font(34), font(28)


class Writer:
    def __init__(self, path):
        self.path = str(path)
        try:
            import imageio_ffmpeg
            self.w = imageio_ffmpeg.write_frames(self.path, (W, H), fps=FPS, codec="libx264",
                                                 quality=8, pix_fmt_out="yuv420p", macro_block_size=8)
            self.w.send(None)
            self.kind = "h264"
        except ImportError:
            self.w = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
            self.kind = "mp4v"
        self.n = 0

    def add(self, rgb):
        if self.kind == "h264":
            self.w.send(np.ascontiguousarray(rgb))
        else:
            self.w.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        self.n += 1

    def close(self):
        self.w.close() if self.kind == "h264" else self.w.release()


def canvas():
    return np.full((H, W, 3), BG, np.uint8)


def write_text(img, items):
    """items: [(text, (x, y), font, colour)]; returns the image with the text drawn."""
    pil = Image.fromarray(img)
    d = ImageDraw.Draw(pil)
    for t, xy, f, c in items:
        d.text(xy, t, font=f, fill=c)
    return np.asarray(pil).copy()


def caption(img, title, sub=""):
    items = [(title, (80, 50), F_H, TXT)]
    if sub:
        items.append((sub, (80, 118), F_B, MUTED))
    return write_text(img, items)


def ease(t):
    return 0.5 - 0.5 * np.cos(np.pi * np.clip(t, 0, 1))


class Plot:
    """Maps top-down (x, z) metres into a pixel box, keeping the aspect ratio."""

    def __init__(self, xz_sets, box, margin=0.06):
        allp = np.concatenate(xz_sets)
        lo, hi = allp.min(0), allp.max(0)
        span = (hi - lo) * (1 + 2 * margin)
        x0, y0, bw, bh = box
        self.s = min(bw / span[0], bh / span[1])
        c = (lo + hi) / 2
        self.cx, self.cy = x0 + bw / 2, y0 + bh / 2
        self.c = c

    def px(self, xz):
        p = (xz - self.c) * self.s
        return np.stack([self.cx + p[:, 0], self.cy - p[:, 1]], 1).astype(np.int32)

    def line(self, img, xz, colour, w=3):
        if len(xz) > 1:
            cv2.polylines(img, [self.px(xz)], False, colour, w, cv2.LINE_AA)


def xz(P):
    return P[:, [0, 2], 3] if P.ndim == 3 else P[:, [0, 2]]


def fit(img, w, h):
    s = min(w / img.shape[1], h / img.shape[0])
    return cv2.resize(img, (int(img.shape[1] * s), int(img.shape[0] * s)), interpolation=cv2.INTER_AREA)


def paste(dst, src, x, y):
    dst[y:y + src.shape[0], x:x + src.shape[1]] = src


# --------------------------------------------------------------------------- #
def scene_title(wr, title, sub, secs=3.0):
    base = write_text(canvas(), [(title, (120, 420), F_BIG, TXT), (sub, (124, 540), F_B, MUTED)])
    n = int(secs * FPS)
    for k in range(n):
        a = min(1, k / 12, (n - k) / 12)
        wr.add((base * a + np.array(BG) * (1 - a)).astype(np.uint8))


def scene_drive(wr, ds, gt, vo, step, seq):
    feat = OrbFeatures(VOConfig().features)
    plot = Plot([xz(gt), xz(vo)], (1180, 180, 680, 840))
    prev = None
    n = len(vo)
    for i in range(step, n, step):
        img = cv2.cvtColor(cv2.imread(str(ds.left_paths[i]), cv2.IMREAD_GRAYSCALE), cv2.COLOR_GRAY2RGB)
        a = cv2.imread(str(ds.left_paths[i - 1]), cv2.IMREAD_GRAYSCALE)
        kb, db = feat.detect(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY))
        ka, da = feat.detect(a)
        ia, ib = feat.match(da, db)
        for p, q in zip(ia[::2], ib[::2]):
            pa, pb = ka[p].pt, kb[q].pt
            if np.hypot(pa[0] - pb[0], pa[1] - pb[1]) < 60:
                cv2.line(img, tuple(map(int, pa)), tuple(map(int, pb)), TRACK_C, 2, cv2.LINE_AA)
                cv2.circle(img, tuple(map(int, pb)), 3, TRACK_C, -1, cv2.LINE_AA)
        f = canvas()
        paste(f, fit(img, 1080, 400), 80, 300)
        plot.line(f, xz(gt), GT_C, 2)
        plot.line(f, xz(vo[:i + 1]), VO_C, 3)
        cv2.circle(f, tuple(plot.px(xz(vo[i:i + 1]))[0]), 9, VO_C, -1, cv2.LINE_AA)
        f = caption(f, "1 · Visual odometry", f"KITTI {seq}: ORB features tracked frame to frame (green); "
                                                 "the path drifts away from ground truth (grey)")
        f = write_text(f, [(f"frame {i:4d}/{n}", (80, 730), F_S, MUTED),
                           ("ground truth", (1180, 1020), F_S, GT_C), ("visual odometry", (1420, 1020), F_S, VO_C)])
        wr.add(f)


def scene_loops(wr, ds, gt, vo, loops, kfs, kf_ids, K, secs=7.0):
    plot = Plot([xz(gt), xz(vo)], (1180, 180, 680, 840))
    feat = OrbFeatures(VOConfig().features)
    kf_of = {f: k for k, f in enumerate(kf_ids)}
    # an example loop: the middle one, with its PnP inlier matches
    ex_img = None
    for i, j in [loops[len(loops) // 2]] + loops:
        if i in kf_of and j in kf_of:
            T, _, inl = pnp_motion(feat, kfs[kf_of[i]], kfs[kf_of[j]], K, VOConfig())
            if T is None:
                continue
            ip, ic = inl
            a = cv2.cvtColor(cv2.imread(str(ds.left_paths[j]), cv2.IMREAD_GRAYSCALE), cv2.COLOR_GRAY2RGB)
            b = cv2.cvtColor(cv2.imread(str(ds.left_paths[i]), cv2.IMREAD_GRAYSCALE), cv2.COLOR_GRAY2RGB)
            pair = np.vstack([a, np.full((24, a.shape[1], 3), BG, np.uint8), b])
            off = a.shape[0] + 24
            for p, q in list(zip(ip, ic))[::max(1, len(ip) // 60)]:
                u = kfs[kf_of[j]].uv_all[q]; v = kfs[kf_of[i]].uv[p]
                cv2.line(pair, (int(u[0]), int(u[1])), (int(v[0]), int(v[1]) + off), LOOP_C, 2, cv2.LINE_AA)
            ex_img = fit(pair, 1060, 600)
            ex_txt = f"frame {j} matched to frame {i}: {len(ip)} PnP inliers"
            break
    n = int(secs * FPS)
    for k in range(n):
        f = canvas()
        plot.line(f, xz(gt), GT_C, 2)
        plot.line(f, xz(vo), VO_C, 3)
        shown = loops[: int(len(loops) * min(1, k / (0.6 * n)))]
        for i, j in shown:
            p = plot.px(xz(vo[[i, j]]))
            cv2.line(f, tuple(p[0]), tuple(p[1]), LOOP_C, 2, cv2.LINE_AA)
        if ex_img is not None:
            paste(f, ex_img, 80, 260)
            f = write_text(f, [(ex_txt, (80, 270 + ex_img.shape[0]), F_S, MUTED)])
        f = caption(f, "2 · Loop closure", f"{len(shown)} of {len(loops)} revisits recognised "
                                               "(bag of words + geometric check): yellow links")
        wr.add(f)


def scene_optimise(wr, gt, vo, slam, loops, secs=5.0, hold=2.0):
    plot = Plot([xz(gt), xz(vo), xz(slam)], (560, 170, 800, 850))
    a_vo = ate_aligned(vo, gt)["rmse"]; a_s = ate_aligned(slam, gt)["rmse"]
    n, nh = int(secs * FPS), int(hold * FPS)
    for k in range(n + nh):
        t = ease(k / n)
        P = (1 - t) * vo[:, :3, 3] + t * slam[:, :3, 3]
        f = canvas()
        plot.line(f, xz(gt), GT_C, 4)
        plot.line(f, P[:, [0, 2]], tuple(int((1 - t) * a + t * b) for a, b in zip(VO_C, SLAM_C)), 3)
        if t < 0.98:
            for i, j in loops[::3]:
                p = plot.px(P[[i, j]][:, [0, 2]])
                cv2.line(f, tuple(p[0]), tuple(p[1]), LOOP_C, 1, cv2.LINE_AA)
        err = (1 - t) * a_vo + t * a_s
        f = caption(f, "3 · Pose-graph optimisation", "loop constraints pull the whole trajectory back into shape")
        f = write_text(f, [(f"error {err:5.1f} m", (1440, 500), F_H, TXT),
                           (f"{a_vo:.1f} m  →  {a_s:.1f} m", (1440, 580), F_B, MUTED)])
        wr.add(f)


def scene_image(wr, path, title, sub, secs=4.0):
    img = cv2.imread(str(path))
    if img is None:
        return
    img = fit(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), 1760, 860)
    base = canvas(); paste(base, img, (W - img.shape[1]) // 2, 190)
    base = caption(base, title, sub)
    n = int(secs * FPS)
    for k in range(n):
        a = min(1, k / 15)
        wr.add((base * a + np.array(BG) * (1 - a)).astype(np.uint8))


def scene_campus(wr, res, campus_data, every=8, secs_morph=4.0):
    A = load_poses_kitti(res / "campus_arkit.txt"); V = load_poses_kitti(res / "campus_vo.txt")
    S = load_poses_kitti(res / "campus_slam.txt")
    R, t = umeyama_align(A, S); Ap = A[:, :3, 3] @ R.T + t
    rot = lambda P: np.stack([-P[:, 2], P[:, 0]], 1)          # long axis horizontal
    plot = Plot([rot(Ap), rot(V[:, :3, 3]), rot(S[:, :3, 3])], (80, 250, 1760, 600))
    e_vo = np.linalg.norm(V[-1, :3, 3] - A[-1, :3, 3]); e_s = np.linalg.norm(S[-1, :3, 3] - A[-1, :3, 3])
    n = int(secs_morph * FPS)
    for k in range(n + 45):
        tt = ease(k / n)
        P = (1 - tt) * V[:, :3, 3] + tt * S[:, :3, 3]
        f = canvas()
        plot.line(f, rot(Ap), GT_C, 4)
        plot.line(f, rot(P), tuple(int((1 - tt) * a + tt * b) for a, b in zip(VO_C, SLAM_C)), 3)
        f = caption(f, "4 · My own data: a 274 m walk with an iPhone",
                    "colour + LiDAR depth; ARKit's own tracking (grey) as the reference")
        f = write_text(f, [(f"end-point error {(1 - tt) * e_vo + tt * e_s:4.1f} m", (80, 900), F_H, TXT)])
        wr.add(f)
    if campus_data is None:
        return
    from vslam.datasets import Record3D
    from vslam.mapping import build_map, chase_camera, render_view
    ds = Record3D(campus_data)
    print("  building the campus map for the flythrough...")
    pts, rgb = build_map(ds, S, every=3, verbose=False)
    Kv = np.array([[560.0, 0, 640], [0, 560.0, 300], [0, 0, 1]])
    idx = list(range(0, len(S), every))
    for k, i in enumerate(idx):
        T = S[i].copy()
        view = render_view(pts, rgb, chase_camera(T, back=3.0, up=1.4, pitch_deg=20), Kv, (1280, 720),
                           bg=BG)
        f = canvas()
        view = cv2.resize(view, (1600, 900), interpolation=cv2.INTER_LINEAR)
        paste(f, view, 160, 160)
        f = caption(f, "5 · The map", f"LiDAR points placed with the corrected poses ({len(pts):,} points)")
        wr.add(f)
        if k % 50 == 0:
            print(f"  flythrough {k}/{len(idx)}")


def scene_end(wr, lines, secs=4.5):
    items = [("Stereo visual SLAM with loop closure", (120, 300), F_H, TXT)]
    for k, (a, b) in enumerate(lines):
        items += [(a, (120, 430 + 90 * k), F_H, (127, 209, 196)), (b, (620, 440 + 90 * k), F_B, TXT)]
    items.append(("Baffour Yeboah-Asare · EECE 5550, Northeastern University", (120, 900), F_S, MUTED))
    base = write_text(canvas(), items)
    for k in range(int(secs * FPS)):
        a = min(1, k / 12)
        wr.add((base * a + np.array(BG) * (1 - a)).astype(np.uint8))


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="KITTI dataset folder")
    ap.add_argument("--seq", default="00")
    ap.add_argument("--results", default="results")
    ap.add_argument("--campus", default=None, help="campus_parts folder (adds the flythrough)")
    ap.add_argument("--no-campus", action="store_true", help="skip the campus scenes")
    ap.add_argument("--step", type=int, default=8, help="show every n-th frame while driving")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    res = Path(a.results)
    out = Path(a.out) if a.out else res / f"demo_{a.seq}.mp4"

    ds = KittiOdometry(a.data, a.seq)
    vo = load_poses_kitti(res / f"{a.seq}_vo.txt"); slam = load_poses_kitti(res / f"{a.seq}_slam.txt")
    gt = ds.gt_poses[:len(vo)]
    loops = [tuple(map(int, l.split())) for l in open(res / f"{a.seq}_loops.txt") if l.strip() and l[0] != "#"]
    _, kfs, kf_ids = load_vo_cache(res / f"{a.seq}_vo_cache.pkl")
    K = ds.calib.K.astype(np.float64)

    wr = Writer(out)
    print(f"Writing {out} ({wr.kind})")
    scene_title(wr, "Where am I? With a camera alone.", "Stereo visual SLAM with pose-graph loop closure")
    print("  driving..."); scene_drive(wr, ds, gt, vo, a.step, a.seq)
    print("  loops..."); scene_loops(wr, ds, gt, vo, loops, kfs, kf_ids, K)
    scene_optimise(wr, gt, vo, slam, loops)
    scene_image(wr, res / f"{a.seq}_map.png", "The 3D map", "stereo points placed with the corrected poses")
    a_vo = ate_aligned(vo, gt)["rmse"]; a_s = ate_aligned(slam, gt)["rmse"]
    end = [(f"{a_vo / a_s:.1f}×", f"lower error on KITTI {a.seq} ({a_vo:.1f} m → {a_s:.1f} m)"),
           (f"{len(loops)}", "loop closures, all verified geometrically")]
    if not a.no_campus and (res / "campus_slam.txt").exists():
        print("  campus..."); scene_campus(wr, res, a.campus)
        A = load_poses_kitti(res / "campus_arkit.txt"); S = load_poses_kitti(res / "campus_slam.txt")
        end.append((f"{np.linalg.norm(S[-1, :3, 3] - A[-1, :3, 3]):.1f} m", "end-point error on a 274 m phone walk"))
    scene_end(wr, end)
    wr.close()
    print(f"Done: {wr.n} frames ({wr.n / FPS:.0f} s) -> {out}")


if __name__ == "__main__":
    main()
