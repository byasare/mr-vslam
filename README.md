# mr-vslam — Stereo Visual SLAM (EECE 5550 final project)

Stereo visual SLAM in Python:

1. **Front end** — stereo visual odometry (ORB features, stereo depth, PnP).
2. **Loop closure** — bag-of-words place recognition + PnP geometric verification +
   temporal consistency.
3. **Back end** — pose-graph optimisation on SE(3) (Levenberg–Marquardt with a graduated
   Cauchy robust kernel), written from scratch and checked against GTSAM.

It also runs on an iPhone LiDAR recording (Record3D app), see section 8.

## Project layout

```
mr-vslam/
├── vslam/                       the library
│   ├── datasets.py              KITTI + iPhone/Record3D loaders, KITTI pose-file read/write
│   ├── features.py              ORB detection (spread over a grid) + ratio-test matching
│   ├── stereo.py                left/right matches -> 3D points (depth from disparity)
│   ├── frontend.py              StereoVO (KITTI) and RGBDVO (iPhone): frame-to-frame motion
│   ├── loop_closure.py          visual vocabulary, BoW place recognition, loop verification
│   ├── backend.py               pose graph + Levenberg-Marquardt on SE(3)
│   ├── slam.py                  glue: VO -> loops -> optimisation
│   ├── geometry.py              SE(3) helpers (exp/log maps, adjoints)
│   └── evaluation.py            ATE, drift %, trajectory plots
├── scripts/
│   ├── run_vo.py                run VO only
│   ├── run_slam.py              run the full pipeline (VO + loop closure + optimisation)
│   ├── run_benchmark.py         run several sequences, write a results table
│   ├── prep_r3d.py              shrink a Record3D .r3d to ~10 Hz, split into ≤350 MB zips
│   ├── run_campus.py            full SLAM on an iPhone recording
│   ├── make_map.py              3D map (.ply) + preview images from a trajectory
│   ├── eval_loops.py            loop-closure precision/recall vs ground truth
│   ├── ablate_kernels.py        back end: VO vs Gaussian vs Huber vs Cauchy, with false loops
│   ├── sweep_vo.py              front end: accuracy vs runtime for features/bucketing/RANSAC
│   ├── stress_test.py           place recognition: BoW vs PCA under viewpoint change + occlusion
│   ├── make_kitti_map.py        sparse 3D map of a KITTI sequence from the optimised poses
│   ├── make_demo_video.py       ~1 min demo video of the whole pipeline (KITTI + campus)
│   ├── compare_features.py      Level 3: ORB vs SuperPoint + LightGlue (odometry + verification)
│   └── make_synthetic_sequence.py   fake KITTI-format sequences (corridor or loop)
├── tests/                       VO, back end (incl. GTSAM comparison), full SLAM
└── requirements.txt
```

## 1. Install (Windows, PowerShell)

Use Python 3.10–3.12.

```powershell
cd path\to\mr-vslam
python -m venv .venv
.venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
pip install -r requirements.txt
```

## 2. Sanity check (no download needed, ~1 minute)

```powershell
python -m pytest tests -q
python scripts/make_synthetic_sequence.py --out synthetic
python scripts/run_vo.py --data synthetic --seq 00 --show
```

Expected: `0 tracking failures` and end-point drift well under 1%.

## 3. Get KITTI Odometry

From the KITTI Odometry benchmark page (free account required) download:

- **odometry data set (grayscale)** — ~22 GB, contains all sequences
- **odometry data set (calibration files)**
- **odometry ground truth poses**

Unzip them into one folder so it looks like this (with 7-Zip you can extract only
`sequences/00` from the big zip to save space):

```
D:\kitti\dataset\
├── sequences\00\image_0\000000.png ...
├── sequences\00\image_1\000000.png ...
├── sequences\00\calib.txt
└── poses\00.txt
```

## 4. Run

```powershell
# quick test on the first 500 frames with a live view of the feature tracks (press q to quit)
python scripts/run_vo.py --data D:\kitti\dataset --seq 00 --max-frames 500 --show

# full sequence (4541 frames), save a feature-track image of frame 100 for your report
python scripts/run_vo.py --data D:\kitti\dataset --seq 00 --save-tracks 100
```

Outputs in `results/`:

| File | What it is |
|---|---|
| `00_vo.txt` | estimated trajectory, KITTI format (one 3x4 pose per line) |
| `00_topdown.png` | bird's-eye plot, VO vs ground truth |
| `tracks_00_000100.png` | feature tracks for one frame |

The console prints ATE RMSE and end-point drift. Expect a few percent drift on
sequence 00 — that drift is exactly what loop closure fixes in Week 3.

## 5. Report-quality evaluation with evo

```powershell
evo_traj kitti results\00_vo.txt --ref D:\kitti\dataset\poses\00.txt -p --plot_mode xz
evo_ape  kitti D:\kitti\dataset\poses\00.txt results\00_vo.txt -va --plot --plot_mode xz
evo_rpe  kitti D:\kitti\dataset\poses\00.txt results\00_vo.txt -va --delta 100 --delta_unit m
```

## 6. Full SLAM (loop closure + pose-graph optimisation)

```powershell
pip install -r requirements.txt        # adds scipy + scikit-learn
python scripts/run_slam.py --data C:\kitti\dataset --seq 00
```

Takes ~5 min for VO plus a few minutes for loop detection and optimisation. VO results are
cached, so to re-try loop-closure settings without re-running VO:

```powershell
python scripts/run_slam.py --data C:\kitti\dataset --seq 00 --reuse-vo --min-inliers 60
```

Outputs in `results/`: `00_slam.png` (before/after plot with loop closures),
`00_slam.txt` (optimised trajectory), `00_loops.txt` (detected loops). Compare with evo:

```powershell
evo_ape kitti C:\kitti\dataset\poses\00.txt results\00_vo.txt   -va
evo_ape kitti C:\kitti\dataset\poses\00.txt results\00_slam.txt -va --plot --plot_mode xz
```

Useful knobs: `--min-inliers` (higher = stricter loops), `--min-gap` (frames before a place
can count as revisited), `--kf-every` (keyframe spacing), `--words` (vocabulary size).

Why not GTSAM? It has no Windows wheels on PyPI. `vslam/backend.py` implements the same
model as GTSAM's `BetweenFactor<Pose3>` and `tests/test_backend.py` checks the two agree
(the test is skipped automatically where GTSAM isn't installed).

## 7. Benchmark several sequences (for the report)

Sequences 00, 05, 06 and 07 have both ground truth and loops. Make sure their image folders
are in `C:\kitti\dataset\sequences\`, then:

```powershell
python scripts/run_benchmark.py --data C:\kitti\dataset --seqs 00 05 06 07 --reuse-vo
```

(`--reuse-vo` reuses the cached VO for sequences already run; new ones run VO normally.)

Outputs: `results/summary.md` (Markdown table to paste into the report), `results/summary.csv`,
and a `<seq>_slam.png` plot per sequence. Metrics:

- **ATE RMSE (aligned)** — identical to `evo_ape -a` (checked to 6 decimals).
- **KITTI translational / rotational error** — the official KITTI benchmark metric: average
  relative error over 100–800 m segments, in % and deg/100 m. This is what papers and the
  KITTI leaderboard report, so you can compare against e.g. ORB-SLAM2.

## 8. iPhone campus walk (Record3D, RGB-D)

```powershell
pip install pyliblzfse                 # decodes the LiDAR depth files
# 1. shrink the 3.4 GB export to ~10 Hz and split it (only needed once)
python scripts/prep_r3d.py "..\2026-12-01--14-13-29\Shareable\2026-12-01--14-13-29.r3d" --out ..\campus_parts
# 2. VO + loop closure + optimisation (~8 min VO, ~1 min the rest)
python scripts/run_campus.py --data ..\campus_parts
# 3. coloured 3D map from the optimised trajectory
python scripts/make_map.py --data ..\campus_parts --poses results\campus_slam.txt
```

Outputs in `results/`: `campus_slam.png` (VO vs SLAM vs ARKit), `campus_vo.txt`,
`campus_slam.txt`, `campus_arkit.txt` (KITTI format, so `evo` works on them),
`campus_slam_map.ply` (open in CloudCompare or MeshLab), `campus_slam_map_topdown.png`
and `campus_slam_map_views.jpg`.

**There is no ground truth.** The phone's own ARKit tracking (camera + IMU) is saved with the
recording and used as an independent *reference*, not as the truth. It is never used by the
pipeline itself.

Results on the 274 m, 5.3 min walk (3209 frames at 10 Hz):

| vs ARKit | VO only | + loop closure |
|---|---|---|
| ATE RMSE, aligned (m) | 3.89 | 1.96 |
| ATE max (m) | 10.57 | 3.40 |
| End-point error (m) | 12.22 | 1.61 |
| Path length (ARKit: 273.5 m) | 270.4 | 270.1 |

34 loop closures, all where the walk passes the start again.

### Why the iPhone front end is different from the KITTI one

The phone has one camera plus LiDAR instead of a stereo pair, and the LiDAR depth stops at
~3.6 m. Walking down a street, that range often contains only smooth pavement, so "LiDAR
depth + PnP" alone lost track on 40–60% of frames. `RGBDVO` therefore:

1. **Rotation from the essential matrix** on *all* matched features (no depth needed), which
   uses distant buildings and is far more accurate than PnP on nearby points (total rotation
   error over the first 400 frames: 6.9° vs 26.8°).
2. **Metric translation from LiDAR points** with that rotation held fixed: a small linear
   least-squares problem (`solve_translation`), with RANSAC.
3. **Triangulates** features the LiDAR can't reach against the frame 0.5 s earlier, so there
   are 3D points even when no depth is available.
4. When no LiDAR points match, the step **length** comes from the recent walking speed
   (median of the last 50 LiDAR-solved steps). Triangulated points alone shrank the scale by
   ~20% per segment; with the prior the path length is within 1% of ARKit.
5. **Per-frame intrinsics**: autofocus changes the focal length by up to 4% during the walk.

## 9. Evaluation for the report (Level 1 + 2 analysis)

All three reuse the VO caches in `results/` where possible. Run from the `mr-vslam` folder
with the venv active.

```powershell
# a) Loop-closure precision/recall (~1.5 min per sequence)
python scripts/eval_loops.py --data C:\kitti\dataset --seqs 00 05 06 07

# b) Back-end ablation with injected false loops (~25 min for sequence 00)
python scripts/ablate_kernels.py --data C:\kitti\dataset --seqs 00

# c) Front-end parameter sweep (needs the images; 9 runs x ~1.5 min)
python scripts/sweep_vo.py --data C:\kitti\dataset --seq 00 --frames 1500

# d) Runtime per stage: re-run the benchmark WITHOUT --reuse-vo once (old caches have no timing)
python scripts/run_benchmark.py --data C:\kitti\dataset --seqs 00 05 06 07
```

| Script | Outputs in `results/` |
|---|---|
| `eval_loops.py` | `loop_pr.md` (table), `loop_pr.png` (PR curves), `loop_pr.csv` |
| `ablate_kernels.py` | `kernel_ablation.md`, `kernel_ablation.png`, `kernel_example_00.png`, `.csv` |
| `sweep_vo.py` | `vo_sweep.md`, `vo_sweep.png` (accuracy vs ms/frame), `.csv` |
| `run_benchmark.py` | `summary.md` now also has a runtime table |

**Loop closure (eval_loops).** A detection is correct if the ground-truth positions are within
5 m. Recall is given over all revisits and over revisits facing the same way (an
appearance-based detector can't recognise a street from the other direction). PnP runs once
with a low inlier floor and the acceptance threshold is swept afterwards. It also plots
bag-of-words retrieval alone, to show what geometric verification adds.

**Kernel ablation.** With only correct loops all kernels agree (nothing to down-weight), so
the script injects bursts of 5 consecutive *false* loop edges between places > 50 m apart,
each claiming the frames are a few metres apart (what a look-alike street produces; bursts
pass the temporal check). Ground truth only decides where they go and scores the result.

## 10. Recognition stress test: bag of words vs PCA (professor's notes)

```powershell
python scripts/stress_test.py --data C:\kitti\dataset --quick   # ~10 min, sequence 00 only
python scripts/stress_test.py --data C:\kitti\dataset           # full: 00 05 06 07, ~1 h
```

Needs the VO caches from section 9d and the images. Outputs in `results/`:
`stress_test.md` (ladder table for slide 8 + every condition), `stress_ladder.png`
(recall per ladder step, breaking point marked), `stress_curves.png` (recall vs occlusion %,
roll and sideways shift), `stress_examples.jpg` (query / BoW match / PCA match per step),
`pr_bow_vs_pca.png` (clean precision/recall for the report), `stress_test.csv`.

* **Queries:** real revisits (an older keyframe >= 300 frames back within 5 m). Ground truth
  only labels them and scores the answers.
* **Viewpoint (real):** revisits binned by heading difference to the best-aligned true match.
  KITTI 00-07 has almost no angled revisits (00: 366 same heading, 26 at 15-45 deg, 10 at
  45 deg or more, 0 opposite-direction within 5 m), so sequences are pooled, and:
* **Viewpoint (controlled):** same-heading queries rolled 5-30 deg about the principal point
  or slid sideways 10-40% (PnP stays exact for both: a roll is a camera rotation, a slide is a
  principal-point shift).
* **Occlusion:** a random grey rectangle over 10-70% of the query (3 placements each) and a
  "truck" blocking the left/right third. ORB is re-extracted and keypoints within 8 px of the
  artificial edge are dropped.
* **PCA baseline:** 64x20 thumbnail -> 64 principal components -> cosine similarity. Trained
  on a different sequence (05, or 00 when testing 05); the BoW vocabulary is trained the same
  way, so neither has seen the test images. Both get the same PnP + temporal check.

## 11. KITTI map and demo video

```powershell
python scripts/make_kitti_map.py --seq 00                                   # results/00_map.ply + .png
python scripts/make_kitti_map.py --seq 00 --poses results/00_vo.txt --out results/00_map_vo.ply
pip install imageio-ffmpeg                                                  # once, for H.264 video
python scripts/make_demo_video.py --data C:\kitti\dataset --seq 00 --campus ..\campus_parts
```

The map uses the stereo points each keyframe already stores (VO cache), placed with the
trajectory you give it and coloured by height above the road. The VO version shows drift as
doubled streets. The video (`results/demo_00.mp4`, ~1 min) runs: title, the drive with
feature tracks and the drifting path, detected loops with an example match, the optimisation
pulling the path onto ground truth, the map, the campus walk corrected, a flythrough of the
campus point cloud, and the headline numbers. It takes ~10 min; `--no-campus` skips the
campus scenes.

## 12. Learned features: SuperPoint + LightGlue vs ORB (Level 3)

One-time install in the venv (NVIDIA GPU, ~2.5 GB):

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install https://github.com/cvg/LightGlue/archive/refs/heads/main.zip
python -c "import torch; print(torch.cuda.is_available())"     # must print True
```

Then (~20 min on an RTX 3060):

```powershell
python scripts/compare_features.py --data C:\kitti\dataset
```

`vslam/learned.py` wraps SuperPoint + LightGlue in the same `detect`/`match` interface as
`OrbFeatures`, so stereo triangulation, PnP and loop verification run unchanged
(`vo.feat = SuperPointLightGlue()`). The script compares:

* **Odometry** on all of KITTI 00 with each feature type, then the same ORB-detected loop
  closures added to each trajectory (only the front end differs): ATE, KITTI t-err/r-err,
  failures, ms/frame.
* **Verification with the true place given:** for real revisits (00, 05, 06, 07) the true
  earlier keyframe is supplied, and each feature type must pass >= 40 PnP inliers with a pose
  within 2 m of ground truth: by viewing-angle difference, and under roll, sideways shift and
  occlusion. This separates the features from place retrieval, which stays ORB bag of words.

Outputs: `results/features.md`, `features_vo.png`, `features_verify.png`, `features.csv`,
`00_vo_splg.txt`, `00_slam_splg.txt`.

## How the front end works

For each new stereo pair:

1. **Detect** ORB features in the left and right images, bucketed on a 4x12 grid so they
   cover the whole image.
2. **Stereo match** left↔right. Images are rectified, so true matches lie on the same row.
   Depth = `fx * baseline / disparity`, giving 3D points in the current camera frame.
3. **Temporal match** the previous frame's 3D features to the new left image.
4. **PnP + RANSAC** (`cv2.solvePnPRansac`, then `solvePnPRefineLM` on inliers) gives
   `T_{t+1,t}`, the motion between frames.
5. **Chain**: `T_w_{t+1} = T_w_t @ inv(T_{t+1,t})`. If PnP fails, the previous motion is
   reused (constant-velocity fallback) and the frame is flagged.

Tunable settings live in the dataclasses `FeatureConfig`, `StereoConfig` and `VOConfig`.

## How loop closure + the back end work

- **Vocabulary**: ORB descriptors from all keyframes are clustered (k-means) into 1000
  visual words. Each keyframe becomes a TF-IDF weighted word histogram.
- **Candidates**: for each keyframe, the 3 most similar keyframes at least `--min-gap`
  frames older.
- **Verification**: PnP + RANSAC between them; accepted with ≥ `--min-inliers` inliers and
  if a neighbouring keyframe also detects the same loop.
- **Pose graph**: one node per frame, odometry edges between consecutive frames, loop edges
  from verification. Residual `Log(Z^-1 X_i^-1 X_j)`; solved by Levenberg–Marquardt on the
  sparse normal equations. The Cauchy kernel starts wide and tightens to 3σ, so correct loops
  pull the map into shape while wrong ones get down-weighted.

## Checklist

- [x] Install and pass the tests
- [x] Run VO on KITTI 00
- [x] Run full SLAM on KITTI 00 (aligned ATE 31.9 m -> 2.77 m)
- [x] Benchmark sequences 00, 05, 06, 07
- [x] Record the campus loop with the iPhone (Record3D)
- [x] Run SLAM on the campus loop (ATE vs ARKit 3.89 m -> 1.96 m, end error 12.2 m -> 1.6 m)
- [x] Build the coloured 3D map
- [x] Loop precision/recall, kernel ablation, VO sweep, runtime scripts
- [ ] Run them on the PC for all sequences (sections 9a-9d)
- [ ] Demo video, report, presentation
