VO on the first 1500 frames of KITTI 00 (1091 m), one setting changed at a time. Time = median per frame, excluding image loading.

| Setting | ATE (m) | KITTI t-err (%) | KITTI r-err (deg/100m) | End drift (%) | Tracking failures | Median PnP inliers | Time (ms/frame) |
|---|---|---|---|---|---|---|---|
| default (4000 ORB, 4x12 grid, 2 px) | 6.38 | 2.15 | 1.27 | 1.77 | 0 | 143 | 31.5 |
| 1000 ORB features | 17.34 | 5.89 | 3.19 | 6.17 | 213 | 31 | 21.0 |
| 2000 ORB features | 6.33 | 2.02 | 1.28 | 1.60 | 2 | 66 | 24.3 |
| 8000 ORB features | 5.35 | 1.99 | 1.18 | 1.25 | 0 | 302 | 49.3 |
| no grid bucketing | 7.05 | 2.33 | 1.38 | 1.84 | 0 | 318 | 33.5 |
| finer grid 8x24 | 5.37 | 2.10 | 1.22 | 1.27 | 0 | 95 | 30.3 |
| RANSAC threshold 1 px | 4.38 | 1.70 | 0.99 | 0.94 | 0 | 97 | 36.4 |
| RANSAC threshold 3 px | 6.69 | 2.17 | 1.32 | 1.83 | 0 | 158 | 31.7 |
| RANSAC threshold 5 px | 7.55 | 2.40 | 1.48 | 2.00 | 0 | 165 | 31.3 |
