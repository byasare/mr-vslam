# ORB vs SuperPoint + LightGlue
## Odometry, KITTI 00 (4541 frames)

Same pipeline, only the features change. 'With loops' adds the same 363 ORB-detected loop closures to each trajectory.

| Features | ATE VO (m) | ATE with loops (m) | KITTI t-err (%) | r-err (deg/100m) | End drift (%) | Failures | Median PnP inliers | Front end (ms/frame) |
|---|---|---|---|---|---|---|---|---|
| ORB | 31.87 | 2.77 | 2.86 | 1.22 | 1.75 | 0 | 132 | 38 |
| SuperPoint+LightGlue | 30.57 | 2.37 | 2.76 | 1.13 | 1.78 | 0 | 453 | 100 |

## Verification with the true place given (KITTI 00, 05, 06, 07)

Pass = >= 40 PnP inliers and pose within 2 m of ground truth. Degradations applied to same-heading revisits only.

| Condition | n | ORB pass | SP+LG pass | ORB median inliers | SP+LG median inliers |
|---|---|---|---|---|---|
| heading 0–15° | 452 | 71% | 100% | 62 | 248 |
| heading 15–45° | 57 | 5% | 72% | 12 | 87 |
| heading 45–90° | 14 | 0% | 36% | 0 | 36 |
| heading 90–180° | 4 | 0% | 0% | 0 | 0 |
| roll 10° | 452 | 58% | 100% | 46 | 220 |
| roll 20° | 452 | 49% | 100% | 39 | 201 |
| roll 30° | 452 | 39% | 100% | 34 | 176 |
| slid sideways 20% | 452 | 68% | 100% | 58 | 236 |
| slid sideways 40% | 452 | 51% | 100% | 40 | 166 |
| 30% occluded | 452 | 37% | 94% | 29 | 122 |
| 50% occluded | 452 | 15% | 61% | 0 | 53 |
| 70% occluded | 452 | 3% | 26% | 0 | 17 |

Time per verification (query features + matching + PnP): ORB 22 ms, SuperPoint+LightGlue 68 ms.

Total runtime 1205 s.
