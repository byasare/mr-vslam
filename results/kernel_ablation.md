KITTI 00: ATE RMSE (m), mean over 3 random placements of the false loops (worst in brackets). VO only: 31.87 m.

| Back end | 0 false edges | 5 false edges | 15 false edges | 50 false edges |
|---|---|---|---|---|
| Gaussian (L2) | 2.77 | 158.01 (170.73) | 170.24 (175.24) | 181.06 (186.43) |
| Huber | 2.77 | 153.83 (164.67) | 176.19 (180.58) | 188.87 (201.07) |
| Cauchy (ours) | 2.77 | 2.76 (2.77) | 2.80 (2.83) | 2.96 (3.11) |

Loop edges left unsatisfied after optimisation (residual > 6σ, i.e. treated as outliers). Ideal: 100% of the false edges and 0 correct loops.

| Back end | 5 false: share rejected | 15 false: share rejected | 50 false: share rejected | correct loops broken (worst run) |
|---|---|---|---|---|
| Gaussian (L2) | 53% | 82% | 99% | 72 |
| Huber | 100% | 100% | 100% | 68 |
| Cauchy (ours) | 100% | 100% | 100% | 0 |

