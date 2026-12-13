Recognition stress test on KITTI 00, 05, 06, 07 (pooled). Correct = ground truth within 5 m. Verified = passes >= 40 PnP inliers + temporal consistency. BoW vocabulary and PCA trained on a different sequence (05; 00 when testing 05). Occlusion: mean over 3 placements.

n = query trials (occlusion steps: queries x levels x placements).

## Ladder (slide 8)

| Step | n | BoW top-1 | BoW verified | PCA top-1 | PCA verified |
|---|---|---|---|---|---|
| 1. Same place, same heading | 715 | 96% | 96% | 93% | 93% |
| 2. Different angle (15-90 deg) | 71 | 13% | 4% | 1% | 0% |
| 3. Opposite direction (>=90 deg) | 4 | 0% | 0% | 0% | 0% |
| 4. Minor occlusion (10-30%) | 6435 | 84% | 80% | 88% | 81% |
| 5. Major occlusion (40-70%) | 8580 | 35% | 21% | 62% | 23% |

Breaking point (first step with verified recall < 80% of step 1, steps with n >= 5): BoW: 2. Different angle (15-90 deg); PCA: 2. Different angle (15-90 deg)

## All conditions

| Group | Condition | Method | n | Top-1 | Top-5 | Verified | Mean inliers | False accepts | Features kept |
|---|---|---|---|---|---|---|---|---|---|
| viewpoint (real) | heading 0-15 deg | BoW | 715 | 96% | 99% | 96% | 137 | 0 | 990 |
| viewpoint (real) | heading 0-15 deg | PCA | 715 | 93% | 95% | 93% | 133 | 0 | 990 |
| viewpoint (real) | heading 15-45 deg | BoW | 57 | 16% | 33% | 5% | 10 | 1 | 983 |
| viewpoint (real) | heading 15-45 deg | PCA | 57 | 2% | 4% | 0% | 2 | 0 | 983 |
| viewpoint (real) | heading 45-90 deg | BoW | 14 | 0% | 0% | 0% | 4 | 0 | 1215 |
| viewpoint (real) | heading 45-90 deg | PCA | 14 | 0% | 21% | 0% | 0 | 0 | 1215 |
| viewpoint (real) | heading 90-180 deg | BoW | 4 | 0% | 0% | 0% | 0 | 0 | 918 |
| viewpoint (real) | heading 90-180 deg | PCA | 4 | 0% | 0% | 0% | 0 | 0 | 918 |
| viewpoint (real) | same heading, lateral 0-2 m | BoW | 715 | 96% | 99% | 96% | 137 | 0 | 990 |
| viewpoint (real) | same heading, lateral 0-2 m | PCA | 715 | 93% | 95% | 93% | 133 | 0 | 990 |
| viewpoint (real) | same heading, lateral 2-5 m | BoW | 0 | - | - | - | nan | 0 | nan |
| viewpoint (real) | same heading, lateral 2-5 m | PCA | 0 | - | - | - | nan | 0 | nan |
| viewpoint (controlled) | roll 5 deg | BoW | 715 | 96% | 98% | 93% | 109 | 1 | 1000 |
| viewpoint (controlled) | roll 5 deg | PCA | 715 | 84% | 92% | 85% | 102 | 1 | 1000 |
| viewpoint (controlled) | roll 10 deg | BoW | 715 | 92% | 98% | 91% | 93 | 0 | 973 |
| viewpoint (controlled) | roll 10 deg | PCA | 715 | 39% | 60% | 47% | 49 | 0 | 973 |
| viewpoint (controlled) | roll 20 deg | BoW | 715 | 81% | 91% | 79% | 70 | 1 | 890 |
| viewpoint (controlled) | roll 20 deg | PCA | 715 | 9% | 20% | 10% | 10 | 0 | 890 |
| viewpoint (controlled) | roll 30 deg | BoW | 715 | 70% | 84% | 64% | 52 | 0 | 778 |
| viewpoint (controlled) | roll 30 deg | PCA | 715 | 4% | 13% | 4% | 5 | 0 | 778 |
| viewpoint (controlled) | sideways shift 10% | BoW | 715 | 97% | 99% | 96% | 126 | 1 | 945 |
| viewpoint (controlled) | sideways shift 10% | PCA | 715 | 35% | 56% | 41% | 51 | 2 | 945 |
| viewpoint (controlled) | sideways shift 20% | BoW | 715 | 94% | 98% | 93% | 110 | 0 | 891 |
| viewpoint (controlled) | sideways shift 20% | PCA | 715 | 12% | 19% | 12% | 13 | 1 | 891 |
| viewpoint (controlled) | sideways shift 30% | BoW | 715 | 84% | 91% | 84% | 90 | 3 | 836 |
| viewpoint (controlled) | sideways shift 30% | PCA | 715 | 7% | 11% | 6% | 5 | 3 | 836 |
| viewpoint (controlled) | sideways shift 40% | BoW | 715 | 73% | 82% | 71% | 71 | 2 | 769 |
| viewpoint (controlled) | sideways shift 40% | PCA | 715 | 4% | 7% | 1% | 2 | 0 | 769 |
| occlusion | 10% occluded | BoW | 2145 | 94% | 98% | 92% | 112 | 0 | 921 |
| occlusion | 10% occluded | PCA | 2145 | 92% | 95% | 89% | 110 | 0 | 921 |
| occlusion | 20% occluded | BoW | 2145 | 85% | 94% | 83% | 88 | 0 | 860 |
| occlusion | 20% occluded | PCA | 2145 | 89% | 94% | 83% | 89 | 0 | 860 |
| occlusion | 30% occluded | BoW | 2145 | 73% | 84% | 66% | 64 | 0 | 784 |
| occlusion | 30% occluded | PCA | 2145 | 85% | 93% | 70% | 68 | 0 | 784 |
| occlusion | 40% occluded | BoW | 2145 | 58% | 72% | 46% | 43 | 0 | 694 |
| occlusion | 40% occluded | PCA | 2145 | 79% | 89% | 51% | 48 | 0 | 694 |
| occlusion | 50% occluded | BoW | 2145 | 42% | 57% | 26% | 26 | 0 | 586 |
| occlusion | 50% occluded | PCA | 2145 | 69% | 85% | 29% | 31 | 0 | 586 |
| occlusion | 60% occluded | BoW | 2145 | 27% | 42% | 8% | 13 | 0 | 452 |
| occlusion | 60% occluded | PCA | 2145 | 57% | 77% | 10% | 16 | 0 | 452 |
| occlusion | 70% occluded | BoW | 2145 | 14% | 27% | 2% | 5 | 0 | 296 |
| occlusion | 70% occluded | PCA | 2145 | 41% | 67% | 1% | 5 | 0 | 296 |
| occlusion | truck, left third | BoW | 715 | 87% | 91% | 82% | 97 | 0 | 785 |
| occlusion | truck, left third | PCA | 715 | 83% | 91% | 79% | 94 | 1 | 785 |
| occlusion | truck, right third | BoW | 715 | 84% | 91% | 84% | 93 | 1 | 763 |
| occlusion | truck, right third | PCA | 715 | 77% | 90% | 80% | 89 | 0 | 763 |

Runtime 1824 s.
