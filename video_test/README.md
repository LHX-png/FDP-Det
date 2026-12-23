# Video-level inference

The experimental unit is a source video. Matching predictions to targets within each image is fixed before exchanging detectors. The validation split includes 1,135 frames from 17 videos and 16,552 boxes after exact duplicate labels are removed. The same split informed model selection.

## Identify the two checkpoints

[checkpoints.csv](checkpoints.csv) pairs YOLO11n with FDP-Det. [checkpoints_pcd.csv](checkpoints_pcd.csv) pairs YOLO11n + PCD with FDP-Det. Both use the 50% training subset. The `sha256_weights` field identifies the original training checkpoint and matches `original_best_sha256` in [Weights/index.csv](../Weights/index.csv).

The permutation and jackknife commands read stored rankings and the original checkpoint identifiers. Both run without model weight files.

## Exact paired permutation test

```bash
python video_test/verify.py
python video_test/verify.py --quick
```

The first command recomputes all 131,072 assignments for YOLO11n and FDP-Det. It uses the included [C# evaluator](permute.cs) in a temporary directory when PowerShell 7 is available. The portable NumPy implementation is much slower. Choose `--engine numpy` or `--engine powershell` to select one explicitly. The quick check recomputes eleven complementary pairs and reads the remaining scores from `perms65536.csv`.

The null treats detector labels as exchangeable within each video. A set bit swaps all detections from one video. The complementary assignment negates the paired difference, so each row in the score file stores both members of a pair. The two-sided test counts absolute differences at least as large as the observed one, including ties to a tolerance of 1e-12. Holm correction covers the two mAP outcomes. The script verifies the counts, differences, p-values and adjusted values against `Table_A1.csv`.

## Delete-one-video jackknife

```bash
python video_test/jackknife.py
```

For each reference detector (YOLO11n or YOLO11n with PCD), the script omits one complete video at a time. It removes the corresponding class targets and recomputes both pooled scores. With G videos, the paired standard error is the square root of (G − 1) / G times the sum of squared deviations of the leave-one-out differences from their mean. The approximate 95% marginal intervals use the full difference plus or minus this standard error times the 97.5th percentile of the t distribution with 16 degrees of freedom. They describe video sensitivity for the fixed checkpoints. They do not adjust for checkpoint selection or repeated comparisons.

## Inputs

`rank.bin` and `rank_pcd.bin` store predictions ordered by descending confidence within class. Ties use video index and file order. Each of the ten blocks starts with two little-endian 32-bit integers giving the number of targets and the number of ranked detections. Each subsequent 32-bit word encodes the video in bits 0–4, detector in bit 5 and ten true-positive flags in bits 6–15. The IoU thresholds range from 0.50 to 0.95 in steps of 0.05. Detector 1 is FDP-Det in both files.

The evaluator pools the retained detections, constructs the precision envelope, interpolates on 101 recall points and integrates by the trapezoid rule. It averages AP over ten classes for mAP50 and across both classes and thresholds for mAP50-95. The rank files suffice for these comparisons. They cannot recover the original images or predicted box coordinates.
