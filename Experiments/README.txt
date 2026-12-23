FLIR validation records
=======================

Runs 1, 2 and 3 label three separately trained groups with different
random seeds. Each group covers the same eight configurations. The
numbers identify rows for paired comparisons. The training CLI takes
a user-supplied seed.

Recompute the tables
--------------------

Run these commands from the repository root. They use only Python's
standard library and read the records in this checkout.

    python Experiments/verify.py --output runs/recomputed
    python Reproduction/verify.py --output runs/recomputed

The first script checks the 24 digests in runs.csv and compares the
mean of the ten per-class AP values with each overall mAP. The JSON
files in metrics/ use two scales.

* Six files for baseline and hfse store results_dict and per-class
  scores as proportions from 0 to 1. The script multiplies them by 100.
* The other 18 files use overall and perclass, with scores already
  expressed as percentages from 0 to 100.

Both scripts retain the source precision until they format the output.
Changes are measured in percentage points. Each paired change subtracts
the reference score within a run. The mean and sample standard deviation
summarize the three reported changes.

The generated CSV tables summarize the paired comparisons across the
eight FLIR ablation configurations, the effects of adding DGT, and the
50% vs. 100% FLIR training-size comparison in FLIR_50_vs_100.csv.

Reproducibility notes
---------------------

The common validation set informed checkpoint selection. Weights/reevaluation.csv
records archived CPU FP32 re-evaluations of the fixed models on all 1,135
validation images, and Model/verification.json archives the 18 tensor-fingerprint
checks. Hardware and CUDA versions can affect a new 150-epoch training run,
whose scores may differ from the archived evaluations.

The fixed-checkpoint video tests are described in video_test/README.md.
Experiments/prompt_sets.csv lists the original prompts and the A and B
wording variants. The encoder check uses the original wording. See
Datasets/index.csv for the five split lists and class vectors.
