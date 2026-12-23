# FLIR training split

[The full list](../Datasets/FLIR/split.csv) identifies each eligible frame and its membership in the balanced subset. The converter uses the thermal JPEGs and the provider's COCO boxes. The selected ten classes exclude frames with annotations from additional categories. The manifests retain empty frames. Source images and annotation files stay with the dataset provider.

## Exact replay

Prepare the full dataset using the [repository instructions](../README.md#data-preparation--text-embeddings). To reconstruct the subset without reading the supplied selection, run the following commands from the repository root.

```bash
python FLIR/make_flir_train50_balanced.py --root local-data/flir-full --data local-data/flir-full/flir.yaml --output local-data/replay
python FLIR/verify_selection.py --selection local-data/replay/selection.csv --root local-data/flir-full
```

The sampler groups the 10,678 frames by the 133 source videos and orders frames by index. It selects one member from each adjacent pair with a fixed sampling seed of 42. It samples from the unpaired tails to reach 5,339 frames. The validation split contains all 1,135 eligible frames in 17 disjoint videos.

For every frame, the feature vector contains ten class-presence flags, ten class box counts, 30 class-by-area counts and an empty-frame flag. The three area bins refer to normalized box area below 1%, from 1% up to 10% exclusive, and at least 10%. For each feature, T is half the total over all training frames and S is the selected total.

```text
F = sum_j ((S[j] - T[j]) / max(1, T[j]))^2
```

Each pass shuffles all within-pair proposals and the matched selected/unselected tail proposals. A swap must lower F by more than 1e-12. The search stops when a pass makes no improvement or after eight passes. The sampling seed is independent of the training argument.

Without `--root` the verifier checks the two split lists, per-video quotas, one-of-two membership, class and area counts, and retention rates from the accompanying summaries. With `--root` it rebuilds the ordered selection and all 51 feature totals from the converted labels.
