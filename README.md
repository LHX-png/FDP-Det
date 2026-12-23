# FDP-Det

Official implementation of **FDP-Det**, a YOLO11n-based infrared object detector integrating Hierarchical Frequency--Spatial Encoding (HFSE), Detail-Guided Transfer (DGT), and Prototype-Coupled Discrimination (PCD).

## What you can verify

The [verification scripts](#verification-scripts) recompute the reported FLIR summaries and video statistics from the archived records. They run without dataset images or trained detector weights. With the FLIR ADAS v2 data, you can also train the models and evaluate the checkpoints you produce.

The five original FLIR detector weight files are not included in this public repository. [Weights/index.csv](Weights/index.csv) lists their identifiers and checksums. [Weights/reevaluation.csv](Weights/reevaluation.csv) reports our CPU FP32 evaluations on 1,135 validation images.

## Installation

Python 3.10 is recommended. Install PyTorch matching your CUDA environment first, then install the remaining dependencies:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

## Data Preparation & Text Embeddings

Download the [Teledyne FLIR ADAS v2](https://oem.flir.com/solutions/automotive/adas-dataset-form/) dataset (thermal images and COCO annotations) and prepare the 50% balanced subset (5,339 train / 1,135 val) or full eligible pool (10,678 train / 1,135 val):

```bash
python prepare_data.py --source "/path/to/FLIR_ADAS_v2" --split-mode 50
python prepare_data.py --source "/path/to/FLIR_ADAS_v2" --split-mode 100
```

Before training FDP-Det or any other configuration that uses PCD, run the following commands once to generate `assets/class_text.json` on CPU. This step is required for `--model both` and `--model all`. The text dependency uses Git. The first run needs access to the MobileCLIP-BLT encoder, and training needs the YOLO11n pretrained model.

```bash
python -m pip install -r requirements-text.txt
python build_text.py
```

Split lists, class prompts, and fixed text embeddings for FLIR, M3FD, LLVIP, LSIFIR, and DVTOD are indexed in [Datasets/index.csv](Datasets/index.csv) and [prompts.csv](prompts.csv).

## Training & Inference

The examples use the 50% split and GPU 0. For the full training pool, prepare the 100% split and pass `--data local-data/flir-full/flir.yaml` to both training and validation. Use a separate `--project` directory for each experiment and update the checkpoint path accordingly.

```bash
# Train YOLO11n and FDP-Det on the 50% FLIR subset
python train.py --model both --seed 42 --device 0

# Train all eight ablation configurations
python Reproduction/train.py --model all --seed 42 --device 0 --project runs/ablation

# The first training command above creates this best.pt file.
# Use your actual checkpoint and image paths for validation and prediction.
python val.py --weights runs/fdp-det/seed-42/weights/best.pt --device 0
python predict.py --weights runs/fdp-det/seed-42/weights/best.pt --source "/path/to/thermal.jpg" --device 0
```

Supported `--model` options: `baseline` (`yolo11n`), `pcd`, `hfse`, `dgt`, `hfse_pcd`, `dgt_pcd`, `hfse_dgt`, `fdp` (`fdp-det`), `both`, and `all`.

## Verification Scripts

Run these commands from the repository root to verify file integrity, archived evaluation records, dataset splits, HFSE numerical reconstruction, and video-level statistics.

```bash
python check_files.py
python Experiments/verify.py
python Reproduction/verify.py
python Datasets/verify.py
python FLIR/verify_selection.py
python Model/check_hfse.py --output hfse-local.json
python video_test/verify.py
python video_test/jackknife.py
```

### Checks that require the original detector weights

Use `val.py --weights` and `predict.py --weights` with your own trained checkpoints. The following checks refer to specific original detector weights and require those files separately.

- `check_files.py --all` checks all five weight files against `WEIGHTS.sha256` and the public index. For the public checkout, use `python check_files.py`.
- `Reproduction/verify.py --check-weights` adds a check of the original weight files to the archived-record checks.
- `Reproduction/validate.py --check` loads the original models for a forward pass. The `--data` mode also requires the FLIR validation set.
- `Model/check_network.py` compares 18 tensors using the original `subset_fdp.pt` and a specific FLIR validation frame. The results are in [Model/verification.json](Model/verification.json).

## License & Acknowledgments

Released under the [AGPL-3.0](LICENSE) license. Built upon [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) and [MobileCLIP](https://github.com/apple-aiml-research/ml-mobileclip). Dataset images and annotations must be obtained from their respective providers.
