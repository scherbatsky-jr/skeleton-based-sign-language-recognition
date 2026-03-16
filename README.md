# Skeleton-Based Sign Language Recognition

GCN + Transformer pipeline for sign language recognition on **LSA64** and **WLASL** datasets.

## Pipeline Overview

1. **Preprocess videos** — extract MediaPipe Holistic skeletons and bone vectors
2. **Train on LSA64** — pretrain the GCN+Transformer backbone on LSA64
3. **Fine-tune on WLASL** — transfer-learn on WLASL with prototype-aware training

---

## 1. Video Preprocessing (`process_videos.py`)

Extracts 75-joint skeletons (33 pose + 21 left hand + 21 right hand) and deterministic bone vectors from videos using MediaPipe Holistic.

### WLASL

```bash
python process_videos.py \
  --dataset wlasl \
  --video_dir wlasl-complete/videos \
  --annotation_file gcn/utils/WLASL_v0.3.json \
  --keypoint_output_dir all_extractions/keypoints/WLASL_keypoints \
  --bone_output_dir all_extractions/keypoints/WLASL_bones \
  --max_len 128 \
  --stride 1
```

### LSA64

```bash
python process_videos.py \
  --dataset lsa64 \
  --video_dir path/to/lsa64/videos \
  --keypoint_output_dir all_extractions/keypoints/LSA_keypoints \
  --bone_output_dir all_extractions/keypoints/LSA_bones \
  --max_len 256
```

### Arguments

| Argument | Default | Description |
|---|---|---|
| `--dataset` | `wlasl` | Dataset layout: `wlasl` or `lsa64` |
| `--video_dir` | `wlasl-complete/videos` | Root directory of video files |
| `--annotation_file` | `gcn/utils/WLASL_v0.3.json` | WLASL annotation JSON (required for `--dataset wlasl`) |
| `--keypoint_output_dir` | `all_extractions/keypoints/WLASL_keypoints` | Output directory for joint `.npy` files (T, 75, 3) |
| `--bone_output_dir` | `all_extractions/keypoints/WLASL_bones` | Output directory for bone `.npy` files (T, B, 3) |
| `--max_len` | `128` | Pad/truncate to this many frames |
| `--stride` | `1` | Temporal sub-sampling stride |
| `--overwrite` | `false` | Recompute and overwrite existing `.npy` files |

---

## 2. LSA64 Pretraining (`gcn/lsa_experiment.py`)

Trains the GCN+Transformer backbone on LSA64 with a supervised classification head, then evaluates with both head accuracy and prototype-based nearest-centroid accuracy. Saves a transfer bundle for WLASL fine-tuning.

### Usage

```bash
# Joint + bone stream (default)
python gcn/lsa_experiment.py --config gcn/configs/lsa64.yml --stream joint_bone

# Single-stream ablations
python gcn/lsa_experiment.py --config gcn/configs/lsa64.yml --stream bone
python gcn/lsa_experiment.py --config gcn/configs/lsa64.yml --stream joint
```

### Arguments

| Argument | Default | Description |
|---|---|---|
| `--config` | `gcn/configs/lsa64.yml` | Path to LSA64 config YAML |
| `--seed` | from config (`123`) | Random seed (overrides config) |
| `--stream` | from config (`joint_bone`) | Stream mode: `joint_bone`, `joint`, or `bone` |

### Outputs

- `runs/LSA64/<experiment>/` — run directory containing:
  - `best_backbone.pth`, `best_head.pth` — best checkpoint weights
  - `transfer_bundle.pt` — backbone + config + class mapping for WLASL transfer
  - `metrics.json` — top-k and prototype accuracy
  - `per_class_accuracy.csv`, `confusion_matrix.png`
  - `split_indices.json`, `config_snapshot.yml`

---

## 3. WLASL Fine-Tuning (`gcn/wlasl_topk.py`)

Fine-tunes the pretrained LSA64 backbone on WLASL with prototype-aware training (EMA prototype bank, KD loss, center-pull loss). Supports frozen, partial, and full fine-tuning modes.

### Usage

```bash
# Full fine-tuning (default)
python gcn/wlasl_topk.py --config gcn/configs/wlasl.yml --mode full

# Partial fine-tuning (unfreeze last N transformer layers)
python gcn/wlasl_topk.py --config gcn/configs/wlasl.yml --mode partial --partial_layers 1

# Frozen backbone (only train the head)
python gcn/wlasl_topk.py --config gcn/configs/wlasl.yml --mode frozen

# Frozen backbone + linear probe
python gcn/wlasl_topk.py --config gcn/configs/wlasl.yml --mode frozen --linear_probe
```

### Stream Ablations

```bash
python gcn/wlasl_topk.py --config gcn/configs/wlasl.yml --mode full --stream joint
python gcn/wlasl_topk.py --config gcn/configs/wlasl.yml --mode full --stream bone
python gcn/wlasl_topk.py --config gcn/configs/wlasl.yml --mode full --stream joint_bone
```

### Training from Scratch (no LSA64 pretrain)

```bash
python gcn/wlasl_topk.py --config gcn/configs/wlasl.yml --mode full --stream joint_bone --from_scratch
```

### Ablation Overrides

```bash
# Disable KD and center-pull losses, freeze prototypes (CE-only ablation)
python gcn/wlasl_topk.py --config gcn/configs/wlasl.yml --mode full --stream joint_bone \
  --lambda_kd 0.0 --lambda_center 0.0 --no_proto_update
```

### Evaluation Only

```bash
python gcn/wlasl_topk.py --config gcn/configs/wlasl.yml --eval_only
```

Runs evaluation using the bundle specified in `evaluation.bundle_path` in the config.

### Arguments

| Argument | Default | Description |
|---|---|---|
| `--config` | `gcn/configs/wlasl.yml` | Path to WLASL config YAML |
| `--mode` | `full` | Fine-tuning mode: `frozen`, `partial`, or `full` |
| `--partial_layers` | `1` | Number of final transformer layers to unfreeze in `partial` mode |
| `--linear_probe` | `false` | Run a linear probe before fine-tuning |
| `--seed` | from config (`123`) | Random seed |
| `--from_scratch` | `false` | Train from scratch (ignore LSA64 pretrained backbone) |
| `--lsa_ckpt` | from config | Override path to pretrained LSA64 backbone `.pth` |
| `--stream` | from config | Stream mode: `joint_bone`, `joint`, or `bone` |
| `--lambda_kd` | from config (`0.2`) | Prototype KD loss weight (0 to disable) |
| `--lambda_center` | from config (`0.01`) | Center-pull loss weight (0 to disable) |
| `--proto_bank_momentum` | from config (`0.1`) | Prototype EMA momentum (0 = freeze, 1 = no EMA) |
| `--num_sub_prototypes` | `3` | Sub-prototypes per class (K) |
| `--no_proto_update` | `false` | Disable prototype bank updates during training |
| `--episodic_eval` | `false` | Run episodic few-shot evaluation after training |
| `--eval_only` | `false` | Skip training, evaluate from saved bundle |

---

## Configuration

Training parameters are defined in YAML config files under `gcn/configs/`. CLI arguments override config values where applicable.

- `gcn/configs/lsa64.yml` — LSA64 pretraining config
- `gcn/configs/wlasl.yml` — WLASL fine-tuning config
