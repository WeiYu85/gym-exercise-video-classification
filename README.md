# Gym Exercise Video Classification — SkillPixel VOAI 2026

**Fine-grained temporal action recognition across 22 gym exercise classes from short video clips, using a fine-tuned VideoMAE-Large transformer.**

[![F1 Score](https://img.shields.io/badge/Macro--F1-0.98914-brightgreen)](#results--performance)
[![Competition](https://img.shields.io/badge/Competition-SkillPixel%20VOAI%202026-blue)](#acknowledgments)
[![Framework](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](#technical-approach)

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Why This Problem Is Hard](#2-why-this-problem-is-hard)
3. [Results & Performance](#3-results--performance)
4. [Dataset](#4-dataset)
5. [Technical Approach](#5-technical-approach)
6. [Installation & Usage](#6-installation--usage)
7. [Results & Analysis](#7-results--analysis)
8. [Acknowledgments](#8-acknowledgments)

---

## 1. Project Overview

This repository contains a solo submission to **SkillPixel VOAI 2026**, a video classification competition requiring identification of **22 distinct gym exercises** from **10-second video clips**. Clips vary substantially in camera angle, lighting, subject body type, and recording style, which makes this a realistic, in-the-wild action-recognition problem rather than a curated lab benchmark.

The task is framed as **whole-clip, single-label video classification**: given a short clip, predict which of the 22 exercise categories it depicts. The final model is a fine-tuned **VideoMAE-Large** transformer (Kinetics-400-pretrained) with a lightweight classification head, trained with mixed precision, mixup regularization, and a progressive (staged) fine-tuning schedule.

---

## 2. Why This Problem Is Hard

The central technical difficulty is that **individual frames are frequently insufficient to disambiguate the class**. Many exercise pairs share near-identical static poses and only differ in the *trajectory of motion* over time — for example, a biceps curl and a hammer curl involve visually similar arm positions at the top and bottom of the movement, with the distinguishing signal encoded almost entirely in wrist orientation and motion path across frames. A frame-level (image) classifier is structurally blind to this kind of distinction.

This motivates a model that reasons over **temporal sequences of frames** rather than isolated images, which is the design principle behind every major choice in this project: video-native pretraining, clip-consistent data augmentation (so augmentation doesn't itself destroy temporal signal), and an architecture that aggregates information across the full sampled clip before making a prediction.

---

## 3. Results & Performance

| Metric | Value |
|---|---|
| **Competition test-set F1 (macro)** | **0.98914** |
| Competition | [SkillPixel VOAI 2026](https://www.kaggle.com/competitions/skill-pixel-voai-2026-gym-exercise-classification) |
| Task | 22-class video classification |
| Leaderboard placement | 1st place (Top 1) |

An F1 score this high, on clips spanning heterogeneous camera angles, lighting conditions, and body types, indicates the model is not overfitting to superficial visual cues (e.g., a specific background or camera setup) but is instead learning motion patterns that generalize across recording conditions — which is precisely the property a temporal model needs to succeed on this task.

> **Note on reproducibility of this number:** the reported F1 is the official competition test-set score. The notebook additionally reports validation macro-F1 per epoch on a stratified internal split, which is the metric used for model selection (see §5.4).

---

## 4. Dataset

| Property | Value |
|---|---|
| Total files | 1,572 labeled + unlabeled video clips |
| Total size | 4.34 GB |
| Classes | 22 gym exercises |
| Clip length | ~10 seconds each |
| Label reference | `label_mapping.csv` (`label_id → class_name`) |
| Split structure | `train/<label_id>/*.mp4` (labeled), `nolabel_test/*.mp4` (flat, unlabeled) |

The training set is organized into per-class subdirectories keyed by integer label ID; the test set is a flat directory of unlabeled clips to be scored. A stratified **85/15 train/validation split** (seed = 42) is carved out of the labeled training data for model selection, ensuring all 22 classes are proportionally represented in validation regardless of class imbalance in the raw data.

---

## 5. Technical Approach

### 5.1 Frame Extraction & Caching

Rather than decoding video on-the-fly during every training epoch (a common I/O bottleneck for video models), the pipeline performs a **one-time frame extraction pass**:

- Videos are decoded with **PyAV**, using `skip_frame = "NONREF"` to skip non-reference (B-)frames for faster decoding.
- **16 frames are sampled uniformly** across each clip's presentation timestamps (`NUM_FRAMES = 16`), giving even temporal coverage of the full 10-second clip rather than clustering near the start.
- Frames are resized to **224×224** with PIL bilinear interpolation and cached to disk as JPEGs (quality 90).
- Extraction is **parallelized with multiprocessing** (up to 8 workers) and is **idempotent** — a video is skipped if all 16 cached frames already exist, making re-runs cheap.
- Clips that fail to decode fully are padded by repeating the last successfully decoded frame, so short/corrupt inputs don't crash the pipeline.

This decouples expensive video decoding from training and means every epoch reads small JPEGs instead of re-decoding video containers.

### 5.2 Data Augmentation — Clip-Consistent Transforms

A key design decision is that **augmentation parameters are sampled once per clip and applied identically to every frame in that clip**, rather than independently per frame. Independent per-frame augmentation (random crops, flips, jitter chosen frame-by-frame) would introduce artificial high-frequency flicker that has no relationship to real motion, actively corrupting the temporal signal the model is meant to learn. Concretely, for training clips:

- A single `RandomResizedCrop` region (scale 0.8–1.0, aspect ratio 0.9–1.1) is chosen once and applied to all 16 frames.
- A single flip decision (p = 0.5) is applied to the whole clip.
- Shared mild brightness/contrast jitter (±10%) is applied to the whole clip.
- All frames are normalized with standard ImageNet statistics.

Validation/test frames use a deterministic pipeline: resize to 256px, center-crop to 224px, normalize — no randomness, for stable evaluation.

### 5.3 Model Architecture

**Final model — VideoMAE-Large classifier (used for the submitted result):**

```
Input clip: (B, T=16, C=3, H=224, W=224)
        │
        ▼
VideoMAEModel.from_pretrained("MCG-NJU/videomae-large-finetuned-kinetics")
        │  (Kinetics-400-pretrained video transformer; gradient checkpointing enabled)
        ▼
CLS token from last_hidden_state[:, 0]
        │
        ▼
LayerNorm → Dropout(0.2) → Linear(hidden_dim → 22 classes)
```

The backbone is [MCG-NJU's VideoMAE-Large](https://huggingface.co/MCG-NJU/videomae-large-finetuned-kinetics), pretrained via masked video autoencoding and fine-tuned on Kinetics-400 — i.e., it already encodes strong, general-purpose motion representations before ever seeing this dataset, which matters given the modest size of the labeled training set (~1.5K clips is small for training a video transformer from scratch). Only the CLS token's final hidden state is used for classification; a new `LayerNorm → Dropout → Linear` head is trained on top of it. Gradient checkpointing is enabled to keep memory usage tractable when the large backbone is later unfrozen.

**Alternative architecture explored (implemented, not used for the final submission):** a `ViTGRU` baseline — a frozen ImageNet-pretrained ViT-B/16 applied per-frame, followed by a 2-layer bidirectional GRU (hidden size 128) over the resulting frame-embedding sequence, with additive attention pooling over time before a linear classification head. This represents a lighter-weight "frame encoder + recurrent temporal aggregator" alternative to full video-transformer fine-tuning, retained in the codebase as a baseline reference point.

### 5.4 Training Strategy

- **Loss:** cross-entropy with label smoothing (0.1) — discourages over-confident predictions, which is useful given how visually similar some exercise classes are.
- **Mixup** (α = 0.2) is applied at the batch level during training (not at validation), interpolating both inputs and labels to smooth decision boundaries between confusable classes. Because mixup produces soft/mixed labels, training-set F1 is not computed during the mixup phase — only the training loss is tracked, and macro-F1 is measured on the (un-mixed) validation set each epoch.
- **Progressive (staged) fine-tuning:**
  - **Epochs 1–2:** the VideoMAE backbone is entirely frozen except its **last 4 transformer encoder blocks**; only these blocks plus the new head are trained, at `lr = 1e-4` (AdamW, weight decay 0.05). This lets the new head adapt without immediately destabilizing the pretrained representations.
  - **Epoch 3 onward:** the **entire backbone is unfrozen**, and training switches to **discriminative learning rates** — `2e-5` for the backbone, `1e-4` for the head and layer-norm — with a fresh `CosineAnnealingLR` scheduler over the remaining epochs. This lets the whole network adapt to the target domain while protecting the pretrained backbone from large, destructive gradient updates.
- **Mixed precision training** (`torch.amp.autocast` + `GradScaler`) for throughput/memory efficiency, with **gradient norm clipping at 1.0** for stability once the large backbone is unfrozen.
- **Total schedule:** 15 epochs, batch size 8.
- **Model selection:** the checkpoint with the best **validation macro-F1** (not loss) is saved, aligning the selection criterion directly with the competition's evaluation metric.
- **Reproducibility:** all relevant seeds (`random`, `numpy`, `torch`) are fixed at 42.

### 5.5 Inference — Test-Time Augmentation

At inference time, predictions are averaged (post-softmax) across **three views of each clip**:

1. the original clip,
2. a horizontally flipped clip,
3. a 90%-scale center crop, resized back to 224×224.

The three softmax distributions are averaged and the argmax is taken as the final prediction. This trades a 3× inference cost for reduced variance from any single crop/orientation, which is a standard, low-risk way to squeeze additional robustness out of a trained model without changing its weights.

---

## 6. Installation & Usage

### 6.1 Requirements

```
python >= 3.10
torch
torchvision
transformers
av
Pillow
numpy
scikit-learn
tqdm
opencv-python
```

Install with:

```bash
pip install -r requirements.txt
```

A CUDA-capable GPU is strongly recommended — the pipeline auto-detects `cuda` and falls back to CPU otherwise, but fine-tuning a large video transformer on CPU is impractical.

### 6.2 Expected Data Layout

```
data/
├── train/
│   ├── 0/            # videos for class label 0
│   ├── 1/            # videos for class label 1
│   └── ...            # one subfolder per label_id, 22 total
├── nolabel_test/       # flat directory of unlabeled clips to score
└── label_mapping.csv    # columns: label_id, class_name
```

### 6.3 Running the Pipeline

This project is notebook-driven. Each notebook runs end-to-end, top to bottom: frame caching → dataset/dataloader setup → model definition → training loop → TTA inference → `submission.csv` generation.

```bash
jupyter notebook notebooks/notebook-videomae.ipynb   # final model (VideoMAE-Large) — produces best_baseline.pt and submission.csv
jupyter notebook notebooks/baseline-resnet18-gru.ipynb    # baseline model — reference comparison
```

Run `notebook-videomae.ipynb` first and in full for the reported result; `baseline-resnet18-gru.ipynb` is independent and can be run separately for comparison. Both expect the data layout in §6.2 to already be in place relative to the repo root.

### 6.4 Running Inference on a New Video

To classify a single new clip:

1. Extract 16 uniformly-sampled frames with the same PyAV pipeline used in training (`extract_frames_pyav`), resized to 224×224.
2. Apply the deterministic evaluation transform (resize 256 → center-crop 224 → ImageNet normalize).
3. Stack into a `(1, 16, 3, 224, 224)` tensor and pass through the trained model, optionally with the same 3-view TTA used in `tta_predict`.
4. Map the predicted class index back to a human-readable label via `label_mapping.csv`.

---

## 7. Results & Analysis

- **Primary result:** 0.98914 macro-F1 on the competition's official test set (see §3), computed via the same multi-class, macro-averaged F1 used for validation model selection during training.
- **What worked:** the combination of a strong Kinetics-pretrained video backbone with staged unfreezing (rather than either fully-frozen linear probing or immediate full fine-tuning) allowed the head to stabilize before exposing the pretrained weights to large gradients — a standard mitigation against catastrophic forgetting on a comparatively small (~1.5K-clip) labeled dataset. Clip-consistent augmentation and TTA both target robustness to the stated sources of variation (camera angle, lighting, body type, recording style) without requiring additional labeled data.

---

## 8. Acknowledgments

This project was completed as a solo entry to **SkillPixel VOAI 2026**. Thanks to the competition organizers for providing the labeled/unlabeled video dataset and evaluation infrastructure that made this benchmark possible. The model backbone builds on the publicly released **VideoMAE** weights (`MCG-NJU/videomae-large-finetuned-kinetics`) via the Hugging Face `transformers` library, pretrained on Kinetics-400.
