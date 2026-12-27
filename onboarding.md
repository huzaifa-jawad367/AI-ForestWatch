# AI-ForestWatch: Comprehensive Technical Onboarding & Repo Guide

> **Branch Target:** `feature/amp` (Corrected Protocol v3 & Segmentation Consolidation)  
> **Repository:** [AI-ForestWatch](file:///c:/Users/Huzaifa%20Jawad/projects/personal/RemoteSensing/AI-ForestWatch/AI-ForestWatch)  
> **Document Purpose:** Complete repository study guide, architecture breakdown, operational runbook, and team onboarding manual.

---

## Table of Contents

1. [Executive Summary & Problem Statement](#1-executive-summary--problem-statement)
2. [Branch History & The Protocol v3 Paradigm Shift](#2-branch-history--the-protocol-v3-paradigm-shift)
3. [Critical Bug Fixes & The "Paper Reproduction" Forensic Audit](#3-critical-bug-fixes--the-paper-reproduction-forensic-audit)
4. [Data Pipeline & Remote Sensing Feature Engineering](#4-data-pipeline--remote-sensing-feature-engineering)
5. [Model Architecture Zoo & Consolidation](#5-model-architecture-zoo--consolidation)
6. [Training Mechanics, Optimization & Reproducibility](#6-training-mechanics-optimization--reproducibility)
7. [Evaluation Protocol & Advanced Segmentation Metrics](#7-evaluation-protocol--advanced-segmentation-metrics)
8. [Interpretability & Paper Visualization Suite](#8-interpretability--paper-visualization-suite)
9. [District-Scale Inference & Temporal Change Detection](#9-district-scale-inference--temporal-change-detection)
10. [Developer Runbook & CLI Workflows](#10-developer-runbook--cli-workflows)
11. [Repository Architecture Map & Code Tour](#11-repository-architecture-map--code-tour)
12. [Gotchas, Invariants & Troubleshooting FAQ](#12-gotchas-invariants--troubleshooting-faq)

---

## 1. Executive Summary & Problem Statement

### 1.1 The Scientific Objective
**AI-ForestWatch** is an end-to-end deep learning framework designed to monitor, quantify, and map forest cover change across northern Pakistan (specifically Khyber Pakhtunkhwa province) under the **Billion Tree Tsunami Afforestation Project (BTTAP)**.

Using medium-resolution satellite imagery from **Landsat-8 (OLI / TIRS)**, the framework performs dense pixel-level binary semantic segmentation:
- **Class 0:** Non-Forest (soil, rock, urban, grassland, water)
- **Class 1:** Forest (coniferous, broadleaf, mixed canopy cover)
- *(Raw Source Label 0):* Unknown / No-data / Cloud shadow / Outside study boundary

By predicting annual forest masks across a 7-year multi-temporal series (**2014 to 2020**), AI-ForestWatch computes pixel-level difference heatmaps that isolate:
1. **Forest Gain (Afforestation / Reforestation):** Non-forest in $t_1 \rightarrow$ Forest in $t_2$.
2. **Forest Loss (Deforestation / Logging / Wildfires):** Forest in $t_1 \rightarrow$ Non-forest in $t_2$.
3. **Stable Forest / Stable Non-Forest:** Persistent land cover categories.

### 1.2 Core Architectural Principles
The codebase is structured around a modular PyTorch template featuring:
- Strict separation of data loading, model topology, loss formulation, and optimization loops.
- **Fail-closed configuration management:** SHA-256 validated split manifests and input normalization statistics.
- Global, unweighted, unknown-masked metric accumulation preventing batch-averaging bias.
- Fully deterministic execution across multi-spectral (18 bands) and RGB (3 bands) modalities.

---

## 2. Branch History & The Protocol v3 Paradigm Shift

### 2.1 Why is the branch named `feature/amp`?
The branch was originally created to explore **Automatic Mixed Precision (AMP)** (`fp16`/`bf16`) to accelerate training throughput and lower GPU memory consumption. 

However, during rigorous ablation and paper reproduction testing, the engineering team uncovered critical numerical instabilities and stochastic divergence:
- Half-precision (`fp16`) gradients suffered from underflow in subtle spectral band ratios and attention weights.
- Non-deterministic GPU kernels (`torch.backends.cudnn.benchmark = True`, TF32 matmuls) caused metric drift across seeds.
- The repository contained historical evaluation and label-encoding flaws that masked the true model performance.

### 2.2 The Pivot to Protocol v3 (`ai_forestwatch_3seed_fp32_v3`)
Rather than simply enabling AMP, this branch evolved into the **authoritative reference implementation for scientific rigor and reproducibility**. It enforces **Protocol v3**:
1. **Strict FP32 Execution:** `trainer.amp = false`, `trainer.precision = 'fp32'`.
2. **Deterministic Backends:**
   ```python
   torch.backends.cudnn.deterministic = True
   torch.backends.cudnn.benchmark = False
   torch.set_float32_matmul_precision('highest')
   torch.backends.cuda.matmul.allow_tf32 = False
   torch.backends.cudnn.allow_tf32 = False
   ```
3. **Fail-Closed Artifact Panning:** Every configuration must specify the SHA-256 hashes of both its dataset split manifest and its normalization parameters. If a single byte differs, training immediately aborts.
4. **Normalized Shared Preprocessing:** Input normalization is performed in the shared data loader pipeline (with $10\sigma$ outlier clipping), preventing ad-hoc, in-model normalization layer drift.
5. **Gradient Clipping:** Strict norm clipping (`max_norm = 0.5`) across all backbones.
6. **Resume-Safe Early Stopping:** Tracks consecutive non-improvement epochs across checkpoint pauses and crashes.

---

## 3. Critical Bug Fixes & The "Paper Reproduction" Forensic Audit

When studying this codebase, understanding the historical bugs fixed on this branch is essential to avoid reintroducing subtle errors:

```
Historical Bug:
Source Labels: [0: No-Data, 1: Non-Forest, 2: Forest]
Old Mapping: target[target != 0] -= 1
Result:
  0 (No-data)    --> 0 (Non-forest)  <-- CORRUPTED!
  1 (Non-forest) --> 0 (Non-forest)
  2 (Forest)     --> 1 (Forest)

Corrected Protocol v3:
  0 (No-data)    --> -100 (ignore_index, masked from loss & metrics)
  1 (Non-forest) --> 0 (Non-forest)
  2 (Forest)     --> 1 (Forest)
```

### 3.1 Bug 1: The Nodata / Unknown Label Collapse
* **The Glitch:** In older versions of the repository, source target labels were adjusted using `encoded = source.clone(); encoded[encoded != 0] -= 1`. Because label `0` (nodata/background outside the district border) was left untouched, it became label `0`, which was identical to non-forest (`1 - 1 = 0`)! The network was trained to treat satellite boundaries and nodata pixels as non-forest.
* **The Fix:** Implemented [encode_segmentation_target](file:///c:/Users/Huzaifa%20Jawad/projects/personal/RemoteSensing/AI-ForestWatch/AI-ForestWatch/utils/labels.py#L11-L57). When `mask_unknown_labels = True`, label `0` is explicitly encoded as `ignore_index = -100`. All loss functions (`FocalLoss2d`, `CrossEntropyLoss`) and metrics ignore `-100`.

### 3.2 Bug 2: Logits vs. Probabilities in Loss Calculation
* **The Glitch:** In certain historical revisions, softmax probabilities (`probabilities = softmax(logits)`) were passed into `FocalLoss2d`. Because `FocalLoss2d` internally computes `F.log_softmax(inputs)` and `F.softmax(inputs)`, feeding probabilities resulted in calculating $\log(\text{softmax}(\text{softmax}(x)))$, severely dampening gradient magnitudes.
* **The Fix:** Standardized `Trainer._loss_input()` and model forward passes:
  ```python
  out_x, softmaxed = self.model(data)
  # out_x is raw unnormalized logits [N, C, H, W]
  loss = self.criterion(out_x, loss_target)
  ```

### 3.3 Bug 3: Early Stopping Patience Reset & Plateau Glitch
* **The Glitch:** 
  1. If training paused at epoch 30 with 8 epochs without improvement, resuming from `checkpoint-epoch30.pth` reset `not_improved_count = 0`, giving the model another 10 epochs of life.
  2. The improvement condition previously checked `val_loss <= mnt_best`. If validation loss hit a plateau (identical float values), it was marked as an improvement, resetting patience to 0.
* **The Fix:** 
  1. Commit [`0eb3097`](file:///c:/Users/Huzaifa%20Jawad/projects/personal/RemoteSensing/AI-ForestWatch/AI-ForestWatch/base/base_trainer.py#L148) stores `early_stop_not_improved` in the checkpoint dictionary and restores it on resume.
  2. Commit [`e29006a`](file:///c:/Users/Huzaifa%20Jawad/projects/personal/RemoteSensing/AI-ForestWatch/AI-ForestWatch/base/base_trainer.py#L91) enforces strict inequality:
     ```python
     improved = (self.mnt_mode == 'min' and log[self.mnt_metric] < self.mnt_best)
     ```
     Plateaus are counted toward early stopping.

### 3.4 Bug 4: Atomic Checkpointing
* **The Glitch:** Standard `torch.save(state, filepath)` writes directly to the destination path. If a job is preempted or crashes during serialization, the checkpoint file is corrupted, preventing resumption.
* **The Fix:** Implemented `BaseTrainer._atomic_torch_save()` using `tempfile.mkstemp`, `os.fsync`, and atomic `os.replace`.

### 3.5 Bug 5: Evaluation State Mutation
* **The Glitch:** At the end of training, testing the best checkpoint previously loaded `model_best.pth` directly into `self.model`, clobbering the final optimizer, scheduler, and RNG state.
* **The Fix:** `Trainer._final_evaluation()` creates an isolated `copy.deepcopy(self.model)`, evaluates it, captures paper artifacts, and restores the original model and RNG state upon completion.

---

## 4. Data Pipeline & Remote Sensing Feature Engineering

### 4.1 Landsat-8 Imagery & Spectral Index Computation
Landsat-8 captures 11 raw sensor bands. To enhance vegetation discrimination, AI-ForestWatch computes **7 spectral indices** on the fly in [get_indices](file:///c:/Users/Huzaifa%20Jawad/projects/personal/RemoteSensing/AI-ForestWatch/AI-ForestWatch/base/datagen.py#L151-L165):

| Index | Name | Formula | Biophysical Sensitivity |
| :--- | :--- | :--- | :--- |
| **NDVI** | Normalized Difference Veg. Index | $\frac{\text{NIR} - \text{Red}}{\text{NIR} + \text{Red}}$ | Chlorophyll absorption, canopy density |
| **EVI** | Enhanced Vegetation Index | $2.5 \cdot \frac{\text{NIR} - \text{Red}}{\text{NIR} + 6\,\text{Red} - 7.5\,\text{Blue} + 1}$ | Dense canopy without NDVI saturation |
| **SAVI** | Soil-Adjusted Veg. Index | $1.5 \cdot \frac{\text{NIR} - \text{Red}}{\text{NIR} + \text{Red} + 0.5}$ | Minimizes soil brightness influence |
| **MSAVI**| Modified Soil-Adjusted Veg. Index | $\frac{2\,\text{NIR} + 1 - \sqrt{(2\,\text{NIR}+1)^2 - 8(\text{NIR}-\text{Red})}}{2}$ | Dynamic soil background calibration |
| **NDMI** | Normalized Difference Moisture Index | $\frac{\text{NIR} - \text{SWIR1}}{\text{NIR} + \text{SWIR1}}$ | Canopy water content & moisture stress |
| **NBR**  | Normalized Burn Ratio | $\frac{\text{NIR} - \text{SWIR2}}{\text{NIR} + \text{SWIR2}}$ | Fire scars, charcoal, barren burn areas |
| **NBR2** | Normalized Burn Ratio 2 | $\frac{\text{SWIR1} - \text{SWIR2}}{\text{SWIR1} + \text{SWIR2}}$ | Distinguishes dry soil from vegetation regrowth |

#### 18-Band Multispectral Tensor Construction:
$$\text{Bands: } [\underbrace{B_1, B_2, B_3, B_4, B_5, B_6, B_7, B_8, B_9, B_{10}, B_{11}}_{\text{Landsat-8 Raw Bands}}, \underbrace{\text{NDVI}, \text{EVI}, \text{SAVI}, \text{MSAVI}, \text{NDMI}, \text{NBR}, \text{NBR2}}_{\text{Calculated Indices}}]$$

### 4.2 Patching, Striding & RAM Caching
1. **Source Tile Dimensions:** $256 \times 256$ pixels.
2. **Patch Extraction:** Extracted via sliding window at $128 \times 128$.
   - **Training:** Stride = 8 pixels. Yields $(\frac{256 - 128}{8} + 1)^2 = 17 \times 17 = 289$ crops per tile.
   - **Validation/Testing:** Stride = 128 pixels (non-overlapping).
3. **RAM Pre-caching:** [BaseTrainDataset](file:///c:/Users/Huzaifa%20Jawad/projects/personal/RemoteSensing/AI-ForestWatch/AI-ForestWatch/base/base_dataset.py#L72-L81) identifies all unique `.pkl` paths and caches the full arrays into system RAM on initialization. **This provides a ~35x I/O speedup.**

### 4.3 Pinned Artifacts & Outlier Clipping
To guarantee reproducible dataset splits across machines:
- **`split.json`:** Pinned SHA-256 hash `a3e3f43bad7d3d94e17073d0b1581b9c429f3030c707b51fce669793d41ee2f1`. Specifies exact crop tuples: `(file_index, row, col)`.
- **`normalization.json`:** Pinned SHA-256 hash `5835d8c93a1904ebe06d81ce00058d5f23bf3f5bc930d717e4168dabf676f0be`. Mean and standard deviation are computed strictly on valid training pixels (`label_1_or_2_finite_nonzero_training_pixels`).
- **Input Clipping:** 
  $$X_{\text{norm}} = \text{clip}\left(\frac{X - \mu}{\sigma}, -10.0, 10.0\right)$$
  Prevents extreme spectral reflections (e.g., glint or snow) from causing gradient spikes.

---

## 5. Model Architecture Zoo & Consolidation

The codebase consolidates all segmentation models into a clean factory interface ([model/model.py](file:///c:/Users/Huzaifa%20Jawad/projects/personal/RemoteSensing/AI-ForestWatch/AI-ForestWatch/model/model.py)).

### 5.1 The 2x2 Architectural Ablation Matrix
To systematically measure the value of **Multi-Feature Fusion (MFF)** and **Squeeze-and-Excitation (SE)**, the repository defines a complete $2 \times 2$ ablation grid for both U-Net and UNet 3+:

```
                    ┌─────────────────────────┬─────────────────────────┐
                    │       Without SE        │         With SE         │
┌───────────────────┼─────────────────────────┼─────────────────────────┤
│ Without MFF       │ UNet                    │ UNetSE                  │
│                   │ UNet3Plus               │ UNet3PlusSE             │
├───────────────────┼─────────────────────────┼─────────────────────────┤
│ With MFF          │ UNetMFF                 │ UNetMFFSE               │
│                   │ UNet3PlusMFF            │ UNet3PlusMFFSE          │
└───────────────────┴─────────────────────────┴─────────────────────────┘
```

```mermaid
graph TD
    subgraph Core Components
        SE[Squeeze-and-Excitation Block<br/>Channel Attention Reduction=16]
        MFF[Multi-Feature Fusion<br/>Skip Connection Aggregation]
    end

    subgraph Standard U-Net Family
        U1[UNet: Vanilla Baseline]
        U2[UNetSE: Channel Re-weighting]
        U3[UNetMFF: Multi-scale Skips]
        U4[UNetMFFSE: Full Fusion + Attention]
    end

    subgraph UNet 3+ Family
        U3P1[UNet3Plus: Full-scale Skips]
        U3P2[UNet3PlusSE: Full-scale Skips + SE]
        U3P3[UNet3PlusMFF: Full-scale Skips + MFF]
        U3P4[UNet3PlusMFFSE: Full SOTA Hybrid]
    end

    subgraph Vision Transformer
        SF[CustomSegformer: mit-b0..b5<br/>Pretrained ImageNet Encoder + MLP Decoder]
    end
```

### 5.2 Architectural Deep-Dive

#### 1. Standard U-Net (`UNet`, `UNetSE`, `UNetMFF`, `UNetMFFSE`)
* **File:** [model/models/unet.py](file:///c:/Users/Huzaifa%20Jawad/projects/personal/RemoteSensing/AI-ForestWatch/AI-ForestWatch/model/models/unet.py)
* **Topologies:** Supports `ENC_1_DEC_1`, `ENC_2_DEC_2`, `ENC_3_DEC_3`, and default `ENC_4_DEC_4`.
* **Squeeze-and-Excitation (SE):** Computes channel-wise summary statistics via Global Average Pooling, followed by two FC layers ($r=16$) and a Sigmoid gate that scales the channel feature maps. Configurable flags apply SE at the input, encoder stages, bottleneck, and/or decoder stages.
* **Multi-Feature Fusion (MFF):** Instead of simple concatenation across identical spatial levels, MFF pools or upsamples skip features across multiple hierarchy levels, concatenating rich contextual multi-scale cues.

#### 2. UNet 3+ Family (`UNet3Plus`, `UNet3PlusSE`, `UNet3PlusMFF`, `UNet3PlusMFFSE`)
* **File:** [model/models/unet3plus.py](file:///c:/Users/Huzaifa%20Jawad/projects/personal/RemoteSensing/AI-ForestWatch/AI-ForestWatch/model/models/unet3plus.py)
* **Full-Scale Skip Connections:** Every decoder layer receives feature maps from smaller scale encoders (via max pooling), same-scale encoders, and larger scale decoders (via bilinear upsampling).
* Standardizes intermediate feature channels to 64 channels per branch before unified aggregation.

#### 3. Custom SegFormer (`CustomSegformer`)
* **File:** [model/models/segformer.py](file:///c:/Users/Huzaifa%20Jawad/projects/personal/RemoteSensing/AI-ForestWatch/AI-ForestWatch/model/models/segformer.py)
* **Backbone:** Mix Transformer (MiT), e.g., `nvidia/mit-b0` through `nvidia/mit-b5`.
* **Multi-Spectral Adaptation:** When `input_channels = 18`, Hugging Face's pretrained patch embedding projection is automatically reinitialized for 18 channels while the remainder of the self-attention transformer blocks retain ImageNet weights.
* **Decoder:** Lightweight all-MLP decode head upsampled bilinearly to input resolution.

---

## 6. Training Mechanics, Optimization & Reproducibility

### 6.1 Hyperparameter Specifications

| Parameter | U-Net Family (MS / RGB) | Custom SegFormer (MS / RGB) |
| :--- | :--- | :--- |
| **Optimizer** | AdamW (`lr=3e-4`, `weight_decay=1e-4`) | AdamW (`lr=6e-5`, $\beta_1=0.9, \beta_2=0.999$, `weight_decay=0.01`) |
| **Scheduler** | `CosineAnnealingLR` ($T_{\max}=60, \eta_{\min}=10^{-6}$) | `WarmupPolynomialLR` (5% linear warmup, power=1.0) |
| **Loss** | `FocalLoss2d` ($\gamma=2.0$, weights=[10, 10]) | `FocalLoss2d` ($\gamma=2.0$, weights=[10, 10]) |
| **Batch Size**| 32 | 32 |
| **Max Epochs**| 60 | 60 |
| **Early Stop**| 10 epochs non-improvement on `val_loss` | 10 epochs non-improvement on `val_loss` |
| **Grad Clip** | Max Norm = 0.5 | Max Norm = 0.5 |
| **Precision** | Strict FP32 | Strict FP32 |

### 6.2 Loss Formulation: Logits-Space Focal Loss
Satellite forest segmentation suffers from class imbalance in mountainous regions. [FocalLoss2d](file:///c:/Users/Huzaifa%20Jawad/projects/personal/RemoteSensing/AI-ForestWatch/AI-ForestWatch/model/loss.py#L12-L30) down-weights easy non-forest background pixels:

$$\text{FL}(p_t) = -\alpha_t (1 - p_t)^\gamma \log(p_t)$$

Implemented numerically via raw logits with log-sum-exp stabilization:
```python
def forward(self, inputs, targets):
    valid = targets != self.ignore_index
    if not valid.any():
        return inputs.sum() * 0.0
    return self.nll_loss(
        (1 - F.softmax(inputs, dim=1)) ** self.gamma * F.log_softmax(inputs, dim=1),
        targets
    )
```

### 6.3 Checkpoint Management & In-Place Resumption
When training is resumed with `--resume <path>`:
1. `ConfigParser` verifies that the `protocol_id` matches `ai_forestwatch_3seed_fp32_v3`.
2. The trainer detects the original directory, preventing duplicate nested paths.
3. RNG states across Python, NumPy, PyTorch CPU, and CUDA are restored.
4. TensorBoard logs purge future events past `start_epoch`, preventing artifact graph overlaps.
5. Persistent logging continues seamlessly in `training_log.txt`.

---

## 7. Evaluation Protocol & Advanced Segmentation Metrics

AI-ForestWatch rejects naive micro-average metric averaging. Instead, [MaskedSegmentationMetrics](file:///c:/Users/Huzaifa%20Jawad/projects/personal/RemoteSensing/AI-ForestWatch/AI-ForestWatch/model/segmentation_metrics.py#L40-L157) accumulates a **global confusion matrix** across the entire evaluation dataset:

$$\mathbf{C} = \begin{bmatrix} C_{00} & C_{01} \\ C_{10} & C_{11} \end{bmatrix} = \begin{bmatrix} \text{True Non-Forest} & \text{False Forest} \\ \text{False Non-Forest} & \text{True Forest} \end{bmatrix}$$

### 7.1 Calculated Metrics
- **IoU (Intersection-over-Union):**
  $$\text{IoU}_c = \frac{C_{cc}}{\sum_j C_{cj} + \sum_i C_{ic} - C_{cc}}, \quad \text{mIoU} = \frac{\text{IoU}_0 + \text{IoU}_1}{2}$$
- **Dice Coefficient / F1-Score:**
  $$\text{Dice}_c = \frac{2 C_{cc}}{\sum_j C_{cj} + \sum_i C_{ic}}, \quad \text{mDice} = \frac{\text{Dice}_0 + \text{Dice}_1}{2}$$
- **Precision & Recall:** Evaluated globally per class.

### 7.2 Boundary IoU
Standard pixel-level IoU is insensitive to subtle boundary degradation in large contiguous forests. AI-ForestWatch implements **Boundary IoU**:
1. Uses binary morphological erosion with a radius equal to **2% of the image diagonal**:
   $$d = \sqrt{H^2 + W^2}, \quad r = \max(1, \text{round}(0.02 \times d))$$
2. Extracts boundary contours: $B = M \setminus \text{Erode}(M, r)$.
3. Computes intersection and union strictly within the boundary band $B$.
4. **Boundary Guarding:** Pixels within radius $r$ of no-data / image borders are excluded so image edges are never scored as false forest boundaries.

---

## 8. Interpretability & Paper Visualization Suite

The repository contains publication-ready interpretability and figure generation scripts:

### 8.1 Automated Paper Artifacts (`visualisation/paper_artifacts.py`)
Triggered automatically during `evaluate.py` or at the end of `train.py`:
- Saves high-resolution (`250 DPI`) vector PDF and PNG figures.
- Generates 5-column qualitative panels:
  `[Natural Color RGB | Ground Truth | Prediction | Forest Probability Heatmap | Error Map]`
- Error maps use categorical color-coding:
  - **Gray:** True Negative (Non-Forest)
  - **Green:** True Positive (Forest)
  - **Orange:** False Positive (Over-predicted forest)
  - **Red:** False Negative (Missed forest)

### 8.2 Squeeze-and-Excitation Interpretability (`se_feature_analysis.py`)
Contains five dedicated experiments analyzing what SE attention achieves:
1. **Feature Map Visualization:** Pre- vs Post-SE spatial activations.
2. **Channel Redundancy Reduction:** Pearson correlation matrices of feature channels demonstrating decorrelation.
3. **Latent Space Separability:** PCA and t-SNE projections with Silhouette score quantification.
4. **Scene Improvement Maps:** Highlights spatial zones where SE corrected false positives/negatives.
5. **Channel Weight Profiling:** Identifies which spectral bands (e.g., NDVI vs SWIR2) are amplified or suppressed.

---

## 9. District-Scale Inference & Temporal Change Detection

To process real-world geographic regions beyond $128 \times 128$ crops, [inference.py](file:///c:/Users/Huzaifa%20Jawad/projects/personal/RemoteSensing/AI-ForestWatch/AI-ForestWatch/inference.py) handles full-scene GeoTIFFs:

```mermaid
sequenceDiagram
    participant GTiff as Landsat-8 GeoTIFF
    participant Shape as District Shapefile
    participant Pipeline as Landsat8InferenceDataLoader
    participant Model as Trained Checkpoint
    participant Map as Output Change Map

    GTiff->>Pipeline: Read raw bands (1..11)
    Shape->>Pipeline: Rasterize & clip boundary mask
    Pipeline->>Pipeline: Compute 7 indices (18 bands total)
    Pipeline->>Pipeline: Pad & slice into 128x128 sliding crops
    Pipeline->>Model: Batch forward pass (FP32)
    Model->>Pipeline: Softmax probabilities & argmax
    Pipeline->>Map: Stitch back to full geographic dimensions
    Map->>Map: Compare Year A vs Year B (Gain/Loss Heatmap)
```

Change Detection Encoding:
- **Pixel = +1:** Forest Gain (Non-Forest in 2014 $\rightarrow$ Forest in 2020) — Colored Green
- **Pixel = -1:** Forest Loss (Forest in 2014 $\rightarrow$ Non-Forest in 2020) — Colored Red
- **Pixel = 0:** Stable land cover

---

## 10. Developer Runbook & CLI Workflows

### 10.1 Environment Setup

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt
```

### 10.2 Training Models

All production runs use configs in `config/protocol_v3/`. Never use root-level legacy configs.

```powershell
# Train standard UNet on 18-band Multispectral data (Seed 42)
python train.py --config config/protocol_v3/UNet_MS.json --epochs 60 --seed 42 --run_id unet_ms_s42

# Train UNet with Squeeze-and-Excitation (SE)
python train.py --config config/protocol_v3/UNetSE_MS.json --epochs 60 --seed 42 --run_id unet_se_ms_s42

# Train Custom SegFormer on RGB bands (Bands 4, 3, 2)
python train.py --config config/protocol_v3/CustomSegformer_RGB.json --epochs 60 --seed 42 --run_id segformer_rgb_s42
```

### 10.3 Resuming Interrupted Training

Resumption is fully in-place and preserves early stopping patience and RNG streams:

```powershell
python train.py --resume saved/experiments_3seeds/models/Landsat8_UNet_MS_v3/UNet/unet_ms_s42/model_last.pth
```

### 10.4 Standalone Evaluation

Evaluate a saved checkpoint against the frozen test split:

```powershell
python evaluate.py `
  -c saved/experiments_3seeds/models/Landsat8_UNet_MS_v3/UNet/unet_ms_s42/config.json `
  -m saved/experiments_3seeds/models/Landsat8_UNet_MS_v3/UNet/unet_ms_s42/model_best.pth
```

### 10.5 Running Feature-Centric SE Interpretability

```powershell
python se_feature_analysis.py `
  -c saved/experiments_3seeds/models/Landsat8_UNetSE_MS_v3/UNetSE/unet_se_ms_s42/config.json `
  -m saved/experiments_3seeds/models/Landsat8_UNetSE_MS_v3/UNetSE/unet_se_ms_s42/model_best.pth `
  -o se_feature_analysis_results
```

### 10.6 District Change Detection Inference

```powershell
python inference.py `
  -c saved/experiments_3seeds/models/Landsat8_UNet_MS_v3/UNet/unet_ms_s42/config.json `
  -r saved/experiments_3seeds/models/Landsat8_UNet_MS_v3/UNet/unet_ms_s42/model_best.pth `
  -d battagram abbottabad `
  -y 2015 2020
```

### 10.7 Launching TensorBoard

```powershell
tensorboard --logdir saved/experiments_3seeds/models/
```

---

## 11. Repository Architecture Map & Code Tour

```
AI-ForestWatch/
├── config/
│   ├── protocol_v3/                    # Authoritative Protocol v3 configurations
│   │   ├── artifacts/
│   │   │   └── small/                  # Frozen split.json & normalization.json
│   │   ├── UNet_MS.json                # Multispectral 18-band configs
│   │   ├── UNet_RGB.json               # 3-band RGB configs
│   │   ├── UNet3PlusMFFSE_MS.json      # SOTA hybrid model config
│   │   └── CustomSegformer_MS.json     # Transformer baseline config
│   └── README.md                       # Protocol v3 configuration guide
├── base/
│   ├── base_data_loader.py             # PyTorch DataLoader wrapper with split logic
│   ├── base_dataset.py                 # RAM-cached BaseTrainDataset & BaseInferenceDataset
│   ├── base_model.py                   # Abstract nn.Module base with parameter counter
│   ├── base_trainer.py                 # Robust training loop, atomic saves, plateau early stop
│   └── datagen.py                      # GDAL tile slicing, 7 spectral index formulas
├── data_loader/
│   └── data_loaders.py                 # Landsat8TrainDataLoader (v3 pinned manifest loader)
├── model/
│   ├── __init__.py                     # Clean model exports
│   ├── model.py                        # Model registry and check_model dispatcher
│   ├── loss.py                         # FocalLoss2d (logits-based, ignore_index=-100)
│   ├── metric.py                       # Metric adapters (legacy names)
│   ├── segmentation_metrics.py         # MaskedSegmentationMetrics & Boundary IoU
│   └── models/
│       ├── unet.py                     # Consolidated UNet, UNetSE, UNetMFF
│       ├── unet3plus.py                # UNet 3+ implementation
│       ├── unet_mff_se.py              # Combined UNet-MFF-SE
│       ├── unet3plus_mff_se.py         # Combined UNet3Plus-MFF-SE
│       ├── segformer.py                # Pretrained MiT HuggingFace adapter
│       └── se_blocks.py                # Squeeze-and-Excitation & MFF blocks
├── trainer/
│   └── trainer.py                      # Subclassed Trainer: metrics, TB logging, FP32 enforcement
├── utils/
│   ├── training_protocol.py            # Strict validation: SHA-256 checks, protocol guards
│   ├── labels.py                       # Unknown label masking: [0, 1, 2] -> [-100, 0, 1]
│   ├── precision.py                    # FP32/AMP precision resolver policy
│   ├── lr_scheduler.py                 # WarmupPolynomialLR for SegFormer
│   └── util.py                         # JSON I/O, MetricTracker, prepare_device
├── visualisation/
│   ├── paper_artifacts.py              # Auto qualitative panels, error maps, vector PDFs
│   ├── qa_generate.py                  # Batch QA visualization generator
│   └── test_visualize.py               # Visual verification of test patches
├── train.py                            # Main training entry point
├── evaluate.py                         # Standalone test split evaluation entry point
├── inference.py                        # District-scale temporal change detection entry point
├── se_feature_analysis.py              # 5-experiment SE interpretability suite
└── requirements.txt                    # Python environment dependencies
```

---

## 12. Gotchas, Invariants & Troubleshooting FAQ

### Q1: Why does `train.py` crash with `ValueError: v3 requires strict FP32`?
**A:** `utils/training_protocol.py` validates every training run against the Protocol v3 standard. If `trainer.amp` is `true` or `trainer.precision` is not `'fp32'`, training is intentionally aborted. Scientific reproduction demands deterministic FP32 arithmetic.

### Q2: Why is `ignore_index` hardcoded to `-100`?
**A:** PyTorch's native `nn.CrossEntropyLoss` and `nn.NLLLoss` use `-100` as their default ignore sentinel. The masking protocol encodes source label `0` (nodata) as `-100`, ensuring it produces exactly zero gradient and is omitted from all metric confusion matrices.

### Q3: How does RAM caching affect system memory?
**A:** `BaseTrainDataset` pre-loads the training `.pkl` files into RAM on startup. For the standard dataset, this requires **~4 to 6 GB of free system RAM**. If training on a constrained machine, ensure sufficient swap space is configured.

### Q4: Can I resume training with a different learning rate or batch size?
**A:** Yes, CLI overrides such as `--lr 1e-4` or `--bs 16` are allowed. However, changing structural parameters like `arch`, `loss`, `split_manifest_sha256`, or `mask_unknown_labels` will trigger a resume assertion error in `assert_resume_compatible`.

### Q5: How do I verify that my checkpoint is valid before running a long job?
**A:** Run `python evaluate.py -c <path_to_config.json> -m <path_to_model_best.pth>`. If it evaluates without errors and produces valid metrics, your environment and checkpoint weights are verified.

---

*(End of Onboarding Guide)*
