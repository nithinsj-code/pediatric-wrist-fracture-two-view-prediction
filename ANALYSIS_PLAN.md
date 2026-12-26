# Pre-Specified Analysis Plan

> **Status:** Locked **before** any model training begins (Phase 3).  
> **Notice:** Research prototype only — not a medical device, not for clinical diagnosis.

## 1. Research Question

Does a neural network that **learns to combine** frontal (AP) and lateral pediatric wrist X-rays detect fractures on first-visit studies better than:
1. a **single-view** model, or
2. a **fixed combination** (mean or max) of single-view scores?

A **"no"** (no statistically supported improvement) is a valid scientific result.

---

## 2. Frozen Cohort & Splits (from Phase 1 Audit)

Source dataset: **GRAZPEDWRI-DX** (`/kaggle/input/datasets/jasonroggy/grazpedwri-dx`), verified in Phase 1:
- **20,327** images and CSV rows across **6,091** unique patients (`0` blank IDs, `0` duplicate filestems, `0` CSV↔image mismatches, `0` exact duplicate files).
- **Strong confounding confirmed**: `cast=1` is `5,539 / 5,776` (95.9%) fracture-positive and follow-ups (`initial_exam` blank) are `8,985 / 9,466` (94.9%) fracture-positive, motivating strict first-visit, cast-free evaluation.
- **Frozen patient-level split** (`data/splits.csv`, seed `42`, stratified by patient-level ever-fracture):
  - `train`: **4,263** patients (70.0%, 58.9% any fracture)
  - `val`: **914** patients (15.0%, 59.0% any fracture)
  - `test`: **914** patients (15.0%, 58.9% any fracture)
- **Frozen primary study cohort** (`data/studies.csv`, one row per `(patient_id, study_number, laterality)` with `initial_exam=1`, both AP & lateral, no `diagnosis_uncertain`, no `cast`; first by `filestem` on ties):
  - `train`: **3,344** studies (`1,579` fracture, 47.2%)
  - `val`: **720** studies (`348` fracture, 48.3%)
  - `test`: **696** studies (`336` fracture, 48.3%)
  - **Total**: **4,760** first-visit AP+lateral studies.
- **View-label disagreement** (across all 4,760 studies): **408 (8.57%)** — AP-only: `54`, lateral-only: `354`, both views: `1,855`.

All models are evaluated on the **exact same** first-visit `val` (720) and `test` (696) studies.

---

## 3. Preprocessing & Augmentation (Verified in Phase 2)

- All **9,520 / 9,520** first-visit images verified true 16-bit (`I;16/uint16`), preserved as `float32` in `[0, 1]` without 8-bit clipping (all 9,520 retained `>256` unique intensity levels; max `41,714`).
- Aspect-ratio-preserving letterbox resize to `384×384` (zero-padded), cached lossless as `uint16` `.npy` in `/kaggle/temp/img_cache` (`2,678.66 MB`).
- Repeated to 3 channels and normalized with ImageNet mean/std.
- **Train-only augmentations**: rotation `±10°`, shift `±5%`, brightness `±0.10`, contrast `±0.10`. **No flips** (horizontal or vertical).

---

## 4. Models (Seeds `1, 2, 3`)

All models use **DenseNet121** (ImageNet-pretrained), mixed precision on T4 GPU, early stopping on **val study-level AUROC**, and resumable per-epoch checkpoints (clean stop before 11 hours). Before full training, each model must pass a **32-sample overfit sanity check**.

| Model | Description | Training Data | Training Label | Study-Level Score |
|---|---|---|---|---|
| **A (Single view)** | DenseNet121 | Individual AP and lateral images of first-visit `train` studies | Each image's own `fracture_visible` | Reported separately for AP (`A_ap`) and lateral (`A_lat`). Primary comparator `A` is the stronger view selected on `val`. |
| **B (Fixed combination)** | No extra training | Reuses Model A's per-view predictions | — | `mean(p_ap, p_lat)` and `max(p_ap, p_lat)`. The better combiner is selected on `val` study-level AUROC and frozen before Phase 7. |
| **C (Learned fusion)** | Shared-weight DenseNet121 encoder; concatenate AP & lateral pooled feature vectors; small classifier head | Paired AP+lateral first-visit `train` studies | Study label (`1` if either view has `fracture_visible=1`) | Learned head output probability. |

### Phase 5 Training-Data Comparison (Sensitivity Experiment)
- Retrain **A** and **C** (3 seeds each) using **all** `train`-patient exams (including follow-ups and casts; paired AP+lateral for C).
- Evaluate on the **same** first-visit `val` studies (720 studies) to measure the impact of adding confounded/follow-up training data.

---

## 5. Metrics

- **Primary metric**: Study-level **AUROC** (reported as mean and spread/SD over seeds `1, 2, 3`).
- **Secondary metrics** (reported in Phase 7 with val-frozen temperature and threshold):
  - **Sensitivity** and **specificity**
  - **Confusion matrix** (TP, FP, TN, FN)
  - **Brier score** (after temperature scaling fitted on `val`)
  - **Review-band coverage** and **error-capture rate** for the `"needs review"` band defined around the `val` threshold targeting **≥0.95 sensitivity**

---

## 6. Pre-Specified Comparisons & Rule for Claiming Improvement

All primary hypothesis comparisons are evaluated **once** on the held-out **test** set (`696` studies across `val`/`test`-disjoint patients) after freezing all models, the combiner choice (`mean` vs `max`), temperature, and decision thresholds on `val`.

- **Paired comparisons**:
  1. `C − A` (learned two-view fusion minus val-selected best single view; `C − A_ap` and `C − A_lat` also reported for transparency)
  2. `C − B` (learned two-view fusion minus val-selected fixed combination)
- **Uncertainty estimation**: **Patient-level bootstrap** (2,000 resamples with replacement grouped by `patient_id`, retaining all studies of each sampled patient) to compute 95% confidence intervals (2.5th and 97.5th percentiles) for each metric and for paired differences.
  - Seed-averaged study probabilities are used for the primary paired bootstrap difference, alongside per-seed results (mean and spread across seeds `1, 2, 3`).
- **Rule for claiming improvement**:
  > An improvement of `C` over comparator `X` (`A` or `B`) is claimed **if and only if the 95% patient-level bootstrap CI of the paired study-level AUROC difference (`C − X`) lies strictly above zero** (`CI_low > 0`).
  >
  > If the 95% CI includes or lies below zero, the conclusion is **"no statistically supported improvement."**

No post-hoc model tuning, threshold changes, or re-testing will be performed after Phase 7 runs.

---

## 7. Pre-Specified Subgroups (Descriptive on Test Set)

Reported descriptively with counts and AUROC (and CIs where sample size allows):
1. **Age band**: `<5 years`, `5–10 years`, `>10 years`
2. **Sex** (`gender`): `F`, `M` (and `O` reported separately if present)
3. **Metal**: `metal == 1` vs `metal == 0`
4. **View disagreement** (exploratory descriptive): concordant vs AP-only vs lateral-only fracture studies

---

## 8. Phase 6 Validation Checks (on `val` Only)

Before Phase 7 test evaluation:
1. **Localization**: Grad-CAM heatmaps for both AP and lateral views; share of heatmap peaks inside annotated fracture bounding boxes.
2. **Shortcut check (side markers)**: Mask `"text"` annotation boxes and measure score change; compare against masking random areas of equal size. (Annotation class mapping verified first from `folder_structure/yolov5/labels`.)
3. **Calibration**: Fit temperature scaling on `val`; report reliability diagram and Brier score before/after.
4. **Operating point**: Select threshold achieving **≥0.95 sensitivity** on `val`, and define a `"needs review"` uncertainty band; report band size and share of errors captured.

---

## 9. Limitations (Pre-Acknowledged)

- Single-hospital dataset (GRAZPEDWRI-DX); **no external validation**.
- Ground-truth labels are taken from the dataset as published and **not independently re-checked** by us.
- Research prototype only; **not** validated or approved for clinical diagnosis.
