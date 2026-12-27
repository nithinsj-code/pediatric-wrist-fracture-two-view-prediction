# Two-View Fracture Detection on First-Visit Pediatric Wrist X-Rays

> **Disclaimer:** **Research use only, not for diagnosis.** This repository is a research prototype, not a medical device.

A reproducible, pre-registered study investigating whether a neural network that **learns to fuse** frontal (AP) and lateral pediatric wrist X-rays outperforms a single view or a simple fixed combination (`mean` / `max`) of single-view scores on the **GRAZPEDWRI-DX** dataset.

---

## TL;DR — Key Finding

**Does learned two-view fusion beat a single view or simple score averaging?**  
**No.** On the locked held-out test set (**696 first-visit studies, 636 patients**), learned fusion (**Model C**) showed **no statistically supported improvement** over either the validation-selected single lateral view (**`A_lat`**) or the validation-selected fixed combination (**`B_mean`**):

| Comparison (Seed-Averaged Test AUROC) | Difference | 95% Patient-Level Bootstrap CI | Claim Improvement (`CI_low > 0`)? |
|---|---:|---:|:---:|
| `C − A_lat` *(selected single view)* | `−0.0002` | `[−0.0089, +0.0081]` | **No** |
| `C − B_mean` *(selected fixed combo)* | `−0.0027` | `[−0.0089, +0.0034]` | **No** |
| `C − B_max` | `−0.0037` | `[−0.0104, +0.0028]` | **No** |
| `C − A_ap` *(vs AP alone)* | **`+0.0228`** | **`[+0.0106, +0.0352]`** | **Yes** |

**What does work best?**
- Adding the **lateral view** matters enormously over **AP alone** (`A_ap = 0.9528` → `A_lat = 0.9759`), directly reflecting the dataset's asymmetric view disagreement (`54` AP-only vs `354` lateral-only fractures).
- A **simple fixed combination** of single-view scores (**`B_mean`: AUROC `0.9783`, Brier `0.0431`, specificity `0.9361`**; **`B_max`: AUROC `0.9794`**) matched or slightly outperformed learned fusion (**`C`: AUROC `0.9757`**) with zero extra fusion parameters.
- A **"no"** is a valid and useful scientific finding: before deploying complex multi-view fusion architectures, always benchmark against strong single-view baselines and simple score pooling.

---

## Project Pipeline

```mermaid
flowchart LR
    P1["Phase 1\nAudit & Frozen Split\n(4,760 studies)"] --> P2["Phase 2\n16-bit Letterbox Cache\n(384x384, no flips)"]
    P2 --> P3["Phase 3\nLocked Analysis Plan\n(ANALYSIS_PLAN.md)"]
    P3 --> P4["Phase 4\nFirst-Visit Models\nA / B / C (3 seeds)"]
    P4 --> P5["Phase 5\nAll-Exams Training\nA / C (3 seeds)"]
    P5 --> P6["Phase 6\nVal Checks\nGrad-CAM, Text Mask,\nCalibration & Band"]
    P6 --> P7["Phase 7\nOne-Shot Locked Test\n(696 studies)"]
    P7 --> P8["Phase 8\nLocal Demo\nFastAPI + Next.js"]
```

---

## Why This Study Design Matters

During the **Phase 1 audit** of GRAZPEDWRI-DX (`20,327` images, `6,091` patients), we confirmed two major potential confounders:
1. **Casts & follow-ups are overwhelmingly fracture-positive**:
   - `cast=1`: **`5,539 / 5,776` (95.9%)** fracture-positive
   - Follow-ups (`initial_exam` blank): **`8,985 / 9,466` (94.9%)** fracture-positive
   - First-visit (`initial_exam=1`): **`4,565 / 10,861` (42.0%)** fracture-positive
   - Evaluating on all exams would let a model cheat by detecting casts rather than fractures. Therefore, **all validation and test evaluations use strictly cast-free, certain, first-visit AP+lateral studies**.
2. **Real AP vs lateral disagreement (`8.57%`)**:
   - Across `4,760` kept first-visit studies, **`408` (8.57%)** had a fracture visible on only one view — **`54` AP-only** vs **`354` lateral-only** (`1,855` visible on both).

### Data Integrity & Frozen Splits (`data/`)
Verified with [src/audit.py](file:///n:/Projects/Z-Alchemists/Pediatric-Fracture-Prediction/src/audit.py):
- `0` blank `patient_id`, `0` duplicate `filestem`, `0` CSV↔image mismatches, `0` exact duplicate files (SHA-256).
- **Patient-level stratified 70/15/15 split** (`data/splits.csv`, seed `42`):
  - `train`: `4,263` patients (58.9% any fracture)
  - `val`: `914` patients (59.0%)
  - `test`: `914` patients (58.9%)
- **First-visit study funnel** (`data/studies.csv`):
  - `10,842` unique `(patient_id, study_number, laterality)`
  - `−5,039` not `initial_exam=1` → `−793` missing AP or lateral → `−248` `diagnosis_uncertain=1` → `−2` `cast=1`
  - **`4,760` kept studies**: `train` **3,344** (`47.2%` pos), `val` **720** (`48.3%` pos), `test` **696** (`48.3%` pos, `636` patients).

### 16-Bit Preprocessing (Phase 2)
Verified with [src/data.py](file:///n:/Projects/Z-Alchemists/Pediatric-Fracture-Prediction/src/data.py):
- All **`9,520 / 9,520`** first-visit images confirmed true **16-bit (`I;16/uint16`)**.
- Converted to `float32 [0, 1]` **without 8-bit clipping** (all `9,520` kept `>256` unique intensity levels; max `41,714`).
- Resized with aspect-ratio-preserving zero-padding (**letterbox `384×384`**), cached lossless as `uint16` `.npy` in `/kaggle/temp/img_cache` (`2,678.66 MB`).
- Repeated to 3 channels and normalized with ImageNet mean/std.
- **Train-only augmentations**: rotation `±10°`, shift `±5%`, brightness `±0.10`, contrast `±0.10`. **No flips.**

---

## Models Compared (DenseNet121, ImageNet-Pretrained, Seeds `1, 2, 3`)

| Model | Architecture | Training Target | Study-Level Score |
|---|---|---|---|
| **`A_ap` / `A_lat`** | Single-view DenseNet121 (`Dropout 0.2`) | Individual images, image-level `fracture_visible` | Per-view probability (`A_lat` selected on `val`) |
| **`B_mean` / `B_max`** | No extra training | Reuses Model A's AP & lateral predictions | `mean(p_ap, p_lat)` or `max(p_ap, p_lat)` (`B_mean` selected on `val`) |
| **`C` (learned fusion)** | Shared DenseNet121 encoder; concat AP+LAT `1024`-d embeddings → `256`-d MLP (`Dropout 0.3`) | Paired AP+lateral studies, study-level label (`1` if either view positive) | Learned classifier output probability |

All models passed a **32-sample overfit sanity check** before full training (`Model A: loss=0.0163, acc=1.000, AUROC=1.0000`; `Model C: loss=0.0197, acc=0.969, AUROC=1.0000`).

---

## Results

### Validation: Phase 4 vs Phase 5 (720 First-Visit Val Studies)

Phase 5 retrains Models A & C using **all `train`-patient exams** (`14,332` views / `4,126` cast for A; `6,553` pairs / `1,862` cast for C) while still evaluating on the **exact same 720 cast-free first-visit `val` studies**.

| Model | Phase 4 (first-visit train only) | Phase 5 (all train exams) | Delta (`P5 − P4`) |
|---|---:|---:|---:|
| `A_ap` | 0.9328 ± 0.0152 | **0.9388 ± 0.0050** | `+0.0060` |
| `A_lat` | 0.9733 ± 0.0029 | **0.9751 ± 0.0020** | `+0.0018` |
| `B_mean` | 0.9738 ± 0.0043 | **0.9773 ± 0.0025** | `+0.0035` |
| `B_max` | 0.9744 ± 0.0032 | **0.9773 ± 0.0033** | `+0.0029` |
| `C` (learned fusion) | 0.9730 ± 0.0010 | **0.9747 ± 0.0007** | `+0.0017` |

Every model improved and became more stable across seeds when trained on all `train`-patient exams.

### Validation Quality Checks (Phase 6)

- **Localization (Grad-CAM peak inside annotated `fracture` box, class `3`, Model A seed 1)**:
  - AP: `139 / 298` (**46.6%**) · LAT: `181 / 339` (**53.4%**) · Overall: `320 / 637` (**50.2%**)
- **Side-marker shortcut check (masking `"text"` class `8` boxes vs equal-area random boxes, `1,433` val images)**:
  - Masking `"text"` boxes: `mean |Δ| = 0.0065` (`median = 0.0004`, signed `+0.00015`)
  - Masking equal-area **random** boxes: `mean |Δ| = 0.0465` (`median = 0.0013`, signed `+0.0340`) — **~7× larger**
  - *No evidence that the model relies on side-marker text as a shortcut.*
- **Temperature scaling & operating thresholds (frozen on `val` before Phase 7)**:
  - `A_lat`: `T=1.009`, Brier `0.0464 → 0.0464`, `thr95=0.305`, review band `[0.305, 0.573]`
  - `B_mean`: `T=0.589`, Brier **`0.0491 → 0.0425`**, `thr95=0.263`, review band `[0.263, 0.320]`
  - `C`: `T=0.674`, Brier **`0.0447 → 0.0425`**, `thr95=0.205`, review band `[0.205, 0.406]`

### Final Held-Out Test Set (Phase 7 — Run Once, Locked, `696` Studies / `636` Patients)

| Model | Seeds AUROC (mean ± std) | Ens AUROC `[95% CI]` | Ens Sens `[95% CI]` | Ens Spec `[95% CI]` | Ens Brier `[95% CI]` | CM (TP/FP/TN/FN) | Review Band |
|---|---|---|---|---|---|---|---|
| `A_ap` *(uncal)* | 0.9447 ± 0.0036 | 0.9528 `[0.9353, 0.9691]` | 0.8423 `[0.8031, 0.8813]` | 0.9694 `[0.9511, 0.9858]` | 0.0702 `[0.0560, 0.0851]` | 283 / 11 / 349 / 53 | — |
| `A_lat` *(frozen cal)* | 0.9712 ± 0.0025 | 0.9759 `[0.9634, 0.9858]` | 0.9405 `[0.9124, 0.9648]` | 0.8861 `[0.8516, 0.9184]` | 0.0515 `[0.0388, 0.0657]` | 316 / 41 / 319 / 20 | 28/696 (4.0%), 24/61 errs (39.3%) |
| **`B_mean`** *(frozen cal)* | 0.9739 ± 0.0023 | **0.9783** `[0.9667, 0.9881]` | 0.9464 `[0.9205, 0.9691]` | **0.9361** `[0.9114, 0.9600]` | **0.0431** `[0.0322, 0.0554]` | 318 / 23 / 337 / 18 | 6/696 (0.9%), 5/41 errs (12.2%) |
| `B_max` *(uncal)* | 0.9744 ± 0.0022 | **0.9794** `[0.9682, 0.9887]` | 0.9494 `[0.9246, 0.9699]` | 0.9278 `[0.8991, 0.9545]` | 0.0554 `[0.0451, 0.0672]` | 319 / 26 / 334 / 17 | — |
| `C` *(frozen cal)* | 0.9710 ± 0.0018 | 0.9757 `[0.9627, 0.9866]` | 0.9435 `[0.9172, 0.9670]` | 0.9083 `[0.8783, 0.9373]` | 0.0435 `[0.0316, 0.0566]` | 317 / 33 / 327 / 19 | 21/696 (3.0%), 17/52 errs (32.7%) |

### Subgroups on Test (Seed-Averaged AUROC)

| Factor | Subgroup | `n` | `n_pos` | `A_lat` | `B_mean` | `C` |
|---|---|---:|---:|---:|---:|---:|
| Age band | `<5` | 52 | 34 | 0.9592 | 0.9739 | 0.9804 |
| Age band | `5-10` | 206 | 132 | 0.9885 | 0.9929 | 0.9838 |
| Age band | `>10` | 438 | 170 | 0.9676 | 0.9675 | 0.9683 |
| Sex | `F` | 348 | 148 | 0.9916 | 0.9906 | 0.9871 |
| Sex | `M` | 348 | 188 | 0.9580 | 0.9655 | 0.9641 |
| Metal | `metal=0` | 695 | 336 | 0.9762 | 0.9789 | 0.9758 |
| Metal | `metal=1` | 1 | 0 | NaN | NaN | NaN |
| View agreement | `concordant` | 639 | 279 | 0.9939 | 0.9956 | 0.9960 |
| View agreement | `AP_only` | 12 | 12 | NaN | NaN | NaN |
| View agreement | `LAT_only` | 45 | 45 | NaN | NaN | NaN |

---

## Repository Structure

```text
Pediatric-Fracture-Prediction/
├── ANALYSIS_PLAN.md         # Pre-specified plan locked before any training (Phase 3)
├── config.json              # Single config file (paths, seeds, splits, hyperparams)
├── requirements.txt         # Extra pinned packages outside Kaggle's PyTorch stack
├── data/
│   ├── splits.csv           # Frozen 70/15/15 patient-level split
│   └── studies.csv          # Frozen 4,760 first-visit AP+lateral studies
├── src/
│   ├── config.py            # Config loader & /kaggle/input auto-discovery
│   ├── audit.py             # Phase 1: integrity checks, cross-tables, splits & studies
│   ├── data.py              # Phase 2: 16-bit letterbox cache, non-flip aug, PyTorch datasets
│   ├── metrics.py           # AUROC, Model B combiners, paired patient bootstrap CIs
│   ├── models.py            # DenseNet121 SingleViewNet (A) & TwoViewFusionNet (C)
│   ├── train.py             # Phase 4: resumable AMP training & 32-sample overfit check
│   ├── train_all_exams.py   # Phase 5: all train-patient exams comparison
│   ├── calibration.py       # Temperature scaling, Brier/ECE, thr95 & needs-review band
│   ├── checks_val.py        # Phase 6: annotation inspection, Grad-CAM, text masking
│   └── eval_test.py         # Phase 7: locked one-shot test evaluation & subgroups
├── demo/
│   ├── backend/main.py      # Phase 8: FastAPI server (in-memory only, rejects non-images)
│   └── frontend/            # Phase 8: Next.js UI (drag-drop upload, gauge, Grad-CAM)
└── tests/                   # 25 unit tests runnable locally without GPU or dataset
```

---

## Reproducing on Kaggle (Tesla T4 GPU, Internet ON)

1. Attach **GRAZPEDWRI-DX** (`/kaggle/input/datasets/jasonroggy/grazpedwri-dx`).
2. Clone this repo in Kaggle and run each phase in order:
   ```bash
   # Phase 1: audit & frozen splits (already committed in data/)
   python -m src.audit --data /kaggle/input/datasets/jasonroggy/grazpedwri-dx --out /kaggle/working/audit --seed 42

   # Phase 2: 16-bit cache & paired sample grids
   python -m src.data --data /kaggle/input/datasets/jasonroggy/grazpedwri-dx --out /kaggle/working/phase2 --cache /kaggle/temp/img_cache --seed 42

   # Phase 4: 32-sample overfit check + first-visit models (seeds 1,2,3)
   python -m src.train --data /kaggle/input/datasets/jasonroggy/grazpedwri-dx --out /kaggle/working/phase4_overfit --cache /kaggle/temp/img_cache --seed 1 --overfit-test
   python -m src.train --data /kaggle/input/datasets/jasonroggy/grazpedwri-dx --out /kaggle/working/phase4 --cache /kaggle/temp/img_cache --seeds 1,2,3 --model all

   # Phase 5: all train-patient exams (seeds 1,2,3)
   python -m src.train_all_exams --data /kaggle/input/datasets/jasonroggy/grazpedwri-dx --out /kaggle/working/phase5 --cache /kaggle/temp/img_cache --seeds 1,2,3 --model all

   # Phase 6: val checks & frozen calibration
   python -m src.checks_val --data /kaggle/input/datasets/jasonroggy/grazpedwri-dx --models-dir /kaggle/working/phase5 --out /kaggle/working/phase6 --cache /kaggle/temp/img_cache --seed 1 --seeds 1,2,3

   # Phase 7: one-shot final test (creates PHASE7_LOCKED.json)
   python -m src.eval_test --data /kaggle/input/datasets/jasonroggy/grazpedwri-dx --models-dir /kaggle/working/phase5 --calibration /kaggle/working/phase6/frozen_val_calibration.json --out /kaggle/working/phase7 --cache /kaggle/temp/img_cache --seeds 1,2,3
   ```

Run all local unit tests (no dataset or GPU required):
```bash
python -m pytest -v
```

---

## Running the Local Demo (Phase 8)

Download `demo_bundle/` from Kaggle Output (`model_A_seed1.pt` and `frozen_val_calibration.json`) into `<repo_root>/demo_bundle/` (ignored by git).

**Terminal 1 — FastAPI Backend:**
```bash
cd demo/backend
pip install -r requirements.txt
uvicorn main:app --host 127.0.0.1 --port 8000
```

**Terminal 2 — Next.js Frontend:**
```bash
cd demo/frontend
npm install
npm run dev
```

Open **http://localhost:3000** and upload a frontal (AP) and lateral wrist radiograph:
- **In-memory only**: uploads are never written to disk.
- **Input validation**: rejects non-image files (`.txt`, `.pdf`, etc.), strongly colored RGB photos, and bright white document scans with HTTP `400`. *(Note: a lightweight heuristic guard cannot catch every out-of-distribution image such as dimly lit grayscale photos of non-radiographs.)*
- **Always displayed**: **"Research use only, not for diagnosis"**.

---

## Dataset Citation & License

- **GRAZPEDWRI-DX**: Nagy, E., Janisch, M., Hržić, F., Sorantin, E., & Tschauner, S. (2022). *A pediatric wrist trauma X-ray dataset (GRAZPEDWRI-DX) for machine learning.* Scientific Data, 9(1), 222. https://doi.org/10.1038/s41597-022-01328-z
- **License**: Released under Creative Commons Attribution 4.0 International (**CC BY 4.0**). Verify exact terms on the Kaggle dataset page / original Figshare repository before redistribution.

---

## Limitations

- **Single hospital**: All radiographs come from one pediatric trauma center (Medical University of Graz, Austria).
- **No external validation**: Generalization to other hospitals, X-ray scanners, or populations is unmeasured.
- **Labels not re-checked**: Ground-truth fracture labels and bounding boxes are used as published in GRAZPEDWRI-DX and were **not** independently re-reviewed by radiologists.
- **Out-of-distribution inputs**: The demo's lightweight image guard cannot reliably reject every non-wrist or dimly lit non-radiograph photo.
- **Research prototype only**: Not cleared, approved, or validated for clinical diagnosis or patient care.
