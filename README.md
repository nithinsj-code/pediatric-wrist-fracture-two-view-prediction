# Two-View Fracture Detection on First-Visit Pediatric Wrist X-Rays

> **Disclaimer:** **Research use only, not for diagnosis.** This repository is a research prototype, not a medical device.

## Research Question

Does a model that **learns to combine** frontal (AP) and lateral pediatric wrist X-rays detect fractures on first-visit studies better than a single view, or a simple fixed combination (`mean` / `max`) of single-view scores?

### Short Answer: **No.**
On the frozen held-out test set (**696 first-visit studies, 636 patients**), learned two-view fusion (**Model C**) showed **no statistically supported improvement** over either the val-selected single lateral view (**`A_lat`**) or the val-selected fixed combination (**`B_mean`**):
- **`C − A_lat`**: **`−0.0002`**, 95% patient-level bootstrap CI **`[−0.0089, +0.0081]`** *(crosses zero)*
- **`C − B_mean`**: **`−0.0027`**, 95% patient-level bootstrap CI **`[−0.0089, +0.0034]`** *(crosses zero)*
- **`C − A_ap`**: **`+0.0228`**, 95% patient-level bootstrap CI **`[+0.0106, +0.0352]`** *(clearly beats AP alone)*

The simple fixed combination of single-view scores (**`B_mean`: AUROC `0.9783`, `B_max`: AUROC `0.9794`**) performed best overall.

---

## Frozen Dataset & Audit Summary (Phase 1 & 2)

Dataset: **GRAZPEDWRI-DX** (`/kaggle/input/datasets/jasonroggy/grazpedwri-dx`), verified with `src/audit.py`:
- **20,327** images & CSV rows across **6,091** unique patients (`0` blank IDs, `0` duplicate filestems, `0` CSV↔image mismatches, `0` exact duplicate files).
- **Confounding confirmed**: `cast=1` is `5,539 / 5,776` (95.9%) fracture-positive; follow-ups (`initial_exam` blank) are `8,985 / 9,466` (94.9%) fracture-positive.
- **Frozen patient-level 70/15/15 split** (`data/splits.csv`, seed `42`):
  - `train`: `4,263` patients (58.9% any fracture)
  - `val`: `914` patients (59.0%)
  - `test`: `914` patients (58.9%)
- **Frozen first-visit AP+lateral studies** (`data/studies.csv`, no `diagnosis_uncertain`, no `cast`):
  - `train`: `3,344` studies (`1,579` fracture, 47.2%)
  - `val`: `720` studies (`348` fracture, 48.3%)
  - `test`: `696` studies (`336` fracture, 48.3%, `636` patients)
  - AP vs lateral disagreement: **`408 / 4,760` (8.57%)** — AP-only: `54`, lateral-only: `354`, both: `1,855`.
- **16-bit preprocessing**: `9,520 / 9,520` first-visit images verified true 16-bit (`I;16/uint16`), preserved in `float32 [0, 1]` without 8-bit clipping (max `41,714` unique `uint16` levels), aspect-ratio letterboxed to `384×384`, cached lossless as `uint16` `.npy` in `/kaggle/temp/img_cache` (`2,678.66 MB`). Train-only augmentations: rotation `±10°`, shift `±5%`, brightness `±0.10`, contrast `±0.10` (**no flips**).

---

## Results

### Validation Comparison — Phase 4 vs Phase 5 (720 First-Visit Val Studies, Seeds `1, 2, 3`)

| Model | Phase 4 (first-visit train only) | Phase 5 (all train exams) | Delta (`P5 − P4`) |
|---|---:|---:|---:|
| `A_ap` | 0.9328 ± 0.0152 | **0.9388 ± 0.0050** | +0.0060 |
| `A_lat` | 0.9733 ± 0.0029 | **0.9751 ± 0.0020** | +0.0018 |
| `B_mean` | 0.9738 ± 0.0043 | **0.9773 ± 0.0025** | +0.0035 |
| `B_max` | 0.9744 ± 0.0032 | **0.9773 ± 0.0033** | +0.0029 |
| `C` (learned fusion) | 0.9730 ± 0.0010 | **0.9747 ± 0.0007** | +0.0017 |

- Overfit check (32 samples, Phase 4): **Model A `PASS`** (`loss=0.0163, acc=1.000, AUROC=1.0000`), **Model C `PASS`** (`loss=0.0197, acc=0.969, AUROC=1.0000`).
- Phase 5 training set (`train` patients only): `14,332` views (`4,126` cast) for A; `6,553` AP+lateral pairs (`1,862` cast) for C.

### Validation Checks (Phase 6)
- **Grad-CAM peak inside `fracture` box (class `3`, Model A seed 1)**: AP `139/298` (**46.6%**), LAT `181/339` (**53.4%**), overall `320/637` (**50.2%**).
- **Side-marker `"text"` masking check (class `8`, `1,433` val images)**:
  - Masking `"text"` boxes: `mean |Δ| = 0.0065` (`median = 0.0004`, signed `+0.00015`)
  - Masking equal-area random boxes: `mean |Δ| = 0.0465` (`median = 0.0013`, signed `+0.0340`) — **~7× larger** (no text-marker shortcut detected).
- **Frozen calibration (`frozen_val_calibration.json`)**:
  - `A_lat`: `T=1.009`, Brier `0.0464 → 0.0464`, `thr95=0.305`, band `[0.305, 0.573]`
  - `B_mean`: `T=0.589`, Brier `0.0491 → 0.0425`, `thr95=0.263`, band `[0.263, 0.320]`
  - `C`: `T=0.674`, Brier `0.0447 → 0.0425`, `thr95=0.205`, band `[0.205, 0.406]`

### Final Held-Out Test Set (Phase 7 — Run Once, Frozen, `696` Studies / `636` Patients)

| Model | Seeds AUROC (mean ± std) | Ens AUROC [95% CI] | Ens Sens [95% CI] | Ens Spec [95% CI] | Ens Brier [95% CI] | CM (TP/FP/TN/FN) | Review Band |
|---|---|---|---|---|---|---|---|
| `A_ap` *(uncal)* | 0.9447 ± 0.0036 | 0.9528 [0.9353, 0.9691] | 0.8423 [0.8031, 0.8813] | 0.9694 [0.9511, 0.9858] | 0.0702 [0.0560, 0.0851] | 283 / 11 / 349 / 53 | — |
| `A_lat` *(frozen cal)* | 0.9712 ± 0.0025 | 0.9759 [0.9634, 0.9858] | 0.9405 [0.9124, 0.9648] | 0.8861 [0.8516, 0.9184] | 0.0515 [0.0388, 0.0657] | 316 / 41 / 319 / 20 | 28/696 (4.0%), 24/61 errs (39.3%) |
| **`B_mean`** *(frozen cal)* | 0.9739 ± 0.0023 | **0.9783** [0.9667, 0.9881] | 0.9464 [0.9205, 0.9691] | **0.9361** [0.9114, 0.9600] | **0.0431** [0.0322, 0.0554] | 318 / 23 / 337 / 18 | 6/696 (0.9%), 5/41 errs (12.2%) |
| `B_max` *(uncal)* | 0.9744 ± 0.0022 | **0.9794** [0.9682, 0.9887] | 0.9494 [0.9246, 0.9699] | 0.9278 [0.8991, 0.9545] | 0.0554 [0.0451, 0.0672] | 319 / 26 / 334 / 17 | — |
| `C` *(frozen cal)* | 0.9710 ± 0.0018 | 0.9757 [0.9627, 0.9866] | 0.9435 [0.9172, 0.9670] | 0.9083 [0.8783, 0.9373] | 0.0435 [0.0316, 0.0566] | 317 / 33 / 327 / 19 | 21/696 (3.0%), 17/52 errs (32.7%) |

#### Paired Differences (Patient-Level Bootstrap 95% CI, 2,000 resamples)
- `C − A_lat` *(selected A)*: `−0.0002` `[-0.0089, +0.0081]` — **`improves_above_zero=False`**
- `C − B_mean` *(selected B)*: `−0.0027` `[-0.0089, +0.0034]` — **`improves_above_zero=False`**
- `C − B_max`: `−0.0037` `[-0.0104, +0.0028]` — **`improves_above_zero=False`**
- `C − A_ap`: `+0.0228` `[+0.0106, +0.0352]` — **`improves_above_zero=True`**

#### Subgroups on Test (Seed-Averaged AUROC)

| Factor | Subgroup | n | n_pos | `A_lat` | `B_mean` | `C` |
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

## Steps to Reproduce on Kaggle (Tesla T4 GPU, Internet ON)

1. Attach **GRAZPEDWRI-DX** (`/kaggle/input/datasets/jasonroggy/grazpedwri-dx`).
2. Run each phase in order:
   ```bash
   # Phase 1: audit & frozen splits (already committed in data/)
   python -m src.audit --data /kaggle/input/datasets/jasonroggy/grazpedwri-dx --out /kaggle/working/audit --seed 42

   # Phase 2: 16-bit cache & paired grids
   python -m src.data --data /kaggle/input/datasets/jasonroggy/grazpedwri-dx --out /kaggle/working/phase2 --cache /kaggle/temp/img_cache --seed 42

   # Phase 4: overfit check + first-visit models (seeds 1,2,3)
   python -m src.train --data /kaggle/input/datasets/jasonroggy/grazpedwri-dx --out /kaggle/working/phase4_overfit --cache /kaggle/temp/img_cache --seed 1 --overfit-test
   python -m src.train --data /kaggle/input/datasets/jasonroggy/grazpedwri-dx --out /kaggle/working/phase4 --cache /kaggle/temp/img_cache --seeds 1,2,3 --model all

   # Phase 5: all train-patient exams (seeds 1,2,3)
   python -m src.train_all_exams --data /kaggle/input/datasets/jasonroggy/grazpedwri-dx --out /kaggle/working/phase5 --cache /kaggle/temp/img_cache --seeds 1,2,3 --model all

   # Phase 6: val checks & frozen calibration
   python -m src.checks_val --data /kaggle/input/datasets/jasonroggy/grazpedwri-dx --models-dir /kaggle/working/phase5 --out /kaggle/working/phase6 --cache /kaggle/temp/img_cache --seed 1 --seeds 1,2,3

   # Phase 7: one-shot final test (locked after run)
   python -m src.eval_test --data /kaggle/input/datasets/jasonroggy/grazpedwri-dx --models-dir /kaggle/working/phase5 --calibration /kaggle/working/phase6/frozen_val_calibration.json --out /kaggle/working/phase7 --cache /kaggle/temp/img_cache --seeds 1,2,3
   ```

Local unit tests (no dataset or GPU required):
```bash
python -m pytest -v
```

---

## Local Demo (Phase 8: FastAPI + Next.js)

Download `demo_bundle/` (`model_A_seed1.pt`, `model_C_seed1.pt`, `frozen_val_calibration.json`) from Kaggle Output and place it at `<repo_root>/demo_bundle/`.

**Backend (FastAPI):**
```bash
cd demo/backend
pip install -r requirements.txt
uvicorn main:app --host 127.0.0.1 --port 8000
```

**Frontend (Next.js):**
```bash
cd demo/frontend
npm install
npm run dev
```

Open http://localhost:3000. Uploads are processed strictly in memory (never stored), non-images are rejected with HTTP `400`, and the UI displays **"Research use only, not for diagnosis"**.

---

## Dataset Citation & License

- **GRAZPEDWRI-DX**: Nagy, E., Janisch, M., Hržić, F., Sorantin, E., & Tschauner, S. (2022). *A pediatric wrist trauma X-ray dataset (GRAZPEDWRI-DX) for machine learning.* Scientific Data, 9(1), 222. https://doi.org/10.1038/s41597-022-01328-z
- **License**: Released under Creative Commons Attribution 4.0 International (**CC BY 4.0**). Please verify the exact license terms on the Kaggle dataset page / original Figshare repository before redistribution.

---

## Limitations

- **Single hospital**: All radiographs come from one pediatric trauma center (Medical University of Graz, Austria).
- **No external validation**: Performance on other hospitals, scanners, or populations is unknown.
- **Labels not re-checked**: Ground-truth fracture labels and bounding boxes are used as published in GRAZPEDWRI-DX and were **not** independently re-reviewed by radiologists for this project.
- **Research prototype only**: Not cleared, approved, or validated for clinical use or medical diagnosis.
