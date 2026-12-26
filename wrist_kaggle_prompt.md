# Project: two-view fracture detection on first-visit pediatric wrist X-rays

## Research question
Does a model that learns to combine frontal (AP) and lateral views detect fractures on first-visit studies better than a single view, or a simple combination of single-view scores? A "no" is a valid result. This is a research prototype, not a medical device.

## How you must work
- You write code on my laptop. I run it on Kaggle and paste the output back. The full data is NOT on my laptop.
- Do ONE phase at a time. For each phase: write the code, test it on small synthetic files locally, commit, tell me the exact Kaggle cells to run, then STOP until I paste the real output and say "continue".
- Never invent results, column names, folder names or file contents. If the data differs from this prompt, stop and tell me.
- Never weaken or delete a check to make something pass.
- First give me your plan and questions.
- One config file, fixed seeds. Never commit data, cache, weights or tokens.

## Kaggle setup
- Data is read-only under /kaggle/input (GRAZPEDWRI-DX images, dataset.csv, annotations). Find the paths automatically and print them.
- Write outputs to /kaggle/working (20 GB limit). Put the image cache in /kaggle/temp so it does not fill the output, and rebuild it if missing.
- One T4 GPU. Input 384x384, mixed precision. Start with batch 32 (single view) and 16 pairs (two view), configurable.
- Sessions stop at 12 hours and GPU quota is about 30 hours a week. Save a resumable checkpoint every epoch, skip finished runs, support resuming from a previous notebook version added as input, and stop cleanly before 11 hours.
- Every script takes --data, --out, --seed and --smoke-test (tiny subset, 1 epoch).
- Use Kaggle's preinstalled PyTorch. Pin only extra packages.
- splits.csv and studies.csv are created once in Phase 1. All later runs reuse the committed copies.

## Phase 1: audit.py and split
Print all columns and example values of dataset.csv first. Expected: filestem, patient_id, study_number, laterality, projection (1=AP, 2=lateral, 3=oblique), initial_exam, cast, metal, diagnosis_uncertain, fracture_visible (1 or blank), age, gender.
Then write audit.py that:
- checks for blank patient_id, duplicate filestem, and CSV rows without an image (and the reverse); finds exact duplicate files;
- reports counts and cross-tables of cast, metal, initial_exam, projection and diagnosis_uncertain against fracture_visible;
- splits ALL patients 70/15/15 (stratified, grouped by patient_id) and saves splits.csv;
- builds studies.csv: one row per (patient_id, study_number, laterality) with initial_exam=1 and both AP and lateral. Study label = fracture if EITHER view has fracture_visible=1. Exclude studies with diagnosis_uncertain or cast. If a study has several images of one view, take the first by filestem. Report how many studies each rule removes and how often the two views' labels disagree.
Add tests: no patient in two splits; every study has exactly one AP and one lateral.

## Phase 2: data loader
Convert 16-bit to float without clipping to 8-bit, resize with padding (keep aspect ratio), cache in 16-bit, repeat to 3 channels, ImageNet normalization. Augment train only: small rotation, shift, brightness, contrast. No flips. Show me a grid of paired AP and lateral samples with labels.

## Phase 3: analysis plan
Before any training, write ANALYSIS_PLAN.md: the models, primary metric (study-level AUROC), comparisons, subgroups and the rule for claiming improvement (95% interval of the paired difference is above zero).

## Phase 4: models (same studies, seeds 1, 2, 3)
- A. Single view: DenseNet121 (ImageNet), trained on the individual images of the train studies with each image's own label.
- B. Fixed combination: mean and max of A's AP and lateral scores (choose which on val).
- C. Learned fusion: shared DenseNet121 encoder, concatenate AP and lateral features, small classifier, study label.
First show that each model can overfit 32 samples. Early stopping on val AUROC. Compare on val.

## Phase 5: training-data comparison
Train A and C again using all train-patient exams (including follow-ups and casts; pairs for C), 3 seeds. Evaluate on the SAME first-visit val studies.

## Phase 6: checks on val
- Grad-CAM for both views, and the share of heatmap peaks inside the fracture boxes.
- Side markers: mask the "text" boxes and measure the score change. Compare with masking random areas of equal size. Confirm the annotation format first.
- Temperature scaling for calibration (fit on val): reliability plot and Brier score.
- Threshold for at least 0.95 sensitivity, and a "needs review" band. Report its size and how many errors it captures.

## Phase 7: final test (once)
Ask me before running. Freeze models, thresholds and temperature. For each model report AUROC, sensitivity, specificity, confusion matrix and Brier score, mean and spread over seeds, with patient-level bootstrap 95% intervals. Give paired differences C minus A and C minus B. Subgroups: age band, sex, metal. Change nothing afterwards.

## Phase 8: demo
FastAPI + Next.js. Upload an AP and a lateral image; show the calibrated score, "needs review" state and both heatmaps. Do not store uploads; reject non-images; show "Research use only, not for diagnosis".

## Phase 9: README
Exact steps to reproduce, results, dataset citation and license, and limitations: one hospital, no external validation, labels not re-checked by us.

Demo: runs locally with the trained weights I download from Kaggle.

Start with your plan and questions. Do not write code yet.
