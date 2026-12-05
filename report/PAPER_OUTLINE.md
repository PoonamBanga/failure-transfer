# Paper outline (you write the text; this is the skeleton)

**Title:** Does Failure Detection Transfer? Distinguishing Unfamiliar Inputs from Wrong Predictions under Natural Distribution Shifts

## 1. Introduction
- Deployment needs flags on wrong predictions, but most methods flag unfamiliar inputs.
- Prior work shows OOD scores are weak failure detectors on average. Read these yourself and cite
  them accurately: Jaeger et al. (ICLR 2023), ImageNet-OOD (ICLR 2024), Guérin et al. (2023),
  Averly & Chao (ICCV 2023), Xia & Bouganis (2022), Traub et al. (2024, AUGRC).
- Open questions: which inputs the scores get wrong, and whether failure detectors transfer to unseen shifts.
- Contributions: one sentence each for RQ1–RQ3.

## 2. Setup
Models, datasets, ID splits, detectors, metrics. All "Design decisions" from the README.

## 3. RQ1: OOD scores vs failure detection
Main table: failure AUROC and OOD AUROC per detector × shift (averaged over models, with the full table in the appendix).

## 4. RQ2: The two problem quadrants
Counts, cross-model overlap, example images.

## 5. RQ3: Transfer
Leave-one-shift-out, synthetic → natural, CIFAR-10-C → ImageNet.

## 6. Limitations
Small ID fitting set, common preprocessing, zero-shot CLIP prompts, DOCTOR/Mahalanobis without input perturbation, no spectral norm for GDA.

## 7. Reproducibility
Code commit, cached logits/features on Hugging Face, one command per table.
