# Literature check (Task B)

Searched and read on 28 December 2026. The key claims were checked against the papers' text on 29 December; section 0 lists what was confirmed, corrected and added. This file answers the deciding question from `report/NEXT_TASKS.md`, lists every paper read with its section or table, and logs the searches.

**How the papers were read.** Each paper was opened at its source as a full PDF, not from an abstract or a search snippet. The exceptions are marked. The PDFs were read through a web tool that answers questions about the text, so the section and table numbers below are what that tool reported. **Before the paper relies on any of them, I am reading the five closest papers myself** (the list is at the end).

---

## 0. Second check, 29 December 2026

**Confirmed in the papers' own text:** Kalita & Singh Sec. 5.6 (all numbers), Jaeger et al. on the plain softmax baseline and on ConfidNet, DG-Res and DeVries, Salvador et al. Table 2 (16.09 and 10.71),
Kamath et al. Table 1 (48.23, 53.67, 56.06), Guillory et al. (0.388), and the CANARY numbers. ShiftProbe's full text (the SSRN PDF) was read on 29 December; see section 1.

**Corrected below:**
- *Kalita & Singh* don't make quite the same comparison as I do. Their numbers say what consistency features add **on top of confidence features** for each kind of training data. They don't say how the same detector changes when it is trained on corrupted instead of clean photos.
- *Meta-Calibration:* the quoted numbers are only in version 2 on arXiv. In the current version every method is trained on corrupted images, so it no longer compares clean with corrupted training. Cite version 2, or leave it out.
- *Heng & Soh* restrict the classes only for CLIP. They leave their supervised model out of ImageNet-R, ImageNet-A and ObjectNet.

**Added (section 2e):** five papers the first search missed. None of them answers the deciding question.

---

## 1. The answer

> Has anyone trained the **same failure detector** on **clean** and on **corrupted** photos and compared the two on **natural** shifts?

**I found no paper that does exactly this.** I did find work that does each half of it, so this falls in the guide's middle row: *someone did something similar*.

Two papers come closest, from opposite sides:

- **Kalita & Singh (arXiv 2610.36640), Sec. 5.6.** The nearest design to mine, but only on synthetic shift, and it measures something slightly different: what consistency features add on top of confidence features. One combiner of confidence and consistency features is fitted three ways: on clean data, on other corruption families, and leave-one-corruption-out. Gains on noise corruptions are +0.009, +0.002 (not significant) and +0.067. They conclude the extra features help "only under a shift that has been observed and labelled". There are no natural shifts and no ImageNet.
- **ShiftProbe (SSRN 7552640, 2 Oct 2026; the SSRN listing names Li & Wang, the PDF says "Anonymous Author(s)").** It uses natural test sets like mine, but never trains on clean photos. One logistic detector on 18 confidence and probe-response features is fitted on ImageNet-C severity 3 only and tested frozen on ImageNet-R and ImageNet-Sketch (Sec. 5.6). It trails the strongest of seven baselines in 3 of 4 architecture–target pairs; for ViT-B/16 on ImageNet-R it falls to 0.7226 against MSP's 0.8871 (Table 4). **Full text read on 29 December:** every learned detector in the paper, theirs and the two learned baselines, is fitted on corrupted photos only (Sec. 3.4, 4, 5.5, 5.6), so it doesn't compare clean with corrupted training. Not peer reviewed; its technical appendix isn't in the PDF.

The same clean-versus-shifted comparison also exists in neighbouring problems, always with a different measure or task:

- **Calibration, not ranking:** Tomani et al. (CVPR 2021), on ImageNet-C and ObjectNet; Salvador et al. (2021), on ImageNet-V2 and ImageNet-Sketch; Bohdal et al. (Meta-Calibration, arXiv version 2 only), on held-out CIFAR-10-C. All three report ECE only.
- **Question answering:** Kamath et al. (ACL 2020) train one calibrator on source data only and on source plus a known shifted dataset, then test on an unseen shifted dataset. The shifted training data is real text from other QA datasets, not synthetic corruption.
- **Dataset-level accuracy prediction:** Guillory et al. (2021) fit on synthetic shifts (ImageNet-C) and on natural shifts and compare (Table 2). This predicts a test set's accuracy, not which images are wrong.

**What this means for the paper.** Keep the plan. Cite these papers and say exactly what differs:
1. I measure per-image failure **ranking** (AUROC, AURC/AUGRC), where the calibration papers measure ECE.
2. I test on **natural ImageNet shifts** (V2, R, Sketch, ObjectNet). Kalita & Singh test on CIFAR-10-C only.
3. I use **matched clean and corrupted training sets**, drawn from the same photos and with the same number of right and wrong answers.
4. I use **seven models**, and I split the gain into simple repair, learning from clean photos, and seeing corrupted photos.

**Credit to share.** Two papers already report related patterns. CANARY's gains grow as plain confidence ranks worse (Sec. 6.2, "headroom law"). Kalita & Singh's gains grow with over-confidence across 19 CIFAR-10-C corruptions (Sec. 5.6, Fig. 4b, Spearman ρ = 0.88). My damaged-confidence result should be presented as agreeing with them, not as new.

---

## 2. Papers read

Columns: what the detector is, what it is **trained or fitted on**, what it is tested on, whether it compares clean and corrupted training, its main number, and how this study differs.

### 2a. Closest to the deciding question

| Paper | Detector | Trained / fitted on | Tested on | Clean vs corrupted compared? | Main number | How this study differs |
|---|---|---|---|---|---|---|
| **Kalita & Singh**, *When Does Perturbation Consistency Add Information Beyond Softmax Confidence?*, arXiv 2610.36640 (Dibrugarh Univ.; 27 Oct 2026) | A fixed consistency score, plus a fitted combiner of confidence and consistency features (Sec. 3.2, 5.2, 5.6) | Clean data; other corruption families; leave-one-corruption-out (Sec. 5.6) | Self-made and official CIFAR-10-C, PGD attacks, SVHN and CIFAR-100 as OOD (Sec. 4.5, 5.6, 5.8). No ImageNet-C, R, V2, Sketch or ObjectNet | **Partly:** three kinds of training data, synthetic shift only (Sec. 5.6) | Gain from adding consistency features to confidence features, on noise: +0.009 fitted clean, +0.002 (n.s.) fitted on other families, +0.067 leave-one-out (Sec. 5.6) | Their test is synthetic; this study's is natural. CIFAR versus ImageNet. Different features |
| **ShiftProbe**, SSRN 7552640 (preprint, 2 Oct 2026, not peer reviewed; Li & Wang on the SSRN listing, anonymous in the PDF) | Scaler + logistic regression on 4 confidence features and 14 responses to 4 brightness/noise probes (Sec. 3.2–3.4) | Corrupted photos only: ImageNet-C severity 3, at most 2,000 per corruption (Sec. 3.4, 5.5, 5.6); CIFAR-10-C for the CIFAR natural sets (Sec. 4, 5.4) | CIFAR-10/100-C (leave-one-corruption-out), CIFAR-10.1/10.2, ImageNet-C sev. 3, ImageNet-Sketch (1,000 classes), ImageNet-R (its 200 classes) (Sec. 4, 5.6) | **No.** No detector is fitted on clean photos | Frozen ImageNet-C detector minus the best baseline: R50 Sketch −0.0097, R50 R +0.0007, ViT Sketch −0.0337, ViT R −0.1645 (Table 4) | I fit the same detector on clean and on corrupted copies of the same photos and compare the two; I also test V2 and ObjectNet |
| **Tomani et al.**, *Post-hoc Uncertainty Calibration for Domain Drift Scenarios*, CVPR 2021, arXiv 2012.10988 | Post-hoc calibrators TS, ETS, IR, IRM, TS-IR (Sec. 4.1) | Clean validation set, or a copy perturbed with Gaussian noise of random direction and growing strength ("-P") (Sec. 4.2, Alg. 1, App. B.1) | CIFAR-10 affine transforms; ImageNet-C (19 corruptions); ObjectNet, 113 overlapping classes (Sec. 4.1, 5.2) | **Yes** (Table 1, Figs. 3 and 5) | Perturbation tuning lowers ECE under shift (Table 1; ObjectNet in Fig. 5). Numbers not extracted | Calibration (ECE, NLL, Brier), not failure ranking. Noise perturbation, not a corruption suite. A single temperature can reorder images by MSP, but here it is tuned for calibration, not ranking |
| **Salvador, Voleti, Iannantuono & Oberman**, *Frustratingly Easy Uncertainty Estimation for Distribution Shift*, arXiv 2106.03762 (venue not on the page) | Temperature scaling | Clean calibration set (TS); or the same images pixelated at intensities 1–5, one temperature each, picked by mean confidence (SAC) or pooled (STS) (Sec. 4.1, 4.2, 7.3) | CIFAR-10-C and ImageNet-C (figures only), ImageNet-V2 (3 variants) and ImageNet-Sketch (Table 2, Sec. 8.2), Office-Home, VisDA | **Yes, on natural shifts** | ECE on Sketch: TS 16.09, SAC 10.71. On V2 the gains are small or tied (Table 2) | ECE only, no ranking measure. A single temperature |
| **Kamath, Jia & Liang**, *Selective Question Answering under Domain Shift*, ACL 2020, arXiv 2006.09462 | Random-forest calibrator on 7 features: two lengths and the top-5 softmax probabilities (Sec. 4.3) | Held-out source data (SQuAD) only, or source plus 2,000 examples from a "known" shifted dataset (Sec. 5.1) | An unseen shifted QA dataset, averaged over 20 pairings (Table 1) | **Yes**, but the shifted training data is a real dataset, not synthetic | Coverage at 80% accuracy: MaxProb 48.23, source-only 53.67, with known shift 56.06 (Table 1) | Text QA, not images. The shifted training data is natural. Nearest precedent for "a learned detector gains from seeing shifted data" |
| **Guillory, Shankar, Ebrahimi, Darrell & Schmidt**, *Predicting with Confidence on Unseen Distributions*, arXiv 2107.03315 | Linear regression from confidence difference (DoC) to accuracy drop (Sec. 3, 4) | Synthetic shifts (ImageNet-C, split Syn1/Syn2) or natural shifts (Sec. 8) | ImageNet-V2, Vid-Robust, Sketch, ImageNet-R; ImageNet-A (Sec. 5) | **Yes**, synthetic vs natural fitting (Table 2) | ImageNet-A: MAE 0.388 fitted on Syn1, about 0.29 fitted on natural (Sec. 5.1, Table 2) | Predicts one accuracy per test set, not which images fail |
| **Bohdal, Yang & Hospedales**, *Meta-Calibration*, arXiv 2106.09613 (venue not on the page) | Meta-learned label smoothing (training-time) | Clean training; meta-validation clean (MC) or corrupted (MC-MD) (Sec. 4.2) | 22 held-out CIFAR-10-C domains (Sec. 4.2) | **Only in arXiv version 2**, synthetic only | Average ECE MC 14.38/13.79 vs MC-MD 10.05/9.42 (version 2). Not in the current version, where all methods are trained on corrupted data (App. D) | Changes the classifier's training. ECE only. No natural shift |

### 2b. The papers named in the guide

| Paper | Detector | Trained / fitted on | Tested on | Clean vs corrupted? | Main number | How this study differs |
|---|---|---|---|---|---|---|
| **CANARY**: Shin & Kim, *A Canary in the Neural Mine*, arXiv 2610.33063 v1 (19 Oct 2026) | Training-free. Per-class kNN distance (k = 100) on the PCA residual of penultimate features, turned into a percentile and mixed with MSP by one weight w (Sec. 5.1–5.4) | PCA and kNN references: correctly classified ImageNet **training** features. Percentiles: correctly classified clean validation images. w: cross-fitted on clean validation (Sec. 5, 5.3, 5.4, 6.1; Table 7). No shifted data at any step (abstract; Sec. 7) | ImageNet-C (75 cells) + A + R = 77 cells per backbone, 5 backbones = 385 cells (Sec. 6.1, Table 2). ObjectNet held out (Table 14). CIFAR-100-C (Sec. 6.3, Table 3) | No | Matches or beats MSP in 382 of 385 cells on e-AURC, 379 on AUROC (abstract). ResNet-50 A1: ImageNet-R 0.8244 → 0.8306 (Table 10); ObjectNet 0.8104 → 0.8121 (Table 14) | All 19 baselines are post-hoc. No learned detector is compared: ConfidNet and OpenMix appear only in Sec. 2 (Sec. 6.1). No V2 or Sketch |
| **Cattelan & Silva**, *How to Fix a Broken Confidence Estimator*, UAI 2024, arXiv 2305.15508 | MaxLogit-pNorm: centre the logits, divide by their p-norm, take the max. Post-hoc (Sec. 4.1.2, Eq. 9) | p tuned on 5,000 clean ImageNet validation images, 10 random splits (Sec. 5). Under 500 images suffice (Sec. 5.1, App. E) | 84 ImageNet models; ImageNetV2 and ImageNet-C at test time only (Sec. 5.3, Fig. 4, Table 3) | No | EfficientNet-V2-XL: NAURC 0.4402 → 0.1693 (Table 1), AUROC 0.7732 → 0.8740 (Table 4, App. C.2). 58 of 84 models gain (Sec. 5.2) | This is my row B. They only *suspect* label smoothing and mixup as causes (Sec. 6). No R, Sketch or ObjectNet |
| **Xia, Laurent, Franchi & Bouganis**, *Towards Understanding Why Label Smoothing Degrades Selective Classification and How to Fix It*, ICLR 2025, arXiv 2403.14715 | MSP; the fix is Cattelan & Silva's logit normalisation (Sec. 5, Eq. 16) | p by AURC grid search on validation (Sec. 5) | ImageNet; ImageNet mixed with Sketch, for evaluation only (Sec. 4, Fig. 6, Table 2) | No | Label smoothing harms selective classification, and more smoothing harms it more (Sec. 3.1, Fig. 3). Mechanism: Sec. 4.1–4.2, Fig. 5 | Explains why my two damaged models gain. No detector trained on shifted data |
| **Jaeger, Lüth, Klein & Bungert**, *A Call to Reflect on Evaluation Practices for Failure Detection in Image Classification*, ICLR 2023, arXiv 2211.15259 | Many scoring functions, including learned ones: ConfidNet, DeepGamblers, DeVries & Taylor (Sec. 4.2, Table 1) | Clean in-distribution training data (SVHN, CIFAR-10/100, BREEDS, CAMELYON-17, iWildCam) | Corruption shift (CIFAR-10/100-C), sub-class shift (BREEDS-Entity-13, CAMELYON-17, iWildCam, CIFAR-100 super-classes), new-class shift (Sec. 4.1, Tables 1, 3) | No | "none of the evaluated methods from literature beats the simple Maximum Softmax Response baseline" (Sec. 4.3) | **Reviewer's claim checked: supported, but narrower.** ConfidNet, DG-Res and DeVries do not generalise to iWildCam/BREEDS or to corruption and sub-class shifts (Sec. 4.3, Table 1). These are training-time detectors trained on clean data, tested on CIFAR-C and sub-class shifts, not on ImageNet natural shifts |
| **Heng & Soh**, *Know When to Abstain: Optimal Selective Classification with Likelihood Ratios*, ICLR 2026, arXiv 2505.15008 | Post-hoc Δ-MDS, Δ-KNN, and their sums with RLog or MSP (Sec. 3.2–3.3, Table 1) | Features of correctly and wrongly classified training samples; λ and k tuned on validation (Sec. 3.2, 5). No shifted data mentioned | ImageNet-R, ImageNet-A and ObjectNet (on their label subsets), ImageNetV2, Sketch, ImageNet-C level 5, each mixed with ImageNet-1K (Sec. 5, App. E) | No | DFN CLIP, average over 1K sets: AURC MSP 11.5 → Δ-KNN-RLog 6.43 (×10⁻², Table 1) | No fitting on shifted data. Test sets mixed with clean images. **Useful for Task A:** for CLIP they restrict R, A and ObjectNet to those sets' classes, as I do; their supervised model is not tested on those sets |
| **Liang, Peng & Sun**, *Selective Classification Under Distribution Shifts*, TMLR 2024, arXiv 2405.05160 | Training-free margin scores RLconf-M and RLgeo-M (Sec. 3.2, Eq. 13) | Nothing to fit | ImageNet-C sev. 3, OpenImage-O, iWildCam, Amazon, CIFAR-10-C, CIFAR-100 (Table 2, Sec. 4.1). No R, Sketch, V2 or ObjectNet | No | ImageNet/EVA, AURC-α at α = 0.1: RLconf-M 0.34 vs MSP 5.21 (×10⁻², Table 3) | Training-free. Only one trained baseline, ScNet (Sec. 4.2) |
| **Laugros, Caplier & Ospici**, *Using Synthetic Corruptions to Measure Robustness to Natural Distribution Shifts*, arXiv 2107.12052 (BMVC 2021 per the BMVA archive) | None: measures accuracy drop (Sec. 3) | – | ImageNet-A, R, V2, Sketch, ObjectNet (Sec. 5.1, 5.4) | – | Proposes ImageNet-Syn2Nat (6 categories × 3 corruptions). Mean correlation with natural robustness: 0.702 for ImageNet-C, 0.650 for ImageNet-P, 0.748 for Syn2Nat (Table 2; header garbled, mapping inferred from text) | Accuracy, not failure detection. Could guide which corruptions to use |
| **Vegur & Bhasme**, *Synthetic Corruptions Understate Class-Wise Conformal Failures under Real Shift*, arXiv 2612.05740 (4 Dec 2026) | Class-wise conformal prediction, score 1 − p (Sec. 3) | Clean Cityscapes validation images (Sec. 3) | Cityscapes-C vs ACDC, BDD100K, Mapillary, IDD (Sec. 3) | No: calibration is always clean | At matched error, real shift costs 4.1–11.4 more points of class-wise coverage than synthetic in 13 of 14 models (Sec. 4.2, Fig. 3) | Segmentation and conformal sets. Supports "synthetic understates natural" |
| **Corbière, Thome, Saporta, Vu, Cord & Pérez**, *Confidence Estimation via Auxiliary Models* (journal version of ConfidNet), arXiv 2012.06508 | ConfidNet regresses the true-class probability; ConDA adds adversarial alignment (Sec. 5) | Labelled source images; unlabelled target images only in the adversarial term (Eqs. 8, 10–12) | GTA5 → Cityscapes (Tables 4, 6); SYNTHIA → Cityscapes/Mapillary (App. C.3). Classification is in-distribution only (Sec. 6.1, Table 1) | No | – | **The unread shift section is synthetic-to-real domain adaptation for segmentation**, using unlabelled target images. Nothing on corruptions or natural classification shifts |
| **Zhu, Cheng, Zhang & Liu**, *OpenMix*, CVPR 2023, arXiv 2303.17093 | Training-time: a reject class plus mixing in-distribution images with outlier images (Sec. 4, Eqs. 3–5) | ID training data plus 300K RandImages outliers (Sec. 3.2, Supp. A.1) | CIFAR-10-C (Sec. 5.3, Fig. 10), CIFAR-10/100-C (Supp. Table 9). No ImageNet-C, no natural shift | No | CIFAR-10-C average AUROC 73.28% → 80.44% (Sec. 5.3) | Retrains the classifier; outliers, not corruptions |

### 2c. Calibration under shift, also read

| Paper | Fitted on | Tested on | Clean vs corrupted? | Note |
|---|---|---|---|---|
| **Zou, Deng & Zheng**, *Adaptive Calibrator Ensemble*, ICCV 2023, arXiv 2303.05331 | One calibrator on clean ImageNet validation; a "hard" one on a clean subset chosen to be ~91% misclassified, not on corrupted images (Sec. 3.4) | V2 A/B/C, Sketch, R, ImageNet-Adv, ImageNet-C (Sec. 4.1, Table 1, Table A4) | No. Tomani's perturbation baseline is mixed on natural shifts (Table 2) | ECE only |
| **Roschewitz, Mehta, De Sousa Ribeiro & Glocker**, *Where are we with calibration under dataset shift in image classification?*, arXiv 2507.07780 | Clean validation, or clean plus ~10% semantic OOD images (Textures) (§3.3, App. A.3) | Living17, Entity30, WILDS, medical sets, DomainNet (Table 1) | No; they argue synthetic benchmarks may not transfer (§1, §2.4) | ECE and Brier only. Calibrators that see semantic OOD data are the most robust (§4.1.1) |
| **Tomani, Waseda, Shen & Cremers**, *Beyond In-Domain Scenarios: Robust Density-Aware Calibration (DAC)*, ICML 2023, arXiv 2302.05118 | A learned positive weighting of kNN distances from several layers, fitted on clean validation only (Sec. 3.3, Eq. 7) | CIFAR-C, ImageNet-C, ObjectNet's non-ImageNet classes (Sec. 4, 5.2) | No | A learned multi-score combination like mine, but fitted clean and scored by ECE |

### 2d. Opened and rejected

| Paper | Why rejected |
|---|---|
| Dadalto et al., REL-U, ICLR 2024, arXiv 2306.01710 | Fitted on clean CIFAR-10 validation only; CIFAR-10-C is test only; no comparison (Sec. 5.2) |
| Bahat & Shakhnarovich, *Confidence from Invariance to Image Transformations*, arXiv 1804.00657 | MLP error detector trained with flip/brightness/contrast augmentation throughout, with no ablation (Sec. 4.2). Its only shift test is novelty detection (Sec. 4.4, Table 5) |
| Zhu & Zhang, TrustLoRA, arXiv 2504.14545 | AugMix and outlier-exposure training, tested on CIFAR-10/100-C; no natural shifts and no clean-vs-corrupted comparison (Sec. 4.1, 5, Table 6) |

### 2e. Added in the second check, 29 December 2026

| Paper | What it does | Why it matters, or why it isn't the same |
|---|---|---|
| **Arunan J**, *Detecting Neural Network Failures through Spectral Analysis of Internal Activations*, ACML 2026, arXiv 2607.20590 | Trains a detector on a frozen classifier in stages: natural mistakes, then shifted images (rotation, translation, noise), then adversarial ones (Sec. 3.6). CIFAR-10 only | Uses shifted training data, but its ablations don't include a clean-only version, and natural shifts are left for future work |
| **Beigelman & Freiman**, *LogitDynamics*, arXiv 2604.10643 | A linear error predictor for vision transformers, trained on one dataset and tested on others (ImageNet, CIFAR-100, Places365) | A learned detector tested on other datasets (Sec. 5.2). No corrupted training |
| **Mitra**, *ShiftGuard*, arXiv 2611.18732 | Logistic regression on confidence scores, with and without a feature distance. CIFAR-10, clean data only | Close to my detector D. The distance did not help. Despite the name, it has no shift experiments |
| **Guo**, *Hard or Mislabeled? Failure Screens Enrich Vision Benchmarks for Label Errors*, arXiv 2611.19044 | Measures how many images that classifiers get wrong have a wrong label | **Useful for my V2 result:** with an independent human relabelling of ImageNet-V2, 27% of the images one ResNet-50 gets wrong have a wrong label. Supports the caution in my hand-label section |
| **Chauhan**, *When Models Fail Together*, arXiv 2612.08927 | Images that every model gets wrong | Reports ImageNet-R and ImageNet-A both with the 200 classes only and with all 1,000. A reference for my class rule, and a good example of reporting both |

| **Anzaku et al.**, *Leveraging Human-Machine Interactions for Computer Vision Dataset Quality Enhancement*, IHCI 2023 (LNCS, 2024), arXiv 2401.17736 | Lists every valid label of the 10,000 ImageNet-V2 photos (matched frequency). One model, EVA-02, proposed 20 labels per photo; two people judged each photo; 6,425 photos went to a second round with more experienced annotators (Sec. 3 and 4) | **Used in check B** (`JOURNAL.md`, sections 27 and 28): 47.88% of the photos have more than one valid label and 1.29% have none. EVA-02 is not one of my models. Pages and DOI come from the authors' GitHub page, not from Springer |
| **Volkov, Kisel, Mishkina, Janouskova & Matas**, *Doomed to Re-Annotate, Forever: The ImageNet Story*, arXiv 2608.13783 | A new annotation of the ImageNet validation set. For other test sets it only estimates a lower bound on the label errors, from photos on which two large models agree: about 11% on ImageNet-V2, 5% on ImageNet-R, 13% on Sketch and 9% on ObjectNet (Sec. 5.3, Table 4) | **Limits check B.** I found no list of every valid label for ImageNet-R, Sketch or ObjectNet (search on 29 December), so the help there can't be checked in the same way. Sketch may have as many wrong labels as ImageNet-V2 |

### 2f. Background, checked for title, authors and venue only

- Xia & Bouganis, *Augmenting Softmax Information for Selective Classification with Out-of-Distribution Data* (SIRC), ACCV 2022; journal extension in IJCV 2024.
- Guérin, Delmas, Ferreira & Guiochet, *Out-Of-Distribution Detection Is Not All You Need*, AAAI 2023, arXiv 2211.16158.
- Averly & Chao, *Unified Out-Of-Distribution Detection: A Model-Specific Perspective*, ICCV 2023, arXiv 2304.06813.
- Yang et al., *ImageNet-OOD: Deciphering Modern Out-of-Distribution Detection Algorithms*, ICLR 2024, arXiv 2310.01755.
- Traub, Bungert, Lüth, Baumgartner, Maier-Hein, Maier-Hein & Jäger, *Overcoming Common Flaws in the Evaluation of Selective Classification Systems* (AUGRC), NeurIPS 2024, arXiv 2407.01032.
- Radosavovic, Kosaraju, Girshick, He & Dollár, *Designing Network Design Spaces* (RegNet), CVPR 2020, arXiv 2003.13678.
- Winnemöller, Kyprianidis & Olsen, *XDoG: An eXtended difference-of-Gaussians compendium including advanced image stylization*, Computers & Graphics 36(6), 740–753, 2012 (Crossref record only).

---

## 3. Search log (28 December 2026)

| # | Where | Search | Close papers found |
|---|---|---|---|
| 1 | Web search | CANARY failure detection misclassification image classification | CANARY (2610.33063), Jaeger et al. |
| 2 | Web search | failure detector trained on corrupted images evaluated on natural distribution shift ImageNet-R | CANARY; **ShiftProbe** (SSRN); ImageNet-OOD |
| 3 | Web search | Selective Question Answering under Domain Shift … calibrator | **Kamath et al.** |
| 4 | Web search | Post-hoc Uncertainty Calibration for Domain Drift Scenarios … perturbed validation | **Tomani et al. 2021** |
| 5 | Web search | misclassification detection corrupted training data | RAT (2503.14783), REL-U. Rest is about label noise |
| 6 | Web search | failure prediction distribution shift augmentation | SURE (2403.00543), Revisiting Confidence Estimation (2403.02886), medical failure-detection benchmark (medRxiv 2026) |
| 7 | Web search | learned confidence estimator covariate shift | Nothing close (importance-weighting calibration, accuracy estimation) |
| 8 | Web search | selective classification synthetic corruptions natural shift | Vegur & Bhasme; Laugros et al.; *What Does It Take to Build a Performant Selective Classifier?* (2510.20242); Taori et al. 2020 |
| 9 | Web search | error detector trained on ImageNet-C | Bahat & Shakhnarovich (1804.00657, 1902.00236) |
| 10 | Web search | meta-model error prediction distribution shift | **Meta-Calibration** (2106.09613); COT (2305.15640) |
| 11 | Web search | Adaptive Calibrator Ensemble … ImageNet-C ObjectNet | **ACE**; **Roschewitz et al. 2025** |
| 12 | Web search | Beyond In-Domain Scenarios: Robust Density-Aware Calibration | **DAC** |
| 13 | Semantic Scholar API | Papers citing Jaeger et al. (91 returned) | **Kalita & Singh (2610.36640)**; TrustLoRA; Typicalness-Aware Learning; others not close by title |
| 14 | Semantic Scholar API | Papers citing Cattelan & Silva | Failed on 28 December. Worked on 29 December: 38 papers, checked by title. ShiftGuard and Chauhan opened |
| 15 | Web search | "When Does Perturbation Consistency Add Information Beyond Softmax Confidence" | Kalita & Singh |
| 16 | Web search | TrustLoRA … | TrustLoRA |
| 17 | Web search | misclassification detector trained on synthetic corruptions tested on ImageNet-R ImageNet-Sketch transfer | Few-shot misclassification detection for VLMs (2503.20492). Rest already seen |
| 18 | Web search | post-hoc confidence estimator trained with corruption augmentation selective classification natural distribution shift ImageNet-V2 | **Salvador et al. (2106.03762)** |
| 19 | Web search / fetch | DoC (Guillory et al.), and venue checks for OpenMix, SIRC, Heng & Soh, Guérin, Averly & Chao, Traub | **Guillory et al.** |
| 20 | Web search, 29 Dec | ShiftProbe, by title and by description | LogitDynamics (2604.10643), Arunan J (2607.20590). No open copy of ShiftProbe |
| 22 | Web search, 29 Dec (4 searches) | every valid label for ImageNet-R, Sketch or ObjectNet | None found. ReaL and ReImageNet cover the ImageNet validation set, Multilabelfy covers ImageNet-V2 |
| 21 | Web search, 29 Dec | misclassification detector trained on corrupted versus clean images, natural shift | *Hard or Mislabeled?* (2611.19044). ShiftProbe and CANARY again |

**Seen in search results but not opened, and rejected from the snippet:**
- SURE, RAT, Revisiting Confidence Estimation: these retrain the classifier and test on CIFAR-10-C.
- Medical failure-detection benchmark: augmentation is applied to the classifier, not the detector.
- 2510.20242: CIFAR-10-C and Camelyon, not a comparison of detector training data.
- 2503.20492: few-shot VLM detector tested on R/Sketch, trained clean.
- Taori et al. (NeurIPS 2020): accuracy robustness only. **Open it before citing.** It is the standard reference for robustness to synthetic shifts transferring poorly to natural shifts.

**Not done:**
- Google Scholar directly; searches went through a general web search engine.
- The citation lists of SIRC and ConfidNet (ConfidNet tried on 29 December, refused by the rate limit).
- Semantic Scholar returned only 91 papers citing Jaeger et al., which is probably incomplete.

---

## 4. Papers I am reading myself before relying on them

1. **ShiftProbe** (SSRN 7552640): **done, 29 December.** The full text has no detector fitted on clean photos (Sec. 3.4, 5.5, 5.6, Table 4). Its technical appendix isn't in the PDF.
2. **Kalita & Singh** (2610.36640), Sec. 5.6 and Fig. 4b: the three fitting variants and their numbers.
3. **Jaeger et al.** (2211.15259), Sec. 4.3 and Table 1: the exact wording about ConfidNet, DG and DeVries.
4. **Tomani et al. 2021**, Table 1 and Fig. 5; **Salvador et al.**, Table 2: confirm they report ECE only.
5. **Kamath et al.**, Table 1: the three coverage numbers.

## 5. Side note for Task A

All the published CANARY numbers in `NEXT_TASKS.md` match the PDF:
- Table 7: 0.8757 and 0.8651.
- Table 10: 0.8244 → 0.8306.
- Table 14: 0.8104 → 0.8121.
- Sec. 6.2, last paragraph: +0.0104 on ObjectNet. This is the within-architecture control, which is the `augreg2` checkpoint I use. The main ViT row in Table 14 (`augreg`) shows Δ 0.0000.

The paper doesn't say whether ImageNet-R and ObjectNet predictions are restricted to those sets' classes (Sec. 6.1). Heng & Soh (Sec. 5) restrict them for CLIP, as I do. Chauhan (2612.08927) reports both ways.

Two small inconsistencies in the CANARY paper:
- Table 14's `augreg` ViT row lists e-AURC 103.2 for both methods but a Δ of "0.1↑".
- The ObjectNet size given (16,825) differs from mine (17,261), which the guide already notes.
