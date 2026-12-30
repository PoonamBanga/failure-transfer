# Does Failure Detection Transfer?

**What does a failure detector gain from seeing shifted images, beyond a simple confidence fix?**

> **Status:** an unpublished research write-up. It has not been peer reviewed, and I don't plan to submit it. The experiments are finished, including five extra checks
> whose rules I wrote down before running them. **Read it here: [report/PAPER_DRAFT.md](report/PAPER_DRAFT.md)** (a full draft; I am still revising the text).

An image classifier can be wrong and still sound sure. A failure detector flags the answers that are probably wrong. A common idea is to train it on
corrupted photos (noise, blur, fog) so that it copes with new kinds of images. I train the same detector on matched sets of clean and corrupted photos, and test
both on real shifts, with seven ImageNet models.

![What training on corrupted photos adds, on six test sets](report/figures/fig1_corrupted_vs_clean.png)

*Each dot is one model. Right of zero, corrupted training photos help; left of zero, they hurt. Lines are 95% ranges. This figure uses the original labels.*

## Main findings

- **Most of the gain is repaired confidence.** Averaged over three natural shifts, the detector gains 0.034 and 0.020 failure AUROC over plain confidence on two models whose
  confidence is damaged, and 0.003 or less on the other five. Most of the two large gains is already there after training on clean photos only.
- **Corrupted photos help on strong shifts, and only on some networks.** They clearly help all five ResNets on Sketch and four of them on ImageNet-R. They never clearly help the ViT or CLIP.
- **The harm on ImageNet-V2 is mostly a label effect.** With the original labels, corrupted photos seem to hurt there. When every valid label of a photo counts as right, no clear loss is left.
- **A rival that uses clean photos only does as well or better on average for most models** (my adapted version of CANARY, arXiv 2610.33063).
- **Part of my own prediction failed.** I wrote it down before testing on new photos. The harm on new ImageNet-V2 photos came back, with the original labels, but the help did not carry over to
  ObjectNet, a strong shift made of real photos.

## The five extra checks

I wrote the rules first ([JOURNAL.md](JOURNAL.md), section 27) and report the failed ones as failed (section 28, [results/new_checks.csv](results/new_checks.csv)).

| Check | What came out |
|---|---|
| A. Is the help on ImageNet-R about drawings? | No. Photos of toys, sculptures and origami gain as much as drawings |
| B. Does the harm on ImageNet-V2 stay when every valid label counts? | **Prediction failed:** none of the three clear losses is left |
| C. Does the pattern hold with another detector, and with more or fewer training photos? | **Failed with boosted trees:** the help on Sketch stays, but the harm on ImageNet-V2 doesn't. The signs hold from 2,500 to 25,000 photos |
| D. Does the help appear when the ImageNet-V2 photos are turned into drawings? | Yes for the ResNets, but the drawings are also a very strong shift, so the cause stays open. The ViT clearly loses |
| E. Does the newer training recipe damage confidence outside ResNets too? | Yes. Two RegNets, one per recipe, show the same split, and all four predictions held with the original labels |

## Where to find things

- [report/PAPER_DRAFT.md](report/PAPER_DRAFT.md): the write-up, with its appendix in [report/PAPER_APPENDIX.md](report/PAPER_APPENDIX.md)
- [JOURNAL.md](JOURNAL.md): the full history, with the decisions and mistakes
- [report/LITERATURE.md](report/LITERATURE.md): the literature search
- [report/NOTES.md](report/NOTES.md): what is still open in the text. [report/PAPER_OUTLINE.md](report/PAPER_OUTLINE.md) and [report/NEXT_TASKS.md](report/NEXT_TASKS.md) are older working files

## Status

- [x] Full pipeline written; unit tests pass on CPU (65 tests, incl. a synthetic end-to-end run)
- [x] Kaggle datasets chosen and checked (see [Data you need on Kaggle](#data-you-need-on-kaggle))
- [x] Step 1 runs on an Apple-silicon Mac (MPS) as well as CUDA; Mac is now the main route
- [x] Smoke test on the Mac (dataset check, corruption check, fp16 vs fp32 check, 512-image extraction)
- [x] Full feature extraction on the Mac → `cache/`
- [x] Steps 2–5 on real features (first full run 27 Dec 2026; kNN k and ImageNet-R references fixed)
- [x] SIRC baseline, confidence/OOD/both groups, paired bootstrap intervals
- [x] Fitting-set comparison: 100 vs 20 training images per class (`scripts/run_fit_comparison.sh`;
  results in `results/100-training-photos-per-class/` and `results/20-training-photos-per-class/`)
- [x] Clean vs synthetic training images for the learned detector, equal sizes (`--protocol clean_vs_synth`)
- [x] Main table, rows A to F, on seven models (`scripts/run_main_table.sh`)
- [x] How damaged each model's confidence is, next to what the detector gains (`scripts/09_confidence_damage.py`)
- [x] The closest rival, CANARY, adapted to my fitting set (`ftransfer/canary.py`, rows N, D+ and E+ of the main table)
- [x] Hand labels for 102 "familiar but wrong" images by two people (`scripts/07_label_sheet.py`, `scripts/08_read_labels.py`, `scripts/15_compare_labellers.py`)
- [x] Prediction written first, then tested on ObjectNet and two more ImageNet-V2 sets (`scripts/run_new_shifts.sh`): one part failed, one held
- [x] Gain split in three with stricter statistics, unseen corruptions, score importance, near-copies (steps 10–12)
- [x] Paper outline and four figures (`report/`, `scripts/13_figures.py`)
- [x] Literature search (`report/LITERATURE.md`)
- [x] My CANARY compared with the published numbers: all three gains within 0.001 (`scripts/14_canary_published.py`, `results/canary_vs_published.csv`)
- [x] Five more checks with the rules published first (`scripts/run_extra_checks.sh`, `JOURNAL.md`, sections 27 and 28): the help on ImageNet-R is not about drawings, and the harm on ImageNet-V2 is mostly a label effect
- [ ] Write-up: every section has a first draft (`report/PAPER_DRAFT.md`); still to do: my own words and the open points in `report/NOTES.md`

## Results

The numbers are in `results/` (`benchmark.csv`, `transfer_loso.csv`, `transfer_synth2nat.csv`,
`transfer_clean_vs_synth.csv`, `quadrants/`). Every one comes from a script's output. The table the paper is built on is
`main_table.csv`; `new_checks.csv` lists the rules of the five later checks and what came out. [JOURNAL.md](JOURNAL.md) explains how the project got there.

**In short:** most of what the detector gains from training on corrupted photos is repaired confidence. The corrupted photos themselves help the ResNets and RegNets on strong shifts, and never
clearly help the ViT or CLIP. The harm I first saw on ImageNet-V2 is mostly a label effect. CANARY, which uses clean photos only, does as well or better on average for most models.

## Pipeline

```
01_extract.py   GPU (Mac/CUDA) run each model once per dataset -> cache/<model>/<dataset>.npz
02_score.py     CPU           fit feature detectors on ID data; score everything -> scores/
03_benchmark.py CPU           how well each score finds wrong answers
04_quadrants.py CPU           familiar or not x right or wrong: counts, cross-model overlap, example image lists
05_transfer.py  CPU           does the detector transfer: leave-one-shift-out, synthetic->natural, clean vs synthetic training, cross-model
06_main_table.py CPU          main table: MSP, simple repairs, SIRC, CANARY, detectors trained on clean / corrupted / natural shifts
07_label_sheet.py CPU         page for labelling "familiar but wrong" images by hand
08_read_labels.py CPU         turn the hand labels into results/hand_labels.csv
09_confidence_damage.py CPU   how damaged each model's confidence is -> results/confidence_damage.csv
10_gain_split.py CPU          gain split into simple repair / clean photos / corrupted photos, 4 metrics, Holm correction
11_extra_checks.py CPU        corruptions the detector never saw; which scores it needs
12_near_duplicates.py GPU/CPU near-copies between the test sets and the photos the detectors learn from
13_figures.py   CPU           the paper's figures, drawn from results/ -> report/figures/
14_canary_published.py CPU    my CANARY against the numbers in its paper
15_compare_labellers.py CPU   how often two people agree on the hand labels
16_v2_unshared_photos.py CPU  the new V2 results without the photos shared with the main V2 set
17_setup_numbers.py CPU       accuracies, training-set sizes and accuracy drops for the paper's setup section
18_appendix_tables.py CPU     the paper's appendix tables, from results/ -> report/PAPER_APPENDIX.md
19_imagenet_r_by_type.py CPU  ImageNet-R split into photos of objects and drawn or painted pictures (check A)
20_v2_multilabel.py CPU       ImageNet-V2 with every valid label counted as right (check B)
21_new_checks_summary.py CPU  the five extra checks against the rules written before them -> results/new_checks.csv
22_drawn_examples.py CPU      what the drawn versions of the ImageNet-V2 photos look like
23_v2_multilabel_headline.py CPU  the paper's average gains, and CANARY, with every valid label on ImageNet-V2
```

Only step 1 needs a GPU, and an Apple-silicon Mac is enough (see [Running step 1 on a Mac](#running-step-1-on-a-mac)).
Steps 2–5 run on the CPU:

```bash
cd ~/research/failure-transfer
../.venv/bin/pytest -q                       # 65 tests, including a synthetic end-to-end run
../.venv/bin/python scripts/02_score.py --config configs/experiment.json --family imagenet
../.venv/bin/python scripts/03_benchmark.py --bootstrap 1000
../.venv/bin/python scripts/04_quadrants.py
../.venv/bin/python scripts/05_transfer.py --protocol loso --bootstrap 1000 --out results/transfer_loso.csv
../.venv/bin/python scripts/05_transfer.py --protocol synth2nat --bootstrap 1000 --out results/transfer_synth2nat.csv
../.venv/bin/python scripts/05_transfer.py --protocol clean_vs_synth --train-sizes 5000 30000 --bootstrap 1000 --out results/transfer_clean_vs_synth.csv
```

## Reproduce the paper

Every table and figure comes from one script. The order, once the data are in `data/` (each command is taken from the script's own docstring; the list has not been run in one go):

```bash
caffeinate -i bash scripts/run_main_table.sh    # features, scores, results/main_table.csv
caffeinate -i bash scripts/run_new_shifts.sh    # ObjectNet and two more V2 sets: results/new_shifts.csv
../.venv/bin/python scripts/06_main_table.py --bootstrap 0 --out /tmp/main.csv --save-to scores_detectors
../.venv/bin/python scripts/06_main_table.py --test-kind new_natural --bootstrap 0 --out /tmp/new.csv --save-to scores_detectors
../.venv/bin/python scripts/10_gain_split.py --out results/gain_split.csv                                   # Figures 1 and 4
../.venv/bin/python scripts/10_gain_split.py --kind new_natural --out results/gain_split_new_shifts.csv
../.venv/bin/python scripts/09_confidence_damage.py                                                         # Figure 2
../.venv/bin/python scripts/11_extra_checks.py --out-dir results
../.venv/bin/python scripts/12_near_duplicates.py --out results/near_duplicates.csv
../.venv/bin/python scripts/14_canary_published.py --models resnet50_a1 vit_b16
../.venv/bin/python scripts/16_v2_unshared_photos.py
../.venv/bin/python scripts/17_setup_numbers.py                                                            # Table 1
caffeinate -i bash scripts/run_extra_checks.sh  # the five extra checks of JOURNAL.md, sections 27 and 28: results/new_checks.csv
../.venv/bin/python scripts/13_figures.py
../.venv/bin/python scripts/18_appendix_tables.py
```

Appendix F also needs `scripts/run_fit_comparison.sh` and `06_main_table.py --canary-fit imagenet_train100` (design decisions 3 and 15), and the hand labels need steps 7, 8 and 15. The two new ImageNet-V2 sets come from the ImageNetV2 authors' Hugging Face page and ObjectNet from a WebDataset copy on Hugging Face (`scripts/fetch_new_shifts.py`).

## Running step 1 on a Mac

The models are only run forward (no training), so Apple's GPU (MPS) is enough. Measured on an
Apple M5 (16 GB), batch 64, fp16 autocast: ResNet-50 220 img/s, ViT-B/16 192 img/s, CLIP B/32
608 img/s, so about 88 img/s for all three together. The same script uses CUDA on Kaggle or
Colab (`--device auto`), so there is one version of the code.

**Precision: use fp32.** Smoke test, 512 images each of ImageNet val, fog s3 and Gaussian noise s5
(27 Dec 2026): fp16 changed up to 1.2% of top-1 predictions (CLIP on Gaussian noise s5; 0–0.2%
elsewhere) and accuracies by at most 0.2 points. fp32 runs all three models at about 38 img/s
including loading (512 images in 13.4 s), so the full ImageNet family takes about 80 minutes.

```bash
cd ~/research/failure-transfer
../.venv/bin/pip install timm open_clip_torch imagecorruptions
# 1. download the four datasets into data/ (git-ignored) with the Kaggle CLI (about 20 GB; commands in scripts/make_config.py)
# 2. find them and write configs/experiment.json
../.venv/bin/python scripts/make_config.py --base data
../.venv/bin/python scripts/check_corruptions.py --config configs/experiment.json
# 3. smoke test in fp32 and fp16 on the same 512 images, then compare
for p in fp32 fp16; do
  ../.venv/bin/python scripts/01_extract.py --config configs/experiment.json --family imagenet \
      --limit 512 --precision $p --out cache_smoke_$p --datasets imagenet_val imagenet_r imagenet_c-fog-s3
done
../.venv/bin/python scripts/compare_caches.py cache_smoke_fp32 cache_smoke_fp16
# 4. full run (keep the Mac awake and plugged in)
caffeinate -i ../.venv/bin/python scripts/01_extract.py --config configs/experiment.json --family imagenet \
    --out cache --precision fp32 --num-workers 8 --batch-size 64
```

`--limit` spreads its images evenly over each dataset, so a 512-image smoke test covers about
500 classes and its accuracies are meaningful. Record the device and precision used (they are also
saved in each cache file's `meta`).

## Design decisions (each needs a sentence in the paper)

1. **Models:** ResNet-50 (`resnet50.tv2_in1k`; timm reports 80.85% top-1 at 224px),
   ViT-B/16 (`vit_base_patch16_224.augreg2_in21k_ft_in1k`), zero-shot CLIP ViT-B/32
   (`ViT-B-32-quickgelu` + OpenAI weights; open_clip warns that plain `ViT-B-32` mismatches
   the OpenAI activation function; prompt "a photo of a {class}."). Record timm/open_clip versions.
2. **Common preprocessing:** every ImageNet model sees Resize(256, bicubic) + CenterCrop(224), so
   all models get identical pixels and one data pass feeds all three. Accuracies may sit slightly
   below published numbers. Report the accuracies you measure.
3. **No ImageNet training set needed.** The 50k ImageNet val images are split per class into
   *fit* (20k; fits Mahalanobis/kNN/GDA), *calib* (5k; thresholds and score normalisation) and
   *test* (25k). The feature detectors therefore see 20 images per class, not 1,281 as in their
   papers. To check whether this holds them back, `scripts/fetch_train_subset.py` downloads 100
   ImageNet *training* images per class (about 11 GB, from TFRecord shards on Kaggle) and
   `02_score.py --fit-dataset imagenet_train100` refits the feature detectors on them. Calib and
   test stay the same, so the runs can be compared directly. The models were trained on these
   images, so I also fit on 20 of them per class (`--fit-per-class 20`): 20 vs 100 training images
   shows the effect of the number of images, and 20 val vs 20 training images shows the effect of
   using images the model has already seen. `scripts/run_fit_comparison.sh` runs all of it.
4. **Synthetic shifts in the same label space:** ImageNet-C-style corruptions (10 types ×
   severities 3 and 5, via the `imagecorruptions` package; run `scripts/check_corruptions.py`
   first, because some corruptions break with recent scikit-image) applied on the fly to 2,000 images
   from the *test* split. This makes "synthetic → natural" a clean experiment, because the label
   space and models stay the same. CIFAR-10-C → ImageNet is the harder, cross-model version (`--protocol cross`).
5. **ImageNet-R** has 200 classes, so the model's outputs, Mahalanobis and GDA are restricted to
   those classes. Its in-distribution reference is matched: the ImageNet val images of the same 200
   classes, scored with the same restriction (`scores/<model>/ref/imagenet_r__{calib,test}.npz`).
   Normalisation, quadrant thresholds, SIRC's constants and OOD AUROC for ImageNet-R all use it.
6. **Score normalisation for transfer:** each score is standardised with the median and IQR of the
   same model's matching *calib* scores, so no labels from the target shift are used.
7. **Fair baseline:** the "best single score" is chosen on the *training* shifts, never on the
   held-out one.
8. **Detectors:** MSP, max logit, energy, entropy, DOCTOR (no input perturbation), Mahalanobis
   (penultimate layer, tied covariance, no input preprocessing), kNN (k chosen on the ID calib
   split from 1–200, because the fitting set has 20 images per class; the paper used k=1000 on all
   of ImageNet train), and DDU-style GDA (tied covariance on
   ImageNet, full on CIFAR; no spectral norm, so not full DDU). The top-2 margin is included as an
   extra cheap feature. **SIRC** (Xia & Bouganis, 2022) is a fixed-rule baseline that mixes a softmax
   score with a feature score. Formula and constants checked against the paper (Eq. 8; a = mean − 3·std,
   b = 1/std of the feature score on ID data) and the authors' code. I run the paper's four versions
   (MSP or entropy, combined with the feature L1 norm or a ViM-style residual), the authors' MSP + kNN,
   and my MSP + Mahalanobis. The constants come from the matching ID calib scores; the paper allows
   training or validation data. My residual centres features at their mean instead of ViM's
   −pinv(W)b, because CLIP's zero-shot head has no bias.
9. **Score groups for the main question:** `05_transfer.py --groups default` trains three detectors
   on the same data: confidence only (6 logit scores), OOD only (Mahalanobis, kNN, GDA) and both.
   Max logit and energy count as confidence scores because they come from the logits.
10. **Metrics:** failure AUROC (errors = positive class), AURC, E-AURC, AUGRC, FPR@95%TPR,
   plus OOD AUROC (shift vs ID test) for contrast. `--bootstrap N` gives 95% intervals on failure
   AUROC and *paired* intervals on differences (each score vs MSP; between transfer groups), all
   scores sharing the same resamples.
11. **Does the learned detector need shifted images?** `--protocol clean_vs_synth` trains it on clean ID
   images and on synthetic shifts, with the same number of images (5,000 and 30,000), averaged over 10
   random training samples. The clean images are the calib and test splits, which the feature detectors
   were not fitted on. At 30,000 every clean image is used, so its draws are identical (`draw_sd` = 0).
   Two differences remain: the synthetic set is 20 corrupted versions of 2,000 photos, and it contains
   more wrong predictions (`train_error_rate`).
12. **Main table (`06_main_table.py`).** Every clean test photo also gets one random corruption (`imagenet_c_mix`,
   25,000 images), so detectors can be trained on the *same* photos clean and corrupted. Each of 20 draws takes
   12,500 photos, and both sets are cut to the same number of right and of wrong answers. The 95% intervals
   resample the test images and use a different training draw each time, so they cover both.
   The simple repairs (temperature scaling, MaxLogit-pNorm) are tuned on the clean calib images only.
13. **Two extra ResNet-50s:** `resnet50_plain` (`resnet50.tv_in1k`: cross-entropy, no label smoothing, mixup or
   CutMix) and `resnet50_a1` (`resnet50.a1_in1k`: label smoothing 0.1, mixup and CutMix as in the main ResNet-50,
   but binary cross-entropy).
14. **Two ResNet-101s as a second case:** `resnet101` (`resnet101.tv2_in1k`, torchvision's newer recipe, like the main
   ResNet-50) and `resnet101_plain` (`resnet101.tv_in1k`, the older recipe). What I expected was written in
   [JOURNAL.md](JOURNAL.md) before running them.
15. **CANARY as a rival, adapted:** the paper's k = 100 needs more photos per class than I have, so k and the mixing weight are
   chosen on the clean calib photos; `ftransfer/canary.py` lists every change. D+ and E+ are D and E with CANARY's distance as a
   tenth score, so that both sides have the same information. The check with 100 photos per class is in
   `results/100-training-photos-per-class/canary.csv` (`06_main_table.py --canary-fit imagenet_train100`).

16. **New test sets (`scripts/fetch_new_shifts.py`, `scripts/run_new_shifts.sh`):** ObjectNet and the "threshold 0.7" and "top images"
   versions of ImageNet-V2. They have their own table (`results/new_shifts.csv`) and never enter the main table. ObjectNet is used only for testing, as
   its authors require. I keep the 104 classes that match exactly one ImageNet class (`configs/objectnet_classes.json`), let the models choose among those
   only, and cut 4 pixels off each side: in this copy the red border has spread 3 pixels into the photo.
17. **Stricter statistics (`10_gain_split.py`):** 10,000 bootstrap resamples; Holm correction over all models and test sets for each part of the gain; differences whose
   whole 95% range lies within 0.01 are called too small to matter (this margin was chosen after the main table was known).

## Data you need on Kaggle

Attach these with **Add Input**. The notebook finds and checks them automatically
(`ftransfer/kaggle_paths.py`). Cite these exact copies in the paper:

| Dataset | Kaggle copy (checked Nov 2026) | Notes |
|---|---|---|
| ImageNet val (50k) | `tusonggao/imagenet-validation-dataset` | 1000 WordNet-ID folders × 50. One file (`n13133613/ILSVRC2012_val_00019877.JPEG`) differs in size from another Kaggle copy, so one of the two was re-saved; negligible, but worth a footnote |
| ImageNet-V2 (matched frequency) | `derrickdaniel/imagenet-v2-test` | use only `…/imagenetv2-matched-frequency-format-val/` (folders 0–999); ignore its TFDS files and the 10,000 shrunk `imagenet_*.jpeg` |
| ImageNet-R | `mauricioalvarezj/imagenet-r` | original files; avoid the Hugging Face re-export, which is re-encoded |
| ImageNet-Sketch | `wanghaohan/imagenetsketch` | contains two identical copies; the path finder uses `sketch/` only (50,889 images) |
| CIFAR-10-C (optional) | `harshadakhatu/cifar-10-c` | 19 corruption files, each stacking severities 1→5 (10,000 images each), + `labels.npy` |

**Budget:** about 180k ImageNet-family images × 3 models. Image decoding and the
corruptions are the slow part, not the GPU. Expect a few GPU hours in total, and
use `--datasets` to split the work across sessions. The cache is about 3–4 GB.

## Not built yet

- **Agreement signals (parked):** augmentation consistency (needs extra flipped/cropped forward passes in
  `01_extract.py`) and 3-model disagreement (can be computed from existing caches).
- **Camelyon17-WILDS:** optional; needs a trained model. Add a `wilds` dataset type and a
  checkpoint loader if you include it.

## Problems & fixes log

Every problem I hit, what caused it and how it was fixed. Newest first.

| Date | Problem | Cause | Fix | Status |
|---|---|---|---|---|
| 28 Dec 2026 | AUGRC and failure AUROC disagreed for the ViT on ImageNet-R | The trained detector's probability rounded to exactly 1.0 for 42% of the photos, and tied photos can't be ranked. This made training on clean photos look worse than it is | Rank by the log-odds (`wrong_score` in `ftransfer/transfer.py`). All tables rerun; only ImageNet-R changes, mostly for the ViT (E−D +0.027 → +0.002). Covered by a test | Fixed |
| 28 Dec 2026 | Leave-one-shift-out would have trained on ObjectNet | `05_transfer.py` trains on every scored set except one | It skips the sets kept for testing (`"kind": "new_natural"`). Caught before ObjectNet was scored; covered by a test | Fixed |
| 28 Dec 2026 | NumPy printed `overflow` / `invalid value encountered in matmul` while scoring | False alarms: no score is NaN or infinite, and recomputing kNN, Mahalanobis and residual scores for 400 ImageNet-Sketch images per model in PyTorch (float64) gave the same values (Mahalanobis up to a constant factor of 1.01 from the covariance denominator) | None needed | Checked |
| 28 Dec 2026 | Extraction would have stopped on the training photos with `KeyError: '.done'` | `fetch_train_subset.py` keeps its progress in a `.done` folder next to the class folders, and the loader rejects any folder that is not a class | The loader skips hidden folders; unknown class folders still raise an error. Covered by a test | Fixed |
| 28 Dec 2026 | The training-photo download stopped after 20 of 176 shards | It was tied to the session that started it, which ended | Restarted as its own process; it resumes from the finished shards | Fixed |
| 27 Dec 2026 | On ImageNet-R, the learned confidence-only detector fell far below MSP (ResNet-50 0.795 vs 0.865) | ImageNet-R scores use 200-class outputs, but were standardised against 1,000-class calib scores, so entropy, energy and the rest sat on a different scale from training | Matched references: ID images of the same 200 classes, scored the same way, used for normalisation, thresholds, SIRC and OOD AUROC | Fixed |
| 27 Dec 2026 | kNN ranked errors *below* correct answers on ImageNet val (failure AUROC 0.32–0.35) | `knn_k` was 50 but the fit split has only 20 images per class, so the 50th neighbour is always another class and the score measured how crowded a class region is | `"knn_k": "auto"`: `02_score.py` picks k from [1, 2, 5, 10, 20, 50, 100, 200] by failure AUROC on the ID *calib* split (no shift data). Chosen: ResNet-50 1, ViT 2, CLIP 1; failure AUROC on ID test now 0.69 / 0.74 / 0.59 | Fixed |
| 27 Dec 2026 | Scoring run took 1 h 43 min instead of 2 min | The Mac went to sleep: only the extraction was wrapped in `caffeinate` | Run long CPU steps with `caffeinate -i` too | Fixed |
| 27 Dec 2026 | On the Mac, 512 images took 395 s instead of ~13 s | macOS starts DataLoader workers with `spawn`; spawned workers loaded images ~50x slower than the main process (cause inside macOS not pinned down) | `--worker-start auto` uses `fork` on macOS: 512 images in 13.4 s, outputs bit-identical to the spawn run (checked with `compare_caches.py`) | Fixed |
| 27 Dec 2026 | fp16 on MPS is not exactly fp32 | Half-precision rounding flips near-tie predictions | Measured: up to 1.2% of predictions differ (CLIP, Gaussian noise s5). Full run uses fp32 | Decided: fp32 |
| 27 Dec 2026 | Kaggle GPU sessions sat in a queue for a long time | Shared free GPU quota | Step 1 now also runs on Apple-silicon GPUs (MPS); `--device auto` picks CUDA, MPS or CPU, so there is still one code path | Fixed |
| 27 Dec 2026 | `fog` corruption crashes with `AttributeError: np.float_ was removed` | `imagecorruptions` 1.1.2 uses `np.float_`, which NumPy 2.0 removed | `ftransfer.data.import_corrupt` restores the alias (`np.float_ = np.float64`, which is what it always was), so the output is unchanged; covered by a test | Fixed |
| 27 Dec 2026 | A 512-image smoke test covered only ~10 classes | `--limit` took the first N images and datasets are stored in class order | `--limit` now spreads its images evenly over the dataset | Fixed |
| 26 Nov 2026 | Some ImageNet-C-style corruptions (e.g. `glass_blur`, `gaussian_blur`) crash | `imagecorruptions` 1.1.2 (its latest release, Dec 2020) calls scikit-image's `gaussian(..., multichannel=True)`, which newer scikit-image removed ([issue #30](https://github.com/bethgelab/imagecorruptions/issues/30)) | `scripts/check_corruptions.py` tests every corruption on Kaggle first; drop the failing ones from the config and list the ones used in the paper | Workaround; check on Kaggle |
| 26 Nov 2026 | CLIP ViT-B/32 with OpenAI weights would silently use the wrong activation function | The plain `ViT-B-32` config in open_clip uses GELU, but the OpenAI weights were trained with QuickGELU | Use `ViT-B-32-quickgelu` | Fixed before first commit |

## License

MIT, see [LICENSE](LICENSE).
