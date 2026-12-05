# Does Failure Detection Transfer?

*Distinguishing unfamiliar inputs from wrong predictions under natural distribution shifts.*

OOD detectors flag inputs that look unfamiliar. Deployment needs something
different: flags on predictions that are wrong. This project measures where the
two diverge, and whether a failure detector trained on some shifts still works on
shifts it has never seen.

| RQ | Question | Script | Output |
|---|---|---|---|
| 1 | How well do OOD/confidence scores separate correct from wrong predictions under shift? | `03_benchmark.py` | `results/benchmark.csv` |
| 2 | What do "unfamiliar but correct" and "familiar but wrong" cases look like; are they the same across models? | `04_quadrants.py` | `results/quadrants/` |
| 3 | Does a learned failure detector transfer to unseen shifts, and do synthetic corruptions teach anything about natural shifts? | `05_transfer.py` | `results/transfer_*.csv` |
| 4 | (optional) Do combined signals transfer better? | not built yet | |

**Minimum viable paper:** RQ1–3 on the ImageNet family alone.

## Status

- [x] Full pipeline written; unit tests pass on CPU (19 tests, incl. a synthetic end-to-end run)
- [x] Kaggle datasets chosen and checked (see [Data you need on Kaggle](#data-you-need-on-kaggle))
- [ ] Smoke test on Kaggle (dataset check, corruption check, 512-image extraction)
- [ ] Full feature extraction → download `cache/`
- [ ] Steps 2–5 on real features
- [ ] RQ4 (optional), figures, paper

## Results

*No results yet.* Every number will come from a script's output.

## Pipeline

```
01_extract.py   GPU (Kaggle)  run each model once per dataset -> cache/<model>/<dataset>.npz
02_score.py     CPU           fit feature detectors on ID data; score everything -> scores/
03_benchmark.py CPU           RQ1 table
04_quadrants.py CPU           RQ2 counts, cross-model overlap, example image lists
05_transfer.py  CPU           RQ3 leave-one-shift-out, synthetic->natural, cross-model
```

Only step 1 needs a GPU. Download `cache/` from Kaggle once; everything else runs on your Mac:

```bash
cd ~/research/failure-transfer
../.venv/bin/pytest -q                       # 19 tests, including a synthetic end-to-end run
../.venv/bin/python scripts/02_score.py --config configs/experiment.json --family imagenet
../.venv/bin/python scripts/03_benchmark.py --bootstrap 1000
../.venv/bin/python scripts/04_quadrants.py
../.venv/bin/python scripts/05_transfer.py --protocol loso
../.venv/bin/python scripts/05_transfer.py --protocol synth2nat
```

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
   papers. State this, and expect it to handicap them somewhat.
4. **Synthetic shifts in the same label space:** ImageNet-C-style corruptions (10 types ×
   severities 3 and 5, via the `imagecorruptions` package; run `scripts/check_corruptions.py`
   first, because some corruptions break with recent scikit-image) applied on the fly to 2,000 images
   from the *test* split. This makes "synthetic → natural" a clean experiment, because the label
   space and models stay the same. CIFAR-10-C → ImageNet is the harder, cross-model version (`--protocol cross`).
5. **ImageNet-R** has 200 classes, so the model's outputs, Mahalanobis and GDA are restricted to
   those classes.
6. **Score normalisation for transfer:** each score is standardised with the median and IQR of the
   same model's *calib* scores, so no labels from the target shift are used.
7. **Fair baseline:** the "best single score" is chosen on the *training* shifts, never on the
   held-out one.
8. **Detectors:** MSP, max logit, energy, entropy, DOCTOR (no input perturbation), Mahalanobis
   (penultimate layer, tied covariance, no input preprocessing), kNN (k=50, scaled down from the
   paper's k=1000 because the fitting set is smaller), and DDU-style GDA (tied covariance on
   ImageNet, full on CIFAR; no spectral norm, so not full DDU). The top-2 margin is included as an
   extra cheap feature.
9. **Metrics:** failure AUROC (errors = positive class), AURC, E-AURC, AUGRC, FPR@95%TPR,
   plus OOD AUROC (shift vs ID test) for contrast. Use `--bootstrap` for confidence intervals.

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

- **RQ4 / Step 6:** augmentation consistency (needs extra flipped/cropped forward passes in
  `01_extract.py`) and 3-model disagreement (can be computed from existing caches).
- **Camelyon17-WILDS:** optional; needs a trained model. Add a `wilds` dataset type and a
  checkpoint loader if you include it.
- **Figures:** plot from the CSVs in a notebook of your own. The analysis and its interpretation are yours to write.

## Problems & fixes log

Every problem we hit, what caused it and how it was fixed. Newest first.

| Date | Problem | Cause | Fix | Status |
|---|---|---|---|---|
| 26 Nov 2026 | Some ImageNet-C-style corruptions (e.g. `glass_blur`, `gaussian_blur`) crash | `imagecorruptions` 1.1.2 (its latest release, Dec 2020) calls scikit-image's `gaussian(..., multichannel=True)`, which newer scikit-image removed ([issue #30](https://github.com/bethgelab/imagecorruptions/issues/30)) | `scripts/check_corruptions.py` tests every corruption on Kaggle first; drop the failing ones from the config and list the ones used in the paper | Workaround; check on Kaggle |
| 26 Nov 2026 | CLIP ViT-B/32 with OpenAI weights would silently use the wrong activation function | The plain `ViT-B-32` config in open_clip uses GELU, but the OpenAI weights were trained with QuickGELU | Use `ViT-B-32-quickgelu` | Fixed before first commit |

## License

MIT, see [LICENSE](LICENSE).
