# What Does a Failure Detector Gain from Seeing Shifted Images?

> **Draft notes, not part of the paper.** Every section now has a first draft (29 December 2026). The claims were rewritten on the same day, after five more checks (`JOURNAL.md`, sections 27 and 28). Sections 3 and 4 were checked again against `results/`; Sections 1, 2 and 5 to 7 are new. Every number comes from `results/`. The appendix is `PAPER_APPENDIX.md`, written by `scripts/18_appendix_tables.py`: don't edit its numbers by hand. Citations show arXiv numbers so they are easy to check; change them to the venue's style at the end.
>
> [TODO before submitting]
> - Put every section into my own words, Sections 3 and 4 too.
> - Read before citing: Anzaku et al. (2401.17736, Sections 3 and 4), Volkov et al. (2608.13783, Section 5.3), Radosavovic et al. (2003.13678) and Winnemöller et al. (2012; only its Crossref record was checked).
> - Open before citing: Taori et al. (2007.00644), ObjectNet (Barbu et al.), the torchvision recipe post (Vryniotis), and the background papers that were checked for title and venue only (Xia & Bouganis, Guérin et al., Averly & Chao, Yang et al.; `LITERATURE.md`, section 2f). The ResNet, ViT and ImageNet papers were checked for title and authors only.
> - ShiftProbe: copy its full title from the SSRN PDF. A web search on 29 December did not find it again, so keep the PDF.
> - Add the first names of the 2026 authors (Shin & Kim, Kalita & Singh, Li & Wang, Guo) from the papers.
> - Section 3.3: say why five ImageNet-C types were left out (impulse noise, glass blur, zoom blur, frost, elastic transform).
> - Add the code link and commit, and cut to the venue's page limit.

## Abstract

A failure detector gives each answer of an image classifier a score that should be high when the answer is wrong. A common idea is to train it on corrupted photos, so that it has seen shifted images before it meets real ones. But a learned detector can also win for a simpler reason: it can repair a model whose confidence is damaged. I separate the two. The same detector, a logistic regression on nine scores, is trained on matched sets of clean and corrupted photos for seven ImageNet classifiers, and tested on ImageNet-V2, ImageNet-R and ImageNet-Sketch. Averaged over these three shifts, the corruption-trained detector beats plain confidence by a sizeable margin only on the two models with damaged confidence (+0.034 and +0.020 failure AUROC), and most of that gain appears without a single corrupted photo. The corrupted photos themselves help on some networks and on strong shifts: the five ResNets on Sketch and four of them on ImageNet-R, where photos of toys and sculptures gain as much as drawings. They never clearly help the ViT or CLIP. On ImageNet-V2 they seemed to hurt, and a prediction written down first found the same harm on two new versions of that set. But this harm is mostly a label effect: when every valid label of a photo counts as right, it disappears or turns into a small gain. The other half of the prediction, help on ObjectNet, failed. A RegNet trained with two recipes repeats the main pattern. Finally, CANARY, a published method that sees only clean photos, matches or beats the corruption-trained detector on average for all seven models, or for five of the seven when every valid label counts. Before training a detector on corrupted photos, it is worth checking for damaged confidence and trying a clean-photo method. Before blaming them for harm, it is worth checking the labels.

## 1. Introduction

An image classifier in use should warn when its answer is probably wrong, so that a person can check it or the system can decline to answer. A *failure detector* does this: it gives each answer a score that should be higher when the answer is wrong. The simplest detector is the model's own confidence, its top softmax probability (MSP; Hendrycks and Gimpel, arXiv 1610.02136), and it is hard to beat. In a broad comparison of failure detectors under shift, none of the published methods beat it overall (Jaeger et al., arXiv 2211.15259). Scores that measure how unfamiliar an input looks are no answer on their own either. They are built to find shifted images, and a familiar-looking image can still be answered wrongly (Xia and Bouganis, arXiv 2207.07506; Guérin et al., arXiv 2211.16158). In my experiments, too, each of them ranks wrong answers well below plain confidence (Appendix F, three models).

A natural next step is to learn a detector. A small model on top of the classifier can combine several scores, and it can be trained on labelled examples of the classifier's own mistakes. If these examples include corrupted photos, with noise, blur or fog, the hope is that the detector learns what shifted images look like and copes better when real shifts arrive. Recent work trains error detectors on corrupted images (ShiftProbe, SSRN 7552640; Kalita and Singh, arXiv 2610.36640), and the same idea has been used to tune calibration methods (Tomani et al., arXiv 2012.10988; Salvador et al., arXiv 2106.03762).

Such a detector can also win for a reason that has nothing to do with shift. Label smoothing makes a model's confidence rank its own mistakes worse (Xia et al., arXiv 2403.14715). Many ImageNet classifiers gain from a simple post-hoc fix of their confidence, and the authors of that fix suspect training ingredients such as label smoothing and mixup (Cattelan and Silva, arXiv 2305.15508). A learned combination of scores computed from the logits can repair part of this damage, with or without shifted photos. If a detector trained on corrupted photos is compared only with plain confidence, the corrupted photos get credit for a repair that clean photos would have given too. The fair comparison is with the same detector trained on clean photos, on matched training sets, and with a simple confidence repair.

This paper asks what a failure detector gains from seeing shifted images, beyond a simple confidence fix. I use seven pretrained ImageNet classifiers: four ResNets from two training recipes, ResNet-50 A1, a ViT-B/16 and zero-shot CLIP. For each, I train the same detector, a logistic regression on six confidence scores and three unfamiliarity scores, once on clean and once on corrupted photos. Both training sets start from the same 12,500 drawn photos and are cut to the same numbers of right and wrong answers. I test both detectors on three natural shifts, ImageNet-V2, ImageNet-R and ImageNet-Sketch, and split their gain over plain confidence into three parts: a simple repair of the confidence score, learning from clean photos, and seeing corrupted instead of clean photos. Because I noticed the main pattern only after looking at these results, I then wrote down a prediction and tested it on three sets I had not used. Later I wrote down rules for five more checks, made them public in the project repository, and only then ran them (Sections 4.5 and 4.6). I also compare with CANARY (arXiv 2610.33063), a recent method that trains nothing and uses clean photos only. Throughout, "hurts" means compared with the same detector trained on clean photos.

I find five things:

1. **Most of the average gain is repaired confidence.** Averaged over the three natural shifts, the corruption-trained detector beats plain confidence by a sizeable margin only on the two models trained with torchvision's newer recipe, whose confidence is damaged (+0.034 and +0.020 failure AUROC). About three quarters and four fifths of these gains are already there without a single corrupted photo (Section 4.1). A RegNet trained with the simple and the newer recipe shows the same split (Section 4.6).
2. **Corrupted photos help on strong shifts, and only on some networks.** After a Holm correction, they help the five ResNets on Sketch and four of them on ImageNet-R. On ImageNet-R the help is the same for photos of toys, sculptures and origami as for drawings. They never clearly help the ViT or CLIP, and on drawn versions of photos they clearly hurt the ViT (Sections 4.2, 4.5 and 4.6).
3. **The harm on ImageNet-V2 is mostly a label effect.** With the original labels, corrupted photos clearly hurt three models there. When every valid label counts as right, none of these losses remains, and the average over the seven models turns from −0.005 to +0.005 (Section 4.5).
4. **Part of my prediction failed.** I had predicted help on ObjectNet and no help on two new versions of ImageNet-V2. The second part held, with the original labels. The first part failed: by the rule I had fixed, two models gained on ObjectNet, where I had predicted at least four (Section 4.3).
5. **A strong rival needs no shifted photos.** CANARY beats the corruption-trained detector on average on six of the seven models and ties on CLIP. With every valid label on ImageNet-V2 it is ahead on four, ties on one and is slightly behind on two (Section 4.4).

I found no earlier paper that trains the same failure detector on clean and on corrupted photos and compares the two on natural shifts. Parts of this question have been studied, and Section 2 says where.

## 2. Related work

**Failure detection and unfamiliar inputs.** Plain confidence (MSP) is the standard baseline for finding wrong answers (Hendrycks and Gimpel, arXiv 1610.02136). Jaeger et al. (arXiv 2211.15259) compared many scoring functions under corruption, sub-class and new-class shifts and found that none of the published ones beat it overall. In their study, learned detectors such as ConfidNet (Corbière et al., arXiv 2012.06508), trained on clean data, did not carry over to corruption and sub-class shifts. How unfamiliar inputs relate to wrong answers has been studied from several sides (Xia and Bouganis, arXiv 2207.07506; Guérin et al., arXiv 2211.16158; Yang et al., arXiv 2310.01755), and Averly and Chao (arXiv 2304.06813) argue that a detector should flag every input the model gets wrong, whatever the cause. Selective classification under shift has also been studied with scores that need no training (Liang et al., arXiv 2405.05160) and with scores fitted on clean data (Heng and Soh, arXiv 2505.15008).

**Fixing confidence.** Temperature scaling divides the logits by one number before the softmax (Guo et al., arXiv 1706.04599). Cattelan and Silva (arXiv 2305.15508) found that many ImageNet classifiers have a confidence estimator that ranks their mistakes badly, and that a simple post-hoc fix, MaxLogit-pNorm, often repairs it; they suspect training ingredients such as label smoothing and mixup. Xia et al. (arXiv 2403.14715) showed that label smoothing does degrade selective classification and that the same kind of fix helps. My "simple repair" is the better of temperature scaling and MaxLogit-pNorm, chosen on clean photos.

**Rivals that use clean photos only.** SIRC (Xia and Bouganis, arXiv 2207.07506) combines a softmax score with a feature score by a fixed rule. CANARY (Shin and Kim, arXiv 2610.33063) mixes MSP with a per-class nearest-neighbour distance and sees no shifted photo at any step. Its authors report larger gains where plain confidence ranks worse, and Kalita and Singh (arXiv 2610.36640) report that the gain from extra features grows with over-confidence. My damaged-confidence result agrees with both and is not new.

**Learned detectors that see shift.** Two papers come closest to my question, from opposite sides. ShiftProbe (SSRN 7552640, not peer reviewed) fits a logistic detector on confidence features and on responses to small brightness and noise probes, using ImageNet-C photos only, and tests it on ImageNet-R and Sketch. No version of it is fitted on clean photos, so it cannot say what the corrupted photos themselves add. For a ViT-B/16 on ImageNet-R its detector falls far below plain confidence (failure AUROC 0.7226 against 0.8871, its Table 4). My corruption-trained detector does not (0.897 against 0.895), but the scores, the training photos and possibly the checkpoint differ, so the two results should not be compared directly. Kalita and Singh fit one combiner of confidence and consistency features on clean data, on other corruption families, and leaving one corruption out. Their comparison uses only synthetic shifts of CIFAR-10, and their numbers describe what consistency features add on top of confidence features. I found no paper that trains the same detector on clean and on corrupted photos and compares the two on natural shifts.

**The same idea for calibration and other tasks.** Tuning a calibration method on perturbed or pixelated photos can lower calibration error under shift (Tomani et al., arXiv 2012.10988; Salvador et al., arXiv 2106.03762). In question answering, a calibrator that has seen one shifted dataset does better on another (Kamath et al., arXiv 2006.09462). Guillory et al. (arXiv 2107.03315) compare fitting on synthetic and on natural shifts to predict a test set's accuracy. These studies measure calibration error or one accuracy per test set; I measure how well the wrong answers are ranked, image by image.

**Synthetic and natural shifts.** Robustness to synthetic corruptions has been found to carry over poorly to natural shifts (Taori et al., arXiv 2007.00644). Laugros et al. (arXiv 2107.12052) measure how well robustness to corruptions tracks robustness to natural shifts, and Vegur and Bhasme (arXiv 2612.05740) find that synthetic corruptions understate how badly conformal prediction fails under real shift in segmentation. My results show a similar gap for failure detection: training on corruptions helps on corruptions the detector never saw, but on natural shifts the help depends on the network and on the shift (Sections 4.5 and 5).

**Labels.** Many ImageNet photos show more than one class, but have one label. Anzaku et al. (arXiv 2401.17736) list every valid label of the ImageNet-V2 photos and find more than one for 47.88% of them. Guo (arXiv 2611.19044) finds a wrong label for 27% of the ImageNet-V2 images that a ResNet-50 gets wrong. Volkov et al. (arXiv 2608.13783) label the ImageNet validation set again and estimate label errors on other test sets, Sketch and ObjectNet among them. I use the labels of Anzaku et al. to test one of my own results (Section 4.5).

## 3. Setup

This section describes the classifiers and test sets, the detectors I compare, how I matched their training photos, and how I measured the results.

### 3.1 Models and test sets

**Models.** I use seven pretrained image classifiers and do not train or change them (Table 1). Four ResNet-50 and ResNet-101 models (He et al., arXiv 1512.03385) come from torchvision: each size once with the original weights ("plain")
and once with torchvision's newer recipe (Vryniotis, 2021), which adds label smoothing, mixup and CutMix, among other changes. ResNet-50 A1 (Wightman et al., arXiv 2110.00476) also uses these three techniques, but a different loss, binary cross-entropy.
The ViT-B/16 (Dosovitskiy et al., arXiv 2010.11929; Steiner et al., arXiv 2106.10270) was pretrained on ImageNet-21k and then trained further on ImageNet. CLIP B/32 (Radford et al., arXiv 2103.00020) is used without training on ImageNet, with the prompt "a photo of a {class}." The checkpoints are loaded with timm (Wightman, 2019) and OpenCLIP (Ilharco et al., 2021).

**Table 1.** The models and their accuracy (%). "Clean" is the part of the ImageNet validation set that the detectors are trained on (25,000 photos, Section 3.1); no classifier was trained on it. On ImageNet-R and ObjectNet, a model may choose only among the classes in that set.

| Model | Checkpoint | Clean | V2 | R | Sketch | ObjectNet |
|---|---|---:|---:|---:|---:|---:|
| ResNet-50 (newer recipe) | `resnet50.tv2_in1k` | 80.0 | 69.6 | 41.2 | 28.0 | 45.6 |
| ResNet-101 (newer recipe) | `resnet101.tv2_in1k` | 81.6 | 70.6 | 43.8 | 30.2 | 48.1 |
| ViT-B/16 | `vit_base_patch16_224.augreg2_in21k_ft_in1k` | 85.4 | 75.7 | 58.9 | 44.8 | 56.2 |
| ResNet-50 A1 | `resnet50.a1_in1k` | 80.2 | 68.6 | 39.8 | 28.8 | 42.3 |
| CLIP B/32 | `ViT-B-32-quickgelu, openai` | 58.9 | 52.8 | 62.5 | 38.6 | 44.6 |
| ResNet-50 plain | `resnet50.tv_in1k` | 75.9 | 63.3 | 35.4 | 23.0 | 37.5 |
| ResNet-101 plain | `resnet101.tv_in1k` | 77.1 | 65.7 | 38.7 | 26.5 | 40.3 |

**Clean photos.** I split the 50,000 ImageNet validation photos (Russakovsky et al., arXiv 1409.0575) into three parts, with the same number of photos from every class in each part: 20,000 to set up the unfamiliarity scores and CANARY, 5,000 to choose settings and to
put scores on a common scale, and 25,000 to train the detectors. The ImageNet training set is not used in the main results.

**Main test sets.** Three natural shifts: ImageNet-V2 in its "matched frequency" version (Recht et al., arXiv 1902.10811; 10,000 newly collected photos), ImageNet-R (Hendrycks et al., arXiv 2006.16241; 30,000 paintings, toys and other renditions
of 200 classes) and ImageNet-Sketch (Wang et al., arXiv 1905.13549; 50,889 sketches in the copy I used).

**New test sets.** Three more sets are used only for the prediction in Section 4.3: the "threshold 0.7" and "top images" versions of ImageNet-V2 (10,000 photos each) and ObjectNet (Barbu et al., 2019, objectnet.dev), which shows household objects from unusual viewpoints and on unusual backgrounds.
I use the 104 ObjectNet classes that match exactly one ImageNet class (17,261 photos). Its license does not allow tuning on it, so it is only used for testing.

**Models and test sets for later checks.** Two more classifiers and four more test sets appear only in Section 4.6. The classifiers are two versions of RegNetY-3.2GF (Radosavovic et al., arXiv 2003.13678) from torchvision. V1 was trained with a simple recipe of 100 epochs, without label smoothing, mixup or CutMix. V2 was trained with torchvision's newer recipe, which has all three. The four test sets are drawn versions of the 10,000 photos in the main ImageNet-V2 set: a cartoon with 12 colours, and line drawings with thin, medium and thick lines (σ = 0.7, 1.4 and 2.8), made with the line detector of Winnemöller et al. (2012). I fixed the settings on eight photos before any model saw the drawings, and I use the drawings only for testing.

**Every valid label.** For ImageNet-V2 I also use the labels of Anzaku et al. (arXiv 2401.17736). With them, an answer is right if it is any valid label of the photo. I leave out the 129 photos without a valid label and compare with the original labels on the same 9,871 photos. The detectors and their scores do not change. The original labels are used everywhere else, unless I say so.

**How strong each shift is.** Compared with clean photos of the same classes, and averaged over the seven models, accuracy is 10.4 points lower on ImageNet-V2, 47.1 on ImageNet-R, 45.6 on Sketch and 35.5 on ObjectNet. On the two new versions of ImageNet-V2 it is 2.7 points lower and 1.9 points higher (Appendix G). I call ImageNet-R and Sketch the strong shifts and ImageNet-V2 the mild one.

All photos are resized to 256 pixels on the short side and cropped to the central 224 × 224, for every model. Accuracies can therefore differ slightly from published ones.

### 3.2 The detectors

**Plain confidence (MSP).** The model's top softmax probability, the usual baseline (Hendrycks and Gimpel, arXiv 1610.02136). A low value is a warning.

**Simple repair.** The best of two known fixes: temperature scaling, which divides the logits by one number before the softmax (Guo et al., arXiv 1706.04599), and MaxLogit-pNorm, which centres the logits, divides them by their p-norm and takes the largest
(Cattelan and Silva, arXiv 2305.15508). For each model, I choose the fix and its setting by failure AUROC on the 5,000 clean photos, from 40 temperatures between 0.05 and 20 and from p = 1 to 10. MSP itself is also a candidate, and Table A0 lists what was chosen. This is more than
calibration: both fixes can change the order of the photos, and I choose them for the best order.

**Learned detector.** A logistic regression that predicts whether an answer is wrong from nine scores. Six are *confidence scores*, computed from the logits: MSP, the largest logit (Hendrycks et al., arXiv 1911.11132), energy (Liu et al., arXiv 2010.03759), entropy, DOCTOR
(Granese et al., arXiv 2106.02395, without its input perturbation) and the gap between the two highest probabilities. Three are *unfamiliarity scores*, computed from the features before the last layer: the Mahalanobis distance (Lee et al., arXiv 1807.03888), the distance to the
k-th nearest photo (Sun et al., arXiv 2204.06507), and the feature density used in DDU (Mukhoti et al., arXiv 2102.11582), here on models without its spectral normalisation. They are set up on 20 photos per class, and k is 1 or 2, chosen on the clean photos.
Each score is standardised with the median and interquartile range on the 5,000 clean photos. For ImageNet-R and ObjectNet, only the clean photos of the same classes are used for this. This step uses no labels from the test set.

I train this detector in four ways:

- *clean-trained, confidence scores only:* on clean photos, with the six confidence scores;
- *clean-trained:* on clean photos, with all nine scores;
- *corruption-trained:* on corrupted photos, with all nine scores;
- *trained on other natural shifts:* on the two main test sets that are not being tested, half from each, with all nine scores.

**CANARY** (arXiv 2610.33063). The closest rival. It mixes MSP with a distance to clean photos of the predicted class and never sees a shifted photo. I found no official code, so I wrote my own version. The paper uses the 100th nearest photo; I have only 20 per class, so I choose
the neighbour (the first or second) and the mixing weight on the 5,000 clean photos. Section 4.5 compares my version with published numbers.

**SIRC** (Xia and Bouganis, arXiv 2207.07506), a second method that uses clean photos only, combines a softmax score with a feature score by a fixed rule. I run the variants from its paper and code, add one with the Mahalanobis distance, and keep the variant that is best on the 5,000 clean photos. Averaged over the three main shifts it stays below CANARY on every model, so it appears only in the appendix (Table A1).

### 3.3 Matched training sets

The main question needs a fair comparison between clean and corrupted training photos. I give each of the 25,000 clean photos one random corruption, from ten of the fifteen corruption types of ImageNet-C (Hendrycks and Dietterich, arXiv 1903.12261): two kinds of noise, two kinds of blur, snow, fog, brightness, contrast, pixelation and JPEG compression, each at severity 3 or 5. The code is the `imagecorruptions` package (Michaelis et al., arXiv 1907.07484).

Corrupted photos are answered wrongly far more often, and extra mistakes to learn from would be an unfair advantage. So I match the two sets. For each training run I draw 12,500 photos at random. The clean-trained detector sees them clean and the corruption-trained one sees their corrupted versions.
I then cut both sets to the same number of wrong and of right answers. This leaves 7,383 to 10,645 photos on average, depending on the model, of which 1,831 to 5,136 were answered wrongly. The detector trained on other natural shifts gets the same numbers.

The cut has a side effect. Both sets come from the same 12,500 photos, but a photo can be answered correctly when clean and wrongly when corrupted, so the final sets are not identical. They share 70% to 86% of their photos, depending on the model.

I repeat this with 20 random draws and report the average.

### 3.4 Measures and statistics

**Failure AUROC.** The main measure: the chance that a randomly chosen wrong answer gets a higher warning score than a randomly chosen right one. 0.5 is guessing and 1 is perfect. I also report AURC (Geifman et al., arXiv 1805.08206), AUGRC (Traub et al., arXiv 2407.01032) and the
error rate that remains when the detector refuses 20% of the answers.

**Ranges.** The 95% ranges come from a bootstrap over the test photos, with 1,000 resamples, or 10,000 for Figures 1 and 4 and for all p-values (2,000 for the check on shared photos in Section 4.3). All methods are compared on the same resamples. Each resample also uses one of the 20 training draws, so a range covers both the choice of test photos and the choice of
training photos. It does not cover other models or other test sets.

**Many comparisons.** I compare seven models on three test sets, which gives 21 comparisons for each question. I call a difference *clear* if its bootstrap p-value stays below 0.05 after a Holm correction over these 21. The correction is done separately for the three main and the three new test sets.
The later checks have their own families, fixed before they were run: 14 cases for ImageNet-R by type of picture, 7 for ImageNet-V2 with every valid label, 28 for the drawn sets, 21 each for the main and the new sets with boosted trees, and 6 each for the RegNets.
Where I use only the 95% range, I say so.

**Too small to matter.** I call a difference too small to matter if its whole 95% range lies within 0.01 of zero. I chose this limit after seeing the main results; Table B2 shows how many cases would count with other limits.

"Hurts" always means compared with the same detector trained on clean photos.

## 4. Results

### 4.1 Most of the average gain is repaired confidence

Averaged over ImageNet-V2, ImageNet-R and ImageNet-Sketch, the corruption-trained detector has a sizeable gain over plain confidence on only two of the seven models: +0.034 for the newer-recipe
ResNet-50 and +0.020 for the newer-recipe ResNet-101 (Table 2). On the other five it gains 0.003 or less.

**Table 2.** Failure AUROC, averaged over the three natural shifts. The best value for each model is in bold.

| Method | ResNet-50 (newer recipe) | ResNet-101 (newer recipe) | ViT-B/16 | ResNet-50 A1 | CLIP B/32 | ResNet-50 plain | ResNet-101 plain |
|---|---:|---:|---:|---:|---:|---:|---:|
| Plain confidence (MSP) | 0.816 | 0.843 | 0.852 | 0.860 | 0.820 | 0.843 | 0.845 |
| Simple repair | 0.836 | 0.851 | 0.853 | 0.857 | 0.821 | 0.840 | 0.830 |
| Clean photos, confidence scores only | 0.839 | 0.855 | 0.857 | 0.854 | 0.821 | 0.834 | 0.830 |
| Clean photos, all scores | 0.841 | 0.858 | 0.857 | 0.858 | **0.822** | 0.838 | 0.837 |
| Corrupted photos, all scores | 0.849 | 0.862 | 0.853 | 0.863 | 0.821 | 0.845 | 0.847 |
| Other natural shifts, all scores | 0.835 | 0.854 | 0.850 | 0.858 | 0.811 | 0.832 | 0.838 |
| CANARY | **0.853** | **0.866** | **0.859** | **0.866** | 0.821 | **0.848** | **0.855** |

These two models are also the ones with the most damaged confidence (Figure 2). I measure damage on clean photos, as the gain in failure AUROC from the best simple repair of the confidence score.
It is 0.073 for the ResNet-50 and 0.028 for the ResNet-101. The ViT is the exception: its confidence is somewhat damaged (0.018), but the detector gains almost nothing (+0.001). Damage alone therefore
does not guarantee a gain. Others have reported related patterns: CANARY gains more where plain confidence is weaker (arXiv 2610.33063), and in the work of Kalita and Singh the gain from
extra features grows with over-confidence (arXiv 2610.36640). My results agree with these.

![Figure 2](figures/fig2_damage_vs_gain.png)

**Figure 2.** Damage to the confidence score, measured on clean photos, against the corruption-trained detector's average gain over MSP on the three natural shifts. Lines are 95% ranges.

Figure 4 splits the gain into three steps: repairing the confidence score, learning from clean photos, and training on corrupted instead of clean photos. For the newer-recipe
ResNet-50, the three steps add 0.020, 0.005 and 0.008. For the newer-recipe ResNet-101 they add 0.008, 0.007 and 0.004. So without a single corrupted photo, about three quarters of the first model's
gain and four fifths of the second's are already there. A comparison with plain confidence alone would have credited all of it to the corrupted photos.

With every valid label on ImageNet-V2, the two gains are +0.030 and +0.020, and about two thirds of each is there without a corrupted photo (Table I9). The other five models then gain 0.002 to 0.010, so the line between the two damaged models and the rest is less sharp. I decided on this check after seeing the result of Section 4.5.

![Figure 4](figures/fig4_gain_split.png)

**Figure 4.** The detector's gain over MSP in three steps, averaged over the three natural shifts. Lines are 95% ranges.

The simple repair has a cost. It is chosen for the best ranking on clean photos, and it lowers failure AUROC on ImageNet-R for all seven models, by 0.001 to 0.032. The same happens on ObjectNet, by
0.002 to 0.021. All 14 losses are clear.

Training on real shifts did not do better than training on corruptions. A detector trained on the other two natural shifts scores below the corruption-trained one on average for all seven models, although for the ViT
the 95% range includes zero.

### 4.2 What corrupted photos add depends on the test set

The averages hide opposite effects. Figure 1 compares the corruption-trained detector with the clean-trained one on each test set. Both are trained on matched sets, with the same numbers of right and wrong answers (Section 3.3).

![Figure 1](figures/fig1_corrupted_vs_clean.png)

**Figure 1.** Change in failure AUROC when the same detector is trained on corrupted instead of clean photos, in matched sets. Lines are 95% ranges. Colours show differences that are clear after the
Holm correction, applied separately to the three main sets and the three new ones. The range for the newer-recipe ResNet-50 on ImageNet-R is wide because the result depends on which photos were drawn for training.

- **ImageNet-Sketch:** corrupted photos clearly help all five ResNets, by 0.009 to 0.019.
- **ImageNet-R:** they clearly help four of the five ResNets, by 0.001 to 0.022. The smallest of these, +0.001 for the newer-recipe ResNet-101, is also too small to matter.
- **ImageNet-V2:** they clearly hurt three models, the ViT and the two older-recipe ResNets, by 0.009 to 0.011. They clearly help none. This is with the original labels. Section 4.5 shows that it is mostly a label effect.

CLIP shows no clear effect on any of the three sets, and the ViT shows no clear gain. In 9 of the 21 cases the whole 95% range lies within 0.01 of zero, which I call too small to matter (Section 3.4).

The help on ImageNet-R needs a careful reading. For three of these four ResNets, the clean-trained detector is worse there than plain confidence: by 0.005 for ResNet-50 A1, 0.013 for ResNet-50 plain and 0.021 for
ResNet-101 plain. For them, corrupted photos do little more than undo this loss. Compared with plain confidence, the corruption-trained detector gains at most 0.004 on ImageNet-R. On Sketch the help is not only a recovery: there the same detector
beats plain confidence on all five ResNets, by 0.008 to 0.044.

### 4.3 A prediction, tested on new photos

I first noticed this pattern after looking at the results, so it could have been luck. Sketch and ImageNet-R are the stronger shifts and ImageNet-V2 is the mild one, which suggested that corrupted photos help on strong shifts and not on mild ones.
I wrote this down as a prediction, with the conditions under which it would fail, and then tested it on three sets I had not used: ObjectNet and two other versions of ImageNet-V2. About a third of the photos in each of these
two versions (3,186 and 3,070 of 10,000) are also in the main ImageNet-V2 set, so only the rest are new.
The prediction and the pass conditions were committed to the project repository before the results.

**Table 3.** The prediction and what happened. Change in failure AUROC from training on corrupted instead of clean photos. An asterisk means that the 95% range excludes zero. This was the rule fixed in
advance, and it is less strict than the correction used in Figure 1.

| Model | ObjectNet | V2 "threshold 0.7" | V2 "top images" |
|---|---:|---:|---:|
| ResNet-50 (newer recipe) | +0.014* | −0.006* | −0.007* |
| ResNet-101 (newer recipe) | +0.001 | −0.006* | −0.006* |
| ViT-B/16 | −0.004 | −0.015* | −0.014* |
| ResNet-50 A1 | +0.005* | −0.001 | −0.001 |
| CLIP B/32 | +0.000 | −0.001 | −0.001 |
| ResNet-50 plain | +0.002 | −0.017* | −0.019* |
| ResNet-101 plain | −0.001 | −0.017* | −0.018* |
| Average | +0.002 | −0.009 | −0.010 |
| Clearly better / clearly worse | 2 / 0 | 0 / 5 | 0 / 5 |
| Predicted | average above 0; better on at least 4, worse on at most 1 | average at or below 0; better on at most 1 | average at or below 0; better on at most 1 |
| Outcome | **failed** | **held** | **held** |

**The prediction held on both ImageNet-V2 sets.** Corrupted photos hurt five of the seven models on each, and all of these losses stay clear after the correction. The harm does not come from the photos shared with the first ImageNet-V2 set: without them, the same five models still lose, by 0.005 to
0.017, with every 95% range below zero. I ran this extra check after seeing the results. About half of the photos in the two new sets are the same (4,996), so they do not count as two separate confirmations.

**But the prediction was about the original labels.** Every valid label is known only for the photos that these two sets share with the main one: 3,172 and 3,060 photos. On these, the same five models clearly lose with the original labels, by 0.010 and 0.012 on average over the seven models. With every valid label no clear loss is left, and the averages are +0.000 and +0.002 (Table I10). The shared photos are not a random sample of either set, so this is a hint and not a proof. Together with Section 4.5, it means that the prediction repeated a real pattern in the scores, but not real harm.

**The prediction failed on ObjectNet.** I had expected a clear gain on at least four models and found two, of which one stays clear after the correction. ObjectNet is a strong shift: accuracy is 35.5 points lower than
on clean photos of the same classes, well past the 20 points I had required. But its images are still photographs. So the help from corrupted photos does not follow from the strength of the shift as I had defined it. Accuracy drops more on
ImageNet-R (47.1 points) and Sketch (45.6), so the help may need a still stronger shift. Sections 4.5 and 4.6 look further, and Section 5 discusses it.

After writing the prediction, but before producing any result on the new sets, I found and fixed an error that gave many images the same detector score. The prediction and its conditions were not changed.

### 4.4 A strong rival needs no shifted photos

CANARY (arXiv 2610.33063) combines MSP with a distance to clean photos of the predicted class. It sees no shifted photo. On average over the three natural shifts it still beats the corruption-trained detector on six of seven models, by
0.003 to 0.007, and there is no clear difference on CLIP (Figure 3; in this section I judge by the 95% range). On ObjectNet it is ahead on all seven, although for two of them the range includes zero.

![Figure 3](figures/fig3_canary.png)

**Figure 3.** Gain in failure AUROC over MSP for my corruption-trained detector and for CANARY. Lines are 95% ranges.

CANARY does not win everywhere. On ImageNet-V2, my detector is ahead on the two models with damaged confidence, by 0.024 and 0.006. On Sketch it is ahead on the two older-recipe ResNets, by 0.012 and 0.005, and on
CLIP by 0.003.

CANARY also uses information that my detector lacks. After seeing this result, I gave the detector CANARY's distance as a tenth score. On average the two are then roughly level: my detector is ahead on three
models, behind on two, and the range includes zero for the other two. On ObjectNet it stays behind on six of seven. So on average, seeing corrupted photos adds little to what a good method already gets from clean ones.

With every valid label on ImageNet-V2, the comparison gets closer. On average over the three shifts, CANARY is then ahead on four models, by 0.002 to 0.007, and tied on ResNet-101 plain. It is behind by 0.002 on CLIP and on ResNet-50 plain (Table I9).

### 4.5 Checks

**Unseen corruptions.** To check that the training itself works, I left out one group of corruptions (noise, blur, weather or digital) and tested on that group. Judged by the 95% range, training on the other groups helped in
16 of 28 cases and hurt in none (Table C1).

**Other measures.** AURC and AUGRC show the same pattern (Table B1): both clearly improve on Sketch for the same five ResNets and clearly worsen on ImageNet-V2, for five and three models. The effect on the errors a user would
see is mixed. If the detector may refuse 20% of the answers, the error rate among the rest changes clearly in only 5 of the 21 cases. It falls by 0.1 to 0.3 percentage points for three ResNets on Sketch and by 1.5 points for ResNet-101 plain on ImageNet-R,
and it rises by 0.7 points for the ViT on Sketch.

**Copied photos.** Eight of the 30,000 photos in ImageNet-R are exact copies of ImageNet validation photos that I use: five can be drawn for training the detectors, and three are among the photos that set up the unfamiliarity scores and CANARY. That is too few to change the results. I found no copies in the other test sets, but a heavily cropped or edited copy could be missed.

**My version of CANARY.** I wrote my own version (Section 3.2). With settings as close to the paper as my data allowed, its gains over MSP are within 0.001 of the three published gains I could compare with (Table H1):
+0.0069 (published +0.0062) and +0.0016 (+0.0018) for ResNet-50 A1 on ImageNet-R and ObjectNet, and +0.0101 (+0.0104) for ViT-B/16 on ObjectNet. Table 2 uses fewer photos per class, so this check supports my code, not each number in the table.

The next four paragraphs report the first three of the five checks whose rules I wrote down first; the check of the detector has two parts. Table I1 lists every rule and its result.

**Every valid label on ImageNet-V2.** Many ImageNet-V2 photos have more than one right answer. I had written down that the harm holds if at least two of the three clear losses of Section 4.2 remain when every valid label counts. None remains (Table I4). The five ResNets and the ViT now gain, four of the ResNets clearly, and the average over the seven models turns from −0.005 (with the original labels) to +0.005 (range +0.003 to +0.006). By my rule, the harm is mostly a label effect.

**ImageNet-R by type of picture.** The file names of ImageNet-R give the type of each picture. I compared photos of objects (toys, sculptures and origami; 3,257) with drawn or painted pictures (18,926). Corrupted photos help on both: clearly on three of the five ResNets for objects and on four for drawings, and by 0.010 on average for each (Table I2). So on ImageNet-R the help is not about drawings.

**Boosted trees instead of a logistic regression.** With a more flexible learner, the help on Sketch stays: all five ResNets clearly gain, by 0.011 to 0.028. The harm does not stay clear: with the original labels, no model clearly loses on the main ImageNet-V2 set, and two and one do on the two new versions (Table I5). I had required all three parts of the pattern, so this check failed. On ImageNet-R the trees vary too much from one training draw to the next to say anything.

**Number of training photos.** With 1,000 to 25,000 drawn photos instead of 12,500, the average over the five ResNets keeps its sign: above zero on Sketch and below zero on ImageNet-V2 with the original labels (Table I6). The help on Sketch does not depend on scarce data: it is +0.018 with 2,500 photos and +0.015 with 25,000.

### 4.6 Drawn photos, and a network outside the ResNets

These are the last two of the five checks.

**Drawn versions of the ImageNet-V2 photos.** The drawn sets (Figure I1 in the appendix) change the look of a photo and keep its label, but the thick lines lose much of the detail. Corrupted photos clearly help all five ResNets on the cartoon, and three, four and three of them on the line drawings with thin, medium and thick lines. The average gains are 0.016, 0.019, 0.021 and 0.025 (Table I7). The rule I had written down calls this outcome "style": the help appears on every drawn set. With every valid label the outcome is the same (Table I11). But the rule cannot rule out strength. All four sets are very strong shifts, on which the five ResNets lose 65 to 77 points of accuracy, more than on Sketch (51.7), and the average gain grows with the drop from set to set (Figure 5). On the drawings with the thickest lines, the ResNets get 3% or less right, so the ranges there are wide.

The ViT goes the other way. Corrupted photos clearly hurt it on all four drawn sets, by 0.007 to 0.052, and just as much with every valid label. CLIP shows no clear effect.

![Figure 5](figures/fig5_gain_vs_drop.png)

**Figure 5.** What corrupted photos add over clean photos, against how much accuracy falls, averaged over the five ResNets. Lines are 95% ranges. The hollow point is ImageNet-V2 with every valid label; its place on the horizontal axis is that of the original labels. The figure was made after seeing the results.

**Two recipes for a RegNet.** In the main table, the two models with the most damaged confidence are both ResNets. I therefore wrote down four predictions for a RegNet with two recipes, and all four held (Tables I1 and I8). The damage is 0.024 with the newer recipe and 0.000 with the simple one. The corruption-trained detector gains +0.015 over plain confidence with the newer recipe, of which 0.012 is there with clean photos only, and +0.004 with the simple one. Corrupted photos clearly help both versions on Sketch, by 0.018 (simple) and 0.008 (newer). With the original labels they clearly hurt the simple version on ImageNet-V2, by 0.009. With every valid label, this loss too becomes a clear gain (+0.008). On average over the three shifts, CANARY is ahead of my detector on both versions, by 0.005 and 0.003.

## 5. Discussion

**Why did corrupted photos seem to hurt on ImageNet-V2?** Mostly because of the labels. When a photo shows several classes, an answer can be right and still count as wrong. Counting every valid label raises the average accuracy of the seven models on ImageNet-V2 from 67.1% to 78.5%, and the apparent harm becomes a small gain. A likely reason is that the clean-trained detector learns from ImageNet photos with the same kind of single label. It can learn to warn on photos with several objects, and the original labels of ImageNet-V2 reward that. I did not test this explanation. It would also mean that the clean-trained detector is a less pure baseline than I had assumed.

**Real harm on one network.** The ViT loses clearly on all four drawn sets, whichever labels I use. So corrupted photos can do harm, but in my results the harm that survives the label check is on one network and on drawings. For most photos of the two new ImageNet-V2 versions I have no valid labels, so I could not check those.

**The training works, but mostly on corruptions.** On corruptions it never saw, the corruption-trained detector clearly beats the clean-trained one in 16 of 28 cases and never clearly loses (Section 4.5). For the ViT the gain is large, +0.089 on weather and +0.059 on digital corruptions (Table C1), yet with the original labels the same ViT gains nothing clear on any natural shift, and it loses on drawn photos. What the detector learns from corruptions carries over to other corruptions. With the original labels, the clear gains on natural shifts are on ImageNet-R and Sketch, plus one model on ObjectNet, and all of them are on ResNets and RegNets, which are convolutional networks. This is a failure-detection version of the gap between synthetic and natural shifts that has been reported for robustness (Section 2).

**Drawings, or very strong shifts?** After the main results, two explanations were open: the help could follow the look of the pictures, or the strength of the shift. My checks point in different directions. By its rule, the check with drawn photos says "style". The check on ImageNet-R says that the help is not about drawings, because photos of toys and sculptures gain as much. One reading fits both: the help appears when the shift is very strong. Averaged over the five ResNets, accuracy falls by 38.9 points on ObjectNet, where the gain is small (+0.004), by 51.7 on Sketch and 53.8 on ImageNet-R, and by 65 to 77 on the drawn sets (Figure 5). I reached this reading after seeing the results, and my earlier prediction about strong shifts failed, so it is an idea to test and not a finding. A set of drawings with a small drop in accuracy, or ordinary photos with a drop as large as Sketch's, would tell the two apart.

**What this means in practice.** Three steps follow. First, measure how damaged the model's confidence is: compare plain confidence with the best simple repair on a few thousand clean photos (Figure 2). If the gap is large, much of what a learned detector offers is a repair. Second, try a method that needs only clean photos, such as CANARY, which had the best average on six of the seven models with the original labels. Do not expect a simple repair chosen on clean photos to carry over: it lowered failure AUROC on ImageNet-R and ObjectNet for all seven models. Third, train on corrupted photos only if very strong shifts are expected, and check the result for the network in use: the ResNets and RegNets gained, CLIP did not, and the ViT lost up to 0.052 on drawings. When such a check shows harm, look at the labels before believing it.

## 6. Limitations

**Few models, and related ones.** Seven models, and two more in one check, is a small number, and several share an architecture or a training recipe. All three models with clearly damaged confidence and a sizeable average gain come from torchvision's newer recipe. With the original labels, every clear gain from corrupted photos is on a convolutional network (ResNet or RegNet), and I have only two transformers, so I cannot say what makes the difference. I describe patterns; I do not claim a general law.

**One detector and one kind of corruption.** The detector is a logistic regression on nine scores. With boosted trees the help on Sketch stays, but the rest of the pattern does not (Section 4.5), and I did not tune the trees. The corruptions are ten of the fifteen ImageNet-C types, at two severities and one per photo. Other synthetic shifts, such as changes of style, were not tried for training.

**Style and strength are still mixed.** The drawn sets were made by a filter, not by people, and all four are very strong shifts. The cartoon's smoothing and few colours are a little like blur and JPEG compression, which are among the training corruptions. The type of an ImageNet-R picture is a search tag from the collection of the dataset, not a checked label. So I cannot separate "not a photograph" from "a very strong shift".

**My own version of CANARY.** There was no official code. My version uses 20 photos per class and chooses k (1 or 2) and the mixing weight on clean photos. Run with settings as close to the paper as my data allowed, it comes within 0.001 of the three published gains I could check (Section 4.5, Table H1). That check covers two models and two test sets, so it supports the code, not every number in Table 2.

**Few photos per class.** The unfamiliarity scores and CANARY are set up on 20 photos per class, far fewer than in their papers. Set up on 100 instead of 20 ImageNet training photos per class, the unfamiliarity scores changed by at most 0.010 in failure AUROC averaged over the three natural shifts (0.014 on a single shift), and plain confidence still beat each of them. CANARY's average gain changed by less than 0.001 from the main setting (20 validation photos per class) to 100 training photos per class. Both checks cover three of the seven models (Appendix F).

**Classes on ImageNet-R and ObjectNet.** On these two sets a model may choose only among the classes of the set. This raises accuracy and changes failure AUROC: for ResNet-50 A1 on ImageNet-R, plain confidence reaches 0.877 with the 200 classes, against 0.816 with all 1,000. My comparisons are not affected, because every method follows the same rule, but my numbers on these two sets cannot be compared directly with those of papers that allow all 1,000 classes.

**Labels.** The harm on ImageNet-V2 depends on the labels (Section 4.5), and the labels I use to show this have limits too. One model, EVA-02, proposed 20 classes per photo, and two people per photo then chose the valid ones, with a second round for 6,425 photos (Anzaku et al., arXiv 2401.17736). A valid class that the model did not propose can therefore be missing. The detectors themselves were still trained with single labels. For ImageNet-R, Sketch and ObjectNet I found no list of every valid label, so the help there cannot be checked in the same way. This matters most for Sketch: among images on which two large models agree, Volkov et al. (arXiv 2608.13783) estimate wrong labels for about 13% on Sketch, 11% on ImageNet-V2, 9% on ObjectNet and 5% on ImageNet-R. I also labelled by hand 34 ImageNet-V2 images that the newer-recipe ResNet-50 got wrong although the Mahalanobis score called them familiar. In 17 of them the model's answer was acceptable. A second person, working separately, found 20 of 34 after the rule for look-alike animals was made clearer (25 before). Over all 102 labelled images from the three main shifts, the two gave the same answer on 67, and on 77 after the clearer rule; on "true model error or not" they agreed on 82 both times (Cohen's kappa 0.59 and 0.58; Appendix E). Neither labeller is a breed expert. Another study finds a wrong label for 27% of the ImageNet-V2 images that a ResNet-50 gets wrong (Guo, arXiv 2611.19044).

**Choices made after seeing results.** I noticed the main pattern after looking at the results, which is why Section 4.3 exists. The 0.01 limit for "too small to matter" was chosen after seeing the main results (Table B2 shows other limits), and so were the check without the shared ImageNet-V2 photos, the detector with CANARY's distance as a tenth score, and every use of the valid labels beyond the first check (Tables I9 to I11). The five later checks had their rules written down first, but I knew the main results when I wrote them. A bug that gave many images the same detector score was found and fixed after the prediction was written, but before any result on the new sets existed.

**Copies between training and test photos.** I found eight exact copies of ImageNet validation photos in ImageNet-R and none elsewhere, but a heavily edited copy could be missed. I did not check the data that the networks themselves were trained on, such as ImageNet-21k for the ViT or the web data of CLIP.

## 7. Conclusion

A failure detector trained on corrupted photos can look much better than plain confidence. In my experiments, most of that advantage came from repairing damaged confidence, which clean photos repair too. A RegNet trained with two recipes showed the same. What the corrupted photos themselves add depends on the network and on the shift: they helped the convolutional networks on strong shifts such as Sketch and ImageNet-R, on photos of objects as much as on drawings, did little on ObjectNet, and never clearly helped the ViT or CLIP with the original labels. The harm they seemed to do on ImageNet-V2 came back on new photos as predicted, and still turned out to be mostly an effect of the labels. A method that sees only clean photos did as well or better on average for most models. Seeing shifted images is therefore not a free improvement for a failure detector, and a result about wrong answers is only as good as the labels that say what is wrong.

## Reproducibility

The code, the configuration and every result table are in the project repository [TODO: link and commit]. Each table and figure is written by one script from the files in `results/`, and the README lists the steps in order. The model outputs were computed once on an Apple M5 GPU (MPS) in full precision; everything else runs on a CPU, with the package versions pinned in `requirements.txt`. Training draws and bootstrap resamples use fixed seeds, and retraining a sample of the detectors on a second machine (Linux on an ARM CPU) reproduced their saved scores to within 10⁻⁸. The datasets are the copies listed in the README: ImageNet validation, ImageNet-V2, ImageNet-R and ImageNet-Sketch from Kaggle, the two other versions of ImageNet-V2 from the ImageNetV2 authors' Hugging Face page, and ObjectNet from a WebDataset copy on Hugging Face.

## References

Anzaku, E. T., Hong, H., Park, J.-W., Yang, W., Kim, K., Won, J., Herath, D. V. K., Van Messem, A. and De Neve, W. (2024). Leveraging human-machine interactions for computer vision dataset quality enhancement. IHCI 2023, Springer LNCS. arXiv 2401.17736. Labels: https://github.com/esla/Multilabelfy

Averly, R. and Chao, W.-L. (2023). Unified out-of-distribution detection: a model-specific perspective. ICCV. arXiv 2304.06813.

Barbu, A., Mayo, D., Alverio, J., Luo, W., Wang, C., Gutfreund, D., Tenenbaum, J. and Katz, B. (2019). ObjectNet: a large-scale bias-controlled dataset for pushing the limits of object recognition models. NeurIPS. https://objectnet.dev

Cattelan, L. F. P. and Silva, D. (2024). How to fix a broken confidence estimator: evaluating post-hoc methods for selective classification with deep neural networks. UAI. arXiv 2305.15508.

Corbière, C., Thome, N., Saporta, A., Vu, T.-H., Cord, M. and Pérez, P. (2021). Confidence estimation via auxiliary models. IEEE TPAMI. arXiv 2012.06508.

Dosovitskiy, A., Beyer, L., Kolesnikov, A., Weissenborn, D., Zhai, X., Unterthiner, T., Dehghani, M., Minderer, M., Heigold, G., Gelly, S., Uszkoreit, J. and Houlsby, N. (2021). An image is worth 16x16 words: transformers for image recognition at scale. ICLR. arXiv 2010.11929.

Geifman, Y., Uziel, G. and El-Yaniv, R. (2019). Bias-reduced uncertainty estimation for deep neural classifiers. ICLR. arXiv 1805.08206.

Granese, F., Romanelli, M., Gorla, D., Palamidessi, C. and Piantanida, P. (2021). DOCTOR: a simple method for detecting misclassification errors. NeurIPS. arXiv 2106.02395.

Guérin, J., Delmas, K., Ferreira, R. S. and Guiochet, J. (2023). Out-of-distribution detection is not all you need. AAAI. arXiv 2211.16158.

Guillory, D., Shankar, V., Ebrahimi, S., Darrell, T. and Schmidt, L. (2021). Predicting with confidence on unseen distributions. ICCV. arXiv 2107.03315.

Guo [TODO: first name] (2026). Hard or mislabeled? Failure screens enrich vision benchmarks for label errors. arXiv 2611.19044.

Guo, C., Pleiss, G., Sun, Y. and Weinberger, K. Q. (2017). On calibration of modern neural networks. ICML. arXiv 1706.04599.

He, K., Zhang, X., Ren, S. and Sun, J. (2016). Deep residual learning for image recognition. CVPR. arXiv 1512.03385.

Hendrycks, D. and Dietterich, T. (2019). Benchmarking neural network robustness to common corruptions and perturbations. ICLR. arXiv 1903.12261.

Hendrycks, D. and Gimpel, K. (2017). A baseline for detecting misclassified and out-of-distribution examples in neural networks. ICLR. arXiv 1610.02136.

Hendrycks, D., Basart, S., Mazeika, M., Zou, A., Kwon, J., Mostajabi, M., Steinhardt, J. and Song, D. (2022). Scaling out-of-distribution detection for real-world settings. ICML. arXiv 1911.11132.

Hendrycks, D., Basart, S., Mu, N., Kadavath, S., Wang, F., Dorundo, E., Desai, R., Zhu, T., Parajuli, S., Guo, M., Song, D., Steinhardt, J. and Gilmer, J. (2021). The many faces of robustness: a critical analysis of out-of-distribution generalization. ICCV. arXiv 2006.16241.

Heng, A. and Soh, H. (2026). Know when to abstain: optimal selective classification with likelihood ratios. ICLR. arXiv 2505.15008.

Ilharco, G., Wortsman, M., Wightman, R., Gordon, C., Carlini, N., Taori, R., Dave, A., Shankar, V., Namkoong, H., Miller, J., Hajishirzi, H., Farhadi, A. and Schmidt, L. (2021). OpenCLIP. https://github.com/mlfoundations/open_clip

Jaeger, P. F., Lüth, C. T., Klein, L. and Bungert, T. J. (2023). A call to reflect on evaluation practices for failure detection in image classification. ICLR. arXiv 2211.15259.

Kalita and Singh [TODO: first names] (2026). When does perturbation consistency add information beyond softmax confidence? Theory and evidence for the decision consistency framework. arXiv 2610.36640.

Kamath, A., Jia, R. and Liang, P. (2020). Selective question answering under domain shift. ACL. arXiv 2006.09462.

Laugros, A., Caplier, A. and Ospici, M. (2021). Using synthetic corruptions to measure robustness to natural distribution shifts. BMVC. arXiv 2107.12052.

Lee, K., Lee, K., Lee, H. and Shin, J. (2018). A simple unified framework for detecting out-of-distribution samples and adversarial attacks. NeurIPS. arXiv 1807.03888.

Li and Wang [TODO: first names and full title] (2026). ShiftProbe. SSRN preprint 7552640, not peer reviewed.

Liang, H., Peng, L. and Sun, J. (2024). Selective classification under distribution shifts. TMLR. arXiv 2405.05160.

Liu, W., Wang, X., Owens, J. and Li, Y. (2020). Energy-based out-of-distribution detection. NeurIPS. arXiv 2010.03759.

Michaelis, C., Mitzkus, B., Geirhos, R., Rusak, E., Bringmann, O., Ecker, A. S., Bethge, M. and Brendel, W. (2019). Benchmarking robustness in object detection: autonomous driving when winter is coming. arXiv 1907.07484. Code: https://github.com/bethgelab/imagecorruptions

Mukhoti, J., Kirsch, A., van Amersfoort, J., Torr, P. H. S. and Gal, Y. (2023). Deep deterministic uncertainty: a new simple baseline. CVPR. arXiv 2102.11582.

Radford, A., Kim, J. W., Hallacy, C., Ramesh, A., Goh, G., Agarwal, S., Sastry, G., Askell, A., Mishkin, P., Clark, J., Krueger, G. and Sutskever, I. (2021). Learning transferable visual models from natural language supervision. ICML. arXiv 2103.00020.

Radosavovic, I., Kosaraju, R. P., Girshick, R., He, K. and Dollár, P. (2020). Designing network design spaces. CVPR. arXiv 2003.13678.

Recht, B., Roelofs, R., Schmidt, L. and Shankar, V. (2019). Do ImageNet classifiers generalize to ImageNet? ICML. arXiv 1902.10811.

Russakovsky, O., Deng, J., Su, H., Krause, J., Satheesh, S., Ma, S., Huang, Z., Karpathy, A., Khosla, A., Bernstein, M., Berg, A. C. and Fei-Fei, L. (2015). ImageNet large scale visual recognition challenge. IJCV. arXiv 1409.0575.

Salvador, T., Voleti, V., Iannantuono, A. and Oberman, A. (2021). Frustratingly easy uncertainty estimation for distribution shift. arXiv 2106.03762.

Shin and Kim [TODO: first names] (2026). A canary in the neural mine: catching an image classifier's silent, confident failures. arXiv 2610.33063, version 1.

Steiner, A., Kolesnikov, A., Zhai, X., Wightman, R., Uszkoreit, J. and Beyer, L. (2022). How to train your ViT? Data, augmentation, and regularization in vision transformers. TMLR. arXiv 2106.10270.

Sun, Y., Ming, Y., Zhu, X. and Li, Y. (2022). Out-of-distribution detection with deep nearest neighbors. ICML. arXiv 2204.06507.

Taori, R., Dave, A., Shankar, V., Carlini, N., Recht, B. and Schmidt, L. (2020). Measuring robustness to natural distribution shifts in image classification. NeurIPS. arXiv 2007.00644.

Tomani, C., Gruber, S., Erdem, M. E., Cremers, D. and Buettner, F. (2021). Post-hoc uncertainty calibration for domain drift scenarios. CVPR. arXiv 2012.10988.

Traub, J., Bungert, T. J., Lüth, C. T., Baumgartner, M., Maier-Hein, K. H., Maier-Hein, L. and Jäger, P. F. (2024). Overcoming common flaws in the evaluation of selective classification systems. NeurIPS. arXiv 2407.01032.

Vegur, N. and Bhasme, M. M. (2026). Synthetic corruptions understate class-wise conformal failures under real shift. arXiv 2612.05740.

Volkov, I., Kisel, N., Mishkina, T., Janouskova, K. and Matas, J. (2026). Doomed to re-annotate, forever: the ImageNet story. arXiv 2608.13783.

Vryniotis, V. (2021). How to train state-of-the-art models using TorchVision's latest primitives. PyTorch blog.

Wang, H., Ge, S., Lipton, Z. and Xing, E. P. (2019). Learning robust global representations by penalizing local predictive power. NeurIPS. arXiv 1905.13549.

Wightman, R. (2019). PyTorch Image Models (timm). https://github.com/huggingface/pytorch-image-models

Wightman, R., Touvron, H. and Jégou, H. (2021). ResNet strikes back: an improved training procedure in timm. arXiv 2110.00476.

Winnemöller, H., Kyprianidis, J. E. and Olsen, S. C. (2012). XDoG: an extended difference-of-Gaussians compendium including advanced image stylization. Computers & Graphics 36(6), 740–753.

Xia, G. and Bouganis, C.-S. (2022). Augmenting softmax information for selective classification with out-of-distribution data. ACCV. arXiv 2207.07506.

Xia, G., Laurent, O., Franchi, G. and Bouganis, C.-S. (2025). Towards understanding why label smoothing degrades selective classification and how to fix it. ICLR. arXiv 2403.14715.

Yang, W., Zhang, B. and Russakovsky, O. (2024). ImageNet-OOD: deciphering modern out-of-distribution detection algorithms. ICLR. arXiv 2310.01755.

*The appendix is in `PAPER_APPENDIX.md`.*
