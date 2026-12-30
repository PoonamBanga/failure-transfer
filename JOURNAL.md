# Project journal

What I did, what I decided and why, and what comes next. Newest entries are at the bottom of each day.
The README explains how to run things; this file explains how the project got here.

## Where things stand

- **Status (30 December 2026):** the project is complete. The experiments, results and code are final. Only a last pass over the text of the write-up is left (`report/NOTES.md`).
- **Question (locked on 28 Dec 2026):** what does a failure detector gain from seeing shifted images, beyond a simple confidence fix?
- **Main finding so far:** averaged over the three natural shifts, the detector's gain over plain confidence (MSP) is sizeable only on the
  two models trained with torchvision's newer recipe, whose confidence is damaged: +0.034 and +0.020. On the other five it gains 0.003 or less.
  Two RegNets, one per recipe, show the same split (section 28, check E).
- **What corrupted photos add:** they help the ResNets and RegNets on strong shifts (Sketch, ImageNet-R, drawn photos). They never clearly help the ViT or CLIP, and they
  clearly hurt the ViT on drawn photos.
- **The help on ImageNet-R is not about drawings.** Photos of toys, sculptures and origami gain as much as drawings (check A). Whether the help follows the
  look of the pictures or a very strong shift is open.
- **The harm on ImageNet-V2 was mostly a label effect.** It came back on both new V2 sets, as I had predicted (section 16), but when every valid label counts, no clear loss
  is left on ImageNet-V2 and the average turns into a small gain (check B). I no longer claim that corrupted photos hurt on ordinary photos.
- **The closest rival, CANARY,** uses clean photos only. On average it beats my detector on six of seven models and ties on one. With every valid label it is ahead on four, tied on one and slightly behind on two.
- **What failed:** the prediction for ObjectNet (section 16), check B, and the check with boosted trees (C1: the help on Sketch stays, the harm on ImageNet-V2 doesn't).
- **Weak spots:** the ViT's confidence is somewhat damaged too, but the detector gains almost nothing there. All three models with a sizeable gain come from the same recipe. Sketch, ImageNet-R and ObjectNet have no
  list of every valid label, so I can't check the help there in the same way.
- **Rule:** the question does not change again until the paper is drafted. New ideas go under "Parked".

## Next steps

- [x] Main table, rows A to F, on the three original models
- [x] The ResNet-50 test: the same table on two ResNet-50s trained differently
- [x] First reading of the result, using the table under "How I will decide"
- [x] Second case: ResNet-101 in two versions, newer recipe and older recipe
- [x] Add an adapted CANARY as a rival method
- [x] Test the strong-versus-mild pattern on three new sets (section 11 has the prediction, section 16 the result)
- [x] Split the gain in three, stricter statistics, more measures, unseen kinds of damage, which scores matter (section 15)
- [x] Look for near-copies between training and test photos (section 17)
- [x] Update the paper outline so that the CANARY comparison is part of the main story (`report/PAPER_OUTLINE.md`)
- [x] Label about 100 "familiar but wrong" images by hand: wrong label, several objects, or a true model error
- [x] Four figures (`scripts/13_figures.py`, section 18)
- [x] Compare my CANARY with the published numbers: all three gains pass (section 21)
- [x] Literature search (`report/LITERATURE.md`, section 20)
- [x] Read ShiftProbe in full: it never trains on clean photos (section 20)
- [x] Five more checks with the rules written first (sections 27 and 28)
- [ ] Optional: show Figure 1 to someone who knows machine learning and ask for feedback
- [ ] Write the paper: every section has a first draft (`report/PAPER_DRAFT.md`, appendix in `report/PAPER_APPENDIX.md`); still to do: my own words and the open points in `report/NOTES.md`. It stays an unpublished write-up (section 29)
- [x] Merge `mac-mps` into `main`

### How I will decide

Written down before seeing the ResNet-50 results, so I can't bend the story to fit them.

| What I see | What the paper says |
|---|---|
| The gain shrinks on the ResNet-50 trained without label smoothing | Detectors mostly repair damaged confidence |
| The gain stays on all three ResNet-50s | Seeing shifted images helps, at least for ResNet-50 |
| No clear pattern | Seeing shifted images adds little, and it depends on the model |

## How the question changed

| When | Question | Why it changed |
|---|---|---|
| 5 Dec | Does failure detection transfer to shifts it has never seen? (three research questions) | Starting point |
| 27 Dec | Do OOD scores add anything to confidence scores, and does that hold on unseen shifts? | One sharper question instead of three loose ones |
| 28 Dec, midday | When a detector works on new shifts, has it learned about shift, or only repaired the model's confidence? | A detector trained only on clean photos gave most of ResNet-50's gain |
| 28 Dec, afternoon (**locked**) | What does a failure detector gain from seeing shifted images, beyond a simple confidence fix? | Simple confidence fixes are already published (Cattelan & Silva), so the new part is what comes on top of them |

## History

### 5 December 2026: the pipeline
- Wrote the full pipeline: run the models once, save their outputs, then do all the analysis on the CPU.
- Chose three very different models: ResNet-50, ViT-B/16 and zero-shot CLIP.

### 27 December 2026: first real results
- **Moved from Kaggle to the Mac.** The free GPU queue was too slow. Used full precision, because half precision changed up to 1.2% of the answers.
- **Fixed kNN.** It ranked wrong answers as safer than right ones, because k = 50 was larger than the 20 photos I have per class. k is now chosen on clean photos.
- **Fixed ImageNet-R.** It has 200 classes but was compared with photos scored over 1,000 classes.
- **Added SIRC** as a rival, checked against the paper and the authors' code, and 95% ranges on every number.
- **Result:** plain confidence (MSP) is hard to beat. OOD scores spot shifted images well but wrong answers poorly. A learned detector clearly beats MSP only for ResNet-50.

### 28 December 2026: is the result real, and what is it about?

**1. Do the OOD scores only look weak because they saw 20 photos per class?** No.
- Downloaded 100 ImageNet training photos per class and refitted the scores.
- Added a third run with 20 training photos per class, because the models were trained on these photos. Without it, two changes would have been mixed up.
- Going from 20 to 100 photos changed the scores by 0.01 at most. MSP still beat each of them on average.

**2. Does the detector need shifted images at all?** Mostly not.
- Trained it on clean photos and on corrupted photos, with the same number of images (5,000 and 30,000).
- ResNet-50: clean photos alone gave about 70 to 84% of the gain over MSP.

**3. Feedback on the project.** I checked its points before accepting them.
- Accepted: compare against simple confidence fixes, train on the *same* photos clean and corrupted, and add ResNet-50s with different training. I also corrected my claim that nobody had tested transfer of trained detectors; that was too broad.
- Found while checking: my ResNet-50 was trained with label smoothing, which is known to damage confidence (Xia et al.).
- Known limit: in leave-one-shift-out, the held-out *corruption* results share photos between training and testing. The natural-shift results don't.

**4. Narrowed the plan.** One question, one main table, three natural test sets, five models.
- Added `resnet50_plain` (the original recipe) and `resnet50_a1` (a newer recipe, also used in the CANARY paper).
- Dropped for now: EfficientNet-B4, a second ViT, CIFAR-10 to ImageNet, Camelyon17, and RQ4.

**5. First try at the main table, and why it wasn't good enough.**
- Trained on 1,600 photos per draw with equal numbers of mistakes. The answer depended heavily on which photos were drawn: the ResNet-50 gain from seeing corrupted photos was +0.018, but anywhere from +0.001 to +0.091.
- Cause: only 2,000 photos had corrupted versions, so the training sets were too small.
- Fix: gave each of the 25,000 clean test photos one random corruption, so clean and corrupted training sets can be large and use the same photos.

**6. The main table, on five models** (`results/main_table.csv`). Failure AUROC, average of the three natural shifts:

| Row | ResNet-50 (original) | ResNet-50 A1 | ResNet-50 plain | ViT-B/16 | CLIP B/32 |
|---|---|---|---|---|---|
| A. MSP | 0.816 | 0.861 | 0.843 | 0.852 | 0.820 |
| B. Simple repair, chosen on clean photos | 0.836 | 0.857 | 0.840 | 0.853 | 0.821 |
| C. Clean photos, confidence only | 0.839 | 0.854 | 0.834 | 0.849 | 0.821 |
| D. Clean photos, all scores | 0.841 | 0.857 | 0.838 | 0.848 | 0.822 |
| E. Corrupted photos, all scores | 0.849 | 0.863 | 0.845 | 0.853 | 0.821 |
| F. Other natural shifts, all scores | 0.835 | 0.858 | 0.831 | 0.847 | 0.811 |
| **Total gain, E minus A** | **+0.033** | +0.002 | +0.002 | +0.001 | +0.001 |

(Corrected later: a ranking bug made ViT's rows C, D and F too low. The right values are 0.857, 0.857 and 0.850. See section 14.)

- **The gain shrinks on the ResNet-50 without label smoothing**, from +0.033 to +0.002. That is the first outcome in my table: detectors mostly repair damaged confidence.
- **But label smoothing alone is not the cause.** The A1 model used the same label smoothing (0.1), and its confidence is fine. One clear difference is the loss: A1 used binary cross-entropy, the damaged model used ordinary cross-entropy. The recipes differ in other ways too, so I can't name the cause yet.
- **For the damaged model,** a simple repair gives about 60% of the gain. Seeing corrupted photos instead of clean ones adds +0.008.
- **For the healthy models,** a detector trained on clean photos is often slightly *worse* than MSP. Training on corrupted photos brings it back to about MSP's level.
- **Corrupted photos help on strong shifts and can hurt on mild ones.** On Sketch they helped all three ResNet-50s. On ImageNet-V2 they never helped, and hurt the plain ResNet-50 and ViT by about 0.01.
- **Real shifts taught less than corruptions** on all five models (row F is below row E). F trains on only two other shifts, E on 20 corruption settings, so variety may be the reason.

**7. A second case: ResNet-101.** The finding rests on one damaged model, so I test it on another network, in two
versions: `resnet101` (torchvision's newer recipe, like the damaged ResNet-50) and `resnet101_plain` (the older recipe).

My prediction, written down before running it:

| | Newer recipe | Older recipe |
|---|---|---|
| Is confidence damaged? (best simple repair minus MSP, on clean calib photos) | yes, at least +0.03 | no, less than +0.01 |
| Total gain of the detector over MSP (E minus A, natural shifts) | at least +0.015 | less than +0.01 |

If both rows hold, the claim stands on two cases. If the newer version shows damage but no gain, or a gain without
damage, the claim is wrong or incomplete and I say so.

**8. What are the "familiar but wrong" images?** (`results/hand_labels.csv`) I labelled 102 images by hand that the
original ResNet-50 got wrong although they looked familiar (Mahalanobis), 34 from each natural shift. The page showed two
names, A and B, without saying which one was the dataset's label.

| | ImageNet-V2 | ImageNet-R | Sketch | All |
|---|---|---|---|---|
| True model error (only the dataset's label fits) | 12 | 31 | 24 | 67 |
| Both names fit | 13 | 0 | 3 | 16 |
| Only the model's answer fits | 4 | 0 | 2 | 6 |
| Neither fits | 0 | 1 | 1 | 2 |
| Couldn't tell | 5 | 2 | 4 | 11 |

- **About two thirds are true model errors** (66%, 95% range 56 to 74%). So OOD scores really do miss mistakes; it is not only bad labels.
- **ImageNet-V2 is different.** In half of its images (17 of 34) the model's answer was acceptable. Many of the "mistakes"
  I ask detectors to find there are not clearly mistakes. This may be part of why seeing corrupted photos didn't help on V2, but I haven't tested that.
- **All 11 "couldn't tell" images were look-alikes,** mostly dog breeds.
- **Limits:** one labeller, who is not a breed expert and could look up breed features; some early images were redone after the
  rules were made clearer; only 34 images per shift, so the ranges are wide. The 15 repeated images all got the same answer,
  but they were seen again on the same day and none was a "couldn't tell", so this is a mild check.

**9. The ResNet-101 result.** Three of my four predictions held, and one missed narrowly.

| | Newer recipe | Older recipe |
|---|---|---|
| Damage: best simple repair minus MSP, clean calib photos | predicted at least +0.03, got **+0.0285** (range 0.021 to 0.037): **just missed** | predicted less than +0.01, got +0.0004: held |
| Total gain: E minus A, natural shifts | predicted at least +0.015, got **+0.0196** (range 0.017 to 0.022): held | predicted less than +0.01, got +0.0029: held |

I don't move the threshold afterwards, so by my own rule this is strong support, not a clean pass. The newer version is
clearly damaged and gains about seven times as much as the older one.

| Row | ResNet-101 (newer) | ResNet-101 plain (older) |
|---|---|---|
| A. MSP | 0.843 | 0.845 |
| B. Simple repair, chosen on clean photos | 0.851 | 0.830 |
| C. Clean photos, confidence only | 0.854 | 0.830 |
| D. Clean photos, all scores | 0.858 | 0.837 |
| E. Corrupted photos, all scores | 0.862 | 0.847 |
| F. Other natural shifts, all scores | 0.854 | 0.838 |

(Corrected later, section 14: row C is 0.855.)

All seven models, most damaged first (`results/confidence_damage.csv`):

| Model | Damage | Gain, average | Gain on V2 | Gain on R | Gain on Sketch |
|---|---|---|---|---|---|
| ResNet-50 (newer recipe) | +0.073 | +0.033 | +0.052 | +0.004 | +0.045 |
| ResNet-101 (newer recipe) | +0.028 | +0.020 | +0.022 | +0.002 | +0.034 |
| ViT-B/16 | +0.018 | +0.001 | +0.001 | +0.002 | +0.001 |
| ResNet-50 A1 | +0.004 | +0.002 | -0.002 | +0.001 | +0.008 |
| CLIP B/32 | +0.002 | +0.001 | -0.000 | +0.000 | +0.003 |
| ResNet-50 plain | +0.001 | +0.002 | -0.015 | +0.002 | +0.020 |
| ResNet-101 plain | +0.000 | +0.003 | -0.011 | +0.001 | +0.018 |

- **ImageNet-V2 shows the pattern most clearly.** On this mild shift only the two damaged models gain. The two older-recipe ResNets lose.
- **Correction to section 6.** Saying the healthy models gain nothing is true only on average. On Sketch the plain ResNets gain about
  0.02, and seeing corrupted photos is what brings it. The paper must show each shift, not only the average.
- **ViT doesn't fit neatly.** It has some damage but no gain, so damage alone doesn't guarantee a gain.
- **For the newer ResNet-101,** a detector trained only on clean photos gives about 76% of the gain (80% after the fix in section 14; 74% for ResNet-50). The simple repair gives 43% (60% for ResNet-50).
- **A repair chosen on clean photos can backfire.** On the older ResNet-101 it looked harmless on clean photos (+0.0004) but cost 0.014 on the natural shifts.
- **Limit:** seven models is a small number, and several are related, so I describe the pattern and don't claim a law.

**10. CANARY, the closest rival.** CANARY (arXiv 2610.33063) mixes MSP with one distance: how far an image is from photos of the
class the model *predicted*, after removing the main directions of variation. It needs clean photos only and trains nothing.

Decided before seeing its results, because the paper needs more photos than I have or leaves the detail open:
- It uses the 100th nearest photo of a class; I have 20 per class. I choose k on clean photos, as for my kNN score.
- I choose the mixing weight on the clean calib photos, and use a "+1" correction so a percentile is never 0.
- There was no official code to compare with. My weights came out close to the paper's for the two models both studies use: 0.80 for ViT
  (paper 0.80) and 0.90 for A1 (paper 0.95).

Failure AUROC, average of the three natural shifts:

| Model | MSP | E. This study's detector, corrupted photos | **N. CANARY, clean photos only** | E+. This study's detector with CANARY's distance added | E+ minus CANARY |
|---|---|---|---|---|---|
| ResNet-50 (newer recipe) | 0.816 | 0.849 | **0.853** | 0.857 | +0.005 (0.003 to 0.006) |
| ResNet-101 (newer recipe) | 0.843 | 0.862 | **0.866** | 0.865 | -0.000 (-0.002 to 0.002) |
| ViT-B/16 | 0.852 | 0.853 | **0.859** | 0.853 | -0.006 (-0.010 to -0.003) |
| ResNet-50 A1 | 0.861 | 0.863 | **0.866** | 0.865 | -0.001 (-0.003 to 0.000) |
| CLIP B/32 | 0.820 | 0.821 | **0.821** | 0.824 | +0.003 (0.002 to 0.004) |
| ResNet-50 plain | 0.843 | 0.845 | **0.848** | 0.851 | +0.003 (0.000 to 0.005) |
| ResNet-101 plain | 0.845 | 0.847 | **0.854** | 0.853 | -0.002 (-0.004 to -0.000) |

- **CANARY beats my detector E on six of seven models** and ties on CLIP, without seeing a shifted photo. It also beats MSP on those six.
  So "MSP is hard to beat" is no longer true for me in general; it was true for the methods I had tried before.
- **Was the comparison fair?** CANARY's distance is information my detector never had. So, after seeing the result, I gave my
  detector that distance as a tenth score (E+). On average it then roughly ties with CANARY: ahead on three models, behind on two, no clear difference on two.
- **The average hides opposite effects.** Compared with CANARY, E+ is better on Sketch for six of seven models (by 0.003 to 0.029), but
  worse on ImageNet-V2 for four (by 0.003 to 0.021) and on ImageNet-R for four (by 0.005 to 0.014). On V2 it is better only for the two damaged models.
- **CANARY also gains most on the damaged models** (+0.037 and +0.023 over MSP, against 0.010 or less elsewhere), which fits my main finding.
- **The small fitting set is not the reason for any of this.** With 100 photos per class instead of 20, CANARY's average gain changed by less than 0.001 on the three models I could check.
- **Check:** distances recalculated separately in PyTorch agree to within 0.0005%.

**What this means for the paper.** The answer to my question gets sharper: on average, seeing corrupted photos adds little that a good
clean-photo method doesn't already give. It helps when the test images look very different (Sketch) and costs something when they look normal (V2).

**11. A test on photos I have never used.** The strong-versus-mild pattern above was noticed after looking at the results, so it
could be luck. To check it, I write a prediction first and then test it on three new sets. The question itself does not change.

The three sets, chosen before downloading them:

| Set | What it is | Expected kind of shift |
|---|---|---|
| ObjectNet | ordinary photos of household objects at odd angles and in odd places | strong, but still photos, not art |
| ImageNet-V2 "threshold 0.7" | new photos, a slightly easier version of the V2 set I used | mild |
| ImageNet-V2 "top images" | new photos, the easiest version | mild |

ObjectNet is the important one. My two strong shifts so far are both mostly art and drawings, so I can't tell "very different" from "not a photo".

What I measure: the same detector trained on corrupted photos minus trained on clean photos (E minus D), failure AUROC, with the
same models, photos, draws and settings as the main table. "Clearly" means that the 95% range does not include zero.

| | Prediction | It fails if |
|---|---|---|
| ObjectNet | corrupted photos help: average over the seven models above zero, clearly better on at least 4, clearly worse on at most 1 | any of these is not met |
| Each new V2 set | corrupted photos don't help: average at or below zero, clearly better on at most 1 model | either is not met |

I also check that the sets are what I think: accuracy should drop by at least 20 points on ObjectNet and by less than 15 on the two V2
sets, compared with clean photos of the same classes, averaged over the models.

What each result would mean:
- **Both hold:** the pattern is about how strong the shift is, and it holds on new data.
- **ObjectNet fails, V2 holds:** corrupted photos help on art and drawings, not on strong shifts in general. The paper must say that instead.
- **V2 fails:** the harm on mild shifts was specific to one set, and I drop that claim.

Less sure, so not part of the test: whether my detector with CANARY's distance (E+) beats CANARY on ObjectNet. I guess the average difference is within 0.01.

Rules fixed in advance:
- ObjectNet has 113 classes that also exist in ImageNet. Nine of them cover several ImageNet classes (for example "chair"), so I use the 104 with exactly one match.
- ObjectNet's authors don't allow tuning on it. I only test on it. It is never used for training, so there is no row F for these sets.
- The new sets stay out of the main table and its averages.
- The two new V2 sets share some photos with each other and with the one I used, so they are not three separate confirmations.
- ImageNet-A is left out: its photos were chosen because an older ResNet-50 gets them wrong, which makes failure detection almost meaningless for that model.

**12. Has someone done this already?** First search, 28 December. I looked for papers that train the same failure detector on clean
and on corrupted photos and test both on natural shifts, and found none. Five close papers were read in part: Jaeger et al. (2211.15259),
Know When to Abstain (2505.15008), Selective Classification Under Distribution Shifts (2405.05160), Laugros et al. (2107.12052) and
Synthetic Corruptions Understate Class-Wise Conformal Failures (2612.05740). The last one is new and near my topic, but it is about
conformal prediction for segmentation. Not finding a paper doesn't prove there is none, so I never write "first".
- **One finding is not mine to claim.** The CANARY paper already reports that its gain is larger when plain confidence is weaker. That
  overlaps with my "damaged confidence" result, so the main claim must be the clean-versus-corrupted comparison.

**13. A second round of feedback, and what I took from it.** The full list, in the order I do it:
- *Must do:* finish the new-photo test; split the gain into simple repair, learning from clean photos and seeing corrupted photos; correct for asking the
  same question many times; say which differences are too small to matter; check the result on other measures; explain that my "simple repair" changes
  the order of the photos and not only the probabilities; look for leaks between training and test photos; claim less where others were first.
- *Should do:* test on kinds of damage the detector never saw; check which scores it relies on; look up how the ViT was trained; ask a professor for feedback.
- *Nice to have:* a second person labels the same 102 images; one script per figure.
- *Not doing:* a full matrix of corruptions, five more models, 300 to 500 more labels. They cost a lot and don't change the answer.
- *Where I disagreed:* the feedback suggested ImageNet-A instead of ObjectNet. Its photos were picked because an older ResNet-50 gets them wrong, so I kept ObjectNet.

**14. A bug in my own detector scores, found and fixed.** The trained detectors gave a probability between 0 and 1. For the ViT on ImageNet-R it
rounded to exactly 1.0 for 42% of the photos, and photos with equal scores can't be ranked. Training on clean photos therefore looked worse than it is.
- **How I found it:** two measures disagreed. AUGRC changed far more than the failure AUROC allows.
- **Fix:** rank by the detector's score before it becomes a probability. A test now covers this.
- **Effect:** for the ViT on ImageNet-R, seeing corrupted photos adds +0.002 instead of +0.027, so its average goes from +0.005 to -0.004. For ResNet-101 on
  ImageNet-R it is +0.0014 instead of +0.0030. For the other five models this gain is unchanged. All tables were rerun.
- **Timing:** fixed after the prediction in section 11 was written, but before any result on the new photos existed.
- **Second catch:** my older leave-one-out script would have trained on ObjectNet once it was scored, which its authors forbid. It now skips the new sets, with a test.

**15. Where the gain comes from, with stricter statistics** (`results/gain_split.csv`, `scripts/10_gain_split.py`). Failure AUROC, average of the three natural shifts:

| Model | Simple repair (B-A) | Learning from clean photos (D-B) | Seeing corrupted photos (E-D) |
|---|---|---|---|
| ResNet-50 (newer recipe) | +0.021 | +0.005 | +0.008 |
| ResNet-101 (newer recipe) | +0.008 | +0.007 | +0.004 |
| ViT-B/16 | +0.001 | +0.004 | -0.004 |
| ResNet-50 A1 | -0.004 | +0.001 | +0.005 |
| CLIP B/32 | +0.000 | +0.001 | -0.000 |
| ResNet-50 plain | -0.002 | -0.002 | +0.007 |
| ResNet-101 plain | -0.014 | +0.007 | +0.010 |

Seeing corrupted photos (E-D) on each set. * = still clear after correcting for 21 comparisons (Holm, 10,000 resamples):

| Model | ImageNet-V2 (mild) | ImageNet-R (strong) | Sketch (strong) |
|---|---|---|---|
| ResNet-50 (newer recipe) | -0.001 | +0.006 | +0.019* |
| ResNet-101 (newer recipe) | -0.003 | +0.001* | +0.014* |
| ViT-B/16 | -0.009* | +0.002 | -0.004 |
| ResNet-50 A1 | +0.000 | +0.006* | +0.009* |
| CLIP B/32 | -0.001 | -0.000 | +0.001 |
| ResNet-50 plain | -0.011* | +0.014* | +0.017* |
| ResNet-101 plain | -0.010* | +0.022* | +0.018* |

- **The pattern survives:** 9 clear gains, all on the strong shifts; 3 clear losses, all on the mild one. It does not hold for the ViT or CLIP.
- **Too small to matter?** I call a difference negligible if its whole 95% range is within 0.01. That is true in 9 of the 21 cases. I chose 0.01 after seeing the main table, and the paper must say so.
- **Other measures:** AURC and AUGRC agree with it: both clearly improve on Sketch for the same five ResNets, and clearly worsen on V2 for five models (AURC) and three (AUGRC).
  If the detector may refuse 20% of the answers, the errors that remain fall clearly on Sketch for three models, by 0.3 points at most, and rise for the ViT. On V2 nothing clear changes. So the practical effect is small.
- **The simple repair makes ImageNet-R worse on all seven models,** although it was chosen because it helps on clean photos. "Repair" here means the
  version with the best ranking on clean photos. It changes the order of the photos, not only the probabilities.
- **Unseen kinds of damage** (`results/heldout_corruptions.csv`): I trained without one group of corruptions (noise, blur, weather or digital) and tested on
  that group, with other photos. Corrupted training clearly helped in 16 of 28 cases and never clearly hurt. So my way of training works. CLIP gains nothing here either.
- **Which scores matter** (`results/which_scores.csv`): after corrupted training the detector gives the unfamiliarity scores more weight, on six of seven models. They add 0.006 to 0.014 on Sketch
  for those six, and little on V2 and ImageNet-R. But the confidence scores alone already show most of the pattern.
- **Why is the ViT's confidence somewhat damaged?** Its model page doesn't say how it was trained. A recipe its author shared uses label smoothing, mixup and CutMix, as the damaged
  ResNets do. That is a likely reason, not a proven one.

**16. The prediction test: one part failed, one part held** (`results/new_shifts.csv`). Seeing corrupted photos (E-D), failure AUROC. * = the 95% range does not include zero.

| Model | ObjectNet | V2 "threshold 0.7" | V2 "top images" |
|---|---|---|---|
| ResNet-50 (newer recipe) | +0.014* | -0.007* | -0.007* |
| ResNet-101 (newer recipe) | +0.001 | -0.006* | -0.006* |
| ViT-B/16 | -0.004 | -0.015* | -0.014* |
| ResNet-50 A1 | +0.005* | -0.001 | -0.001 |
| CLIP B/32 | +0.000 | -0.001 | -0.001 |
| ResNet-50 plain | +0.002 | -0.017* | -0.019* |
| ResNet-101 plain | -0.001 | -0.017* | -0.018* |
| **Average** | **+0.002** | **-0.009** | **-0.009** |

| | I predicted | I got | |
|---|---|---|---|
| ObjectNet | average above zero, clearly better on at least 4 models, clearly worse on at most 1 | above zero, better on **2**, worse on 0 | **failed** |
| V2 "threshold 0.7" | average at or below zero, clearly better on at most 1 | below zero, better on 0, worse on 5 | held |
| V2 "top images" | the same | below zero, better on 0, worse on 5 | held |
| Accuracy drop on ObjectNet | at least 20 points | 35.5 points | as expected |
| Accuracy drop on the V2 sets | less than 15 points | 2.7 points, and 1.9 points *higher* | as expected |

- **What it means, by the rule I wrote down before:** corrupted photos help on art and drawings, not on strong shifts in general. ObjectNet is a
  strong shift, the accuracy drops by 35 points, yet only the original ResNet-50 has a gain that stays clear after correcting for many comparisons.
- **The harm on ordinary photos is real.** It shows on five of seven models on both sets, and is stronger than on the V2 set I started with. It also shows on the "top images", where
  the labels had the most human agreement, so bad labels alone don't explain it. The two sets share photos, so this is not two separate confirmations.
- **The "top images" are hardly a shift at all:** the models do slightly better there than on ordinary ImageNet photos. A simple reading is that training on corrupted photos costs something on normal photos.
- **CANARY on ObjectNet** beats my detector trained on corrupted photos on all seven models. Even with its distance added, mine is behind by 0.006 on average (I had guessed a difference within 0.01).
  Plain MSP is also ahead of my detector on five of seven models there.
- **I don't change the prediction or the thresholds afterwards.** The paper reports the failed part as failed.

**17. Did any training photo end up in a test set?** (`results/near_duplicates.csv`, `scripts/12_near_duplicates.py`) I compared every test photo with all 50,000 ImageNet
validation photos, which is where my detectors learn from.
- Eight photos in ImageNet-R are exact copies, five of them from the part the detectors train on. That is 5 of 30,000 photos, far too few to matter.
- No copies in the V2 sets, Sketch or ObjectNet. One V2 pair passed the limit but only shows two similar fields.
- **Limits:** a copy that was heavily cropped or edited could be missed. I also didn't check the photos the seven networks themselves were trained on.

**18. The paper outline and the figures** (`report/PAPER_OUTLINE.md`, `report/figures/`, `scripts/13_figures.py`). The outline from 6 December still had the three
old research questions, so I rewrote it around the locked question, with the failed prediction and CANARY in the main story. The four figures are drawn
straight from the result tables: corrupted against clean photos on six test sets, damage against gain, my detector against CANARY, and the gain in three parts.
- **A claim I corrected on the way.** I had written that the detector "clearly beats" plain confidence only on the two damaged models. By my own rule that
  is wrong: for ResNet-50 A1 (+0.002) and ResNet-101 plain (+0.003) the range excludes zero too. Those gains are tiny, so I now say the gain is *sizeable* only on the damaged two.
- **What the CANARY average also hides:** on ImageNet-V2 my detector E is ahead of CANARY on the two damaged models (by 0.024 and 0.006).
- **Part of why corrupted photos hurt on V2:** without the unfamiliarity scores the loss shrinks from about 0.010 to 0.004 on the two plain ResNets. The ViT keeps nearly all of its loss, so this is not the whole story.

**19. What was still open on the feedback lists.** I went through the feedback again. Most points are done. Still open: comparing my CANARY with a published number,
a proper literature search, a second person for the hand labels, and a professor's feedback. `report/NEXT_TASKS.md` explains the first two in full.
- **Why my numbers differ from the CANARY paper.** For ResNet-50 A1 on ImageNet-R they report 0.824 for plain confidence and I report 0.877. The likely reason: I let the model
  choose among the 200 classes of ImageNet-R only. With all 1,000 classes I get 0.816, close to theirs. The paper doesn't state its rule, so this is my reading.
- **It doesn't change my comparisons,** because every method in my tables follows the same rule.

**20. The literature search** (`report/LITERATURE.md`). The deciding question was: has anyone trained the same failure detector on clean and on corrupted photos and compared the two on natural shifts?
- **I found no paper that does exactly this.** The search had two rounds, and the key numbers were checked in the papers themselves.
- **Two come close.** ShiftProbe trains an error detector on ImageNet-C and tests it on ImageNet-R and Sketch, but I could only read its abstract, which doesn't mention a detector trained on clean photos.
  Kalita & Singh use clean and corrupted training data, but test only on corrupted CIFAR-10.
- **The idea exists for calibration and for text.** Those papers measure something else, and I cite them.
- **A claim from that feedback, now checked:** Jaeger et al. do show that trained detectors such as ConfidNet don't carry over to corruptions and sub-class shifts. They were trained on clean data, and not tested on my ImageNet shifts.
- **Still open:** if ShiftProbe did compare with a clean-trained detector, I have to change how I present my work.
- **ShiftProbe checked in full, 29 December: it doesn't.** Every learned detector in the paper, theirs and the two learned baselines, is fitted on corrupted photos only:
  ImageNet-C severity 3 for the ImageNet tests (Sec. 3.4, 5.5, 5.6) and CIFAR-10-C for CIFAR-10.1 and 10.2 (Sec. 4, 5.4). No version is fitted on clean photos, so as far as I
  know my clean-versus-corrupted comparison is still new. I cite ShiftProbe as the closest work and say what differs: the same photos clean and corrupted, V2 and ObjectNet too.
- **What ShiftProbe adds for me.** Its ImageNet-C-trained detector falls far below plain confidence for ViT-B/16 on ImageNet-R (0.7226 against 0.8871, Table 4). The authors blame the
  learned weights moving with the photos, mostly the energy feature, and possibly the 200-class restriction (Sec. 5.6, Fig. 6). It is outside evidence that a detector trained
  only on corrupted photos can fail badly on art. They restrict ImageNet-R to its 200 classes, as my main tables do.
- **About the PDF itself:** it names no authors ("Anonymous Author(s)"; the SSRN listing gives Li & Wang), says it hasn't been peer reviewed, and refers to a technical appendix that isn't in it.

**21. Does my CANARY behave like the published one? The rule, written before running** (`report/NEXT_TASKS.md`, task A). Written on 29 December, before any number below existed.
- **What I compare.** The three gains the paper gives for models both studies use, as failure AUROC (CANARY minus MSP): ResNet-50 A1 on ImageNet-R +0.0062 (Table 10)
  and on ObjectNet +0.0018 (Table 14), and my ViT-B/16 (`augreg2`) on ObjectNet +0.0104 (Section 6.2, the within-architecture control). All from version 1 of the paper.
- **How I run it, as close to the paper as my data allows** (`scripts/14_canary_published.py`). The model may choose any of the 1,000 classes on every set.
  CANARY is fitted on the 100 training photos per class (it keeps the correctly answered ones), with the paper's rule for the number of directions.
  k = 50 is the main setting and k = 20 is reported too; the paper's k = 100 is impossible with at most 100 photos per class.
  w is chosen as in the paper: the best of 0, 0.05, ..., 1 on one random half of `imagenet_val`, five times (random seed 0), then the average.
  Percentiles are taken against all correctly answered `imagenet_val` photos. Nothing is chosen on ImageNet-R or ObjectNet.
- **Pass rule.** A gain passes if mine (k = 50) has the same sign as the published one and is within 0.005 of it. k = 20, e-AURC and the 95% ranges are reported but are not part of the rule.
- **What each outcome means** (from `NEXT_TASKS.md`): all three pass, so I write "my adapted version comes close to the published gains on the models and test sets both studies use";
  some pass, so I give the table and call it "adapted CANARY" everywhere; none pass and no bug is found, so I call it a "CANARY-style baseline" and weaken result 4.
- **Not touched:** `ftransfer/canary.py`, the main table and `new_shifts.csv`.
- **Result so far (29 December): the ViT passes.** On ObjectNet mine is +0.0101 (95% range +0.0094 to +0.0109) against the published +0.0104; with k = 20 it is +0.0103.
  MSP 0.8089, CANARY 0.8190 (`results/canary_vs_published.csv`). w came out 0.85 on all five halves; the paper used 0.80. 92,282 of the 100,000 training photos
  were answered correctly, and the fewest for any class is 41, so for a few classes k = 50 uses the farthest photo. These numbers were first computed step by step in a small
  sandbox; running `scripts/14_canary_published.py` in one go on the Mac gave the same ones.
- **Final result (29 December, run on the Mac): all three gains pass.**

  | Model, test set | Published gain | This study's gain (95% range) | Difference | |
  |---|---|---|---|---|
  | ResNet-50 A1, ImageNet-R | +0.0062 | +0.0069 (+0.0067 to +0.0071) | 0.0007 | passes |
  | ResNet-50 A1, ObjectNet | +0.0018 | +0.0016 (+0.0014 to +0.0018) | 0.0002 | passes |
  | ViT-B/16, ObjectNet | +0.0104 | +0.0101 (+0.0094 to +0.0109) | 0.0003 | passes |

- **By the rule above I may write:** "my adapted version comes close to the published gains on the models and test sets both studies use".
- For ResNet-50 A1, w came out 0.95 on all five halves, the same as in the paper. With k = 20 the gains are +0.0064 and +0.0016. The e-AURC (x 1000) falls by 6.7 on ImageNet-R (paper: 5.5)
  and by 1.4 on ObjectNet (paper: 1.7).
- **Limits.** The 0.005 margin was wide for ObjectNet, where the published gain is only 0.0018, but the actual differences are far smaller than the margin. The check covers two models and two test sets.
  It uses the paper's settings as far as I can. My main table uses fewer photos per class and other values of k, so this supports my CANARY code, not every number in that table.

**22. A second person for the hand labels: how it works, written before any answer came in.** A friend labels the same 117 screens (102 images and the same
15 repeats), in the same order and with the same A and B sides as the first labeller, on a web page that doesn't show the key or the first answers.
- **The same rules,** but written on the page from the start. The first labeller got them along the way, with help on two breed pairs that the second doesn't get.
- **One small difference:** one of the three example photos for "bathtub" was swapped, because it showed a baby in a bath. The 102 images themselves are unchanged.
- **First round, 29 December** (`results/label_agreement_round1.csv`, `scripts/15_compare_labellers.py`). The two people gave the same answer on 67 of 102 images (kappa 0.40, a modest
  agreement). On the plain question "is this a true model error or not?" they agree on 82 of 102 (kappa 0.59).

  | | First person | Second person |
  |---|---|---|
  | True model error | 67 | 57 |
  | Both names fit | 16 | 36 |
  | Only the model's answer fits | 6 | 4 |
  | Neither fits | 2 | 4 |
  | Couldn't tell | 11 | 1 |

- **Where they differ most:** all 11 images the first person couldn't tell are look-alike animals, and the second person answered "both" on every one. The rules said not to do that for a
  single animal. He also gave 13 of the 15 repeated images the same answer twice.
- **What holds for both people:** most of the 102 are true model errors (67 and 57), and on ImageNet-V2 the model's answer was acceptable in at least half of the 34 images (17 and 25).
  The 25 is probably too high because of the animals: without his "both" on look-alike animals it is 18.
- These first-round answers are kept and reported, whatever a later re-check of the animals gives.
- **A short second round, planned before its answers came in.** Asked what he meant, the second person said he couldn't tell the breeds apart. He now answers 15 screens again, with that rule
  made clearer: every screen where both names are animals and he had answered "both", including the four where the first person didn't answer "can't tell". The paper gives the agreement for both rounds.
- **Second round, 29 December** (`results/label_agreement_round2.csv`, `results/hand_labels_second_person_round2.csv`). On the 15 animal screens he now chose "can't tell" 8 times and one
  of the two names 7 times. The two people give the same answer on **77 of 102 images** (kappa 0.56). On "true model error or not?" nothing changes: 82 of 102 (kappa 0.58).

  | | First person | Second person, round 1 | Second person, round 2 |
  |---|---|---|---|
  | True model error | 67 | 57 | 61 |
  | Both names fit | 16 | 36 | 21 |
  | Only the model's answer fits | 6 | 4 | 7 |
  | Neither fits | 2 | 4 | 4 |
  | Couldn't tell | 11 | 1 | 9 |

- **What holds for both people after both rounds:** most of the 102 are true model errors (67 and 61, and the same 54 for both), and on ImageNet-V2 the model's answer was acceptable in at
  least half of the 34 images (17 and 20, and the same 15 for both).
- **Limits.** The second round came after I had seen the first, and only for screens where he had answered "both", so its higher agreement is partly the result of a clearer rule. The paper gives
  both rounds. Neither person is a breed expert. The main disagreement left is 7 images where the first person saw only the dataset's label and the second accepted both names.

**23. First draft of the results section** (`report/PAPER_DRAFT.md`), 29 December. The two result tables in it are made from the result files, and the numbers in the text were compared with them. Three things came out of that:
- **A claim I corrected.** Section 15 and the outline said that refusing 20% of the answers saves 0.3 points of errors at most. That is only true on Sketch. On ImageNet-R it saves 1.5 points for
  ResNet-101 plain, and on Sketch it costs the ViT 0.7 points. These and two smaller gains on Sketch are the only clear changes in 21 cases, together with the 0.3 for the damaged ResNet-50.
- **The help on ImageNet-R is mostly recovery.** On three ResNets the clean-trained detector is worse there than plain confidence. Corrupted photos undo that, but against plain confidence the gain
  is 0.004 at most. On Sketch the detector does beat plain confidence on all five ResNets, by 0.008 to 0.044.
- **Rounding.** Some older numbers were rounded twice. The gain of the damaged ResNet-50 is 0.0335168, so +0.034 and not +0.033, and its simple repair is +0.020, not +0.021. The damage of
  ResNet-101 is 0.02846, so +0.028 and not +0.029 (corrected in section 9 too). The paper uses the exact values. Older sections of this journal keep the old ones.

**24. Checking the draft again: the "new" V2 sets are only partly new** (`results/v2_unshared_photos.csv`, `scripts/16_v2_unshared_photos.py`), 29 December. Section 11 said that the V2 sets share some photos.
Counted now: 3,186 of the 10,000 photos in "threshold 0.7" and 3,070 in "top images" are also in the main V2 set, and the two new sets have 4,996 in common.
- **The result holds without them.** On the photos that are not in the main V2 set, corrupted training still clearly hurts the same five models on both sets (average -0.008 and -0.009). Nothing was trained again.
- **This check was not planned before the results were known,** and the paper says so.
- **Also today:** all write-ups now say "I" instead of "we". In the sections with predictions and rules, only the wording about who did it changed, not the numbers or conditions; the original text is in the git history.

**25. First draft of the setup section** (`report/PAPER_DRAFT.md`, `scripts/17_setup_numbers.py`), 29 December. Written from the code, the config and the result files.
- **"The same photos" was too strong.** The clean and the corrupted training set start from the same 12,500 drawn photos, but both are then cut to the same number of right and of wrong answers. A photo can be answered
  correctly when clean and wrongly when corrupted, so the final sets share only 70 to 86% of their photos (`results/matched_sets.csv`). The results don't change; the paper and the notes now say "matched sets".
- **Tables renumbered:** Table 1 is now the seven models with their accuracy (`results/accuracy.csv`), Table 2 the main table, Table 3 the prediction.

**26. A check of the whole project, and a first draft of every section** (`report/PAPER_DRAFT.md`, `report/PAPER_APPENDIX.md`, `scripts/18_appendix_tables.py`), 29 December.
- **The numbers hold.** Every number in Sections 3 and 4 matches `results/`. Accuracy and plain confidence recomputed from the saved model outputs give the same values. The clean- and corruption-trained detectors, trained again on a second computer (Linux, ARM CPU) for a sample of models and draws, give the saved scores to within 10⁻⁸. All 47 tests pass there too.
- **ObjectNet is a strong shift, but weaker than ImageNet-R and Sketch.** Accuracy falls by 35.5 points on ObjectNet, by 47.1 on ImageNet-R and by 45.6 on Sketch (`results/accuracy_drop.csv`, now written by `scripts/17_setup_numbers.py`). So my data can't separate "not a photograph" from "a very strong shift". The prediction still failed by the rule I fixed (at least 20 points), and the paper now says both.
- **Every clear gain from corrupted photos is on a ResNet.** The ViT and CLIP never gain clearly, so the abstract, the introduction and the main sentence below now say so.
- **Corrections in the draft.** Table 1 called the detectors' training photos "the test part" of the validation set. ImageNet-C has fifteen corruption types and I use ten. The check without the shared V2 photos uses 2,000 resamples. One of the four clear gains on ImageNet-R (+0.001, ResNet-101 newer recipe) is also too small to matter. The three copied photos in the fitting split also set up CANARY.
- **New in the appendix:** every method on every test set, with SIRC (it stays below CANARY on every model on average); the other measures; how many cases count as too small to matter with other limits (6, 9, 13 and 15 of 21 for 0.005, 0.01, 0.015 and 0.02); unseen corruptions; which scores matter; the hand labels; 20 against 100 photos per class; how strong each shift is; and the CANARY check.
- **Two small corrections to my notes.** Going from 20 to 100 photos per class (28 December, point 1) changed the unfamiliarity scores by less than 0.01 on average over the three shifts, but by up to 0.014 on a single shift (CLIP, kNN, Sketch). And `LITERATURE.md` said temperature scaling cannot reorder images; it can, which is why the paper calls the simple repair more than calibration.
- **Still open:** the TODOs at the top of the draft (my own words, papers to open, author names, why five corruption types were left out, the commit).

**27. Five more checks, written down before running any of them.** Written on 29 December, before any run and before computing any statistic for the new groups, labels or sets. The rules don't change afterwards. If I find a bug
later, I fix it, add a test and write it here, and the rules stay as they are.

*Statistics, the same as in the paper.* "Clear" means p < 0.05 after a Holm correction within the family given for each check, with 10,000 resamples over the photos and the 20 training draws. "Too small to matter" means that the whole 95%
range lies within ±0.01; this limit is now fixed. "Hurts" means compared with the same detector trained on clean photos (E minus D). "The five ResNets" are ResNet-50 and ResNet-101 (newer recipe), ResNet-50 A1, ResNet-50 plain and ResNet-101 plain.
The drawn sets, like ObjectNet, are never used for training or for choosing a setting.

**A. ImageNet-R split by type of picture** (no new photos). The type is in each file name.
- **Group P, photos of physical objects:** toy, sculpture, origami (3,257 photos).
- **Group D, drawn or painted pictures:** art, cartoon, deviantart, graffiti, graphic, painting, sketch, sticker, tattoo (18,926 photos).
- **Left out as unclear:** misc, videogame and embroidery (7,817 photos). They are reported by type, outside the rule.
- **Measured:** for each model and group, the accuracy drop against the clean test photos of the same 200 classes, and E minus D. Holm family: 7 models × 2 groups = 14.
- **"Help"** on a group: E minus D is clearly positive on at least 3 of the five ResNets. **"No help":** the upper end of the 95% range is below +0.01 on at least 3 of the five. Anything else is "unclear". If a group meets both (clear gains
  that are too small to matter), it is also "unclear".

| Outcome | What it means |
|---|---|
| Help on D, no help on P, and P's average drop within 10 points of D's | The help follows "not a photo" |
| Help on D, no help on P, and P's drop more than 10 points smaller | Style and strength can't be separated |
| Help on both | The help is not about drawings |
| No help on D | I have to rethink what drives the help on ImageNet-R |
| Anything else | Unclear |

- The average drop in this rule is over the five ResNets, because the rule is about them. The average over all seven models is reported too.
- **Caveat:** the type is a search tag from the collection of the dataset, not a checked label.

**B. ImageNet-V2 with several valid labels** (no new photos).
- **Labels:** Anzaku et al., "Leveraging Human-Machine Interactions for Computer Vision Dataset Quality Enhancement", from the GitHub repository `esla/Multilabelfy`. Known before this check, without running any model: all 10,000 photos are
  covered, 47.88% have more than one valid label, 129 have none, and 8,797 keep their original label.
- **Rescoring:** an answer is right if it is any valid label. The 129 photos without a valid label are left out. The original labels are used on the same 9,871 photos for comparison. The detector scores don't change, only right and wrong. Holm family: 7 models.
- With the original labels, three models clearly lose on ImageNet-V2: ViT, ResNet-50 plain and ResNet-101 plain.
- **"The harm holds"** if at least 2 of these 3 are still clear losses. **"Mostly a label effect"** if at most 1 is, and the average of E minus D over the seven models is above -0.002. Anything else is **"partly"**.

**C1. A second type of detector.** The main table and the three new sets again with gradient-boosted trees (`--learner gbm`: depth 3, learning rate 0.05, 300 rounds, seed 0), nothing tuned. Holm families: 21 for the main sets and 21 for the new sets.
**"The pattern holds"** if all three parts hold; otherwise I report which parts fail:
1. clear help on Sketch for at least 4 of the five ResNets;
2. a clear loss on ImageNet-V2 for at least 2 of ViT, ResNet-50 plain and ResNet-101 plain;
3. on each of the two new V2 sets, at least 3 clear losses and at most 1 clear gain.

**C2. The number of training photos.** The main sets again with 1,000, 2,500, 5,000 and 25,000 drawn photos (the main table uses 12,500), logistic regression, 20 draws each. This check is descriptive, with 95% ranges.
- **"The sign holds"** if, at every size from 2,500 up, the average of E minus D over the five ResNets is above 0 on Sketch and at or below 0 on ImageNet-V2.
- **"The help needs scarce data"** if the Sketch average at 25,000 is less than half the average at 2,500.
- Row F is left out here: at 25,000 it would need more right answers from ImageNet-V2 than some models give. This doesn't touch the clean- and corruption-trained detectors.

**D. Drawn versions of the ImageNet-V2 photos** (new images). The same 10,000 photos become four test-only sets: a cartoon with 12 colours, and line drawings at σ = 0.7, 1.4 and 2.8. I fixed the settings of the transform by looking at 8 photos,
without running any model.
- **Measured:** the accuracy drop against the clean test photos, and E minus D for the seven main models. Holm family: 7 × 4 = 28.
- **"Help"** on a set: E minus D is clearly positive for at least 3 of the five ResNets. **"No help":** for at most 1.

| Outcome | Rule |
|---|---|
| Style | Help on the cartoon and on all three line sets |
| Strength | No help on the cartoon, help on σ = 2.8, and the five-ResNet average of E minus D rises with the average drop over the four sets (Spearman at least 0.8) |
| Neither | No help on any of the four sets |
| Mixed | Anything else |

- The average drop is over the five ResNets, as in check A.
- **Caveat:** the cartoon's smoothing and its few colours are a little like blur and JPEG, which are among the training corruptions. The line drawings are not like any training corruption.

**E. A pair of recipes outside the ResNets** (new model outputs). torchvision's `regnet_y_3_2gf` with two sets of weights:
- **V1, the simple recipe:** 100 epochs, without label smoothing, mixup or CutMix (torchvision's recipe for "medium models"); 78.9% top-1.
- **V2, the newer recipe:** label smoothing 0.1, mixup and CutMix, among other changes (torchvision issue 3995, "New Recipe (without FixRes mitigations)"); 82.0% top-1.
- The pair stays out of the main table and its averages. Holm families: 2 models × 3 main sets, and 2 × 3 for the new sets. The drawn sets are reported for the RegNets too, outside the rule of check D.

| | Prediction |
|---|---|
| E1 | Damage (best simple repair minus MSP, clean calibration photos) is at least +0.015 for V2 and below +0.010 for V1 |
| E2 | The total gain (E minus A, average of V2, R and Sketch) is at least +0.010 for V2 and below +0.005 for V1 |
| E3 | Corrupted photos clearly help both models on Sketch |
| E4 | Corrupted photos clearly hurt V1 on ImageNet-V2 |

- **"The recipe causes the damage, outside ResNets too"** holds if E1 holds for both weights. **"The corrupted-photo pattern replicates"** holds if E3 and E4 both hold.

**28. What the five checks say** (`results/new_checks.csv`, Tables I1 to I11 in `report/PAPER_APPENDIX.md`), 29 December. The rules in section 27 were public on GitHub at 17:24, before the first run at 17:32. No rule was changed.

| Check | Written before | What came out | Result |
|---|---|---|---|
| A. ImageNet-R by type | a table of outcomes | help on drawings (4 of 5 ResNets) and on photos of objects (3 of 5), +0.010 on average for both | the help is not about drawings |
| B. Every valid label on V2 | at least 2 of the 3 clear losses remain | 0 of 3; the seven-model average goes from -0.005 to +0.005 | **fail**: mostly a label effect |
| C1. Boosted trees | all three parts hold | help on Sketch: 5 of 5. Harm on V2: 0 of 3. New V2 sets: 2 and 1 clear losses, at least 3 needed on each | **fail**: 1 of 3 parts |
| C2. Number of photos: the sign | above 0 on Sketch, at or below 0 on V2, from 2,500 photos up | Sketch +0.018 to +0.015, V2 -0.005 at every size | pass |
| C2. Scarce data | less than half the Sketch help left at 25,000 photos | +0.015 against +0.018 at 2,500 | no, the help doesn't need scarce data |
| D. Drawn V2 photos | a table of outcomes | clear help on 5, 3, 4 and 3 of the five ResNets | "style" |
| E1. Damage of the RegNets | at least +0.015 (V2 weights), below +0.010 (V1) | +0.024 and +0.000 | pass, both |
| E2. Total gain | at least +0.010 (V2 weights), below +0.005 (V1) | +0.015 and +0.004 | pass, both |
| E3. Help on Sketch | clear on both | +0.008 (V2 weights) and +0.018 (V1) | pass |
| E4. Harm on ImageNet-V2 | clear on V1 | -0.009 | pass, with the original labels |

- **A.** The average drop in accuracy of the five ResNets is 56.9 points on photos of objects and 54.2 on drawings (51.7 and 46.8 over all seven models). So my old sentence "corrupted photos help on art and drawings" was wrong for ImageNet-R.
- **B.** This is the most important result. The harm came back when I tested it on new photos, and it was still mostly a label effect: a repeated test with the same kind of labels repeats the same mistake. I checked it with separate code for four
  of the models and got the same numbers. A likely reason, not tested: the clean photos carry single labels too, so the clean-trained detector learns to warn on photos with several objects, and the original V2 labels reward that.
- **C1.** The trees vary a lot between training draws on ImageNet-R (ranges of about ±0.1), so they say nothing there.
- **D.** The rule says "style", but it can't rule out strength: all four drawn sets cost the ResNets 65 to 77 points, more than Sketch (51.7), and the average gain grows with the drop over the four sets (Spearman 1.00). On the
  coarsest lines the ResNets get 3% or less right, so those ranges are wide. New: the ViT clearly loses on all four sets, by 0.007 to 0.052.
- **A and D together** point in different directions, unless what counts is a very strong shift. That reading came after the results, so it stays an idea.
- **E.** The newer recipe damages confidence outside the ResNets too. Accuracy on the whole validation set is 78.7% and 81.7%, 0.2 to 0.3 points below torchvision's numbers, probably because I use one way of resizing for all models.

*Outside the rules, decided after seeing B* (`results/v2_multilabel_*.csv`):
- **The new V2 sets.** 3,186 and 3,070 of their photos are also in the main set, and 3,172 and 3,060 of these have a valid label. On these photos five models clearly lose with the original labels on each set, and none with every valid label
  (averages -0.010 and -0.012 become +0.000 and +0.002). The shared photos aren't a random sample, so this is a hint.
- **The headline numbers.** With every valid label on V2 the two sizeable gains are +0.030 and +0.020, about two thirds of each is there without corrupted photos (three quarters and four fifths with the original labels), and the other five models gain 0.002 to 0.010.
  CANARY is ahead on four models, tied on ResNet-101 plain, and behind by 0.002 on CLIP and ResNet-50 plain.
- **The drawn sets and the RegNets.** D gives the same outcome, and the ViT still loses. The loss in E4 becomes a clear gain (+0.008).
- **Other test sets.** I searched for lists of every valid label for ImageNet-R, Sketch and ObjectNet and found none (`report/LITERATURE.md`). One study estimates about 13% wrong labels on Sketch, more than on ImageNet-V2 (11%).

*Notes on the runs.* Row F was left out for C2, as planned. `results/confidence_damage.csv` is slightly out of date: a rerun changes the gains of ResNet-50 A1 by 0.0001 to 0.0002. I left it as it is, and no number in the paper changes. The RegNet run was stopped once and continued later; finished
image sets were kept.

*Fixed on 30 December 2026.* I ran `scripts/09_confidence_damage.py` again, so `results/confidence_damage.csv` now matches `results/main_table.csv`. Only two gains of ResNet-50 A1 changed: 0.0021 to 0.0022 on average, and 0.0005 to 0.0007 on ImageNet-R.
The figures, the appendix and the numbers in the paper stay the same.

**The main sentence for the paper now:** most of what a failure detector gains from training on corrupted photos is repaired confidence; the corrupted photos themselves help convolutional networks on strong shifts, never clearly help the ViT or CLIP, and
the harm I first saw on ImageNet-V2 is mostly a label effect; a good method that uses only clean photos does as well or better on average for most models.

### 30 December 2026

**29. The write-up stays unpublished.** I decided not to submit it. The draft stays on GitHub as a full write-up, so there is no venue, page limit or template to fit, and no new experiments for now.
The draft notes moved from the top of the paper to `report/NOTES.md`. I also found that "Main findings" in the README still had the two claims I dropped after the five checks (help on art and drawings, harm on normal photos). They are corrected now.

## Parked

Ideas I am deliberately not doing before the paper is drafted.

- EfficientNet-B4 and a second ViT-B/16, if a reviewer asks for more models
- Camelyon17 medical images
- RQ4: agreement between models, and agreement between flipped or cropped copies of an image
