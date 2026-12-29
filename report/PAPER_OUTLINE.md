# Paper outline (the draft text is in `PAPER_DRAFT.md`)

Rewritten on 28 December 2026, after the main experiments. The claims were changed on 29 December, after five more checks (`JOURNAL.md`, sections 27 and 28). The first version (6 December) had three loose research questions.
Every number below comes from `results/`. If a table is rerun, check this file again.

**Working title:** What Does a Failure Detector Gain from Seeing Shifted Images?

**The question:** what does a failure detector gain from seeing shifted images, beyond a simple confidence fix?

**The answer in one sentence:** mostly repaired confidence. The corrupted photos themselves help convolutional networks on strong shifts and never clearly help the ViT or CLIP;
the harm on ImageNet-V2 is mostly a label effect; a good method that uses only clean photos (CANARY) does as well or better on average for most models.

"Hurts" always means compared with the same detector trained on clean photos. Say this once, early, and keep to it.

## What I claim, and what I don't

| Claim | Evidence | Where |
|---|---|---|
| 1. What corrupted photos add depends on the test set. After correction they clearly help in 9 of 14 cases on ImageNet-R and Sketch, and clearly hurt in 3 of 7 on ImageNet-V2 with the original labels | `gain_split.csv` | Figure 1 |
| 2. On new photos, with the prediction written first, the harm came back (5 of 7 models on both new V2 sets). The help did not carry over to ObjectNet (2 of 7 models by the rule I had fixed, 1 after correction; I had predicted at least 4) | `new_shifts.csv` | Figure 1, Table 3 |
| 3. Averaged over the three natural shifts, the detector's gain over plain confidence is sizeable only where that confidence is damaged: +0.034 and +0.020, against 0.003 or less on the other five models | `main_table.csv`, `confidence_damage.csv` | Figure 2 |
| 4. CANARY, with clean photos only, beats my detector on average on six of seven models and ties on CLIP. With every valid label on V2: ahead on four, tied on one, slightly behind on two | `main_table.csv`, `v2_multilabel_headline.csv` | Figure 3, Table I9 |
| 5. The harm on ImageNet-V2 is mostly a label effect: with every valid label none of the 3 clear losses is left, and the average goes from -0.005 to +0.005 | `v2_multilabel.csv` | Section 4.5, Table I4 |
| 6. On ImageNet-R, corrupted photos help on photos of toys, sculptures and origami as much as on drawings (+0.010 each) | `imagenet_r_by_type.csv` | Section 4.5, Table I2 |
| 7. The damage from the newer recipe, and the help on Sketch, come back on a RegNet with two recipes: four of four predictions held | `new_checks.csv` | Section 4.6, Table I8 |

**I don't claim:**
- that the other five models gain *nothing*. For ResNet-50 A1 and ResNet-101 plain the gain is tiny (0.002 and 0.003), but its range excludes zero.
- to be first. I found no paper with this exact comparison, but never write "first". ShiftProbe comes close; its full text has no detector trained on clean photos.
- that gains are larger when confidence is weaker. CANARY's authors already report that, and Kalita & Singh see a related pattern. Claim 3 supports them and cites both.
- that label smoothing causes the damage. ResNet-50 A1 also used it and is fine.
- a general law. Seven models, several of them related.
- that corrupted photos hurt on ordinary photos. The harm on ImageNet-V2 is mostly a label effect (check B), and with boosted trees it isn't clear either (check C1).
- that the help is about art and drawings. Photos of objects in ImageNet-R gain as much (check A).
- that corrupted photos help every model. Every clear gain is on a ResNet or RegNet; the ViT and CLIP never gain clearly, and the ViT loses on drawn photos (check D).
- that style, or strength, is the cause. The rule of check D says "style", but all four drawn sets are very strong shifts, and check A says the help isn't about drawings. A very strong shift fits both, but I saw that only afterwards.
- that corrupted photos help on "strong shifts". That was my prediction, and it failed.

## 1. Introduction (about 1 page)
- A deployed model should warn when its answer is probably wrong. Unfamiliar and wrong are not the same thing.
- A natural idea: train a small detector on corrupted photos, so that it has seen shift before.
- The problem: such a detector can win for a boring reason, by repairing bad confidence. Then the corrupted photos get credit they didn't earn.
- What I do: split the gain into three parts: simple repair, learning from clean photos, seeing corrupted photos.
- End with claims 1 to 4, including the failed prediction.

## 2. Related work (about ¾ page)
I am reading each paper myself before citing it. Notes, sections and numbers are in `report/LITERATURE.md`.
- **OOD scores as failure detectors:** Jaeger et al. (2211.15259): no tested method beats plain confidence overall, and trained detectors such as ConfidNet don't carry over to corruptions or sub-class shifts. Also Xia & Bouganis (2022), Guérin et al. (2023), Averly & Chao (2023), ImageNet-OOD (2024)
- **Fixing confidence:** Cattelan & Silva (2305.15508); Xia et al. on label smoothing (2403.14715)
- **Closest rival:** CANARY (2610.33063)
- **Closest to my question:** ShiftProbe (SSRN 7552640) trains an error detector on ImageNet-C and tests it on ImageNet-R and Sketch. Kalita & Singh (2610.36640) fit a detector on clean and on corrupted data, but test only on CIFAR-10-C. ShiftProbe never trains on clean photos (full text read on 29 December), so it can't say what the corrupted photos themselves add. On ImageNet-R with a ViT-B/16 its detector falls far below plain confidence (0.7226 against 0.8871, Table 4). Mine doesn't (0.897 against 0.895), but the scores, the training photos and possibly the checkpoint differ, so don't compare the numbers directly. Cite it as an SSRN preprint, not peer reviewed
- **The same idea for calibration:** Tomani et al. (2012.10988) and Salvador et al. (2106.03762) tune on perturbed photos and test on natural shifts, but they measure calibration error, not ranking
- **The same idea for text:** Kamath et al. (2006.09462): a calibrator that has seen another shifted dataset does better on unseen shifted questions
- **Failure detection under shift:** Know When to Abstain (2505.15008), Selective Classification Under Distribution Shifts (2405.05160)
- **What corruptions teach about real shifts:** Laugros et al. (2107.12052), Vegur & Bhasme (2612.05740)
- **Measures:** Traub et al. (2024, AUGRC)

## 3. Setup (about 1½ pages)
- **Seven models:** ResNet-50 and ResNet-101 (newer and older recipe each), ResNet-50 A1, ViT-B/16, zero-shot CLIP B/32
- **Test sets:** ImageNet-V2, ImageNet-R, Sketch (main table). ObjectNet and two more V2 sets (prediction test only)
- **The rows of the main table:** A plain confidence, B simple repair, C and D detector trained on clean photos, E on corrupted photos, F on other natural shifts, N CANARY
- **The key control:** D and E start from the *same* 12,500 drawn photos, clean or corrupted, and are cut to the same number of right and wrong answers. After the cut they share 70 to 86% of their photos (`matched_sets.csv`), so don't write "the same photos"
- **Measure:** failure AUROC. AURC, AUGRC and the errors left after refusing 20% go in the appendix
- **Statistics:** 95% ranges over photos and training draws; Holm correction, separately for the main sets and the new sets (21 comparisons each)
- **Say openly:** the 0.01 "too small to matter" limit was chosen after seeing the main table

## 4. Results (about 3 pages)

**4.1 Most of the average gain is repaired confidence.** Figure 2, Figure 4, Table 2.
- For the damaged ResNet-50, simple repair gives +0.020 of the +0.034 and corrupted photos +0.008.
- The ViT is the exception: some damage, no gain. Show it, don't hide it.
- The simple repair changes the *order* of the photos, not only the probabilities: it is chosen for the best ranking on clean photos. So it is more than calibration. Say this where row B is introduced.
- The simple repair is not free. Chosen on clean photos, it makes ImageNet-R and ObjectNet worse on all seven models.

**4.2 What corrupted photos add depends on the test set.** Figure 1.
- Sketch: clear gains on all five ResNets. ImageNet-R: clear gains on four. ImageNet-V2: clear losses on three models.
- On ImageNet-R much of the help is recovery: the clean-trained detector is worse than plain confidence on three ResNets, and against plain confidence the corruption-trained one gains at most 0.004.
- CLIP gains nothing anywhere, and the ViT gains nothing clear.

**4.3 The prediction test.** Figure 1, Table 3 (predicted, got, held or failed).
- V2 held on both sets, ObjectNet failed. Report the failed part as failed.
- Table 3 counts "clear" by the 95% range, because that was the rule written down first. Figure 1 uses the stricter Holm correction, so it shows 1 clear gain on ObjectNet, not 2. Say this in the caption.
- ObjectNet is a strong shift (accuracy falls by 35.5 points) but still photos. So "strong", as I had defined it, was the wrong explanation. A still stronger shift remains possible (checks A and D).
- The V2 part held with the original labels only. On the photos the new sets share with the main one, the harm is gone with every valid label (`v2_multilabel_new_versions.csv`). A hint, because they aren't a random sample.
- The two new V2 sets share about half their photos, so they are not two separate confirmations. About a third of each is also in the main V2 set; without those photos the harm stays clear on the same five models (`v2_unshared_photos.csv`). Say both.

**4.4 A strong rival needs no shifted photos.** Figure 3.
- CANARY wins on average and on ObjectNet (all seven models).
- The average hides two things. My detector is ahead on Sketch for the two older-recipe ResNets (and by 0.003 for CLIP), and on ImageNet-V2 for the two damaged models.
- With CANARY's distance added as a tenth score, my detector roughly ties with it: ahead on three models, behind on two, unclear on two.

**4.5 Checks.** Short here, details in the appendix.
- Corruptions the detector never saw: clear help in 16 of 28 cases, clear harm in none. So the training itself works.
- Other measures agree on Sketch and V2. After refusing 20% of the answers, the errors left change clearly in only 5 of 21 cases: 0.1 to 0.3 points fewer for three ResNets on Sketch, 1.5 points fewer for ResNet-101 plain on ImageNet-R, 0.7 points more for the ViT on Sketch.
- Near-copies: 5 of ImageNet-R's 30,000 photos are copies of photos my detectors can train on. Too few to matter.

- The next four checks had their rules written first (`JOURNAL.md`, section 27): every valid label on V2, ImageNet-R by type of picture, boosted trees, number of training photos. Report the failed ones as failed.

**4.6 Drawn photos, and a network outside the ResNets.** Figure 5, Tables I7 and I8.
- Drawn V2 photos: the ResNets gain on all four sets, the ViT loses on all four. Give the rule's verdict ("style") and say in the same place that it can't rule out strength.
- RegNet with two recipes: all four predictions held. The harm on V2 (E4) held with the original labels only.

## 5. Discussion (about ½ page)
- Why did corrupted photos seem to hurt on V2? Mostly the labels. The point below is about the original labels.
- Why might corrupted photos hurt on normal photos? Part of the reason seems to be that the detector learns to trust the unfamiliarity scores more. Its weights move that way on six of seven models, and without those scores the loss on V2 shrinks from about 0.010 to 0.004 on the two plain ResNets. But the ViT keeps nearly all of its loss (0.009 to 0.008), so this is not the whole story (`which_scores.csv`).
- Advice for practice: check for damaged confidence first, then try a clean-photo method, and use corrupted photos only if you expect very strong shifts. If a check shows harm, look at the labels first.

## 6. Limitations (about ½ page)
- Seven models, several related. Both damaged ones come from the same recipe.
- The drawn sets come from a filter and are all very strong shifts, so style and strength stay mixed.
- The valid labels have limits: one model (EVA-02) proposed the candidates, and there is no such list for ImageNet-R, Sketch or ObjectNet.
- CANARY is my own version, with 20 photos per class. There was no official code to compare with. Run with the paper's settings as far as I could, it comes close to the published gains on the models and test sets both studies use: +0.0069 against +0.0062, +0.0016 against +0.0018 and +0.0101 against +0.0104 (`canary_vs_published.csv`). The main table uses fewer photos per class and other values of k.
- On ImageNet-R and ObjectNet I let the models choose only among the classes in the set. Other papers may not, so my numbers there are not directly comparable with theirs.
- On ImageNet-V2, the model's answer was acceptable in 17 of the 34 "mistakes" I labelled by hand. A second person, working separately, found 20 of 34. Over all 102 images the two gave the same answer on 67, and on 77 after the rule for look-alike animals was made clearer; on "true model error or not" they agreed on 82 both times (kappa 0.59 and 0.58). Report both rounds. Neither is a breed expert. Another study finds a wrong label in 27% of the V2 images that a ResNet-50 gets wrong (Guo, 2611.19044).
- A bug in how scores were ranked was found and fixed after the prediction was written, but before any result on the new sets.
- The main pattern was first noticed after looking at the results. That is why section 4.3 exists.

## 7. Conclusion (a few sentences)
- Most of the gain is repaired confidence; what corrupted photos add depends on the network and the shift; the harm on V2 was mostly a label effect; a clean-photo method does as well or better for most models. A result about wrong answers is only as good as the labels.

## Reproducibility (unnumbered)
Code commit, one command per table (`scripts/run_main_table.sh`, `scripts/run_new_shifts.sh`), one script for all figures (`scripts/13_figures.py`).

## Figures and tables

| | Shows | Source |
|---|---|---|
| Figure 1 | What corrupted photos add over clean photos, on six test sets | `fig1_corrupted_vs_clean` |
| Figure 2 | Damage against gain | `fig2_damage_vs_gain` |
| Figure 3 | My detector and CANARY, both against plain confidence | `fig3_canary` |
| Figure 4 | The gain in three parts | `fig4_gain_split` |
| Figure 5 | What corrupted photos add against the drop in accuracy, five-ResNet averages | `fig5_gain_vs_drop` |
| Table 1 | The seven models and their accuracy | `accuracy.csv` |
| Table 2 | Main table, average of the three natural shifts, all rows and models | `main_table.csv` |
| Table 3 | The prediction and what happened | `new_shifts.csv`, `gain_split_new_shifts.csv`; the prediction itself: JOURNAL.md, section 11 (section 16 has older rounding) |

**Appendix** (`report/PAPER_APPENDIX.md`, written by `scripts/18_appendix_tables.py`): main table for each test set, other measures, unseen corruptions, which scores matter, hand labels, near-copies, 100 against 20 photos per class, and the five later checks (Tables I1 to I11).

**Point out in the caption of Figure 1:** the newer-recipe ResNet-50 has a very wide range on ImageNet-R, because the result there depends on which photos were drawn for training.
