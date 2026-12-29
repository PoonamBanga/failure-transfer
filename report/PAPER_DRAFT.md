# What Does a Failure Detector Gain from Seeing Shifted Images?

> **Draft notes, not part of the paper.** Only section 4 is written so far (first draft, 29 December 2026). [TODO: I still need to check it and put it into my own words.]
> Every number comes from `results/`. Section 3 will define the terms used here: *failure AUROC* (higher is better, 0.5 is guessing), *MSP* (the model's top probability),
> the *simple repair*, the *clean-trained* and *corruption-trained* detectors, and the ranges.

## 4. Results

I call a difference *clear* if it remains significant after a Holm correction over 21 combinations of model and test set, done separately for the three main and the three new test sets (p < 0.05). Where I use only the 95% range, I say so. "Hurts" always
means compared with the same detector trained on clean photos.

### 4.1 Most of the average gain is repaired confidence

Averaged over ImageNet-V2, ImageNet-R and ImageNet-Sketch, the corruption-trained detector has a sizeable gain over plain confidence on only two of the seven models: +0.034 for the newer-recipe
ResNet-50 and +0.020 for the newer-recipe ResNet-101 (Table 1). On the other five it gains 0.003 or less.

**Table 1.** Failure AUROC, averaged over the three natural shifts. The best value for each model is in bold.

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

Figure 4 splits the gain into three steps: repairing the confidence score, learning from clean photos, and replacing the clean photos with corrupted copies of the same photos. For the newer-recipe
ResNet-50, the three steps add 0.020, 0.005 and 0.008. For the newer-recipe ResNet-101 they add 0.008, 0.007 and 0.004. So without a single corrupted photo, about three quarters of the first model's
gain and four fifths of the second's are already there. A comparison with plain confidence alone would have credited all of it to the corrupted photos.

![Figure 4](figures/fig4_gain_split.png)

**Figure 4.** The detector's gain over MSP in three steps, averaged over the three natural shifts. Lines are 95% ranges.

The simple repair has a cost. It is chosen for the best ranking on clean photos, and it lowers failure AUROC on ImageNet-R for all seven models, by 0.001 to 0.032. The same happens on ObjectNet, by
0.002 to 0.021. All 14 losses are clear.

Training on real shifts did not do better than training on corruptions. A detector trained on the other two natural shifts scores below the corruption-trained one on average for all seven models, although for the ViT
the 95% range includes zero.

### 4.2 What corrupted photos add depends on the test set

The averages hide opposite effects. Figure 1 compares the corruption-trained detector with the clean-trained one on each test set. Both use the same photos and the same numbers of right and wrong answers.

![Figure 1](figures/fig1_corrupted_vs_clean.png)

**Figure 1.** Change in failure AUROC when the same detector is trained on corrupted instead of clean copies of the same photos. Lines are 95% ranges. Colours show differences that are clear after the
Holm correction, applied separately to the three main sets and the three new ones. The range for the newer-recipe ResNet-50 on ImageNet-R is wide because the result depends on which photos were drawn for training.

- **ImageNet-Sketch:** corrupted photos clearly help all five ResNets, by 0.009 to 0.019.
- **ImageNet-R:** they clearly help four of the five ResNets, by 0.001 to 0.022.
- **ImageNet-V2:** they clearly hurt three models, the ViT and the two older-recipe ResNets, by 0.009 to 0.011. They clearly help none.

CLIP shows no clear effect on any of the three sets, and the ViT shows no clear gain. In 9 of the 21 cases the whole 95% range lies within 0.01 of zero, which I call too small to matter. I chose this limit
after seeing the main table.

The help on ImageNet-R needs a careful reading. For three of these four ResNets, the clean-trained detector is worse there than plain confidence: by 0.005 for ResNet-50 A1, 0.013 for ResNet-50 plain and 0.021 for
ResNet-101 plain. For them, corrupted photos do little more than undo this loss. Compared with plain confidence, the corruption-trained detector gains at most 0.004 on ImageNet-R. On Sketch the help is not only a recovery: there the same detector
beats plain confidence on all five ResNets, by 0.008 to 0.044.

### 4.3 A prediction, tested on new photos

I first noticed this pattern after looking at the results, so it could have been luck. Sketch and ImageNet-R are the stronger shifts and ImageNet-V2 is the mild one, which suggested that corrupted photos help on strong shifts and not on mild ones.
I wrote this down as a prediction, with the conditions under which it would fail, and then tested it on three sets I had not used: ObjectNet and two other versions of ImageNet-V2. About a third of the photos in each of these
two versions (3,186 and 3,070 of 10,000) are also in the ImageNet-V2 set of Table 1, so only the rest are new.
The prediction and the pass conditions were committed to the project repository before the results.

**Table 2.** The prediction and what happened. Change in failure AUROC from training on corrupted instead of clean photos. An asterisk means that the 95% range excludes zero. This was the rule fixed in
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

**The prediction held on both ImageNet-V2 sets.** Corrupted photos hurt five of the seven models on each, and all of these losses stay clear after the correction. The photos in "top images" are those that
human annotators matched to their label most often (Recht et al., arXiv 1902.10811), so wrong labels alone are unlikely to explain the harm. The harm does not come from the photos shared with the first ImageNet-V2 set: without them, the same five models still lose, by 0.005 to
0.017, with every 95% range below zero. I ran this extra check after seeing the results. About half of the photos in the two new sets are the same (4,996), so they do not count as two separate confirmations.

**The prediction failed on ObjectNet.** I had expected a clear gain on at least four models and found two, of which one stays clear after the correction. ObjectNet is a strong shift: accuracy is 35.5 points lower than
on clean photos of the same classes. But its images are still photographs. The help from corrupted photos therefore does not follow from the strength of the shift. What fits my results is
narrower: it appears on art and drawings.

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

### 4.5 Checks

**Unseen corruptions.** To check that the training itself works, I left out one group of corruptions (noise, blur, weather or digital) and tested on that group. Judged by the 95% range, training on the other groups helped in
16 of 28 cases and hurt in none.

**Other measures.** AURC and AUGRC show the same pattern: both clearly improve on Sketch for the same five ResNets and clearly worsen on ImageNet-V2, for five and three models. The effect on the errors a user would
see is mixed. If the detector may refuse 20% of the answers, the error rate among the rest changes clearly in only 5 of the 21 cases. It falls by 0.1 to 0.3 percentage points for three ResNets on Sketch and by 1.5 points for ResNet-101 plain on ImageNet-R,
and it rises by 0.7 points for the ViT on Sketch.

**Copied photos.** Eight of the 30,000 photos in ImageNet-R are exact copies of ImageNet validation photos that I use: five can be drawn for training the detectors, and three help to set up the unfamiliarity scores. That is too few to change the results. I found no copies in the other test sets, but a heavily cropped or edited copy could be missed.

**My version of CANARY.** I found no official code, so I wrote my own version. With settings as close to the paper as my data allowed, its gains over MSP are within 0.001 of the three published gains I could compare with:
+0.0069 (published +0.0062) and +0.0016 (+0.0018) for ResNet-50 A1 on ImageNet-R and ObjectNet, and +0.0101 (+0.0104) for ViT-B/16 on ObjectNet. Table 1 uses fewer photos per class, so this check supports my code, not each number in the table.
