# Two tasks: check CANARY (done), finish the literature search (done)

This file explains the project and both tasks from the start, so that a person or an AI assistant who has never seen the repo can do them.
Task A needs the saved model outputs in `cache/`, which are not on GitHub. Run it in the project folder on the Mac. Task B can be done anywhere.

## 1. The project in short

**Problem.** An image classifier is sometimes wrong and still sounds sure. A *failure detector* gives each answer a score that should be high when the
answer is wrong. People often train such detectors on artificially corrupted photos (noise, blur, fog), hoping they learn to cope with new kinds of images.
But the detector may win for a simpler reason: it only repairs a model whose confidence was poor to begin with.

**Question (locked).** What does a failure detector gain from seeing shifted images, beyond a simple confidence fix?

**Setup.** Seven ImageNet models. The same small detector (logistic regression on 9 scores) is trained on matched sets of the same drawn photos, once clean and once corrupted.
It is tested on real shifts: ImageNet-V2 (new normal photos), ImageNet-R (art, toys, cartoons), Sketch (drawings) and, later, ObjectNet and two more V2 sets.

**Measure.** Failure AUROC: take one wrong and one right answer at random. How often does the wrong one get the higher warning score? 0.5 is guessing, 1.0 is perfect.

| Name | Method |
|---|---|
| A | MSP: the model's plain confidence |
| B | Simple repair of the confidence, tuned on clean photos |
| D | My detector, trained on clean photos |
| E | My detector, trained on corrupted photos |
| N | CANARY, a published rival (arXiv 2610.33063) that uses clean photos only |

## 2. My results

**Points 1 and 2 are out of date.** They are the results as they stood when I wrote these tasks. Five later checks (`JOURNAL.md`, section 28) show that the harm on ImageNet-V2 is mostly a label effect and that the help on ImageNet-R is not about drawings.

1. **Corrupted photos help on art and drawings and hurt on normal photos (E minus D).** After correcting for 21 comparisons they clearly help in 9 of 14 cases
   on ImageNet-R and Sketch, by 0.001 to 0.022, and clearly hurt in 3 of 7 on ImageNet-V2, by about 0.01.
2. **Tested on new photos, with the prediction written first.** The harm came back on both new V2 sets (5 of 7 models). The help did not carry over to ObjectNet:
   2 of 7 models, where I had predicted at least 4. So the help is on art and drawings, not on strong shifts in general.
3. **A sizeable average gain over plain confidence appears on only two models,** the two with damaged confidence: +0.034 and +0.020. The other five gain 0.003 or less.
4. **CANARY beats my detector E on average on six of seven models** and ties on CLIP, without seeing a shifted photo.

Result 4 is why Task A matters. If my version of CANARY is wrong, that result is wrong too.

---

## Task A. Does my CANARY behave like the published one?

**Done on 29 December 2026: all three gains pass.** The numbers are in `JOURNAL.md`, section 21, and `results/canary_vs_published.csv`. The text below is the task as it was written before the run.

### What is unknown
The authors have released no code that I could find, so `ftransfer/canary.py` was written from the paper. I have never compared it with a number they published.

### The published numbers
Two of my models are in the paper. All numbers are from version 1 (19 October 2026).

| Model here | Checkpoint | Test set | MSP | CANARY | Gain | Where in the paper |
|---|---|---|---|---|---|---|
| `resnet50_a1` | `resnet50.a1_in1k` | clean validation | 0.8757 | – | – | Table 7 |
| `resnet50_a1` | | ImageNet-R | 0.8244 | 0.8306 | +0.0062 | Table 10 |
| `resnet50_a1` | | ObjectNet | 0.8104 | 0.8121 | +0.0018 | Table 14 |
| `vit_b16` | `vit_base_patch16_224.augreg2_in21k_ft_in1k` | clean validation | 0.8651 | – | – | Table 7 |
| `vit_b16` | | ObjectNet | – | – | +0.0104 | Section 6.2 |

- e-AURC × 1000 (lower is better), MSP then CANARY: ImageNet-R 126.9 and 121.4, ObjectNet 120.1 and 118.4, both for `resnet50_a1`.
- Mixing weight w: 0.95 for `resnet50_a1`, 0.80 for `vit_b16`. Mine: 0.90 and 0.80.
- **Trap:** the ViT in the paper's Tables 8 and 14 is a *different* checkpoint (`augreg`, not `augreg2`). Don't compare my ViT with those columns.
- The paper also gives +0.0042 for my ViT averaged over 77 test sets. I don't have all 77, so I can't check that one.

### My numbers can't be compared directly
On ImageNet-R (200 classes) and ObjectNet (104 classes) I only let the model choose among the classes in that set. The paper doesn't say what it does, but its numbers fit
a model that may choose any of the 1,000 classes. I checked this with MSP, which has no settings to tune:

| Model, test set | Published MSP | This study, all 1,000 classes | This study, only the set's classes (used in my tables) |
|---|---|---|---|
| `resnet50_a1`, clean validation | 0.8757 | 0.8775 | same |
| `resnet50_a1`, ImageNet-R | 0.8244 | **0.8160** | 0.8774 |
| `resnet50_a1`, ObjectNet | 0.8104 | **0.8147** | 0.8301 |
| `vit_b16`, clean validation | 0.8651 | 0.8637 | same |

My e-AURC × 1000 with all 1,000 classes is 130.0 on ImageNet-R (published 126.9) and 115.9 on ObjectNet (published 120.1). So the starting point agrees to within 0.009.

CANARY's gain in my tables, with the restricted classes: `resnet50_a1` +0.0080 on ImageNet-R and +0.0044 on ObjectNet; `vit_b16` +0.0093 on ObjectNet.
The direction agrees with the paper. The size is not a fair comparison yet.

### Differences that will remain

| | Paper | This study |
|---|---|---|
| Photos CANARY learns from | ImageNet training set, correctly answered only | 20 validation photos per class (main tables); 100 training photos per class are on disk |
| k (which nearest photo) | 100 | chosen on clean photos: 1 for A1, 2 for ViT |
| Weight w | averaged over 5 random half splits of the validation set | best of 0, 0.05, …, 1 on 5,000 validation photos |
| ObjectNet | 16,825 photos, rule not explained | 17,261 photos, 104 classes with exactly one ImageNet match |
| Cropping | not stated | Resize 256, CenterCrop 224 |

### Steps
1. **Write the pass rule in `JOURNAL.md` before running anything.** Suggested: on each of the three published gains, mine has the same sign and is within 0.005.
2. Get features of the 100 training photos per class for `resnet50_a1`. `vit_b16` already has them.
   ```bash
   caffeinate -i ../.venv/bin/python scripts/01_extract.py --config configs/experiment.json --family imagenet \
       --precision fp32 --num-workers 8 --batch-size 64 --models resnet50_a1 --datasets imagenet_train100
   ```
3. Write `scripts/14_canary_published.py`. For each of the two models:
   - Load `cache/<model>/<set>.npz` with `ftransfer.cache.load_cache`. It has `logits`, `features`, `labels` and `paths`.
   - Let the model choose among all 1,000 classes: `pred = logits.argmax(1)`, `correct = pred == labels`, uncertainty `= detectors.msp(logits)`.
   - Fit `ftransfer.canary.Canary` on `imagenet_train100`. It keeps the correctly answered photos by itself.
   - Take k = 50 and report k = 20 as well. k = 100 is impossible, because no class has more than 100 photos.
   - Choose w as the paper does, on `imagenet_val`: five random halves, best w on one half, then the average. `Canary.tune` chooses k and w together on whatever you give it, so set `k` by hand and write the five-halves step in the new script.
   - Percentiles are taken against all correctly answered `imagenet_val` photos.
   - Report MSP, CANARY and the gain as failure AUROC and e-AURC (`metrics.failure_auroc`, `metrics.e_aurc`), with a 95% range on the gain.
4. Save `results/canary_vs_published.csv` with the published and my numbers side by side.
5. Add a small test, run `../.venv/bin/pytest -q`, and write the result in `JOURNAL.md`, whichever way it comes out.

### Rules
- Don't change `ftransfer/canary.py`, the main table or `new_shifts.csv` to get closer to the paper. If you find a real bug, stop, write it down, fix it with a test, and rerun every table.
- Never choose k, w or anything else on ImageNet-R or ObjectNet. ObjectNet's authors forbid tuning on it.

### What the result means
| Result | What the paper says |
|---|---|
| All three gains pass | "My adapted version comes close to the published gains on the models and test sets both studies use" |
| Some pass | Give the table, and call it "adapted CANARY" everywhere |
| None pass, and no bug is found | Call it a "CANARY-style baseline" and weaken result 4 |

---

## Task B. Has someone done this already?

**Done on 28 and 29 December 2026. The answer is in `report/LITERATURE.md`.** ShiftProbe (SSRN 7552640) was read in full on 29 December: it never trains a detector on clean photos.

### What is unknown
I searched once, on 28 December 2026, and found no paper that does what I do. Five close papers were read only in part. That is too little to rely on.

### The one question that decides
> Has anyone trained the **same failure detector** on **clean** and on **corrupted** photos and compared the two on **natural** shifts?

### Read these properly
For each paper note: what the detector is, **what it is trained on**, what it is tested on, whether it compares clean and corrupted training, its main number, and one sentence on how this study differs. Give the section or table for every claim.

| Paper | Why it matters |
|---|---|
| CANARY, 2610.33063 | Closest rival. Already reports larger gains where plain confidence is weaker |
| Cattelan & Silva, *How to Fix a Broken Confidence Estimator*, 2305.15508 | My simple repair (row B) comes from here |
| Xia et al., *Why Label Smoothing Degrades Selective Classification*, 2403.14715 | One known cause of damaged confidence |
| Jaeger et al., *A Call to Reflect on Evaluation Practices for Failure Detection*, 2211.15259 | Tests failure detectors under shift. **Check:** feedback on the project said it shows that trained detectors such as ConfidNet fail under shift. I never verified that |
| Heng et al., *Know When to Abstain*, 2505.15008 | Selective classification on almost the same test sets |
| Liang et al., *Selective Classification Under Distribution Shifts*, 2405.05160 | Very close topic |
| Laugros et al., *Using Synthetic Corruptions to Measure Robustness to Natural Distribution Shifts*, 2107.12052 | Which corruptions say something about real shifts |
| Vegur et al., *Synthetic Corruptions Understate Class-Wise Conformal Failures under Real Shift*, 2612.05740 | New, and near my topic |
| Corbière et al., ConfidNet, 2012.06508 | A learned failure detector. Its section on distribution shift is unread |
| OpenMix (CVPR 2023) | Trains with extra data to catch wrong answers |
| Xia & Bouganis (SIRC, 2022); Guérin et al. (2023); Averly & Chao (2023); Yang et al. (ImageNet-OOD), 2310.01755; Traub et al. (AUGRC, 2024) | Background I will cite |

### Search again
- Use Google Scholar, Semantic Scholar and arXiv. Also look at papers that cite Jaeger et al., Cattelan & Silva, SIRC and ConfidNet.
- Try: "misclassification detection corrupted training data", "failure prediction distribution shift augmentation", "learned confidence estimator covariate shift", "selective classification synthetic corruptions natural shift", "error detector trained on ImageNet-C", "meta-model error prediction distribution shift".
- Write down every search, the date, and the papers that looked close, including the rejected ones and why.

### Rules
- Open the paper itself. Don't cite from an abstract, a search result or an AI summary.
- An AI assistant can invent papers and numbers. Check that every title, author and number exists.
- Never write "I am the first". Write "I found no paper that…".

### What the result means
| Result | What I do |
|---|---|
| Nobody has done it | Keep the paper as planned |
| Someone did something similar | Cite it and say exactly what differs, for example my matched photos or the natural test sets |
| Someone did exactly this | Stop and talk about the framing before writing more |

### What to bring back
A file `report/LITERATURE.md` with the table of papers, the search log, and one paragraph that answers the deciding question.
