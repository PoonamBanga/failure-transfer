# Project journal

What we did, what we decided and why, and what comes next. Newest entries are at the bottom of each day.
The README explains how to run things; this file explains how the project got here.

## Where we are now

- **Question (locked on 28 Dec 2026):** what does a failure detector gain from seeing shifted images, beyond a simple confidence fix?
- **Doing now:** the main table (rows A to F) on five models, with matched training photos.
- **Rule:** the question does not change again until the paper is drafted. New ideas go under "Parked".

## Next steps

- [ ] Main table, rows A to F, on the three original models
- [ ] The ResNet-50 test: the same table on two ResNet-50s trained differently
- [ ] Decide the main claim, using the table under "How we will decide"
- [ ] Add an adapted CANARY as a rival method
- [ ] Label about 100 "familiar but wrong" images by hand: wrong label, several objects, or a true model error
- [ ] Figures, then write the paper
- [ ] Merge `mac-mps` into `main`

### How we will decide

Written down before seeing the ResNet-50 results, so we can't bend the story to fit them.

| What we see | What the paper says |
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
- **Fixed kNN.** It ranked wrong answers as safer than right ones, because k = 50 was larger than the 20 photos we have per class. k is now chosen on clean photos.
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

**3. Outside review.** We checked its points before accepting them.
- Accepted: compare against simple confidence fixes, train on the *same* photos clean and corrupted, and add ResNet-50s with different training. We also corrected our claim that nobody had tested transfer of trained detectors; that was too broad.
- Found while checking: our ResNet-50 was trained with label smoothing, which is known to damage confidence (Xia et al.).
- Known limit: in leave-one-shift-out, the held-out *corruption* results share photos between training and testing. The natural-shift results don't.

**4. Narrowed the plan.** One question, one main table, three natural test sets, five models.
- Added `resnet50_plain` (the original recipe) and `resnet50_a1` (a newer recipe, also used in the CANARY paper).
- Dropped for now: EfficientNet-B4, a second ViT, CIFAR-10 to ImageNet, Camelyon17, and RQ4.

**5. First try at the main table, and why it wasn't good enough.**
- Trained on 1,600 photos per draw with equal numbers of mistakes. The answer depended heavily on which photos were drawn: the ResNet-50 gain from seeing corrupted photos was +0.018, but anywhere from +0.001 to +0.091.
- Cause: only 2,000 photos had corrupted versions, so the training sets were too small.
- Fix: gave each of the 25,000 clean test photos one random corruption, so clean and corrupted training sets can be large and use the same photos.

## Parked

Ideas we are deliberately not doing before the paper is drafted.

- EfficientNet-B4 and a second ViT-B/16, if a reviewer asks for more models
- Camelyon17 medical images
- RQ4: agreement between models, and agreement between flipped or cropped copies of an image
