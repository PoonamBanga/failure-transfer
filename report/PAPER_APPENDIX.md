# Appendix

> Written by `scripts/18_appendix_tables.py` from `results/`. Don't edit the numbers by hand; rerun the script.

## A. Every method on every test set

**Table A0.** Settings chosen on the 5,000 clean calibration photos. SIRC combines a softmax score with a feature score; MSP + Mahalanobis is my addition, the other variants come from the SIRC paper and its code.

| Model | Simple repair | SIRC variant | CANARY k | CANARY w |
|---|---|---|---:|---:|
| ResNet-50 (newer recipe) | MaxLogit-pNorm, p=5 | MSP + Mahalanobis | 1 | 0.65 |
| ResNet-101 (newer recipe) | MaxLogit-pNorm, p=5 | MSP + Mahalanobis | 2 | 0.75 |
| ViT-B/16 | MaxLogit-pNorm, p=6 | MSP + kNN | 2 | 0.80 |
| ResNet-50 A1 | MaxLogit-pNorm, p=6 | MSP + Mahalanobis | 1 | 0.90 |
| CLIP B/32 | temperature, T=0.794 | MSP + feature L1 norm | 1 | 0.90 |
| ResNet-50 plain | temperature, T=0.926 | MSP + Mahalanobis | 1 | 0.90 |
| ResNet-101 plain | MaxLogit-pNorm, p=8 | MSP + Mahalanobis | 1 | 0.85 |

**Table A1.** Failure AUROC averaged over ImageNet-V2, ImageNet-R and ImageNet-Sketch (Table 2 with more rows). Trained detectors: mean over the 20 training draws.

| Method | ResNet-50 (newer recipe) | ResNet-101 (newer recipe) | ViT-B/16 | ResNet-50 A1 | CLIP B/32 | ResNet-50 plain | ResNet-101 plain |
|---|---:|---:|---:|---:|---:|---:|---:|
| Plain confidence (MSP) | 0.816 | 0.843 | 0.852 | 0.860 | 0.820 | 0.843 | 0.845 |
| Simple repair | 0.836 | 0.851 | 0.853 | 0.857 | 0.821 | 0.840 | 0.830 |
| SIRC, best variant on clean photos | 0.823 | 0.852 | 0.856 | 0.860 | 0.815 | 0.844 | 0.848 |
| Clean photos, confidence scores only | 0.839 | 0.855 | 0.857 | 0.854 | 0.821 | 0.834 | 0.830 |
| Clean photos, all scores | 0.841 | 0.858 | 0.857 | 0.858 | 0.822 | 0.838 | 0.837 |
| Corrupted photos, all scores | 0.849 | 0.862 | 0.853 | 0.863 | 0.821 | 0.845 | 0.847 |
| Other natural shifts, all scores | 0.835 | 0.854 | 0.850 | 0.858 | 0.811 | 0.832 | 0.838 |
| CANARY | 0.853 | 0.866 | 0.859 | 0.866 | 0.821 | 0.848 | 0.855 |
| Clean photos, all scores + CANARY's distance | 0.845 | 0.861 | 0.856 | 0.860 | 0.824 | 0.844 | 0.841 |
| Corrupted photos, all scores + CANARY's distance | 0.857 | 0.865 | 0.853 | 0.865 | 0.824 | 0.851 | 0.853 |

**Table A2.** Failure AUROC on ImageNet-V2. Trained detectors: mean over the 20 training draws.

| Method | ResNet-50 (newer recipe) | ResNet-101 (newer recipe) | ViT-B/16 | ResNet-50 A1 | CLIP B/32 | ResNet-50 plain | ResNet-101 plain |
|---|---:|---:|---:|---:|---:|---:|---:|
| Plain confidence (MSP) | 0.793 | 0.826 | 0.836 | 0.864 | 0.802 | 0.851 | 0.845 |
| Simple repair | 0.855 | 0.859 | 0.851 | 0.866 | 0.803 | 0.851 | 0.844 |
| SIRC, best variant on clean photos | 0.807 | 0.832 | 0.839 | 0.864 | 0.798 | 0.851 | 0.846 |
| Clean photos, confidence scores only | 0.843 | 0.850 | 0.846 | 0.860 | 0.802 | 0.848 | 0.842 |
| Clean photos, all scores | 0.846 | 0.852 | 0.846 | 0.862 | 0.803 | 0.847 | 0.844 |
| Corrupted photos, all scores | 0.845 | 0.849 | 0.837 | 0.862 | 0.802 | 0.836 | 0.834 |
| Other natural shifts, all scores | 0.825 | 0.830 | 0.823 | 0.861 | 0.778 | 0.817 | 0.820 |
| CANARY | 0.821 | 0.842 | 0.844 | 0.866 | 0.804 | 0.853 | 0.849 |
| Clean photos, all scores + CANARY's distance | 0.846 | 0.852 | 0.846 | 0.863 | 0.807 | 0.849 | 0.845 |
| Corrupted photos, all scores + CANARY's distance | 0.845 | 0.849 | 0.837 | 0.863 | 0.806 | 0.832 | 0.831 |

**Table A3.** Failure AUROC on ImageNet-R. Trained detectors: mean over the 20 training draws.

| Method | ResNet-50 (newer recipe) | ResNet-101 (newer recipe) | ViT-B/16 | ResNet-50 A1 | CLIP B/32 | ResNet-50 plain | ResNet-101 plain |
|---|---:|---:|---:|---:|---:|---:|---:|
| Plain confidence (MSP) | 0.865 | 0.881 | 0.895 | 0.877 | 0.857 | 0.864 | 0.863 |
| Simple repair | 0.832 | 0.856 | 0.882 | 0.866 | 0.855 | 0.863 | 0.844 |
| SIRC, best variant on clean photos | 0.835 | 0.866 | 0.895 | 0.871 | 0.852 | 0.865 | 0.866 |
| Clean photos, confidence scores only | 0.865 | 0.881 | 0.895 | 0.872 | 0.857 | 0.848 | 0.833 |
| Clean photos, all scores | 0.863 | 0.882 | 0.895 | 0.872 | 0.857 | 0.852 | 0.842 |
| Corrupted photos, all scores | 0.869 | 0.884 | 0.897 | 0.878 | 0.857 | 0.866 | 0.864 |
| Other natural shifts, all scores | 0.869 | 0.884 | 0.895 | 0.878 | 0.857 | 0.864 | 0.863 |
| CANARY | 0.890 | 0.899 | 0.900 | 0.885 | 0.856 | 0.871 | 0.876 |
| Clean photos, all scores + CANARY's distance | 0.867 | 0.883 | 0.895 | 0.873 | 0.859 | 0.855 | 0.844 |
| Corrupted photos, all scores + CANARY's distance | 0.878 | 0.885 | 0.897 | 0.879 | 0.859 | 0.871 | 0.870 |

**Table A4.** Failure AUROC on ImageNet-Sketch. Trained detectors: mean over the 20 training draws.

| Method | ResNet-50 (newer recipe) | ResNet-101 (newer recipe) | ViT-B/16 | ResNet-50 A1 | CLIP B/32 | ResNet-50 plain | ResNet-101 plain |
|---|---:|---:|---:|---:|---:|---:|---:|
| Plain confidence (MSP) | 0.790 | 0.821 | 0.825 | 0.840 | 0.803 | 0.813 | 0.825 |
| Simple repair | 0.822 | 0.839 | 0.827 | 0.838 | 0.803 | 0.808 | 0.804 |
| SIRC, best variant on clean photos | 0.826 | 0.858 | 0.832 | 0.844 | 0.794 | 0.815 | 0.832 |
| Clean photos, confidence scores only | 0.807 | 0.834 | 0.831 | 0.831 | 0.804 | 0.807 | 0.814 |
| Clean photos, all scores | 0.815 | 0.841 | 0.830 | 0.839 | 0.805 | 0.816 | 0.826 |
| Corrupted photos, all scores | 0.835 | 0.855 | 0.826 | 0.848 | 0.806 | 0.833 | 0.844 |
| Other natural shifts, all scores | 0.810 | 0.850 | 0.832 | 0.835 | 0.798 | 0.814 | 0.830 |
| CANARY | 0.846 | 0.856 | 0.834 | 0.848 | 0.802 | 0.821 | 0.839 |
| Clean photos, all scores + CANARY's distance | 0.822 | 0.847 | 0.827 | 0.843 | 0.805 | 0.827 | 0.835 |
| Corrupted photos, all scores + CANARY's distance | 0.849 | 0.862 | 0.825 | 0.853 | 0.807 | 0.850 | 0.856 |

**Table A5.** Failure AUROC on ObjectNet. Trained detectors: mean over the 20 training draws.

| Method | ResNet-50 (newer recipe) | ResNet-101 (newer recipe) | ViT-B/16 | ResNet-50 A1 | CLIP B/32 | ResNet-50 plain | ResNet-101 plain |
|---|---:|---:|---:|---:|---:|---:|---:|
| Plain confidence (MSP) | 0.819 | 0.824 | 0.838 | 0.830 | 0.817 | 0.809 | 0.811 |
| Simple repair | 0.812 | 0.815 | 0.827 | 0.824 | 0.811 | 0.807 | 0.790 |
| SIRC, best variant on clean photos | 0.821 | 0.828 | 0.841 | 0.831 | 0.815 | 0.809 | 0.811 |
| Clean photos, confidence scores only | 0.815 | 0.829 | 0.839 | 0.815 | 0.815 | 0.805 | 0.806 |
| Clean photos, all scores | 0.814 | 0.829 | 0.839 | 0.818 | 0.813 | 0.805 | 0.806 |
| Corrupted photos, all scores | 0.828 | 0.831 | 0.834 | 0.823 | 0.813 | 0.807 | 0.805 |
| CANARY | 0.831 | 0.837 | 0.847 | 0.835 | 0.816 | 0.810 | 0.814 |
| Clean photos, all scores + CANARY's distance | 0.817 | 0.832 | 0.840 | 0.823 | 0.809 | 0.807 | 0.809 |
| Corrupted photos, all scores + CANARY's distance | 0.834 | 0.834 | 0.836 | 0.828 | 0.810 | 0.804 | 0.804 |

**Table A6.** Failure AUROC on ImageNet-V2 "threshold 0.7". Trained detectors: mean over the 20 training draws.

| Method | ResNet-50 (newer recipe) | ResNet-101 (newer recipe) | ViT-B/16 | ResNet-50 A1 | CLIP B/32 | ResNet-50 plain | ResNet-101 plain |
|---|---:|---:|---:|---:|---:|---:|---:|
| Plain confidence (MSP) | 0.805 | 0.832 | 0.849 | 0.871 | 0.805 | 0.860 | 0.859 |
| Simple repair | 0.871 | 0.873 | 0.867 | 0.873 | 0.808 | 0.860 | 0.858 |
| SIRC, best variant on clean photos | 0.815 | 0.836 | 0.850 | 0.871 | 0.801 | 0.860 | 0.860 |
| Clean photos, confidence scores only | 0.865 | 0.862 | 0.860 | 0.867 | 0.806 | 0.855 | 0.854 |
| Clean photos, all scores | 0.866 | 0.863 | 0.860 | 0.869 | 0.806 | 0.855 | 0.854 |
| Corrupted photos, all scores | 0.859 | 0.857 | 0.845 | 0.868 | 0.805 | 0.838 | 0.837 |
| CANARY | 0.827 | 0.846 | 0.854 | 0.872 | 0.805 | 0.861 | 0.861 |
| Clean photos, all scores + CANARY's distance | 0.866 | 0.863 | 0.860 | 0.870 | 0.809 | 0.856 | 0.855 |
| Corrupted photos, all scores + CANARY's distance | 0.857 | 0.857 | 0.845 | 0.868 | 0.808 | 0.832 | 0.831 |

**Table A7.** Failure AUROC on ImageNet-V2 "top images". Trained detectors: mean over the 20 training draws.

| Method | ResNet-50 (newer recipe) | ResNet-101 (newer recipe) | ViT-B/16 | ResNet-50 A1 | CLIP B/32 | ResNet-50 plain | ResNet-101 plain |
|---|---:|---:|---:|---:|---:|---:|---:|
| Plain confidence (MSP) | 0.807 | 0.839 | 0.865 | 0.882 | 0.814 | 0.873 | 0.872 |
| Simple repair | 0.883 | 0.884 | 0.886 | 0.884 | 0.817 | 0.873 | 0.871 |
| SIRC, best variant on clean photos | 0.818 | 0.842 | 0.867 | 0.882 | 0.810 | 0.873 | 0.873 |
| Clean photos, confidence scores only | 0.873 | 0.872 | 0.879 | 0.878 | 0.815 | 0.868 | 0.867 |
| Clean photos, all scores | 0.875 | 0.874 | 0.879 | 0.879 | 0.815 | 0.869 | 0.870 |
| Corrupted photos, all scores | 0.868 | 0.867 | 0.865 | 0.879 | 0.814 | 0.850 | 0.852 |
| CANARY | 0.832 | 0.853 | 0.871 | 0.882 | 0.816 | 0.874 | 0.876 |
| Clean photos, all scores + CANARY's distance | 0.875 | 0.874 | 0.879 | 0.880 | 0.820 | 0.870 | 0.870 |
| Corrupted photos, all scores + CANARY's distance | 0.866 | 0.867 | 0.865 | 0.878 | 0.818 | 0.840 | 0.843 |

## B. Other measures, and the limit for "too small to matter"

**Table B1.** What corrupted photos add (E minus D) under four measures. * = clear after the Holm correction over the 21 cases of each measure (10,000 resamples).

*Failure AUROC (higher is better).*

| Model | ImageNet-V2 | ImageNet-R | ImageNet-Sketch |
|---|---:|---:|---:|
| ResNet-50 (newer recipe) | −0.001 | +0.006 | +0.019* |
| ResNet-101 (newer recipe) | −0.003 | +0.001* | +0.014* |
| ViT-B/16 | −0.009* | +0.002 | −0.004 |
| ResNet-50 A1 | +0.000 | +0.006* | +0.009* |
| CLIP B/32 | −0.002 | +0.000 | +0.001 |
| ResNet-50 plain | −0.011* | +0.014* | +0.017* |
| ResNet-101 plain | −0.010* | +0.022* | +0.018* |

*AURC × 100 (lower is better).*

| Model | ImageNet-V2 | ImageNet-R | ImageNet-Sketch |
|---|---:|---:|---:|
| ResNet-50 (newer recipe) | +0.08 | −0.35 | −1.10* |
| ResNet-101 (newer recipe) | +0.19* | −0.14* | −0.80* |
| ViT-B/16 | +0.48* | −0.18 | +0.23 |
| ResNet-50 A1 | −0.04 | −0.31* | −0.52* |
| CLIP B/32 | +0.37* | +0.05 | +0.01 |
| ResNet-50 plain | +0.81* | −0.64* | −0.84* |
| ResNet-101 plain | +0.73* | −0.92* | −1.50* |

*AUGRC × 100 (lower is better).*

| Model | ImageNet-V2 | ImageNet-R | ImageNet-Sketch |
|---|---:|---:|---:|
| ResNet-50 (newer recipe) | +0.02 | −0.14 | −0.39* |
| ResNet-101 (newer recipe) | +0.06 | −0.03* | −0.29* |
| ViT-B/16 | +0.16* | −0.05 | +0.10 |
| ResNet-50 A1 | −0.01 | −0.14* | −0.19* |
| CLIP B/32 | +0.04 | +0.00 | −0.03 |
| ResNet-50 plain | +0.26* | −0.32* | −0.30* |
| ResNet-101 plain | +0.22* | −0.52* | −0.34* |

*Error rate after refusing 20% of the answers, in points (lower is better).*

| Model | ImageNet-V2 | ImageNet-R | ImageNet-Sketch |
|---|---:|---:|---:|
| ResNet-50 (newer recipe) | −0.04 | −0.33 | −0.32* |
| ResNet-101 (newer recipe) | −0.16 | −0.02 | −0.21* |
| ViT-B/16 | +0.04 | −0.03 | +0.69* |
| ResNet-50 A1 | −0.07 | −0.09 | −0.13* |
| CLIP B/32 | +0.03 | +0.02 | −0.03 |
| ResNet-50 plain | +0.28 | −0.74 | −0.16 |
| ResNet-101 plain | −0.09 | −1.46* | −0.25 |

**Table B2.** How many of the 21 cases of Figure 1 (main sets) count as too small to matter, for other limits. The limit used, 0.01, was chosen after seeing the main results.

| Limit | Cases too small to matter |
|---|---:|
| 0.005 | 6 of 21 |
| 0.010 (used) | 9 of 21 |
| 0.015 | 13 of 21 |
| 0.020 | 15 of 21 |

## C. Corruptions the detector never saw

**Table C1.** Corruptions the detector never saw. D and E are trained without one group of corruptions, on photos that are not in the test, and tested on the photos with that group (noise 4,956, blur 4,980, weather 7,554, digital 7,510). E minus D, failure AUROC. * = the 95% range excludes zero: 16 gains and 0 losses out of 28.

| Model | Noise | Blur | Weather | Digital |
|---|---:|---:|---:|---:|
| ResNet-50 (newer recipe) | +0.014* | +0.006 | +0.005* | +0.009* |
| ResNet-101 (newer recipe) | +0.007* | +0.004* | +0.003 | +0.000 |
| ViT-B/16 | −0.004 | −0.002 | +0.089* | +0.059* |
| ResNet-50 A1 | +0.009 | +0.003 | +0.003* | +0.004 |
| CLIP B/32 | +0.000 | +0.000 | +0.000 | +0.000 |
| ResNet-50 plain | +0.010* | +0.023* | +0.006* | +0.024* |
| ResNet-101 plain | +0.012* | +0.028* | +0.006* | +0.024* |

## D. Which scores matter

**Table D1.** Which scores carry the effect of corrupted photos. E minus D when both detectors use only the six confidence scores, only the three unfamiliarity scores, or all nine. * = the 95% range excludes zero.

*ImageNet-V2.*

| Model | confidence only | unfamiliarity only | all nine |
|---|---:|---:|---:|
| ResNet-50 (newer recipe) | −0.002 | −0.004* | −0.001 |
| ResNet-101 (newer recipe) | +0.000 | −0.008* | −0.003* |
| ViT-B/16 | −0.008* | +0.000 | −0.009* |
| ResNet-50 A1 | +0.001 | +0.003* | +0.000 |
| CLIP B/32 | −0.001 | −0.046* | −0.002* |
| ResNet-50 plain | −0.004* | −0.010* | −0.011* |
| ResNet-101 plain | −0.004* | −0.009* | −0.010* |

*ImageNet-R.*

| Model | confidence only | unfamiliarity only | all nine |
|---|---:|---:|---:|
| ResNet-50 (newer recipe) | −0.001 | −0.010* | +0.006 |
| ResNet-101 (newer recipe) | +0.000* | −0.012* | +0.001* |
| ViT-B/16 | +0.002* | +0.003 | +0.002 |
| ResNet-50 A1 | +0.006* | +0.039* | +0.006* |
| CLIP B/32 | +0.000 | +0.005 | +0.000 |
| ResNet-50 plain | +0.017* | +0.014* | +0.014* |
| ResNet-101 plain | +0.030* | +0.032* | +0.022* |

*ImageNet-Sketch.*

| Model | confidence only | unfamiliarity only | all nine |
|---|---:|---:|---:|
| ResNet-50 (newer recipe) | +0.021* | −0.004* | +0.019* |
| ResNet-101 (newer recipe) | +0.011* | −0.006* | +0.014* |
| ViT-B/16 | −0.016* | +0.000 | −0.004* |
| ResNet-50 A1 | +0.007* | +0.022* | +0.009* |
| CLIP B/32 | +0.002* | +0.023* | +0.001 |
| ResNet-50 plain | +0.014* | +0.011* | +0.017* |
| ResNet-101 plain | +0.016* | +0.014* | +0.018* |

**Table D2.** Sum of the weights of the three unfamiliarity scores in the detector with all nine scores (standardised scores, averaged over the 20 draws).

| Model | Clean photos | Corrupted photos |
|---|---:|---:|
| ResNet-50 (newer recipe) | 0.24 | 0.65 |
| ResNet-101 (newer recipe) | 0.24 | 0.62 |
| ViT-B/16 | 0.06 | 0.88 |
| ResNet-50 A1 | 0.15 | 0.35 |
| CLIP B/32 | 0.11 | 0.07 |
| ResNet-50 plain | 0.25 | 0.68 |
| ResNet-101 plain | 0.27 | 0.80 |

## E. Hand labels

**Table E1.** Hand labels of 102 images that the newer-recipe ResNet-50 got wrong although the Mahalanobis score called them familiar, 34 from each main natural shift. The page showed the dataset's label and the model's answer as A and B, without saying which was which.

| Answer | All 102, first person | All 102, second, round 1 | All 102, second, round 2 | ImageNet-V2 (34), first person | ImageNet-V2 (34), second, round 1 | ImageNet-V2 (34), second, round 2 |
|---|---:|---:|---:|---:|---:|---:|
| True model error (only the dataset's label fits) | 67 | 57 | 61 | 12 | 7 | 7 |
| Both names fit | 16 | 36 | 21 | 13 | 24 | 17 |
| Only the model's answer fits | 6 | 4 | 7 | 4 | 1 | 3 |
| Neither fits | 2 | 4 | 4 | 0 | 1 | 1 |
| Couldn't tell | 11 | 1 | 9 | 5 | 1 | 6 |

**Table E2.** Agreement between the two people.

| Round | Question | Same answer | Cohen's kappa |
|---|---|---:|---:|
| Round 1 | five answers | 67 of 102 | 0.40 |
| Round 1 | true model error or not | 82 of 102 | 0.59 |
| Round 2 | five answers | 77 of 102 | 0.56 |
| Round 2 | true model error or not | 82 of 102 | 0.58 |

## F. How many photos per class the scores are set up on

**Table F1.** Unfamiliarity scores set up on 20 or on 100 ImageNet *training* photos per class (three models). Failure AUROC averaged over the three main natural shifts, and the largest change on a single shift.

| Model | Score | 20 per class | 100 per class | Change | Largest change on one shift |
|---|---|---:|---:|---:|---:|
| ResNet-50 (newer recipe) | MSP | 0.816 | 0.816 | +0.000 | 0.000 |
| ResNet-50 (newer recipe) | Mahalanobis | 0.774 | 0.775 | +0.001 | 0.002 |
| ResNet-50 (newer recipe) | kNN | 0.697 | 0.701 | +0.004 | 0.007 |
| ResNet-50 (newer recipe) | Feature density (DDU-style) | 0.774 | 0.775 | +0.001 | 0.002 |
| ViT-B/16 | MSP | 0.852 | 0.852 | +0.000 | 0.000 |
| ViT-B/16 | Mahalanobis | 0.788 | 0.789 | +0.000 | 0.001 |
| ViT-B/16 | kNN | 0.783 | 0.784 | +0.001 | 0.002 |
| ViT-B/16 | Feature density (DDU-style) | 0.788 | 0.789 | +0.000 | 0.001 |
| CLIP B/32 | MSP | 0.820 | 0.820 | +0.000 | 0.000 |
| CLIP B/32 | Mahalanobis | 0.569 | 0.573 | +0.004 | 0.007 |
| CLIP B/32 | kNN | 0.546 | 0.556 | +0.010 | 0.014 |
| CLIP B/32 | Feature density (DDU-style) | 0.569 | 0.573 | +0.004 | 0.007 |

**Table F2.** CANARY's average gain over MSP on the three main natural shifts, set up on 20 validation photos per class (Table 2) or on 100 training photos per class.

| Model | 20 validation photos per class | 100 training photos per class | Change |
|---|---:|---:|---:|
| ResNet-50 (newer recipe) | +0.037 | +0.036 | −0.0007 |
| ViT-B/16 | +0.007 | +0.008 | +0.0004 |
| CLIP B/32 | +0.000 | +0.000 | +0.0000 |

## G. How strong each shift is

**Table G1.** How many points lower the accuracy is than on clean photos of the same classes (negative: higher). For ImageNet-R and ObjectNet, the clean photos are those of the same classes, and the model chooses among those classes, as on the test set.

| Model | ImageNet-V2 | ImageNet-R | ImageNet-Sketch | ObjectNet | ImageNet-V2 "threshold 0.7" | ImageNet-V2 "top images" |
|---|---:|---:|---:|---:|---:|---:|
| ResNet-50 (newer recipe) | 10.4 | 53.1 | 52.0 | 36.7 | 3.3 | −1.2 |
| ResNet-101 (newer recipe) | 11.1 | 51.0 | 51.5 | 36.7 | 3.2 | −1.1 |
| ViT-B/16 | 9.7 | 37.2 | 40.5 | 33.5 | 3.0 | −0.3 |
| ResNet-50 A1 | 11.6 | 54.3 | 51.5 | 41.0 | 3.5 | −1.1 |
| CLIP B/32 | 6.1 | 23.4 | 20.3 | 20.1 | −0.9 | −5.6 |
| ResNet-50 plain | 12.6 | 56.6 | 52.9 | 40.8 | 3.6 | −2.0 |
| ResNet-101 plain | 11.5 | 54.2 | 50.7 | 39.5 | 2.9 | −1.6 |
| Average of the seven | 10.4 | 47.1 | 45.6 | 35.5 | 2.7 | −1.9 |

## H. My version of CANARY against the published numbers

**Table H1.** My version of CANARY against the published gains over MSP (failure AUROC), with settings as close to the paper as my data allow: all 1,000 classes, 100 training photos per class, k = 50, w chosen as in the paper. The pass rule (same sign, within 0.005) was written down before the run.

| Model | Test set | Published | Mine (95% range) | w | Passes |
|---|---|---:|---:|---:|---:|
| ResNet-50 A1 | ImageNet-R | +0.0062 | +0.0069 (+0.0067 to +0.0071) | 0.95 | yes |
| ResNet-50 A1 | ObjectNet | +0.0018 | +0.0016 (+0.0014 to +0.0018) | 0.95 | yes |
| ViT-B/16 | ObjectNet | +0.0104 | +0.0101 (+0.0094 to +0.0109) | 0.85 | yes |

## I. Five more checks, with the rules written first

**Table I1.** The rules of five more checks, written into the project's journal and published before any of them was run, and what came out. Checks A and D had no prediction, only a table of what each outcome would mean. Square brackets: 95% ranges. The last column shows the same comparison with every valid label of ImageNet-V2, where it applies. I added it after seeing check B, and it changes no result.

| Check | Rule | Written before | Found | Result | With every valid label |
|---|---|---|---|---|---|
| A | ImageNet-R by type of picture | no prediction, a table of outcomes | the help is not about drawings. drawn or painted: help (4 clear gains and 0 clear losses of 5 ResNets; 1 with the upper end below +0.01; average +0.0098 [+0.0055, +0.0169], drop 54.2 points); photos of objects: help (3 clear gains and 0 clear losses of 5 ResNets; 1 with the upper end below +0.01; average +0.0100 [+0.0050, +0.0177], drop 56.9 points) | outcome |  |
| B | ImageNet-V2 with every valid label | the harm holds: at least 2 of the 3 clear losses remain | mostly a label effect. 0 of 3 remain; average of the seven models +0.0046 [+0.0029, +0.0063], with the original labels −0.0053 [−0.0072, −0.0035] | fail |  |
| C1, part 1 | Boosted trees: help on Sketch | at least 4 clear gains of 5 ResNets | 5 clear gains and 0 clear losses of 5 ResNets | pass |  |
| C1, part 2 | Boosted trees: harm on ImageNet-V2 | at least 2 clear losses of 3 models | 0 clear gains and 0 clear losses of 3 models | fail |  |
| C1, part 3 | Boosted trees: harm on the new V2 sets | on each set at least 3 clear losses and at most 1 clear gain | imagenet_v2_threshold: 0 clear gains and 2 clear losses of 7 models; imagenet_v2_top: 0 clear gains and 1 clear losses of 7 models | fail |  |
| C1 | Boosted trees: the pattern holds | all three parts hold | 1 of 3 parts hold | fail |  |
| C2 | The sign holds with more or fewer training photos | from 2,500 photos up: above 0 on Sketch, at or below 0 on ImageNet-V2 | Sketch: 1,000 photos +0.0199 [+0.0054, +0.0325]; 2,500 photos +0.0181 [+0.0103, +0.0285]; 5,000 photos +0.0165 [+0.0120, +0.0228]; 12,500 photos +0.0153 [+0.0113, +0.0194]; 25,000 photos +0.0152 [+0.0132, +0.0175]. ImageNet-V2: 1,000 photos −0.0056 [−0.0179, −0.0002]; 2,500 photos −0.0052 [−0.0104, −0.0011]; 5,000 photos −0.0052 [−0.0080, −0.0030]; 12,500 photos −0.0049 [−0.0070, −0.0030]; 25,000 photos −0.0048 [−0.0065, −0.0033] | pass |  |
| C2 | The help needs scarce data | true if the Sketch average at 25,000 photos is less than half that at 2,500 | False: +0.0152 against +0.0181 | outcome |  |
| D | Drawn versions of the ImageNet-V2 photos | no prediction, a table of outcomes | style. cartoon: help (5 clear gains and 0 clear losses of 5 ResNets, average +0.0158 [+0.0119, +0.0199], drop 64.6 points); lines1: help (3 clear gains and 0 clear losses of 5 ResNets, average +0.0188 [+0.0086, +0.0322], drop 73.4 points); lines2: help (4 clear gains and 0 clear losses of 5 ResNets, average +0.0209 [+0.0137, +0.0284], drop 74.3 points); lines3: help (3 clear gains and 0 clear losses of 5 ResNets, average +0.0246 [+0.0130, +0.0366], drop 77.1 points); Spearman 1.00 | outcome | style. cartoon: help (5 clear gains and 0 clear losses of 5 ResNets, average +0.0193 [+0.0150, +0.0243]); lines1: help (3 clear gains and 0 clear losses of 5 ResNets, average +0.0201 [+0.0112, +0.0330]); lines2: help (4 clear gains and 0 clear losses of 5 ResNets, average +0.0222 [+0.0150, +0.0300]); lines3: help (3 clear gains and 0 clear losses of 5 ResNets, average +0.0256 [+0.0144, +0.0377]) |
| E1 | Damage, V2 weights (newer recipe) | at least +0.015 | +0.0244 | pass |  |
| E1 | Damage, V1 weights (simple recipe) | below +0.010 | +0.0002 | pass |  |
| E2 | Total gain, V2 weights | at least +0.010 | +0.0150 | pass |  |
| E2 | Total gain, V1 weights | below +0.005 | +0.0042 | pass |  |
| E3 | Corrupted photos help on Sketch | clear gain for both weights | V1 +0.0182 [+0.0080, +0.0284], p_holm 0.0012; V2 +0.0085 [+0.0058, +0.0114], p_holm 0.0012 | pass |  |
| E4 | Corrupted photos hurt on ImageNet-V2 | clear loss for V1 | V1 −0.0088 [−0.0135, −0.0045], p_holm 0.0012; V2 −0.0016 [−0.0040, +0.0006], p_holm 0.1756 | pass | V1 +0.0079 [+0.0038, +0.0122], p_holm 0.0028; V2 +0.0066 [+0.0038, +0.0095], p_holm 0.0020 |
| E | The recipe causes the damage, outside ResNets too | E1 holds for both weights | True | pass |  |
| E | The corrupted-photo pattern replicates | E3 and E4 hold | True | pass |  |

**Table I2.** ImageNet-R by type of picture: E minus D, failure AUROC, and how many points lower the accuracy is than on clean photos of the same 200 classes. Photos of objects: toys, sculptures and origami (3,257). Drawn or painted: art, cartoons, deviantart, graffiti, graphics, paintings, sketches, stickers and tattoos (18,926). * = clear after the Holm correction over these 14 cases. The type is a search tag from the dataset's collection.

| Model | Photos of objects | Accuracy drop | Drawn or painted | Accuracy drop |
|---|---:|---:|---:|---:|
| ResNet-50 (newer recipe) | +0.004 | 57.3 | +0.005 | 53.3 |
| ResNet-101 (newer recipe) | +0.001 | 52.9 | +0.001* | 51.8 |
| ViT-B/16 | +0.002 | 45.3 | +0.003 | 35.8 |
| ResNet-50 A1 | +0.008* | 58.3 | +0.005* | 54.2 |
| CLIP B/32 | +0.000 | 31.7 | +0.000 | 21.0 |
| ResNet-50 plain | +0.014* | 59.3 | +0.015* | 57.1 |
| ResNet-101 plain | +0.022* | 56.8 | +0.023* | 54.6 |
| Average, five ResNets | +0.010 (+0.005 to +0.018) | 56.9 | +0.010 (+0.005 to +0.017) | 54.2 |
| Average, seven models | +0.007 (+0.004 to +0.013) | 51.7 | +0.007 (+0.004 to +0.013) | 46.8 |

**Table I3.** The same for each type, averaged over the five ResNets (95% range). Outside the rule. The types misc, videogame and embroidery were left out of both groups as unclear.

| Type | Photos | E minus D | Accuracy drop |
|---|---:|---:|---:|
| origami | 550 | +0.014 (+0.007 to +0.024) | 63.9 |
| embroidery | 722 | +0.013 (+0.005 to +0.034) | 71.8 |
| cartoon | 3,726 | +0.013 (+0.005 to +0.025) | 70.8 |
| tattoo | 1,947 | +0.012 (+0.006 to +0.020) | 73.7 |
| graphic | 644 | +0.012 (+0.005 to +0.024) | 55.6 |
| graffiti | 941 | +0.010 (+0.004 to +0.019) | 71.4 |
| toy | 1,511 | +0.010 (+0.005 to +0.018) | 54.7 |
| sketch | 4,634 | +0.010 (+0.005 to +0.018) | 45.5 |
| misc | 5,673 | +0.010 (+0.005 to +0.017) | 51.5 |
| videogame | 1,422 | +0.009 (+0.004 to +0.017) | 42.1 |
| art | 1,528 | +0.009 (+0.005 to +0.015) | 48.5 |
| sculpture | 1,196 | +0.008 (+0.003 to +0.017) | 56.6 |
| deviantart | 2,163 | +0.008 (+0.004 to +0.015) | 42.7 |
| sticker | 508 | +0.007 (−0.001 to +0.017) | 67.4 |
| painting | 2,835 | +0.007 (+0.004 to +0.013) | 36.6 |

**Table I4.** ImageNet-V2 scored with the original label and with every valid label (Anzaku et al., 2024), on the same 9,871 photos. E minus D, failure AUROC (95% range). The detectors and their scores are the same; only right and wrong change. * = clear after the Holm correction over the seven models, for each kind of label.

| Model | Accuracy (%), original | Accuracy (%), all valid | E minus D, original | E minus D, all valid |
|---|---:|---:|---:|---:|
| ResNet-50 (newer recipe) | 70.2 | 81.4 | −0.001 (−0.004 to +0.001) | +0.008* (+0.005 to +0.011) |
| ResNet-101 (newer recipe) | 71.1 | 82.6 | −0.003* (−0.006 to −0.001) | +0.006* (+0.003 to +0.009) |
| ViT-B/16 | 76.2 | 88.3 | −0.009* (−0.015 to −0.005) | +0.006 (+0.001 to +0.011) |
| ResNet-50 A1 | 69.2 | 80.9 | +0.000 (−0.001 to +0.002) | +0.005* (+0.003 to +0.007) |
| CLIP B/32 | 53.3 | 63.5 | −0.002 (−0.003 to +0.000) | +0.000 (−0.002 to +0.002) |
| ResNet-50 plain | 63.8 | 75.3 | −0.012* (−0.017 to −0.008) | +0.003 (−0.001 to +0.006) |
| ResNet-101 plain | 66.1 | 77.8 | −0.010* (−0.015 to −0.006) | +0.005* (+0.002 to +0.009) |
| Average, five ResNets | 68.1 | 79.6 | −0.005 (−0.007 to −0.003) | +0.005 (+0.003 to +0.007) |
| Average, seven models | 67.1 | 78.5 | −0.005 (−0.007 to −0.004) | +0.005 (+0.003 to +0.006) |

**Table I5.** E minus D, failure AUROC, when the detector is a set of boosted trees instead of a logistic regression (in brackets). * = clear after the Holm correction over 21 cases, separately for the three main and the three new sets.

| Model | ImageNet-V2 | ImageNet-R | ImageNet-Sketch | ObjectNet | ImageNet-V2 "threshold 0.7" | ImageNet-V2 "top images" |
|---|---:|---:|---:|---:|---:|---:|
| ResNet-50 (newer recipe) | −0.004 (−0.001) | +0.068* (+0.006) | +0.011* (+0.019*) | +0.002 (+0.014*) | −0.005 (−0.006*) | −0.006 (−0.007*) |
| ResNet-101 (newer recipe) | −0.002 (−0.003) | +0.096 (+0.001*) | +0.028* (+0.014*) | +0.004 (+0.001) | −0.003 (−0.006*) | −0.005 (−0.006*) |
| ViT-B/16 | −0.003 (−0.009*) | −0.016 (+0.002) | +0.000 (−0.004) | +0.003 (−0.004) | −0.004 (−0.015*) | −0.002 (−0.014*) |
| ResNet-50 A1 | −0.003 (+0.000) | +0.063 (+0.006*) | +0.014* (+0.009*) | +0.003 (+0.005) | −0.004 (−0.001) | −0.006 (−0.001) |
| CLIP B/32 | −0.004 (−0.002) | +0.016 (+0.000) | +0.003 (+0.001) | −0.003 (+0.000) | −0.005 (−0.001) | −0.007 (−0.001) |
| ResNet-50 plain | −0.005 (−0.011*) | +0.054 (+0.014*) | +0.026* (+0.017*) | +0.002 (+0.002) | −0.011* (−0.017*) | −0.012* (−0.019*) |
| ResNet-101 plain | −0.003 (−0.010*) | −0.026 (+0.022*) | +0.020* (+0.018*) | −0.002 (−0.001) | −0.007* (−0.017*) | −0.008 (−0.018*) |

**Table I6.** E minus D, failure AUROC, for other numbers of drawn training photos: average over the five ResNets (95% range).

| Photos drawn | ImageNet-V2 | ImageNet-R | ImageNet-Sketch |
|---|---:|---:|---:|
| 1,000 | −0.006 (−0.018 to +0.000) | +0.037 (+0.002 to +0.095) | +0.020 (+0.005 to +0.032) |
| 2,500 | −0.005 (−0.010 to −0.001) | +0.021 (+0.006 to +0.062) | +0.018 (+0.010 to +0.028) |
| 5,000 | −0.005 (−0.008 to −0.003) | +0.016 (+0.006 to +0.051) | +0.017 (+0.012 to +0.023) |
| 12,500 (main table) | −0.005 (−0.007 to −0.003) | +0.010 (+0.005 to +0.017) | +0.015 (+0.011 to +0.019) |
| 25,000 | −0.005 (−0.006 to −0.003) | +0.008 (+0.005 to +0.012) | +0.015 (+0.013 to +0.017) |

![Figure I1](figures/fig_drawn_examples.png)

**Figure I1.** Eight photos from ImageNet-V2, picked at random, and their four drawn versions. The first random pick without people is shown.

**Table I7.** Drawn versions of the ImageNet-V2 photos: E minus D, failure AUROC, and in the last brackets how many points lower the accuracy is than on clean photos. * = clear after the Holm correction over 28 cases (over 8 for the two RegNets, which are outside the rule).

| Model | Cartoon | Lines, σ = 0.7 | Lines, σ = 1.4 | Lines, σ = 2.8 |
|---|---:|---:|---:|---:|
| ResNet-50 (newer recipe) | +0.022* (66.0) | +0.033* (74.7) | +0.040* (75.7) | +0.016 (78.5) |
| ResNet-101 (newer recipe) | +0.014* (61.4) | +0.014* (71.8) | +0.015* (73.3) | +0.027* (78.7) |
| ViT-B/16 | −0.007* (46.3) | −0.039* (65.3) | −0.034* (68.4) | −0.052* (76.9) |
| ResNet-50 A1 | +0.008* (61.8) | +0.009* (70.1) | +0.012* (72.8) | +0.015* (77.5) |
| CLIP B/32 | +0.000 (46.5) | +0.000 (51.9) | −0.001 (51.9) | −0.005 (56.6) |
| ResNet-50 plain | +0.017* (67.1) | +0.002 (75.0) | +0.029* (74.6) | +0.061* (75.1) |
| ResNet-101 plain | +0.018* (66.4) | +0.037 (75.6) | +0.008 (75.0) | +0.004 (75.9) |
| Average, five ResNets | +0.016 (+0.012 to +0.020) (64.6) | +0.019 (+0.009 to +0.032) (73.4) | +0.021 (+0.014 to +0.028) (74.3) | +0.025 (+0.013 to +0.037) (77.1) |
| RegNetY-3.2GF, V1 (simple recipe) | +0.019* (69.7) | +0.027 (77.7) | +0.043 (77.3) | +0.061 (77.9) |
| RegNetY-3.2GF, V2 (newer recipe) | +0.007* (59.9) | +0.007 (75.5) | +0.009* (76.8) | +0.003 (79.6) |

**Table I8.** One network outside the ResNets with two training recipes (torchvision's `regnet_y_3_2gf`). "Average" is over ImageNet-V2, ImageNet-R and ImageNet-Sketch. * = clear after the Holm correction over 6 cases, separately for the main and the new sets (over 5 in the last row).

|  | RegNetY-3.2GF, V1 (simple recipe) | RegNetY-3.2GF, V2 (newer recipe) |
|---|---:|---:|
| Accuracy on clean photos (%) | 78.9 | 81.8 |
| Damage (95% range) | +0.000 (+0.000 to +0.003) | +0.024 (+0.017 to +0.032) |
| Average failure AUROC, MSP | 0.844 | 0.845 |
| Average failure AUROC, corrupted photos | 0.848 | 0.860 |
| Average failure AUROC, CANARY | 0.854 | 0.863 |
| Total gain, E minus A | +0.004 (+0.002 to +0.006) | +0.015 (+0.013 to +0.017) |
| Already there with clean photos, D minus A | −0.012 (−0.019 to −0.004) | +0.012 (+0.010 to +0.014) |
| E minus D, ImageNet-V2 | −0.009* (−0.014 to −0.005) | −0.002 (−0.004 to +0.001) |
| E minus D, ImageNet-R | +0.038* (+0.019 to +0.061) | +0.002* (+0.001 to +0.003) |
| E minus D, ImageNet-Sketch | +0.018* (+0.008 to +0.028) | +0.008* (+0.006 to +0.011) |
| E minus D, ObjectNet | +0.002 (−0.002 to +0.009) | +0.003 (−0.001 to +0.005) |
| E minus D, ImageNet-V2 "threshold 0.7" | −0.017* (−0.023 to −0.011) | −0.006* (−0.009 to −0.003) |
| E minus D, ImageNet-V2 "top images" | −0.018* (−0.024 to −0.012) | −0.007* (−0.010 to −0.004) |
| E minus D, ImageNet-V2, every valid label | +0.008* (+0.004 to +0.012) | +0.007* (+0.004 to +0.009) |

Tables I9 to I11 are outside the rules: I decided on them after seeing check B. "All valid" counts every valid label of an ImageNet-V2 photo as right.

**Table I9.** The headline numbers with both kinds of label, averaged over ImageNet-V2, ImageNet-R and ImageNet-Sketch (95% ranges). Only the ImageNet-V2 part changes. The original labels are used on the same 9,871 photos, so these numbers can differ slightly from Table 2. The last columns give the part of the gain that is there without corrupted photos, (D minus A) / (E minus A), where the gain is above 0.01 and D is above A.

| Model | E minus MSP, original | E minus MSP, all valid | CANARY minus E, original | CANARY minus E, all valid | Clean photos' share, original | Clean photos' share, all valid |
|---|---:|---:|---:|---:|---:|---:|
| ResNet-50 (newer recipe) | +0.0336 (+0.0313 to +0.0360) | +0.0300 (+0.0275 to +0.0327) | +0.0030 (+0.0013 to +0.0048) | +0.0067 (+0.0048 to +0.0084) | 76% | 64% |
| ResNet-101 (newer recipe) | +0.0195 (+0.0172 to +0.0218) | +0.0198 (+0.0175 to +0.0222) | +0.0034 (+0.0016 to +0.0053) | +0.0034 (+0.0015 to +0.0053) | 80% | 65% |
| ViT-B/16 | +0.0009 (−0.0032 to +0.0040) | +0.0054 (+0.0016 to +0.0082) | +0.0062 (+0.0033 to +0.0103) | +0.0037 (+0.0013 to +0.0071) |  |  |
| ResNet-50 A1 | +0.0020 (+0.0010 to +0.0030) | +0.0045 (+0.0032 to +0.0057) | +0.0038 (+0.0029 to +0.0048) | +0.0020 (+0.0009 to +0.0032) |  |  |
| CLIP B/32 | +0.0009 (+0.0000 to +0.0016) | +0.0017 (+0.0005 to +0.0025) | −0.0007 (−0.0014 to +0.0003) | −0.0016 (−0.0024 to −0.0004) |  |  |
| ResNet-50 plain | +0.0020 (−0.0002 to +0.0037) | +0.0090 (+0.0071 to +0.0105) | +0.0036 (+0.0020 to +0.0058) | −0.0024 (−0.0038 to −0.0006) |  |  |
| ResNet-101 plain | +0.0027 (+0.0007 to +0.0045) | +0.0104 (+0.0087 to +0.0121) | +0.0072 (+0.0056 to +0.0088) | +0.0010 (−0.0003 to +0.0024) |  |  |

**Table I10.** E minus D on the photos that the two new ImageNet-V2 versions share with the main one and that have a valid label (3,172 of "threshold 0.7", 3,060 of "top images"). They are not a random sample of either version. * = clear after the Holm correction over the 14 cases of each kind of label.

| Model | "threshold 0.7", original | "threshold 0.7", all valid | "top images", original | "top images", all valid |
|---|---:|---:|---:|---:|
| ResNet-50 (newer recipe) | −0.008* (−0.013 to −0.004) | +0.002 (−0.003 to +0.007) | −0.008* (−0.014 to −0.003) | +0.004 (−0.001 to +0.009) |
| ResNet-101 (newer recipe) | −0.008* (−0.013 to −0.004) | +0.001 (−0.004 to +0.006) | −0.010* (−0.016 to −0.005) | +0.002 (−0.003 to +0.007) |
| ViT-B/16 | −0.016* (−0.025 to −0.008) | +0.000 (−0.009 to +0.008) | −0.016* (−0.026 to −0.007) | +0.006 (−0.003 to +0.015) |
| ResNet-50 A1 | −0.001 (−0.004 to +0.001) | +0.002 (−0.001 to +0.005) | −0.001 (−0.005 to +0.001) | +0.004 (+0.001 to +0.007) |
| CLIP B/32 | +0.001 (−0.002 to +0.003) | +0.002 (+0.000 to +0.005) | −0.001 (−0.003 to +0.001) | +0.000 (−0.003 to +0.003) |
| ResNet-50 plain | −0.019* (−0.028 to −0.012) | −0.005 (−0.011 to +0.001) | −0.024* (−0.034 to −0.016) | −0.005 (−0.013 to +0.002) |
| ResNet-101 plain | −0.018* (−0.026 to −0.011) | +0.000 (−0.006 to +0.005) | −0.021* (−0.031 to −0.013) | +0.002 (−0.004 to +0.009) |
| Average, five ResNets | −0.011 (−0.015 to −0.007) | +0.000 (−0.003 to +0.003) | −0.013 (−0.018 to −0.009) | +0.001 (−0.002 to +0.005) |
| Average, seven models | −0.010 (−0.013 to −0.007) | +0.000 (−0.003 to +0.003) | −0.012 (−0.016 to −0.008) | +0.002 (−0.001 to +0.005) |

**Table I11.** E minus D on the drawn versions of the ImageNet-V2 photos: original labels / every valid label, on the same 9,871 photos. * = clear after the Holm correction (over 28 cases for the seven models, and over 10 for the RegNets, ImageNet-V2 included).

| Model | Cartoon | Lines, σ = 0.7 | Lines, σ = 1.4 | Lines, σ = 2.8 |
|---|---:|---:|---:|---:|
| ResNet-50 (newer recipe) | +0.022* / +0.027* | +0.033* / +0.038* | +0.041* / +0.040* | +0.016 / +0.017 |
| ResNet-101 (newer recipe) | +0.014* / +0.017* | +0.014* / +0.016* | +0.015* / +0.019* | +0.027* / +0.029* |
| ViT-B/16 | −0.008* / −0.011* | −0.039* / −0.046* | −0.034* / −0.039* | −0.051* / −0.053* |
| ResNet-50 A1 | +0.008* / +0.010* | +0.009* / +0.012* | +0.012* / +0.015* | +0.015* / +0.016* |
| CLIP B/32 | +0.000 / +0.001 | +0.000 / +0.001 | −0.001 / +0.000 | −0.005 / −0.005 |
| ResNet-50 plain | +0.017* / +0.020* | +0.002 / +0.005 | +0.029* / +0.026* | +0.061* / +0.062* |
| ResNet-101 plain | +0.018* / +0.022* | +0.037 / +0.029 | +0.008 / +0.011 | +0.003 / +0.004 |
| Average, five ResNets | +0.016 / +0.019 | +0.019 / +0.020 | +0.021 / +0.022 | +0.024 / +0.026 |
| RegNetY-3.2GF, V1 (simple recipe) | +0.019* / +0.024* | +0.026 / +0.046 | +0.047 / +0.063* | +0.072* / +0.060* |
| RegNetY-3.2GF, V2 (newer recipe) | +0.007* / +0.009* | +0.007* / +0.007* | +0.009* / +0.009* | +0.003 / +0.003 |
