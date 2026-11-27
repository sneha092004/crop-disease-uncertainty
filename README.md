# Tomato Leaf Disease Detection with Uncertainty

Crop disease classifiers are often confidently wrong on real-world photos.
This project trains a tomato leaf disease classifier, estimates its uncertainty
with MC Dropout and temperature scaling, and tests it on real-world photos to
see whether that uncertainty can be trusted.

**Research demo only, not for real farming decisions.**

## Problem
Models trained on lab-style PlantVillage images reach high accuracy, but they
can fail on field photos. A wrong diagnosis delivered with high confidence is
risky for a farmer. The core problem: the model does not know when it does not
know.

## Data
- **Training / validation / test:** PlantVillage (Hughes & Salathé), via Kaggle
  (`mohitsingh1804/plantvillage`), 10 tomato classes. Training uses 90% of the
  train folder, validation the other 10%, and the lab test set is the
  dataset's original `val` folder (3,631 images).
- **Real-world test:** 31 tomato leaf photos from Google Images (Creative
  Commons filter), 5 classes. Used for evaluation only and not redistributed
  in this repository. Labels were assigned by me from search terms and visual
  inspection and may contain errors.

## Method
1. **Baseline:** MobileNetV2 (transfer learning), input size 224, 5 epochs,
   trained on the full training split.
2. **Uncertainty:** MC Dropout (30 stochastic passes); predictive entropy as
   the uncertainty score.
3. **Calibration:** temperature scaling fitted on the validation set
   (T = 0.75), evaluated with ECE and a reliability diagram.
4. **Abstention rule:** flag an image as "unsure" if its entropy is above the
   90th percentile of lab test entropy.

## Results (single final run)

| Metric | Value |
|---|---|
| Lab test accuracy | 90.9% |
| Real-photo accuracy (n=31) | 25.8% (8 of 31) |
| Avg entropy, lab / real | 0.49 / 0.54 |
| ECE lab, before / after temperature scaling | 0.046 / 0.009 |
| ECE real, before / after temperature scaling | 0.558 / 0.576 |
| AUROC, entropy as error detector (real, n=31) | 0.766 |
| Fixed-threshold rule on real photos | flagged 2 of 31 (both wrong) |
| Error rate on unflagged real photos | 72.4% (21 of 29) |

![Confusion matrix](plots/confusion_matrix.png)
![Reliability diagram](plots/reliability.png)
![Coverage vs accuracy](plots/coverage.png)

## Demo
![Demo](plots/demo.png)

Example output of the Gradio demo on a field photo. I could not verify the
true label of this photo, and the model is only about 26% accurate on real
photos in my test.

## Findings
- Accuracy dropped from 90.9% on lab images to 25.8% on real photos
  (strong domain shift).
- Entropy rose only slightly on real photos (0.49 to 0.54), so the model
  stayed confident while being mostly wrong.
- Temperature scaling improved calibration on lab data (ECE 0.046 to 0.009)
  but not on real photos (0.558 to 0.576).
- Entropy ranked errors reasonably well in this run (AUROC 0.766), but a
  threshold set on lab data flagged only 2 of 31 real photos.

## Limitations
- The real test set is small (31 images, 5 classes), so these numbers are noisy.
- Results varied between runs (real-photo accuracy roughly 23% to 36%, AUROC
  roughly 0.60 to 0.78) because of random initialisation, stochastic MC
  Dropout and the small test set. The table reports one final run, so
  conclusions about uncertainty quality are tentative.
- Training used lab-condition images only, and only tomato classes.
- Single-model MC Dropout may not be enough for field deployment.

## Future work
Stronger augmentation (lighting, background, crops), training with some real
field images, deep ensembles, and a larger real-world test set.

## Credits
PlantVillage dataset (Hughes & Salathé). Real-world test images were collected
from Google Images (Creative Commons filter) for evaluation only.
