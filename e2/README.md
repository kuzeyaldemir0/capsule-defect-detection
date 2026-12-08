# E2 – Capsule Defect Detection Results

E2 is a PatchCore detector that looks only at the capsule band of the image. The notebook `e2_final_package.ipynb`
sets the final thresholds and trains the defect-type stage.

## Results (MVTec AD capsule test set: 23 good, 109 defective)

| Metric | E2 | PatchCore baseline (main notebook) |
| --- | --- | --- |
| Image AUROC | **0.9996** | 0.984 |
| Recall | **98.8 %** | 86.2 % |
| Missed defects | **1.2 %** | 13.8 % |
| Good capsules flagged (23 test goods) | 3.9 % | 4.3 % |
| Defect type accuracy | 78.9 % | 78.7 % |
| Caught and right type | **77.5 %** | 67.0 % |

The two columns were evaluated with different protocols, so compare them with care.

## What is different

- **Crop to the capsule band** (x 4–96 %, y 29–73 %) and resize to **256×512**. The whole capsule, including both
  ends, stays in the image.
- **PatchCore** (Anomalib 2.7.0, WideResNet-50, layer 2 + 3) with all 219 good training images and a 2 % coreset.
  One decision takes 38 ms on a T4 GPU.
- **Defect type:** the DINOv2 + logistic regression stage from `defect_classification.ipynb`, using E2's heat map to
  find the defect.

## Decision

| Score | Output |
| --- | --- |
| < 37.57 | PASS |
| 37.57 – 46.86 | SUSPICIOUS – checked once by a person |
| ≥ 46.86 | REJECT – defect type is recorded |

We checked these thresholds on all 219 training goods, each scored by a model that had not seen it.
**No good capsule landed in REJECT** (0/219). Between 4 % and 13 % of good capsules go to SUSPICIOUS.

## Evaluation

Repeated stratified 5-fold × 10 on the test set: the threshold is chosen in 4 parts and measured on the 5th.
This is not an independent test set; new real capsule photos would be the next step.
