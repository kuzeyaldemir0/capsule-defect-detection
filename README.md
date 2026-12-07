# FENG 497 - Defect Detection Group Project

In this project, we're using the Capsule subset of the MVTEC AD dataset and trying to detect defective capsules by using different anomaly detection algorithms.

## Getting Started

1. Install [uv](https://docs.astral.sh/uv/), then install the dependencies (Python 3.13):

   ```bash
   uv sync
   ```

2. Download the **capsule** category of [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) and extract it into the repo root:

   ```
   capsule/
   ├── train/good/        # 219 good images
   ├── test/good/         # 23 good images
   ├── test/<defect>/     # 109 defective images in 5 defect types
   └── ground_truth/      # pixel masks (only used to sanity-check defect localization)
   ```

3. Open `patchcore_capsule.ipynb`, pick the `.venv` kernel and run all cells. It saves its results to `outputs/patchcore_results.npz`.
4. Then run `defect_classification.ipynb`, which reads that file. The first run downloads DINOv2 (~350 MB) via `torch.hub`.

## Repository Structure

| File                           | What it is                                                     |
| ------------------------------ | -------------------------------------------------------------- |
| `patchcore_capsule.ipynb`      | Stage 1: PatchCore, defective or not                           |
| `defect_classification.ipynb`  | Stage 2: which defect type, for images PatchCore flags         |
| `pyproject.toml`               | Dependencies (managed with uv)                                 |

## PatchCore Notebook

PatchCore learns only from good images, so no defect examples are needed for training. The notebook:

1. **Extracts patch features** from an ImageNet-pretrained WideResNet-50 (layer 2 + layer 3). The network is not trained further.
2. **Builds a memory bank** by keeping 10% of the training patches via greedy coreset sampling, which picks patches that cover the feature space as evenly as possible.
3. **Scores images**: each patch's score is the distance to its nearest memory bank patch, and the image score is the highest patch score.
4. **Flags an image as defective** if its score is above the threshold (see [Decision Rule](#3-decision-rule)).

### Why we hold out good training images

We set aside 25% of the good training images (54 of 219) as a **calibration set** and don't put them in the memory bank. Two reasons:

- **The threshold shouldn't come from the test set**, otherwise the test results would be optimistic.
- **The test set has only 23 good images**, so the smallest non-zero FPR it can measure is 1/23 ≈ 4.3%. With 54 calibration images we can aim for a lower FPR (2%).

The cost is a smaller memory bank (165 images instead of 219).

### Current results

| Image AUROC | Recall           | FPR           |
| ----------- | ---------------- | ------------- |
| 0.984       | 0.862 (94 / 109) | 0.043 (1 / 23) |

The test set is small, so treat recall and FPR as rough estimates.

### Phase 1 follow-up on pills

We ran [PatchCore on pills](patchcore_pill.ipynb) with a separate memory bank and threshold. The pill threshold of 2.0835 flagged 1 of 53 good calibration images (1.89%). On the test set, it flagged **1/26 good pills (3.85% FPR)** and caught **122/141 defects (86.52% recall)**, with an image AUROC of **0.9523**.

Pooling the two test sets would more than double the number of good examples, from 23 to 49, while changing the observed FPR only slightly: **1/23 (4.35%)** for capsules alone and **2/49 (4.08%)** across both products. We have yet to decide whether to use the combined result in the final report.

## Defect Classification Notebook

When PatchCore flags a capsule, the second stage predicts one of five defect types: crack, faulty imprint, poke, scratch, or squeeze.

The notebook crops a 320×320 square around the spot PatchCore finds most unusual. In 97% of defective images, that square includes at least part of the marked defect. A pretrained image model (DINOv2) turns the crop into numbers that describe its appearance. A classifier called logistic regression learns from labelled examples to predict the defect type.

### How we tested it

We tested the classifier on all 109 labelled defective capsules. We divided them into five groups with a similar mix of defect types, trained on four groups, and tested on the fifth. Each group took a turn as the test group, so every prediction was made on an image the classifier had been trained without. We repeated this with ten different shuffles.

### Results

- **Classifier alone:** It named the defect correctly 78.7% of the time on average. Always guessing the most common type would give about 21%. The most common mix-up was between cracks and pokes.
- **Both stages together:** In one five-group run, PatchCore flagged 94 of the 109 defective capsules. The classifier gave 73 of those 94 the right label (77.7%). Overall, **73 of 109 defects (67.0%) were both detected and correctly identified**.
- One good capsule also reached the classifier. Because it must choose one of the five defect types, it labelled that capsule as a squeeze.

## Evaluation Metrics

### 1. Image-level AUROC (Area Under the Receiver Operating Characteristic Curve):

AUROC is the probability that a randomly chosen anomalous (defective) image receives a higher anomaly score than a randomly chosen normal image. 

It is threshold-independent: because it is computed from raw anomaly scores before any threshold is applied, it summarizes performance across all possible thresholds rather than at one fixed decision point. We therefore use it mainly to assess how well our anomaly detection model separates normal from anomalous images, independent of the threshold chosen later for deployment.

$$
\text{AUROC} = P\big(\text{score}(\text{defective}) > \text{score}(\text{normal})\big)
$$

### 2. Recall, FPR, and Precision

We decided to treat `defective` as the positive class since that's what we're trying to find.

|                    | Model says defective (positive)  | Model says normal (negative)         |
| ------------------ | -------------------------------- | ------------------------------------ |
| Actually defective | True Positive (TP): caught it    | False Negative (FN): missed defect   |
| Actually normal    | False Positive (FP): false alarm | True Negative (TN): correctly passed |

Each metric looks at a different group of images:

- **Recall** looks only at the defective images: what share did we catch?

  ```math
  \text{Recall} = \frac{\text{TP}}{\text{TP} + \text{FN}}
  ```

- **False Positive Rate (FPR)** looks only at the good images: what share did we wrongly flag?

  ```math
  \text{FPR} = \frac{\text{FP}}{\text{FP} + \text{TN}}
  ```

- **Precision** mixes both groups: of everything flagged, what share is actually defective?

  ```math
  \text{Precision} = \frac{\text{TP}}{\text{TP} + \text{FP}}
  ```

Because precision mixes the two groups, it changes when the ratio between them changes, even if the model stays exactly the same. Recall and FPR don't, because each one stays inside its own group. They still depend on the model, the threshold, and which kinds of defects and good images are in the set.

For example, with recall 0.86 and FPR 0.043, precision is about 0.99 on our test set (83% defective) but only about 0.17 in a factory where 1% of capsules are defective. So we focus on recall and FPR, which show how the model performs on defective and good capsules separately, regardless of how many of each there are.

### 3. Decision Rule

We choose the threshold using **only the held-out good images** (the calibration set), aiming for an FPR of at most 2%:

1. Compute the anomaly score of each of the $n$ calibration images.
2. Allow at most $k = \lfloor 0.02 \cdot n \rfloor$ of them above the threshold. With $n = 54$, $k = 1$.
3. Sort the scores from highest to lowest and set the threshold to the $(k+1)$-th score. Here, that's the second-highest score.
4. At test time, an image with a score **above** the threshold is flagged as defective.

The test set isn't used to choose the threshold. It's only used to measure how well that threshold works on unseen images.
