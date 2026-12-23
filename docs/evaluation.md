# Evaluation metrics

This document explains the metrics reported by [`src/evaluate.py`](../src/evaluate.py).

| Metric | Meaning |
| --- | --- |
| `auc_2y` | AUC of the predicted 2-year risk. |
| `auc_5y` | AUC of the predicted 5-year risk. |
| `mean_auc` | Mean of `auc_2y` and `auc_5y`: the challenge score. |

The metrics use the label columns `label_2y` and `label_5y` of the label table made by [`preprocessing/create_labels.py`](../preprocessing/create_labels.py). The table has one row per patient: her baseline exam, the first exam with `cancer_present` = 0. A label is 1 if the first recorded breast cancer after the baseline is at most 2 (or 5) years after it, and 0 otherwise. A patient without a recorded cancer after the baseline is negative at both horizons, whatever her follow-up: this is an assumption of the dataset. No patient is excluded from the evaluation. See [`preprocessing/README.md`](../preprocessing/README.md) for the full definition.

## How the AUC is computed

The AUC is computed separately for each horizon (2 years and 5 years). The explanation below uses the 5-year horizon; the 2-year AUC works in the same way.

### Definition

Split the baseline exams into two groups:

- **Positive exams**: breast cancer within 5 years (`label_5y` = 1).
- **Negative exams**: all other exams (`label_5y` = 0).

Form every pair that consists of one positive exam and one negative exam. For each pair, compare the two predicted risks:

- the pair counts 1 if the positive exam has the higher risk,
- the pair counts 0.5 if both exams have the same risk,
- the pair counts 0 if the positive exam has the lower risk.

The AUC is the sum of these counts divided by the number of pairs:

```text
AUC = (pairs ranked correctly + 0.5 * tied pairs) / (positive exams * negative exams)
```

This number is equal to the area under the ROC curve, which plots the sensitivity against 1 minus the specificity for every possible risk threshold (Hanley and McNeil, 1982).

### Interpretation

The AUC is the probability that the model assigns a higher risk to a randomly chosen exam that is followed by cancer within 5 years than to a randomly chosen exam that is not.

- 1.0: every positive exam has a higher risk than every negative exam.
- 0.5: the ranking is no better than chance.
- Below 0.5: the ranking is worse than chance.

The AUC depends only on the order of the predicted risks. It does not change when all risks are rescaled, so it measures discrimination and not calibration.

### Example

Seven baseline exams, evaluated at 5 years:

| Exam | Cancer after the baseline | Last exam after the baseline | Label | Risk |
| --- | --- | --- | --- | ---: |
| A | no | 6 years | 0 | 0.10 |
| B | no | 8 years | 0 | 0.20 |
| C | after 7 years | | 0 | 0.75 |
| D | after 1 year | | 1 | 0.70 |
| E | after 3 years | | 1 | 0.75 |
| F | after 4 years | | 1 | 0.90 |
| G | no | 3 years | 0 | 0.95 |

Exam G is negative although its last exam is only 3 years after the baseline: no cancer is recorded, so it is negative by the assumption of the dataset. There are 3 x 4 = 12 pairs of a positive and a negative exam. Seven are ranked correctly. The pairs (D, C), (D, G), (E, G), and (F, G) are ranked incorrectly, because the negative exam has the higher risk. The pair (E, C) is tied.

```text
AUC = (7 + 0.5 * 1) / 12 = 0.625
```

### Relation to the reference implementations

The Mirai and Sybil reference implementations (functions `compute_auc_x_year_auc` and `compute_auc_at_followup`) compute a time-dependent AUC: they leave out exams without cancer and with less follow-up than the horizon. BIG-MRI leaves out no exam, because every baseline exam has a label at both horizons. The AUC is therefore the ordinary ROC AUC of the predicted risk against the binary label.

### Implementation

The AUC is computed with [`sklearn.metrics.roc_auc_score`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html), the same function that the Mirai and Sybil reference implementations call.

## Challenge score

The challenge score is the mean of the two AUCs:

```text
mean_auc = (auc_2y + auc_5y) / 2
```

For example, an AUC of 0.70 at 2 years and 0.625 at 5 years give a score of 0.6625.

## References

- Yala A, et al. Towards Robust Mammography-Based Models for Breast Cancer Risk. Science Translational Medicine, 2021. [doi:10.1126/scitranslmed.aba4373](https://www.science.org/doi/10.1126/scitranslmed.aba4373). Code: [yala/Mirai](https://github.com/yala/Mirai), function `compute_auc_x_year_auc` in `onconet/learn/utils.py`.
- Mikhael PG, et al. Sybil: A Validated Deep Learning Model to Predict Future Lung Cancer Risk From a Single Low-Dose Chest Computed Tomography. Journal of Clinical Oncology, 2023. Code: [reginabarzilaygroup/Sybil](https://github.com/reginabarzilaygroup/Sybil), function `compute_auc_at_followup` in `sybil/utils/metrics.py`.
- Hanley JA, McNeil BJ. The meaning and use of the area under a receiver operating characteristic (ROC) curve. Radiology, 1982;143(1):29-36.
