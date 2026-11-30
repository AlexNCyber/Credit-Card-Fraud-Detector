# Results (kaggle data)

Rows: 284,807 | Frauds: 492 (0.173%) | Review cost: $5.00 | 5-fold CV

## Cross-validation (mean ± std PR-AUC)

| Model | PR-AUC | ROC-AUC (OOF) | OOF cost ($) |
|---|---|---|---|
| XGBoost (scale_pos_weight) | 0.849 ± 0.017 | 0.983 | 12,573 |
| Random Forest + SMOTE | 0.848 ± 0.021 | 0.980 | 10,635 |
| Random Forest (class_weight) | 0.843 ± 0.020 | 0.952 | 12,751 |
| XGBoost + SMOTE | 0.840 ± 0.018 | 0.980 | 12,339 |
| Logistic (baseline) | 0.762 ± 0.043 | 0.979 | 13,862 |
| Logistic (class_weight) | 0.748 ± 0.050 | 0.982 | 13,488 |

## Test set: XGBoost (scale_pos_weight)

PR-AUC **0.870** (95% CI 0.811-0.927), ROC-AUC 0.978. Cost with no model: $10,645.

| Threshold rule | Thr | TP | FN | FP | F1 | Cost ($) |
|---|---|---|---|---|---|---|
| Default 0.5 | 0.500 | 83.0 | 15.0 | 17.0 | 0.838 | 2,017 |
| F1-optimal | 0.736 | 81.0 | 17.0 | 13.0 | 0.844 | 2,201 |
| Cost-optimal | 0.054 | 88.0 | 10.0 | 123.0 | 0.570 | 2,438 |
