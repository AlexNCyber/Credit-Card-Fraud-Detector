# Credit Card Fraud Detection (Imbalanced Classification)

Train and compare classifiers that spot fraudulent card transactions when fraud is ~0.17% of the data, and choose the decision threshold by **business cost** rather than a default 0.5.

## Highlights

- **Right metrics for rare events:** PR-AUC, precision/recall and cost, not accuracy (predicting "legit" every time scores 99.8%).
- **No leakage:** a stratified hold-out test set is touched once; scaling and SMOTE run *inside* each CV fold.
- **Six models compared** with 5-fold stratified CV (mean ± std): logistic regression (baseline / class-weighted), random forest (class-weighted / + SMOTE), XGBoost (`scale_pos_weight` / + SMOTE).
- **Cost-based threshold:** a missed fraud costs the transaction `Amount`; a false alarm costs a flat review fee. The threshold that minimises total cost is picked from out-of-fold predictions and compared with the F1-optimal and default thresholds.
- **Uncertainty:** bootstrap 95% confidence interval on test PR-AUC (there are only ~100 frauds in the test split).
- **Reusable:** trained model saved with `joblib`, plus a `predict.py` script to score new transactions.

## Dataset

[Credit Card Fraud Detection (Kaggle, ULB)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud): 284,807 European card transactions over two days, 492 frauds (0.172%). Features `V1`-`V28` are PCA components (anonymised); `Time` and `Amount` are raw.

Download `creditcard.csv` and place it at `data/creditcard.csv`. It is git-ignored (~150 MB).

## Quick start

```bash
git clone <your-repo-url> && cd credit-card-fraud-detection
pip install -r requirements.txt

python src/fraud_detection.py                 # trains, evaluates, saves results/ and models/
python src/fraud_detection.py --review-cost 10 --folds 5
python src/predict.py path/to/new_transactions.csv
```

No dataset yet? `python src/fraud_detection.py --synthetic` runs on generated demo data to check the code works. **Do not report synthetic numbers as results.**

The walkthrough notebook is in `notebooks/fraud_detection_walkthrough.ipynb`.

## Project structure

```
├── data/                  # put creditcard.csv here (git-ignored)
├── models/                # saved model (git-ignored)
├── notebooks/             # step-by-step walkthrough
├── results/               # plots + metrics.json + results.md (generated)
├── src/
│   ├── fraud_detection.py # training / evaluation pipeline
│   └── predict.py         # score new transactions
└── requirements.txt
```

## Method

1. **Split:** 80/20 stratified train/test.
2. **Model selection:** 5-fold stratified CV on the training set; rank by mean PR-AUC.
3. **Imbalance handling:** class weights, damped `scale_pos_weight`, and SMOTE (minority raised to 10% of majority) applied only to training folds.
4. **Thresholds:** chosen from out-of-fold predictions of the best model: F1-optimal and cost-optimal.
5. **Final evaluation:** refit on all training data, score the test set once, bootstrap the PR-AUC CI.

### Cost model (assumption, edit to fit your business)

| Outcome | Cost |
|---|---|
| Missed fraud (false negative) | the transaction `Amount` (money lost) |
| False alarm (false positive) | `--review-cost` (default $5, manual review / customer friction) |

The $5 figure is an illustrative assumption, not an industry benchmark. Results depend on it, so re-run with your own number.

## Results
# Results (kaggle data)

Rows: 284,807 | Frauds: 492 (0.173%) | Review cost: $5.00 | 5-fold CV

## Cross-validation (mean � std PR-AUC)

| Model | PR-AUC | ROC-AUC (OOF) | OOF cost ($) |
|---|---|---|---|
| XGBoost (scale_pos_weight) | 0.849 � 0.017 | 0.983 | 12,573 |
| Random Forest + SMOTE | 0.848 � 0.021 | 0.980 | 10,635 |
| Random Forest (class_weight) | 0.843 � 0.020 | 0.952 | 12,751 |
| XGBoost + SMOTE | 0.840 � 0.018 | 0.980 | 12,339 |
| Logistic (baseline) | 0.762 � 0.043 | 0.979 | 13,862 |
| Logistic (class_weight) | 0.748 � 0.050 | 0.982 | 13,488 |

## Test set: XGBoost (scale_pos_weight)

PR-AUC **0.870** (95% CI 0.811-0.927), ROC-AUC 0.978. Cost with no model: $10,645.

| Threshold rule | Thr | TP | FN | FP | F1 | Cost ($) |
|---|---|---|---|---|---|---|
| Default 0.5 | 0.500 | 83.0 | 15.0 | 17.0 | 0.838 | 2,017 |
| F1-optimal | 0.736 | 81.0 | 17.0 | 13.0 | 0.844 | 2,201 |
| Cost-optimal | 0.054 | 88.0 | 10.0 | 123.0 | 0.570 | 2,438 |

![alt text](results/fraud_results.png)


## Limitations

- Features are anonymised PCA components, so feature importances are not interpretable in business terms.
- Only ~492 frauds exist, so test-set metrics are noisy; rely on the CV figures and the bootstrap interval.
- Fraud patterns drift over time; the data covers only two days and a random split ignores that. A time-based split would be a more realistic evaluation.
- The cost model is simplified (flat review fee, no customer-experience or chargeback costs).

## Ideas for extension

- Time-based train/test split and drift monitoring
- Probability calibration (isotonic / Platt) before thresholding
- Hyperparameter search (Optuna) optimising cost directly
- SHAP explanations for flagged transactions

## License

MIT
