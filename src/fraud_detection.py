from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import RobustScaler
from xgboost import XGBClassifier

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REVIEW_COST = 5.0  # assumption: cost of manually reviewing one flagged transaction


# --------------------------------------------------------------------------- data
def make_synthetic(n: int = 150_000, seed: int = SEED) -> pd.DataFrame:
    """Demo data with the same schema/imbalance as the Kaggle set. Not real fraud."""
    rng = np.random.RandomState(seed)
    X, y = make_classification(n_samples=n, n_features=28, n_informative=12, n_redundant=6,
                               n_clusters_per_class=1, weights=[0.9983, 0.0017],
                               class_sep=1.6, flip_y=0, random_state=seed)
    df = pd.DataFrame(X, columns=[f"V{i}" for i in range(1, 29)])
    df["Amount"] = np.round(np.exp(rng.normal(3.5, 1.4, n)), 2)
    df["Time"] = np.sort(rng.randint(0, 172_800, n))
    df["Class"] = y
    return df[["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount", "Class"]]


def load_data(path: str | Path | None, synthetic: bool = False, n_synthetic: int = 150_000):
    if synthetic:
        return make_synthetic(n_synthetic), "synthetic"
    path = Path(path) if path else ROOT / "data" / "creditcard.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download creditcard.csv from "
            "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud and place it in data/, "
            "or pass --synthetic for a demo run.")
    return pd.read_csv(path), "kaggle"


# ------------------------------------------------------------------------- models
def make_prep() -> ColumnTransformer:
    """Scale the two skewed raw columns; V1..V28 are already PCA-scaled."""
    return ColumnTransformer([("scale", RobustScaler(), ["Time", "Amount"])],
                             remainder="passthrough",
                             verbose_feature_names_out=False).set_output(transform="pandas")


def build_models(y_train: pd.Series) -> dict:
    spw = float(np.sqrt((y_train == 0).sum() / max(y_train.sum(), 1)))  # damped class weight

    def pipe(clf, smote: bool = False) -> Pipeline:
        steps = [("prep", make_prep())]
        if smote:  # oversample minority to 10% of majority, only on each training fold
            steps.append(("smote", SMOTE(sampling_strategy=0.1, random_state=SEED)))
        steps.append(("clf", clf))
        return Pipeline(steps)

    def xgb(**kw):
        return XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
                             colsample_bytree=0.8, eval_metric="aucpr", n_jobs=-1,
                             random_state=SEED, **kw)

    def rf():
        return RandomForestClassifier(n_estimators=150, min_samples_leaf=2, n_jobs=-1,
                                      random_state=SEED,
                                      class_weight=None)

    return {
        "Logistic (baseline)": pipe(LogisticRegression(max_iter=2000)),
        "Logistic (class_weight)": pipe(LogisticRegression(max_iter=2000, class_weight="balanced")),
        "Random Forest (class_weight)": pipe(RandomForestClassifier(
            n_estimators=150, min_samples_leaf=2, class_weight="balanced_subsample",
            n_jobs=-1, random_state=SEED)),
        "Random Forest + SMOTE": pipe(rf(), smote=True),
        "XGBoost (scale_pos_weight)": pipe(xgb(scale_pos_weight=spw)),
        "XGBoost + SMOTE": pipe(xgb(), smote=True),
    }


# ---------------------------------------------------------------- cost / thresholds
def total_cost(y_true, pred, amount, review_cost: float) -> float:
    """Lost Amount on missed frauds + review_cost per false alarm."""
    y_true, pred, amount = map(np.asarray, (y_true, pred, amount))
    fn = (y_true == 1) & (pred == 0)
    fp = (y_true == 0) & (pred == 1)
    return float(amount[fn].sum() + review_cost * fp.sum())


def threshold_grid(proba: np.ndarray) -> np.ndarray:
    return np.unique(np.concatenate([np.linspace(0.005, 0.995, 199),
                                     np.quantile(proba, np.linspace(0.90, 1.0, 300))]))


def cost_curve(y_true, proba, amount, review_cost):
    grid = threshold_grid(proba)
    costs = np.array([total_cost(y_true, proba >= t, amount, review_cost) for t in grid])
    return grid, costs


def cost_threshold(y_true, proba, amount, review_cost):
    grid, costs = cost_curve(y_true, proba, amount, review_cost)
    i = int(np.argmin(costs))
    return float(grid[i]), float(costs[i])


def f1_threshold(y_true, proba) -> float:
    p, r, t = precision_recall_curve(y_true, proba)
    f1 = 2 * p * r / (p + r + 1e-12)
    return float(t[int(np.argmax(f1[:-1]))])


# --------------------------------------------------------------------- evaluation
def cross_validate(models: dict, X: pd.DataFrame, y: pd.Series, folds: int):
    """Manual CV loop so we get per-fold PR-AUC *and* out-of-fold probabilities."""
    skf = StratifiedKFold(folds, shuffle=True, random_state=SEED)
    oof = {n: np.zeros(len(y)) for n in models}
    scores = {n: [] for n in models}
    for k, (tr, va) in enumerate(skf.split(X, y), 1):
        for name, model in models.items():
            est = clone(model).fit(X.iloc[tr], y.iloc[tr])
            p = est.predict_proba(X.iloc[va])[:, 1]
            oof[name][va] = p
            scores[name].append(average_precision_score(y.iloc[va], p))
        print(f"  fold {k}/{folds} done")
    return oof, scores


def bootstrap_ci(y_true, proba, n_boot: int = 500, seed: int = SEED):
    rng = np.random.RandomState(seed)
    y_true = np.asarray(y_true)
    pos, neg = np.where(y_true == 1)[0], np.where(y_true == 0)[0]
    vals = []
    for _ in range(n_boot):  # resample frauds and legit separately to keep the ratio
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        vals.append(average_precision_score(y_true[idx], proba[idx]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def feature_importance(fitted_pipe: Pipeline, top: int = 10) -> pd.Series:
    names = fitted_pipe.named_steps["prep"].get_feature_names_out()
    clf = fitted_pipe.named_steps["clf"]
    vals = clf.feature_importances_ if hasattr(clf, "feature_importances_") else np.abs(clf.coef_[0])
    return pd.Series(vals, index=names).nlargest(top)[::-1]


# ------------------------------------------------------------------------ pipeline
def run_pipeline(df: pd.DataFrame, source: str = "kaggle", folds: int = 5,
                 review_cost: float = DEFAULT_REVIEW_COST, out_dir: Path | None = None,
                 model_dir: Path | None = None, n_boot: int = 500) -> dict:
    t0 = time.time()
    out_dir = Path(out_dir or ROOT / "results")
    model_dir = Path(model_dir or ROOT / "models")
    out_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    X, y = df.drop(columns="Class"), df["Class"]
    print(f"Data source: {source} | rows={len(df):,} | frauds={int(y.sum())} "
          f"({y.mean():.3%}) | review cost=${review_cost:.2f}")

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    X_tr, X_te = X_tr.reset_index(drop=True), X_te.reset_index(drop=True)
    y_tr, y_te = y_tr.reset_index(drop=True), y_te.reset_index(drop=True)
    amt_tr, amt_te = X_tr["Amount"].values, X_te["Amount"].values  # raw dollars

    # ---- cross-validation on the training portion
    models = build_models(y_tr)
    print(f"\nCross-validating {len(models)} models ({folds}-fold stratified)...")
    oof, scores = cross_validate(models, X_tr, y_tr, folds)

    cv_rows = []
    for name in models:
        t_cost, c_cost = cost_threshold(y_tr, oof[name], amt_tr, review_cost)
        cv_rows.append({"model": name,
                        "PR-AUC mean": float(np.mean(scores[name])),
                        "PR-AUC std": float(np.std(scores[name])),
                        "ROC-AUC (OOF)": float(roc_auc_score(y_tr, oof[name])),
                        "cost-opt threshold": t_cost, "OOF cost ($)": c_cost})
    cv = pd.DataFrame(cv_rows).set_index("model").sort_values("PR-AUC mean", ascending=False)
    print("\n=== Cross-validation (training portion) ===")
    print(cv.round(4).to_string())

    best_name = cv.index[0]
    no_model_train = float(amt_tr[y_tr.values == 1].sum())
    print(f"\nBest by CV PR-AUC: {best_name}")
    print(f"OOF cost with NO model: ${no_model_train:,.0f}")

    # ---- thresholds from out-of-fold predictions (no test data involved)
    thr_f1 = f1_threshold(y_tr, oof[best_name])
    thr_cost, _ = cost_threshold(y_tr, oof[best_name], amt_tr, review_cost)

    # ---- refit on all training data, score the test set once
    final = clone(models[best_name]).fit(X_tr, y_tr)
    proba = final.predict_proba(X_te)[:, 1]
    pr_auc = float(average_precision_score(y_te, proba))
    ci = bootstrap_ci(y_te, proba, n_boot)
    roc = float(roc_auc_score(y_te, proba))
    no_model_test = float(amt_te[y_te.values == 1].sum())

    test_rows = []
    for label, thr in [("Default 0.5", 0.5), ("F1-optimal", thr_f1), ("Cost-optimal", thr_cost)]:
        pred = (proba >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()
        test_rows.append({"threshold rule": label, "threshold": float(thr), "TP": int(tp),
                          "FN": int(fn), "FP": int(fp), "F1": float(f1_score(y_te, pred)),
                          "cost ($)": total_cost(y_te, pred, amt_te, review_cost)})
    test_tbl = pd.DataFrame(test_rows).set_index("threshold rule")
    print(f"\n=== Test set ({int(y_te.sum())} frauds): {best_name} ===")
    print(f"PR-AUC {pr_auc:.4f} (95% CI {ci[0]:.4f}-{ci[1]:.4f}) | ROC-AUC {roc:.4f}")
    print(f"Cost with NO model: ${no_model_test:,.0f}")
    print(test_tbl.round(4).to_string())
    print(f"Accuracy of 'always legit': {(y_te == 0).mean():.4%} (why accuracy is misleading)")

    # ---- plots
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
    for name in models:
        p, r, _ = precision_recall_curve(y_tr, oof[name])
        ax[0].plot(r, p, label=f"{name} ({average_precision_score(y_tr, oof[name]):.3f})")
    ax[0].set(xlabel="Recall", ylabel="Precision", title="Precision-Recall (out-of-fold, train)")
    ax[0].legend(fontsize=7, loc="lower left")
    grid, costs = cost_curve(y_tr, oof[best_name], amt_tr, review_cost)
    ax[1].plot(grid, costs)
    ax[1].axvline(thr_cost, ls="--", c="g", label=f"cost-optimal {thr_cost:.3f}")
    ax[1].axvline(thr_f1, ls=":", c="r", label=f"F1-optimal {thr_f1:.3f}")
    ax[1].axhline(no_model_train, ls="-.", c="gray", label="no model")
    ax[1].set(xlabel="Threshold", ylabel="Total cost ($)", title=f"Cost vs threshold: {best_name}",
              yscale="log")
    ax[1].legend(fontsize=8)
    imp = feature_importance(final)
    ax[2].barh(imp.index, imp.values)
    ax[2].set_title("Top 10 features")
    plt.tight_layout()
    plot_path = out_dir / "fraud_results.png"
    plt.savefig(plot_path, dpi=130)
    plt.close(fig)

    # ---- persist metrics + model
    metrics = {"data_source": source, "n_rows": int(len(df)), "n_frauds": int(y.sum()),
               "review_cost": review_cost, "folds": folds, "best_model": best_name,
               "cv": cv.reset_index().to_dict("records"),
               "test": {"PR-AUC": pr_auc, "PR-AUC 95% CI": list(ci), "ROC-AUC": roc,
                        "no_model_cost": no_model_test,
                        "thresholds": test_tbl.reset_index().to_dict("records")}}
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    md = [f"# Results ({source} data)\n",
          f"Rows: {len(df):,} | Frauds: {int(y.sum())} ({y.mean():.3%}) | "
          f"Review cost: ${review_cost:.2f} | {folds}-fold CV\n",
          "## Cross-validation (mean ± std PR-AUC)\n",
          "| Model | PR-AUC | ROC-AUC (OOF) | OOF cost ($) |", "|---|---|---|---|"]
    for name, r in cv.iterrows():
        md.append(f"| {name} | {r['PR-AUC mean']:.3f} ± {r['PR-AUC std']:.3f} | "
                  f"{r['ROC-AUC (OOF)']:.3f} | {r['OOF cost ($)']:,.0f} |")
    md += [f"\n## Test set: {best_name}\n",
           f"PR-AUC **{pr_auc:.3f}** (95% CI {ci[0]:.3f}-{ci[1]:.3f}), ROC-AUC {roc:.3f}. "
           f"Cost with no model: ${no_model_test:,.0f}.\n",
           "| Threshold rule | Thr | TP | FN | FP | F1 | Cost ($) |", "|---|---|---|---|---|---|---|"]
    for name, r in test_tbl.iterrows():
        md.append(f"| {name} | {r['threshold']:.3f} | {r['TP']} | {r['FN']} | {r['FP']} | "
                  f"{r['F1']:.3f} | {r['cost ($)']:,.0f} |")
    (out_dir / "results.md").write_text("\n".join(md) + "\n")

    joblib.dump({"pipeline": final, "threshold_cost": thr_cost, "threshold_f1": thr_f1,
                 "features": list(X.columns), "best_model": best_name,
                 "review_cost": review_cost, "data_source": source},
                model_dir / "fraud_model.joblib")
    print(f"\nSaved results to {out_dir} and model to {model_dir} "
          f"({time.time() - t0:.0f}s total)")
    return {"cv": cv, "test": test_tbl, "metrics": metrics, "plot": plot_path,
            "best_name": best_name, "model": final, "oof": oof, "y_train": y_tr}


def main():
    import matplotlib
    matplotlib.use("Agg")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--data", help="path to creditcard.csv (default: data/creditcard.csv)")
    ap.add_argument("--synthetic", action="store_true", help="use generated demo data")
    ap.add_argument("--n-synthetic", type=int, default=150_000)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--review-cost", type=float, default=DEFAULT_REVIEW_COST)
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--model-dir", default=str(ROOT / "models"))
    a = ap.parse_args()
    df, source = load_data(a.data, a.synthetic, a.n_synthetic)
    run_pipeline(df, source, a.folds, a.review_cost, a.out, a.model_dir)


if __name__ == "__main__":
    main()
