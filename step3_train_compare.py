"""
STEP 3 - Train and compare classifiers with group-aware cross-validation.

3b (this version): cross-validation setup + metrics + two baselines
    - DummyClassifier      : always predicts the most common class (the "floor")
    - LogisticRegression   : simplest real model
3c will add more models to the MODELS dictionary below.

Only the TRAINING set is used here. The test set stays untouched until step 4.
"""
import time

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.pipeline import Pipeline

import config as C
from preprocessing import build_preprocessor, load_xy

N_FOLDS = 5

# Metrics we record for every fold
SCORING = {
    "accuracy": "accuracy",                    # % of rows predicted correctly
    "balanced_accuracy": "balanced_accuracy",  # average recall over the 4 classes
    "f1_macro": "f1_macro",                    # average F1 over the 4 classes (our main metric)
}


def make_pipeline(model):
    """Preprocessing + model in ONE object, so preprocessing is re-fitted inside each fold."""
    return Pipeline([("prep", build_preprocessor()), ("model", model)])


MODELS = {
    "Baseline (most frequent)": DummyClassifier(strategy="most_frequent"),
    "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
}


def show_folds(cv, X, y, groups):
    """Print what each CV fold looks like, proving no eye is in both parts."""
    print(f"{'fold':<5}{'train rows':>11}{'val rows':>10}{'train eyes':>12}{'val eyes':>10}{'shared eyes':>13}   val class %")
    for i, (tr, va) in enumerate(cv.split(X, y, groups), 1):
        shared = len(set(groups.iloc[tr]) & set(groups.iloc[va]))
        dist = y.iloc[va].value_counts(normalize=True).reindex(C.CLASS_ORDER).mul(100).round(0).astype(int).astype(object)
        print(f"{i:<5}{len(tr):>11,}{len(va):>10,}{groups.iloc[tr].nunique():>12,}"
              f"{groups.iloc[va].nunique():>10,}{shared:>13}   {dist.to_dict()}")
    print()


def main():
    X, y, groups = load_xy(C.TRAIN_CSV)
    cv = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=C.RANDOM_STATE)

    print(f"{N_FOLDS}-fold StratifiedGroupKFold on the TRAINING set only\n")
    show_folds(cv, X, y, groups)

    rows = []
    for name, model in MODELS.items():
        t0 = time.time()
        res = cross_validate(make_pipeline(model), X, y, groups=groups, cv=cv,
                             scoring=SCORING, return_train_score=True, n_jobs=-1)
        secs = time.time() - t0

        print(f"=== {name}  ({secs:.1f}s) ===")
        print("  macro-F1 per fold:", [round(float(s), 3) for s in res["test_f1_macro"]])
        row = {"model": name, "time_s": round(secs, 1)}
        for m in SCORING:
            val, trn = res[f"test_{m}"], res[f"train_{m}"]
            row[f"{m}_mean"], row[f"{m}_std"] = val.mean(), val.std()
            row[f"train_{m}"] = trn.mean()
            print(f"  {m:<18} val = {val.mean():.3f} +/- {val.std():.3f}    train = {trn.mean():.3f}")
        print()
        rows.append(row)

    results = pd.DataFrame(rows).sort_values("f1_macro_mean", ascending=False)
    C.REPORT_DIR.mkdir(exist_ok=True)
    results.round(4).to_csv(C.REPORT_DIR / "cv_results.csv", index=False)
    print(results[["model", "accuracy_mean", "balanced_accuracy_mean", "f1_macro_mean",
                   "f1_macro_std", "train_f1_macro", "time_s"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
