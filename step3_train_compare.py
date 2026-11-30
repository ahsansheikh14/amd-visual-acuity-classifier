"""
STEP 3 - Train and compare classifiers with group-aware cross-validation.

3b: cross-validation setup + metrics + two baselines
    - DummyClassifier      : always predicts the most common class (the "floor")
    - LogisticRegression   : simplest real model (straight-line boundaries)
3c: four more flexible models, same CV, same metrics -> fair comparison
    - KNN, Decision Tree, Random Forest, Histogram Gradient Boosting
    Results -> reports/cv_results.csv and figures/11_model_comparison.png

Only the TRAINING set is used here. The test set stays untouched until step 4.
"""
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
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
    # Looks at the 25 most similar training rows and takes a majority vote
    "KNN (k=25)": KNeighborsClassifier(n_neighbors=25),
    # One tree of yes/no questions; depth and leaf size limited so it can't memorise
    "Decision Tree": DecisionTreeClassifier(max_depth=10, min_samples_leaf=50,
                                            class_weight="balanced", random_state=C.RANDOM_STATE),
    # 200 different trees, each on a random sample of rows/features, then vote
    "Random Forest": RandomForestClassifier(n_estimators=200, min_samples_leaf=20,
                                            class_weight="balanced_subsample",
                                            n_jobs=1, random_state=C.RANDOM_STATE),
    # Trees built one after another, each fixing the mistakes of the previous ones
    "Gradient Boosting": HistGradientBoostingClassifier(class_weight="balanced",
                                                        random_state=C.RANDOM_STATE),
}


def show_folds(cv, X, y, groups):
    """Print what each CV fold looks like, proving no patient is in both parts."""
    print(f"{'fold':<5}{'train rows':>11}{'val rows':>10}{'train pts':>12}{'val pts':>10}{'shared pts':>13}   val class %")
    for i, (tr, va) in enumerate(cv.split(X, y, groups), 1):
        shared = len(set(groups.iloc[tr]) & set(groups.iloc[va]))
        dist = y.iloc[va].value_counts(normalize=True).reindex(C.CLASS_ORDER).mul(100).round(0).astype(int).astype(object)
        print(f"{i:<5}{len(tr):>11,}{len(va):>10,}{groups.iloc[tr].nunique():>12,}"
              f"{groups.iloc[va].nunique():>10,}{shared:>13}   {dist.to_dict()}")
    print()


def plot_comparison(results):
    """Left: validation scores per model. Right: train vs validation macro-F1 (overfitting check)."""
    r = results.sort_values("f1_macro_mean")          # best model at the top
    y = np.arange(len(r))
    fig, axes = plt.subplots(1, 2, figsize=(14, 0.6 * len(r) + 2.2), sharey=True)

    ax = axes[0]
    metrics = [("accuracy", "Accuracy", "#9c9c9c"),
               ("balanced_accuracy", "Balanced accuracy", "#f47230"),
               ("f1_macro", "Macro-F1 (main metric)", "#257de0")]
    h = 0.26
    for k, (m, label, col) in enumerate(metrics):
        ax.barh(y + (k - 1) * h, r[f"{m}_mean"], height=h * 0.92, xerr=r[f"{m}_std"],
                color=col, label=label, error_kw=dict(ecolor="#191919", lw=0.8, capsize=2))
    for yi, v in zip(y, r["f1_macro_mean"]):
        ax.text(v + 0.012, yi + h, f"{v:.3f}", va="center", fontsize=8.5, fontweight="bold")
    ax.set_yticks(y, r["model"])
    ax.set_xlim(0, 0.8)
    ax.set_xlabel("Score on validation folds (mean +/- std, 5-fold group CV)")
    ax.set_title("Model comparison (training set, cross-validated)")
    ax.legend(frameon=False, loc="lower right", fontsize=8.5)
    ax.grid(axis="y", visible=False)

    ax = axes[1]
    for yi, tr, va in zip(y, r["train_f1_macro"], r["f1_macro_mean"]):
        ax.plot([va, tr], [yi, yi], color="#cccccc", lw=2, zorder=1)
        ax.text(tr + 0.015, yi, f"gap {tr - va:+.3f}", va="center", fontsize=8.5, color="#666666")
    ax.scatter(r["f1_macro_mean"], y, s=70, color="#257de0", label="Validation", zorder=2)
    ax.scatter(r["train_f1_macro"], y, s=70, color="#9c9c9c", label="Train", zorder=2)
    ax.set_xlim(0, 1.15)
    ax.set_xlabel("Macro-F1")
    ax.set_title("Overfitting check: train vs validation")
    ax.legend(frameon=False, loc="lower right", fontsize=8.5)
    ax.grid(axis="y", visible=False)
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    C.FIG_DIR.mkdir(exist_ok=True)
    fig.savefig(C.FIG_DIR / "11_model_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print()
    print("saved figures/11_model_comparison.png")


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
    plot_comparison(results)


if __name__ == "__main__":
    main()
