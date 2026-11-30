"""
STEP 3d - Hyperparameter tuning of the two finalists from 3c.

Finalists: Random Forest (val macro-F1 0.487) and Gradient Boosting (0.484).

Method: RandomizedSearchCV
  - tries N random combinations ("candidates") from a grid of settings
  - scores every candidate with the SAME 5-fold StratifiedGroupKFold as 3c
    (still training set only, patients never shared between folds)
  - scoring = macro-F1

Selection rule for the final model (decided BEFORE looking at results):
  highest validation macro-F1; if the two finalists are within 0.005 of each
  other (smaller than fold-to-fold noise), choose the one that overfits less
  (smaller train-validation gap).

Outputs: reports/tuning_results.csv, reports/best_params.json,
         figures/12_tuning_results.png
"""
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedGroupKFold

import config as C
from preprocessing import load_xy
from step3_train_compare import N_FOLDS, make_pipeline

TIE_MARGIN = 0.005

# Each entry: model with fixed settings, the settings to search, how many candidates to try.
# Names start with "model__" because the model sits in the pipeline step called "model".
SEARCHES = {
    "Gradient Boosting": {
        "model": HistGradientBoostingClassifier(class_weight="balanced", early_stopping=False,
                                                random_state=C.RANDOM_STATE),
        "space": {
            "model__learning_rate": [0.03, 0.05, 0.1, 0.2],   # size of each correction step
            "model__max_iter": [100, 200, 400],                # number of trees (boosting rounds)
            "model__max_leaf_nodes": [15, 31, 63],             # how complex each tree may be
            "model__min_samples_leaf": [20, 50, 100, 200],     # rows needed in every leaf
            "model__l2_regularization": [0.0, 0.1, 1.0],       # penalty against extreme values
        },
        "n_iter": 15,
        "default_f1": 0.484,
    },
    "Random Forest": {
        "model": RandomForestClassifier(class_weight="balanced_subsample", n_jobs=1,
                                        random_state=C.RANDOM_STATE),
        "space": {
            "model__n_estimators": [200, 300],                 # number of trees voting
            "model__max_depth": [None, 15, 25],                # max questions per tree
            "model__min_samples_leaf": [5, 10, 20, 50],        # rows needed in every leaf
            "model__max_features": ["sqrt", 0.5],              # features tried at each question
        },
        "n_iter": 6,
        "default_f1": 0.487,
    },
}


def plot_tuning(all_results, best):
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))
    colors = {"Gradient Boosting": "#257de0", "Random Forest": "#f47230"}

    # Left: every candidate tried, validation score; default as a line
    ax = axes[0]
    for i, (name, df) in enumerate(all_results.groupby("model_name", sort=False)):
        jitter = np.random.default_rng(0).uniform(-0.12, 0.12, len(df))
        ax.scatter(df["mean_test_score"], i + jitter, s=45, alpha=0.75, color=colors[name])
        ax.plot([SEARCHES[name]["default_f1"]] * 2, [i - 0.3, i + 0.3], color="#191919", lw=1.5, ls="--")
        b = df["mean_test_score"].max()
        ax.text(b + 0.001, i + 0.32, f"best {b:.3f}", fontsize=9, fontweight="bold")
    ax.set_yticks(range(len(SEARCHES)), list(all_results["model_name"].unique()))
    ax.set_xlabel("Validation macro-F1 (5-fold group CV)")
    ax.set_title("Every setting tried (dots) vs default settings (dashed)")
    ax.grid(axis="y", visible=False)

    # Right: best tuned candidate per model, train vs validation
    ax = axes[1]
    names = list(best)
    y = np.arange(len(names))
    for yi, n in zip(y, names):
        tr, va = best[n]["train_f1"], best[n]["val_f1"]
        ax.plot([va, tr], [yi, yi], color="#cccccc", lw=2, zorder=1)
        ax.scatter([va], [yi], s=80, color=colors[n], zorder=2)
        ax.scatter([tr], [yi], s=80, color="#9c9c9c", zorder=2)
        ax.text(tr + 0.01, yi, f"gap {tr - va:+.3f}", va="center", fontsize=9, color="#666666")
        ax.text(va - 0.01, yi + 0.18, f"val {va:.3f}", ha="right", fontsize=9)
    ax.set_yticks(y, names)
    ax.set_xlim(0.4, 1.05)
    ax.set_ylim(-0.6, len(names) - 0.4)
    ax.set_xlabel("Macro-F1   (colored = validation, grey = train)")
    ax.set_title("Best tuned setting: overfitting check")
    ax.grid(axis="y", visible=False)
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "12_tuning_results.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved figures/12_tuning_results.png")


def main():
    X, y, groups = load_xy(C.TRAIN_CSV)
    cv = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=C.RANDOM_STATE)

    frames, best = [], {}
    for name, s in SEARCHES.items():
        n_fits = s["n_iter"] * N_FOLDS
        print(f"=== Tuning {name}: {s['n_iter']} candidates x {N_FOLDS} folds = {n_fits} fits ===")
        t0 = time.time()
        search = RandomizedSearchCV(
            make_pipeline(s["model"]), param_distributions=s["space"], n_iter=s["n_iter"],
            scoring="f1_macro", cv=cv, n_jobs=-1, refit=False, return_train_score=True,
            random_state=C.RANDOM_STATE, verbose=1,
        )
        search.fit(X, y, groups=groups)
        print(f"    done in {(time.time() - t0) / 60:.1f} min")

        res = pd.DataFrame(search.cv_results_)
        res["model_name"] = name
        res["gap"] = res["mean_train_score"] - res["mean_test_score"]
        frames.append(res)

        i = search.best_index_
        best[name] = {
            "val_f1": float(res.loc[i, "mean_test_score"]),
            "val_std": float(res.loc[i, "std_test_score"]),
            "train_f1": float(res.loc[i, "mean_train_score"]),
            "default_val_f1": s["default_f1"],
            "params": {k.replace("model__", ""): v for k, v in search.best_params_.items()},
        }
        top = res.sort_values("mean_test_score", ascending=False).head(5)
        cols = [c for c in res.columns if c.startswith("param_")]
        print(top[cols + ["mean_test_score", "std_test_score", "mean_train_score", "gap"]]
              .rename(columns=lambda c: c.replace("param_model__", "")).round(4).to_string(index=False))
        print(f"    default {s['default_f1']:.3f} -> tuned {best[name]['val_f1']:.3f}\n")

    all_results = pd.concat(frames, ignore_index=True)
    keep = ["model_name"] + [c for c in all_results.columns if c.startswith("param_")] + \
           ["mean_test_score", "std_test_score", "mean_train_score", "gap", "mean_fit_time"]
    all_results[keep].sort_values("mean_test_score", ascending=False).round(4) \
        .to_csv(C.REPORT_DIR / "tuning_results.csv", index=False)

    # ---- Apply the selection rule ----
    gb, rf = best["Gradient Boosting"], best["Random Forest"]
    diff = rf["val_f1"] - gb["val_f1"]
    if abs(diff) < TIE_MARGIN:
        winner = min(best, key=lambda n: best[n]["train_f1"] - best[n]["val_f1"])
        reason = (f"Validation macro-F1 differs by only {abs(diff):.4f} (< {TIE_MARGIN}), "
                  f"so the model with the smaller train-validation gap was chosen.")
    else:
        winner = max(best, key=lambda n: best[n]["val_f1"])
        reason = f"Highest validation macro-F1 (difference {abs(diff):.4f} >= {TIE_MARGIN})."
    print(f"FINAL MODEL: {winner}\nReason: {reason}")

    out = {"final_model": winner, "reason": reason, "finalists": best}
    (C.REPORT_DIR / "best_params.json").write_text(json.dumps(out, indent=2, default=str))
    plot_tuning(all_results, best)


if __name__ == "__main__":
    main()
