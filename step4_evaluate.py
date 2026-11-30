"""
STEP 3e / 4 - Final model: train on the full training set, evaluate ONCE on the test set.

1. Read the winner + its tuned settings from reports/best_params.json (step 3d).
2. Fit the full pipeline (preprocessing + model) on ALL training rows.
3. Open the locked test set (643 patients never seen before) and score it once.
4. Visualise: confusion matrix, per-class metrics, ROC curves, feature importance.
5. Save models/best_model.joblib for the GUI.

The test set is used ONLY here, after every modelling decision has been made.
"""
import json
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, auc, balanced_accuracy_score,
                             classification_report, confusion_matrix, f1_score,
                             precision_recall_fscore_support, roc_curve)
from sklearn.preprocessing import label_binarize

import config as C
from preprocessing import load_xy
from step3_train_compare import make_pipeline

VA_COLORS = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cce3fd", "#519ced", "#1757ac", "#0e3d7e"])


def build_final_model():
    info = json.loads((C.REPORT_DIR / "best_params.json").read_text())
    name = info["final_model"]
    params = info["finalists"][name]["params"]
    if name == "Gradient Boosting":
        model = HistGradientBoostingClassifier(class_weight="balanced", early_stopping=False,
                                               random_state=C.RANDOM_STATE, **params)
    else:
        model = RandomForestClassifier(class_weight="balanced_subsample", n_jobs=-1,
                                       random_state=C.RANDOM_STATE, **params)
    return name, params, make_pipeline(model)


def scores(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "f1_macro": f1_score(y_true, y_pred, average="macro"),
    }


def within_one_class(y_true, y_pred):
    """Share of predictions that are the right class OR a neighbouring class."""
    idx = {c: i for i, c in enumerate(C.CLASS_ORDER)}
    t = np.array([idx[v] for v in y_true]); p = np.array([idx[v] for v in y_pred])
    return float(np.mean(np.abs(t - p) <= 1))


def bootstrap_ci_by_eye(y_true, y_pred, groups, n=500, seed=0):
    """95% interval for test macro-F1, resampling whole PATIENTS (not rows)."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"t": y_true.values, "p": y_pred, "g": groups.values})
    by_patient = {g: d for g, d in df.groupby("g")}
    patients = np.array(list(by_patient))
    vals = []
    for _ in range(n):
        sample = pd.concat([by_patient[g] for g in rng.choice(patients, len(patients), replace=True)])
        vals.append(f1_score(sample["t"], sample["p"], average="macro"))
    return np.percentile(vals, [2.5, 97.5])


# ---------------- figures ----------------
def fig_confusion(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred, labels=C.CLASS_ORDER)
    cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    for ax, data, title, fmt in [
        (axes[0], cm, "Counts", lambda v: f"{v:,}"),
        (axes[1], cm_pct, "Row % (= recall of each true class)", lambda v: f"{v:.0f}%"),
    ]:
        ax.imshow(data, cmap=BLUES, vmin=0)
        for i in range(4):
            for j in range(4):
                v = data[i, j]
                dark = v > data.max() * 0.55
                ax.text(j, i, fmt(v), ha="center", va="center", fontsize=11,
                        fontweight="bold" if i == j else "normal",
                        color="white" if dark else "#191919")
        ax.set_xticks(range(4), C.CLASS_ORDER); ax.set_yticks(range(4), C.CLASS_ORDER)
        ax.set_xlabel("Predicted VA group"); ax.set_ylabel("True VA group")
        ax.set_title(title)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.suptitle("Confusion matrix on the TEST set (643 unseen patients). Diagonal = correct",
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "13_confusion_matrix.png", dpi=150, bbox_inches="tight"); plt.close(fig)


def fig_per_class(y_true, y_pred):
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=C.CLASS_ORDER)
    x = np.arange(4); w = 0.26
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for k, (vals, label, col) in enumerate([(p, "Precision", "#9c9c9c"), (r, "Recall", "#f47230"),
                                            (f, "F1", "#257de0")]):
        ax.bar(x + (k - 1) * w, vals, width=w * 0.92, color=col, label=label)
        for xi, v in zip(x, vals):
            ax.text(xi + (k - 1) * w, v + 0.01, f"{v:.2f}", ha="center", fontsize=8.5)
    ax.set_xticks(x, [f"{c}\n(n={n:,})" for c, n in zip(C.CLASS_ORDER, s)])
    ax.set_ylim(0, 1); ax.set_ylabel("Score")
    ax.set_title("Per-class performance on the test set")
    ax.legend(frameon=False, ncol=3, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", color="#e6e6e6"); ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "14_per_class_metrics.png", dpi=150, bbox_inches="tight"); plt.close(fig)


def fig_roc(y_true, proba, classes):
    Y = label_binarize(y_true, classes=classes)
    fig, ax = plt.subplots(figsize=(6.5, 6))
    aucs = {}
    for c in C.CLASS_ORDER:
        j = list(classes).index(c)
        fpr, tpr, _ = roc_curve(Y[:, j], proba[:, j])
        aucs[c] = auc(fpr, tpr)
        ax.plot(fpr, tpr, lw=2, color=VA_COLORS[C.CLASS_ORDER.index(c)], label=f"{c}  (AUC = {aucs[c]:.3f})")
    ax.plot([0, 1], [0, 1], ls="--", color="#9c9c9c", lw=1, label="random guess (AUC = 0.5)")
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate (recall)")
    ax.set_title("ROC curves, one class vs the rest (test set)")
    ax.legend(frameon=False, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False); ax.grid(color="#e6e6e6")
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "15_roc_curves.png", dpi=150, bbox_inches="tight"); plt.close(fig)
    return aucs


def fig_importance(pipe, X_test, y_test):
    r = permutation_importance(pipe, X_test, y_test, scoring="f1_macro", n_repeats=5,
                               random_state=C.RANDOM_STATE, n_jobs=-1)
    imp = pd.DataFrame({"feature": X_test.columns, "mean": r.importances_mean, "std": r.importances_std}) \
        .sort_values("mean")
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.barh(imp["feature"], imp["mean"], xerr=imp["std"], color="#257de0", height=0.6,
            error_kw=dict(ecolor="#191919", lw=0.8, capsize=2))
    for i, v in enumerate(imp["mean"]):
        ax.text(max(v, 0) + 0.003, i, f"{v:.3f}", va="center", fontsize=8.5)
    ax.set_xlabel("Drop in test macro-F1 when the feature is shuffled")
    ax.set_title("Permutation feature importance (test set)")
    ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="x", color="#e6e6e6"); ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "16_feature_importance.png", dpi=150, bbox_inches="tight"); plt.close(fig)
    return imp.sort_values("mean", ascending=False)


def main():
    X_train, y_train, _ = load_xy(C.TRAIN_CSV)
    X_test, y_test, g_test = load_xy(C.TEST_CSV)

    name, params, pipe = build_final_model()
    print(f"Final model: {name}\nSettings: {params}\n")

    t0 = time.time()
    pipe.fit(X_train, y_train)                  # learn from ALL 92k training rows
    print(f"Trained on {len(X_train):,} rows in {time.time() - t0:.1f}s")

    # ---- the one and only look at the test set ----
    y_pred = pipe.predict(X_test)
    proba = pipe.predict_proba(X_test)
    test = scores(y_test, y_pred)
    test["within_one_class"] = within_one_class(y_test, y_pred)
    lo, hi = bootstrap_ci_by_eye(y_test, y_pred, g_test)

    base = make_pipeline(DummyClassifier(strategy="most_frequent")).fit(X_train, y_train)
    base_scores = scores(y_test, base.predict(X_test))

    cv_f1 = json.loads((C.REPORT_DIR / "best_params.json").read_text())["finalists"][name]["val_f1"]
    train_scores = scores(y_train, pipe.predict(X_train))

    print(f"\nTEST set: {len(X_test):,} rows from {g_test.nunique()} patients never seen in training\n")
    print(f"{'metric':<20}{'train':>8}{'CV (3d)':>9}{'TEST':>8}{'baseline':>10}")
    for m in ["accuracy", "balanced_accuracy", "f1_macro"]:
        cv = f"{cv_f1:.3f}" if m == "f1_macro" else "-"
        print(f"{m:<20}{train_scores[m]:>8.3f}{cv:>9}{test[m]:>8.3f}{base_scores[m]:>10.3f}")
    print(f"{'within one class':<20}{'':>8}{'':>9}{test['within_one_class']:>8.3f}")
    print(f"\n95% CI of test macro-F1 (bootstrap over patients): {lo:.3f} - {hi:.3f}\n")

    report = classification_report(y_test, y_pred, labels=C.CLASS_ORDER, digits=3)
    print(report)

    fig_confusion(y_test, y_pred)
    fig_per_class(y_test, y_pred)
    aucs = fig_roc(y_test, proba, pipe.classes_)
    print("ROC AUC per class:", {k: round(v, 3) for k, v in aucs.items()})
    print("\nComputing permutation importance...")
    imp = fig_importance(pipe, X_test, y_test)
    print(imp.round(4).to_string(index=False))

    # ---- save the model for the GUI ----
    C.MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(pipe, C.MODEL_DIR / "best_model.joblib")
    meta = {"model": name, "params": params, "features": C.ALL_FEATURES,
            "classes": list(pipe.classes_), "test_metrics": test,
            "test_f1_macro_95ci": [lo, hi], "roc_auc": aucs, "cv_f1_macro": cv_f1}
    (C.MODEL_DIR / "model_info.json").write_text(json.dumps(meta, indent=2, default=float))

    # ---- markdown summary for the report ----
    md = [f"# Final test-set results\n", f"Model: **{name}**, settings `{params}`\n",
          f"Trained on {len(X_train):,} rows / {X_train.shape[1]} features; tested on "
          f"{len(X_test):,} rows from {g_test.nunique()} unseen patients.\n",
          "| Metric | Train | CV (3d) | **Test** | Baseline |", "|---|---|---|---|---|"]
    for m in ["accuracy", "balanced_accuracy", "f1_macro"]:
        md.append(f"| {m} | {train_scores[m]:.3f} | {cv_f1:.3f} | **{test[m]:.3f}** | {base_scores[m]:.3f} |"
                  if m == "f1_macro" else
                  f"| {m} | {train_scores[m]:.3f} | - | **{test[m]:.3f}** | {base_scores[m]:.3f} |")
    md += [f"| within one class | | | **{test['within_one_class']:.3f}** | |",
           f"\n95% CI of test macro-F1 (bootstrap over patients): **{lo:.3f} - {hi:.3f}**\n",
           "## Classification report\n", "```", report, "```",
           "\n## ROC AUC (one-vs-rest)\n", *[f"- {k}: {v:.3f}" for k, v in aucs.items()],
           "\n## Permutation importance (drop in macro-F1)\n", imp.round(4).to_markdown(index=False)]
    (C.REPORT_DIR / "test_results.md").write_text("\n".join(md), encoding="utf-8")
    print("\nSaved models/best_model.joblib, models/model_info.json, reports/test_results.md, figures 13-16")


if __name__ == "__main__":
    main()
