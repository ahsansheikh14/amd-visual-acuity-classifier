"""
STEP 2 - Exploratory Data Analysis.

Dataset-level plots (missing values, train-vs-test comparison) use the whole
dataset. Plots that relate features to the target use the TRAINING set only,
so no decision we make is influenced by the test set.

All figures are saved to figures/.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd

import config as C

# ---- Palette ----
# Ordered blue ramp for the 4 ordered VA classes (worse -> better vision)
VA_COLORS = dict(zip(C.CLASS_ORDER, ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]))
TRAIN_C, TEST_C = "#257de0", "#f47230"
NEUTRAL = "#9c9c9c"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
DIVERGING = LinearSegmentedColormap.from_list("bwr_soft", ["#1757ac", "#efefef", "#c62828"])

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
    "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.edgecolor": "#cccccc", "axes.labelcolor": TEXT2,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
})


def transformed(df, col):
    """Same transform the model uses: log1p for lesion volumes, unchanged otherwise."""
    return np.log1p(df[col]) if col in C.LOG_FEATURES else df[col]


def save(fig, name):
    fig.savefig(C.FIG_DIR / name)
    plt.close(fig)
    print("saved", name)


def fig_missing(raw):
    miss = raw.isna().mean().sort_values() * 100
    fig, ax = plt.subplots(figsize=(7, 5))
    colors = [TRAIN_C if v > 0 else NEUTRAL for v in miss.values]
    ax.barh(miss.index, miss.values, color=colors, height=0.6)
    for i, v in enumerate(miss.values):
        if v > 0.5:
            ax.text(v + 0.3, i, f"{v:.1f}%", va="center", color=TEXT, fontsize=9)
    ax.set_xlabel("% of rows missing")
    ax.set_title("Missing values in the raw dataset")
    ax.grid(axis="y", visible=False)
    save(fig, "01_missing_values.png")


def fig_class_distribution(clean):
    counts = clean[C.TARGET].value_counts().reindex(C.CLASS_ORDER)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.bar(counts.index, counts.values, color=[VA_COLORS[c] for c in counts.index], width=0.6)
    for i, v in enumerate(counts.values):
        ax.text(i, v + 600, f"{v:,}\n({100 * v / counts.sum():.1f}%)", ha="center", fontsize=9)
    ax.set_xlabel("grouped_VA (ETDRS letters; higher = better vision)")
    ax.set_ylabel("Number of visits")
    ax.set_title("Target class distribution (cleaned data) - imbalanced")
    ax.set_ylim(0, counts.max() * 1.18)
    ax.grid(axis="x", visible=False)
    save(fig, "02_class_distribution.png")


def fig_train_test(train, test):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), gridspec_kw={"width_ratios": [1, 1.6]})

    # (a) rows and patients in each set
    ax = axes[0]
    labels = ["Rows (visits)", "Patients (IDs)"]
    tr = [len(train), train[C.ID_COL].nunique()]
    te = [len(test), test[C.ID_COL].nunique()]
    x = np.arange(2)
    for k, (vals, col, name) in enumerate([(tr, TRAIN_C, "Train"), (te, TEST_C, "Test")]):
        ax.bar(x + (k - 0.5) * 0.36, vals, width=0.34, color=col, label=name)
        for xi, v in zip(x, vals):
            ax.text(xi + (k - 0.5) * 0.36, v, f"{v:,}", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x, labels)
    ax.set_yscale("log")
    ax.set_ylabel("Count (log scale)")
    ax.set_title("Train vs test size\n(split by patient ID, 0 shared patients)")
    ax.legend(frameon=False)
    ax.grid(axis="x", visible=False)

    # (b) class proportions in each set
    ax = axes[1]
    x = np.arange(len(C.CLASS_ORDER))
    for k, (df, col, name) in enumerate([(train, TRAIN_C, "Train"), (test, TEST_C, "Test")]):
        p = df[C.TARGET].value_counts(normalize=True).reindex(C.CLASS_ORDER) * 100
        ax.bar(x + (k - 0.5) * 0.36, p.values, width=0.34, color=col, label=name)
        for xi, v in zip(x, p.values):
            ax.text(xi + (k - 0.5) * 0.36, v + 0.6, f"{v:.1f}%", ha="center", fontsize=8.5)
    ax.set_xticks(x, C.CLASS_ORDER)
    ax.set_xlabel("grouped_VA")
    ax.set_ylabel("% of rows in set")
    ax.set_title("Class proportions are similar in train and test")
    ax.legend(frameon=False)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, "03_train_vs_test.png")


def fig_visits_per_eye(clean):
    v = clean.groupby(C.ID_COL).size()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(v, bins=40, color=TRAIN_C, edgecolor="white", linewidth=1)
    ax.axvline(v.median(), color=TEXT, ls="--", lw=1.2)
    ax.text(v.median() + 2, ax.get_ylim()[1] * 0.9, f"median = {v.median():.0f} visits", fontsize=9)
    ax.set_xlabel("Visits per patient (both eyes combined)")
    ax.set_ylabel("Number of patients")
    ax.set_title("Each patient has many visits -> rows are NOT independent\n(why a group-wise split is required)")
    ax.grid(axis="x", visible=False)
    save(fig, "04_visits_per_eye.png")


def fig_skew(train):
    fig, axes = plt.subplots(2, 8, figsize=(20, 5))
    for j, col in enumerate(C.OCT_FEATURES):
        axes[0, j].hist(train[col], bins=50, color=NEUTRAL, edgecolor="white", linewidth=0.5)
        axes[0, j].set_title(col, fontsize=10)
        axes[0, j].ticklabel_format(axis="x", style="sci", scilimits=(0, 0))
        is_log = col in C.LOG_FEATURES
        axes[1, j].hist(transformed(train, col), bins=50, color=TRAIN_C if is_log else NEUTRAL,
                        edgecolor="white", linewidth=0.5)
        axes[1, j].set_title("log1p" if is_log else "kept as-is (not skewed)", fontsize=8.5, color=TEXT2)
        if not is_log:
            axes[1, j].ticklabel_format(axis="x", style="sci", scilimits=(0, 0))
        axes[0, j].set_yticks([]); axes[1, j].set_yticks([])
    axes[0, 0].set_ylabel("raw voxels", fontsize=10)
    axes[1, 0].set_ylabel("after transform", fontsize=10)
    fig.suptitle("Lesion/fluid volumes are heavily right-skewed (top); log1p fixes them (bottom). "
                 "Neurosensory & RPE are already symmetric  [train set]",
                 fontweight="bold", y=1.02)
    fig.tight_layout()
    save(fig, "05_skewness_raw_vs_log.png")


def fig_boxplots(train):
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.5))
    for ax, col in zip(axes.ravel(), C.OCT_FEATURES):
        data = [transformed(train[train[C.TARGET] == c], col) for c in C.CLASS_ORDER]
        bp = ax.boxplot(data, patch_artist=True, widths=0.55, showfliers=False,
                        medianprops=dict(color="white", lw=2))
        for patch, c in zip(bp["boxes"], C.CLASS_ORDER):
            patch.set_facecolor(VA_COLORS[c]); patch.set_edgecolor(VA_COLORS[c])
        for el in ("whiskers", "caps"):
            for line in bp[el]:
                line.set_color(TEXT2)
        ax.set_xticks(range(1, 5), C.CLASS_ORDER, fontsize=8.5)
        ax.set_title(col)
        ax.set_ylabel("log1p(voxels)" if col in C.LOG_FEATURES else "voxels")
        ax.grid(axis="x", visible=False)
    fig.suptitle("Retinal biomarkers by VA group (train set, outliers hidden)\n"
                 "Fluid / scar features (SHRM, IRF, fvPED) are higher in worse-vision groups",
                 fontweight="bold")
    fig.tight_layout()
    save(fig, "06_features_by_VA_boxplots.png")


def fig_correlation(train):
    df = pd.DataFrame({col: transformed(train, col) for col in C.OCT_FEATURES})
    df["DaysSinceBaseline"] = train["DaysSinceBaseline"]
    df["VA (ordinal 0-3)"] = train[C.TARGET].map({c: i for i, c in enumerate(C.CLASS_ORDER)})
    corr = df.corr(method="spearman")
    fig, ax = plt.subplots(figsize=(9, 7.5))
    im = ax.imshow(corr, cmap=DIVERGING, vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(corr)), corr.columns)
    ax.grid(False)
    for i in range(len(corr)):
        for j in range(len(corr)):
            v = corr.iloc[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(v) > 0.55 else TEXT)
    fig.colorbar(im, ax=ax, fraction=0.04, label="Spearman correlation")
    ax.set_title("Feature correlation (train set, Spearman)")
    save(fig, "07_correlation_heatmap.png")
    return corr["VA (ordinal 0-3)"].drop("VA (ordinal 0-3)").sort_values()


def stacked_by(train, col, order, fname, title):
    tab = pd.crosstab(train[col], train[C.TARGET], normalize="index").reindex(index=order, columns=C.CLASS_ORDER) * 100
    n = train[col].value_counts().reindex(order)
    fig, ax = plt.subplots(figsize=(8, 0.75 * len(order) + 1.6))
    left = np.zeros(len(order))
    for c in C.CLASS_ORDER:
        ax.barh(range(len(order)), tab[c].values, left=left, color=VA_COLORS[c],
                edgecolor="white", linewidth=2, height=0.65, label=c)
        for i, (l, w) in enumerate(zip(left, tab[c].values)):
            if w > 6:
                ax.text(l + w / 2, i, f"{w:.0f}%", ha="center", va="center",
                        color="white" if c != "0-35" else TEXT, fontsize=8.5)
        left += tab[c].values
    ax.set_yticks(range(len(order)), [f"{o}  (n={n[o]:,})" for o in order])
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of visits")
    ax.grid(False)
    ax.invert_yaxis()
    ax.legend(ncol=4, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    ax.set_title(title + "   (legend: grouped_VA)", pad=30)
    save(fig, fname)


def fig_va_over_time(train):
    bins = [-np.inf, 0, 180, 365, 730, 1095, 1825, np.inf]
    labels = ["before 0", "0-6 mo", "6-12 mo", "1-2 yr", "2-3 yr", "3-5 yr", "5+ yr"]
    t = train.assign(period=pd.cut(train["DaysSinceBaseline"], bins=bins, labels=labels, right=False))
    stacked_by(t, "period", labels, "10_VA_over_treatment_time.png",
               "VA group by time since first injection (train set)")


def main():
    C.FIG_DIR.mkdir(exist_ok=True)
    raw = pd.read_csv(C.RAW_CSV)
    clean = pd.read_csv(C.CLEAN_CSV)
    train = pd.read_csv(C.TRAIN_CSV)
    test = pd.read_csv(C.TEST_CSV)

    fig_missing(raw)
    fig_class_distribution(clean)
    fig_train_test(train, test)
    fig_visits_per_eye(clean)
    fig_skew(train)
    fig_boxplots(train)
    target_corr = fig_correlation(train)
    stacked_by(train, C.AGE_COL, C.AGE_ORDER, "08_VA_by_age.png", "VA group by age group (train set)")
    stacked_by(train, "grouped_ethnicity", ["White", "Asian", "Black", "Other or unknown"],
               "09_VA_by_ethnicity.png", "VA group by ethnicity (train set)")
    fig_va_over_time(train)

    # Text summary for the report
    lines = ["# EDA summary (train set)\n", "## Descriptive statistics of OCT features (raw voxels)\n",
             train[C.NUMERIC_FEATURES].describe().T.round(1).to_markdown(),
             "\n\n## Skewness (raw vs log1p)\n",
             pd.DataFrame({"raw": train[C.OCT_FEATURES].skew(),
                           "log1p": np.log1p(train[C.OCT_FEATURES]).skew(),
                           "used by model": ["log1p" if c in C.LOG_FEATURES else "raw (scaled)"
                                             for c in C.OCT_FEATURES]}).round(2).to_markdown(),
             "\n\n## Spearman correlation of each feature with VA (0 = worst, 3 = best)\n",
             target_corr.round(3).to_frame("rho").to_markdown()]
    (C.REPORT_DIR / "eda_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
