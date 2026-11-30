"""
STEP 1 - Data cleaning and group-aware train/test split.

What this script does (each step is logged to reports/preprocessing_log.md):
  1. Load the raw Moorfields CSV.
  2. Remove rows with no target label (grouped_VA is NA).
  3. Remove rows where the OCT scan features are missing.
  4. Remove the few rows with missing demographics.
  5. Remove exact duplicate rows.
  5b. Remove failed OCT segmentations (retina volume implausibly small).
  6. Feature engineering: IsFirstTreatedEye = (Eye == FirstTreatedEye).
  7. Split by patient ID (GroupShuffleSplit): every visit of a patient (both
     eyes) goes either to TRAIN or to TEST, never both -> no data leakage.
  8. Save data/train.csv and data/test.csv plus a split summary.

Encoding / scaling is NOT done here. It is fitted on the training set only
inside the model pipeline (step 3), so the test set never influences it.
"""
import json

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

import config as C

log_lines = []


def log(msg=""):
    print(msg)
    log_lines.append(msg)


def snapshot(df, step):
    log(f"| {step} | {len(df):,} | {df[C.ID_COL].nunique():,} |")


def main():
    C.DATA_DIR.mkdir(exist_ok=True)
    C.REPORT_DIR.mkdir(exist_ok=True)

    log("# Preprocessing log\n")
    df = pd.read_csv(C.RAW_CSV)
    log(f"Raw file: `{C.RAW_CSV.name}`, {df.shape[0]:,} rows x {df.shape[1]} columns\n")

    log("## Missing values in the raw data\n")
    log("| Column | Missing | % |")
    log("|---|---|---|")
    for col, n in df.isna().sum().items():
        log(f"| {col} | {n:,} | {100 * n / len(df):.1f}% |")

    log("\n## Cleaning steps\n")
    log("| Step | Rows left | Patients (IDs) left |")
    log("|---|---|---|")
    snapshot(df, "0. Raw data")

    df = df.dropna(subset=[C.TARGET])
    snapshot(df, "1. Drop rows without grouped_VA (no label to learn from)")

    df = df.dropna(subset=C.OCT_FEATURES)
    snapshot(df, "2. Drop rows without OCT measurements (no scan that visit)")

    df = df.dropna(subset=["Gender", "FirstTreatedEye", C.AGE_COL])
    snapshot(df, "3. Drop rows with missing gender / first-treated eye / age")

    df = df.drop_duplicates()
    snapshot(df, "4. Drop exact duplicate rows")

    df = df[(df["Neurosensory"] >= C.MIN_NEUROSENSORY) & (df["RPE"] >= C.MIN_RPE)]
    snapshot(df, f"5. Drop failed segmentations (Neurosensory < {C.MIN_NEUROSENSORY:,} "
                 f"or RPE < {C.MIN_RPE:,} voxels; a normal retina is ~6M)")

    # Feature engineering: is this the eye that was treated first?
    df["IsFirstTreatedEye"] = (df["Eye"] == df["FirstTreatedEye"]).map({True: "Yes", False: "No"})
    df = df.drop(columns=["FirstTreatedEye"])
    log("\nFeature engineering: `FirstTreatedEye` replaced by `IsFirstTreatedEye` "
        "(Yes if this row's eye is the first treated eye). "
        "`ID` is kept only for grouping; it is NOT used as a model feature.")

    neg = (df[C.OCT_FEATURES] < 0).sum().sum()
    log(f"\nSanity check: negative voxel counts = {neg}")
    assert set(df[C.TARGET].unique()) == set(C.CLASS_ORDER)

    df.to_csv(C.CLEAN_CSV, index=False)

    # ---------- Group-aware split ----------
    log("\n## Train/test split (grouped by patient ID)\n")
    log("A random row-wise split would put visits of the same patient in both sets, "
        "letting the model memorise individual patients. `ID` identifies a patient "
        "(both eyes share it), so we use "
        f"`GroupShuffleSplit(test_size={C.TEST_SIZE}, random_state={C.RANDOM_STATE})` "
        "with `groups=ID`.\n")

    gss = GroupShuffleSplit(n_splits=1, test_size=C.TEST_SIZE, random_state=C.RANDOM_STATE)
    train_idx, test_idx = next(gss.split(df, df[C.TARGET], groups=df[C.ID_COL]))
    train, test = df.iloc[train_idx], df.iloc[test_idx]

    overlap = set(train[C.ID_COL]) & set(test[C.ID_COL])
    assert not overlap, "Leakage! A patient appears in both sets."

    log("| Set | Rows | Patients | % of rows |")
    log("|---|---|---|---|")
    for name, part in [("Train", train), ("Test", test)]:
        log(f"| {name} | {len(part):,} | {part[C.ID_COL].nunique():,} | {100 * len(part) / len(df):.1f}% |")
    log(f"\nPatients shared between train and test: **{len(overlap)}** (leakage check passed)\n")

    log("### Class distribution\n")
    log("| grouped_VA | Train rows | Train % | Test rows | Test % |")
    log("|---|---|---|---|---|")
    tr_c, te_c = train[C.TARGET].value_counts(), test[C.TARGET].value_counts()
    for cls in C.CLASS_ORDER:
        log(f"| {cls} | {tr_c[cls]:,} | {100 * tr_c[cls] / len(train):.1f}% "
            f"| {te_c[cls]:,} | {100 * te_c[cls] / len(test):.1f}% |")

    train.to_csv(C.TRAIN_CSV, index=False)
    test.to_csv(C.TEST_CSV, index=False)
    log(f"\nSaved: `data/train.csv`, `data/test.csv`, `data/clean_full.csv`")

    summary = {
        "train_rows": len(train), "test_rows": len(test),
        "train_eyes": int(train[C.ID_COL].nunique()), "test_eyes": int(test[C.ID_COL].nunique()),
        "overlapping_eyes": len(overlap),
        "train_class_counts": {k: int(tr_c[k]) for k in C.CLASS_ORDER},
        "test_class_counts": {k: int(te_c[k]) for k in C.CLASS_ORDER},
    }
    (C.REPORT_DIR / "split_summary.json").write_text(json.dumps(summary, indent=2))
    (C.REPORT_DIR / "preprocessing_log.md").write_text("\n".join(log_lines), encoding="utf-8")


if __name__ == "__main__":
    main()
