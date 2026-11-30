"""
STEP 3a - Preprocessing pipeline.

Turns the raw columns of train.csv / test.csv into a purely numeric matrix
that ML models can use. Every choice here comes from the EDA:

  Column group                       Transform                  Why (EDA figure)
  ---------------------------------  -------------------------  ------------------------------
  IRF, SRF, SHRM, 3 x PED (6 cols)   log1p -> StandardScaler    heavily right-skewed (fig 05)
  Neurosensory, RPE, Days            StandardScaler             already roughly symmetric
  Eye, IsFirstTreatedEye, Gender,    OneHotEncoder              categories with no order
    grouped_ethnicity
  grouped_age                        OrdinalEncoder 0..3        categories WITH an order (fig 08)

The preprocessor is fitted on the TRAINING data only (inside the model
pipeline), so means/std-devs from the test set never leak into training.

Run this file directly to see a before/after demo on 3 training rows.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (FunctionTransformer, OneHotEncoder,
                                   OrdinalEncoder, StandardScaler)

import config as C


def load_xy(path):
    """Read a CSV and split it into X (features), y (target), groups (patient IDs)."""
    df = pd.read_csv(path)
    X = df[C.ALL_FEATURES]          # only the 14 input columns; ID is NOT a feature
    y = df[C.TARGET]                # the label we want to predict
    groups = df[C.ID_COL]           # used only to keep each patient in one CV fold
    return X, y, groups


def build_preprocessor():
    """Return an UNFITTED ColumnTransformer. It learns its numbers when .fit() is called."""
    log_then_scale = Pipeline([
        ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scale", StandardScaler()),
    ])

    return ColumnTransformer(
        transformers=[
            ("lesions_log", log_then_scale, C.LOG_FEATURES),
            ("linear_scaled", StandardScaler(), C.LINEAR_FEATURES),
            ("categories", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
             C.CATEGORICAL_FEATURES),
            ("age_ordinal", OrdinalEncoder(categories=[C.AGE_ORDER]), [C.AGE_COL]),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


if __name__ == "__main__":
    pd.set_option("display.width", 200, "display.max_columns", 30)
    X_train, y_train, groups = load_xy(C.TRAIN_CSV)
    print(f"X_train shape: {X_train.shape}   (rows, input columns)")
    print(f"y_train shape: {y_train.shape}")
    print(f"distinct patients in train: {groups.nunique()}\n")

    sample = X_train.iloc[:3]
    print("BEFORE preprocessing (3 raw rows):")
    print(sample.T, "\n")

    pre = build_preprocessor()
    pre.fit(X_train)                       # learns means, std-devs, category lists
    out = pd.DataFrame(pre.transform(sample), columns=pre.get_feature_names_out())
    print(f"AFTER preprocessing: {out.shape[1]} numeric columns")
    print(out.T.round(3), "\n")

    scaler = pre.named_transformers_["lesions_log"].named_steps["scale"]
    print("What the scaler LEARNED from train (log1p space):")
    print(pd.DataFrame({"mean": scaler.mean_, "std": scaler.scale_}, index=C.LOG_FEATURES).round(3))
