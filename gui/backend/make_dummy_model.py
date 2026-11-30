from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler


REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = REPO_ROOT / "data" / "train.csv"
OUTPUT_PATH = Path(__file__).resolve().parent / "models" / "dummy_model.joblib"

FEATURE_COLUMNS = [
    "Neurosensory",
    "RPE",
    "IRF",
    "SRF",
    "SHRM",
    "Drusenoid_PED",
    "Serous_PED",
    "Fibrovascular_PED",
    "DaysSinceBaseline",
    "Eye",
    "IsFirstTreatedEye",
    "Gender",
    "grouped_ethnicity",
    "grouped_age",
]
LOG_SCALED_COLUMNS = [
    "IRF",
    "SRF",
    "SHRM",
    "Drusenoid_PED",
    "Serous_PED",
    "Fibrovascular_PED",
]
CATEGORICAL_COLUMNS = ["Eye", "IsFirstTreatedEye", "Gender", "grouped_ethnicity"]


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Training data not found: {DATA_PATH}")

    training_data = pd.read_csv(DATA_PATH)
    missing_columns = set(FEATURE_COLUMNS + ["grouped_VA"]) - set(training_data.columns)
    if missing_columns:
        raise ValueError(f"Training data is missing columns: {', '.join(sorted(missing_columns))}")

    training_data = training_data.dropna(subset=FEATURE_COLUMNS + ["grouped_VA"])
    log_pipeline = Pipeline(
        [
            ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("scaler", StandardScaler()),
        ]
    )
    preprocessor = ColumnTransformer(
        [
            ("log_voxels", log_pipeline, LOG_SCALED_COLUMNS),
            ("scaled_numeric", StandardScaler(), ["Neurosensory", "RPE", "DaysSinceBaseline"]),
            ("categories", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLUMNS),
            (
                "age",
                OrdinalEncoder(categories=[["50-59", "60-69", "70-79", "ge80"]]),
                ["grouped_age"],
            ),
        ]
    )
    pipeline = Pipeline(
        [
            ("preprocessor", preprocessor),
            (
                "classifier",
                LogisticRegression(max_iter=1000, class_weight="balanced"),
            ),
        ]
    )
    pipeline.fit(training_data[FEATURE_COLUMNS], training_data["grouped_VA"])

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, OUTPUT_PATH)
    print(f"Saved placeholder model to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
