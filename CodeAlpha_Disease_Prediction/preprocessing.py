"""
preprocessing.py
----------------
Data loading, cleaning, encoding, scaling, and stratified splitting
for the three UCI Machine Learning Repository disease datasets:
1. Early Stage Diabetes Risk Prediction (UCI ID: 529)
2. Heart Disease - Cleveland (UCI ID: 45)
3. Breast Cancer Wisconsin (Diagnostic) (UCI ID: 17)

Key Machine Learning Best Practices Applied:
- Remove exact duplicate rows BEFORE splitting so identical records cannot
  leak across both training and test sets.
- Fit all imputers, encoders, and scalers ONLY on training data inside a
  scikit-learn ColumnTransformer / Pipeline to prevent data leakage.
- Use stratified train-test splitting (random_state=42) to preserve the
  class distribution in both training and test sets.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

# Fixed random seed for reproducibility across splits, cross-validation, and models
RANDOM_STATE: int = 42
TEST_SIZE: float = 0.20

BASE_DIR = Path(__file__).resolve().parent
DATASETS_DIR = BASE_DIR / "datasets"


@dataclass(frozen=True)
class DiseaseConfig:
    """Configuration describing one disease dataset and its preprocessing schema."""

    key: str
    display_name: str
    uci_id: int
    uci_name: str
    source_url: str
    csv_filename: str
    target_col: str
    positive_label_name: str
    negative_label_name: str
    drop_cols: tuple[str, ...]
    numeric_cols: tuple[str, ...]
    binary_cols: tuple[str, ...]
    categorical_cols: tuple[str, ...]
    ordinal_categories: dict[str, list[str]]
    description: str


DISEASE_CONFIGS: dict[str, DiseaseConfig] = {
    "diabetes": DiseaseConfig(
        key="diabetes",
        display_name="Diabetes (Early Stage Risk)",
        uci_id=529,
        uci_name="Early Stage Diabetes Risk Prediction",
        source_url="https://archive.ics.uci.edu/dataset/529/early+stage+diabetes+risk+prediction+dataset",
        csv_filename="diabetes.csv",
        target_col="class",
        positive_label_name="Positive (High Risk)",
        negative_label_name="Negative (Low Risk)",
        drop_cols=(),
        numeric_cols=("age",),
        binary_cols=(),
        categorical_cols=(
            "gender",
            "polyuria",
            "polydipsia",
            "sudden_weight_loss",
            "weakness",
            "polyphagia",
            "genital_thrush",
            "visual_blurring",
            "itching",
            "irritability",
            "delayed_healing",
            "partial_paresis",
            "muscle_stiffness",
            "alopecia",
            "obesity",
        ),
        ordinal_categories={
            "gender": ["Female", "Male"],
            "polyuria": ["No", "Yes"],
            "polydipsia": ["No", "Yes"],
            "sudden_weight_loss": ["No", "Yes"],
            "weakness": ["No", "Yes"],
            "polyphagia": ["No", "Yes"],
            "genital_thrush": ["No", "Yes"],
            "visual_blurring": ["No", "Yes"],
            "itching": ["No", "Yes"],
            "irritability": ["No", "Yes"],
            "delayed_healing": ["No", "Yes"],
            "partial_paresis": ["No", "Yes"],
            "muscle_stiffness": ["No", "Yes"],
            "alopecia": ["No", "Yes"],
            "obesity": ["No", "Yes"],
        },
        description=(
            "Symptom-based questionnaire dataset from Sylhet Diabetes Hospital, Bangladesh, "
            "predicting early-stage diabetes risk from age, gender, and 14 clinical symptoms."
        ),
    ),
    "heart_disease": DiseaseConfig(
        key="heart_disease",
        display_name="Heart Disease (Cleveland)",
        uci_id=45,
        uci_name="Heart Disease",
        source_url="https://archive.ics.uci.edu/dataset/45/heart+disease",
        csv_filename="heart_disease.csv",
        target_col="num",
        positive_label_name="Heart Disease Present",
        negative_label_name="No Heart Disease",
        drop_cols=(),
        numeric_cols=("age", "trestbps", "chol", "thalach", "oldpeak", "ca"),
        binary_cols=("sex", "fbs", "exang"),
        categorical_cols=("cp", "restecg", "slope", "thal"),
        ordinal_categories={},
        description=(
            "Cleveland Clinic clinical dataset predicting angiographic coronary heart disease "
            "from demographics, resting vitals, ECG results, and exercise stress test metrics."
        ),
    ),
    "breast_cancer": DiseaseConfig(
        key="breast_cancer",
        display_name="Breast Cancer Wisconsin",
        uci_id=17,
        uci_name="Breast Cancer Wisconsin (Diagnostic)",
        source_url="https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic",
        csv_filename="breast_cancer.csv",
        target_col="Diagnosis",
        positive_label_name="Malignant",
        negative_label_name="Benign",
        drop_cols=("ID",),
        numeric_cols=(
            "radius1",
            "texture1",
            "perimeter1",
            "area1",
            "smoothness1",
            "compactness1",
            "concavity1",
            "concave_points1",
            "symmetry1",
            "fractal_dimension1",
            "radius2",
            "texture2",
            "perimeter2",
            "area2",
            "smoothness2",
            "compactness2",
            "concavity2",
            "concave_points2",
            "symmetry2",
            "fractal_dimension2",
            "radius3",
            "texture3",
            "perimeter3",
            "area3",
            "smoothness3",
            "compactness3",
            "concavity3",
            "concave_points3",
            "symmetry3",
            "fractal_dimension3",
        ),
        binary_cols=(),
        categorical_cols=(),
        ordinal_categories={},
        description=(
            "Digitized fine-needle aspirate (FNA) breast mass cell nuclei measurements "
            "computing mean, standard error, and worst values across 10 morphological properties."
        ),
    ),
}


def load_raw_dataset(disease_key: str, datasets_dir: Path = DATASETS_DIR) -> pd.DataFrame:
    """Load the raw CSV file for a given disease key from datasets/."""
    if disease_key not in DISEASE_CONFIGS:
        raise ValueError(f"Unknown disease key: {disease_key!r}. Valid: {list(DISEASE_CONFIGS)}")
    config = DISEASE_CONFIGS[disease_key]
    csv_path = datasets_dir / config.csv_filename
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset file not found at {csv_path}. Run the dataset download step first."
        )
    return pd.read_csv(csv_path)


def clean_dataset(disease_key: str, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, dict[str, Any]]:
    """
    Clean raw DataFrame before splitting:
    1. Drop identifier columns (e.g., patient ID) that do not generalize.
    2. Remove exact duplicate rows to prevent train/test leakage.
    3. Convert target column into a binary integer Series (0 = negative, 1 = positive).

    Note: Missing values are NOT imputed here; they are imputed inside the
    scikit-learn Pipeline after the train-test split to avoid data leakage.
    """
    config = DISEASE_CONFIGS[disease_key]
    working = df.copy()

    raw_rows = int(len(working))
    missing_before = {
        col: int(cnt) for col, cnt in working.isnull().sum().items() if cnt > 0
    }

    # Drop non-predictive ID columns before checking duplicates
    if config.drop_cols:
        cols_to_drop = [c for c in config.drop_cols if c in working.columns]
        working = working.drop(columns=cols_to_drop)

    # Count and remove exact duplicate records prior to train/test split
    duplicate_count = int(working.duplicated().sum())
    if duplicate_count > 0:
        working = working.drop_duplicates().reset_index(drop=True)

    # Standardize binary target column (1 = disease/positive, 0 = healthy/negative)
    raw_target = working[config.target_col]
    if disease_key == "diabetes":
        y = (raw_target.astype(str).str.strip() == "Positive").astype(int)
    elif disease_key == "heart_disease":
        # UCI Heart Disease target `num` is 0 (no disease) or 1..4 (presence/severity)
        y = (pd.to_numeric(raw_target, errors="coerce") > 0).astype(int)
    elif disease_key == "breast_cancer":
        # UCI Breast Cancer target `Diagnosis` is 'M' (Malignant) or 'B' (Benign)
        y = (raw_target.astype(str).str.strip() == "M").astype(int)
    else:
        raise ValueError(f"Unsupported target mapping for {disease_key}")

    X = working.drop(columns=[config.target_col])

    # Ensure numeric/binary columns have proper numeric types
    for col in config.numeric_cols + config.binary_cols:
        if col in X.columns:
            X[col] = pd.to_numeric(X[col], errors="coerce")

    cleaning_summary: dict[str, Any] = {
        "raw_rows": raw_rows,
        "clean_rows": int(len(X)),
        "duplicates_removed": duplicate_count,
        "missing_values_by_column": missing_before,
        "total_missing_cells": int(sum(missing_before.values())),
        "num_raw_features": int(X.shape[1]),
        "positive_count": int(y.sum()),
        "negative_count": int((1 - y).sum()),
        "positive_rate": float(y.mean()),
    }
    return X, y, cleaning_summary


def build_preprocessor(disease_key: str) -> ColumnTransformer:
    """
    Create an unfitted scikit-learn ColumnTransformer for the specified disease.

    Because the transformer is returned unfitted, fitting it inside a Pipeline
    during cross-validation or on X_train guarantees zero data leakage from
    validation/test folds into imputation, encoding, or feature scaling.
    """
    config = DISEASE_CONFIGS[disease_key]
    transformers: list[tuple[str, Any, list[str]]] = []

    # 1. Continuous/numerical features: median imputation + standard scaling
    if config.numeric_cols:
        num_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("num", num_pipe, list(config.numeric_cols)))

    # 2. Numeric binary flags (0/1): mode imputation (keeps 0/1 interpretability)
    if config.binary_cols:
        bin_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
            ]
        )
        transformers.append(("bin", bin_pipe, list(config.binary_cols)))

    # 3. Categorical features:
    #    - If explicit binary/ordinal categories are defined (Diabetes Yes/No, Female/Male),
    #      encode cleanly with OrdinalEncoder (0/1) followed by StandardScaler so linear/SVM
    #      models receive well-scaled inputs.
    #    - If nominal multi-class categories (Heart Disease cp, restecg, slope, thal),
    #      use OneHotEncoder(handle_unknown="ignore") so no false ordinal order is assumed.
    if config.categorical_cols:
        if config.ordinal_categories:
            ordered_cats = [config.ordinal_categories[c] for c in config.categorical_cols]
            cat_pipe = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    (
                        "encoder",
                        OrdinalEncoder(
                            categories=ordered_cats,
                            handle_unknown="use_encoded_value",
                            unknown_value=-1,
                        ),
                    ),
                    ("scaler", StandardScaler()),
                ]
            )
        else:
            cat_pipe = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    (
                        "encoder",
                        OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                    ),
                ]
            )
        transformers.append(("cat", cat_pipe, list(config.categorical_cols)))

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )


def prepare_train_test_data(
    disease_key: str,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
    datasets_dir: Path = DATASETS_DIR,
) -> dict[str, Any]:
    """
    Load, clean, and perform a stratified train-test split for a disease dataset.

    Returns a dictionary with X_train, X_test, y_train, y_test, cleaning_summary,
    and an unfitted ColumnTransformer ready to be placed inside model Pipelines.
    """
    raw_df = load_raw_dataset(disease_key, datasets_dir=datasets_dir)
    X, y, cleaning_summary = clean_dataset(disease_key, raw_df)

    # Stratified split preserves the positive/negative ratio across train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    return {
        "config": DISEASE_CONFIGS[disease_key],
        "raw_df": raw_df,
        "X": X,
        "y": y,
        "X_train": X_train.reset_index(drop=True),
        "X_test": X_test.reset_index(drop=True),
        "y_train": y_train.reset_index(drop=True),
        "y_test": y_test.reset_index(drop=True),
        "cleaning_summary": cleaning_summary,
        "preprocessor": build_preprocessor(disease_key),
    }


def build_feature_schema(disease_key: str, X: pd.DataFrame) -> list[dict[str, Any]]:
    """
    Build UI-friendly metadata (type, min, max, median/default, options) for every
    raw input feature so the Streamlit form validates and aligns with training.
    """
    config = DISEASE_CONFIGS[disease_key]
    schema: list[dict[str, Any]] = []

    for col in X.columns:
        if col in config.ordinal_categories:
            options = config.ordinal_categories[col]
            mode_val = str(X[col].mode(dropna=True).iloc[0])
            schema.append(
                {
                    "name": col,
                    "kind": "categorical",
                    "options": options,
                    "default": mode_val if mode_val in options else options[0],
                }
            )
        elif col in config.categorical_cols:
            unique_vals = sorted(int(v) for v in X[col].dropna().unique())
            mode_val = int(X[col].mode(dropna=True).iloc[0])
            schema.append(
                {
                    "name": col,
                    "kind": "nominal_int",
                    "options": unique_vals,
                    "default": mode_val,
                }
            )
        elif col in config.binary_cols:
            mode_val = int(X[col].mode(dropna=True).iloc[0])
            schema.append(
                {
                    "name": col,
                    "kind": "binary_int",
                    "options": [0, 1],
                    "default": mode_val,
                }
            )
        else:
            series = pd.to_numeric(X[col], errors="coerce").dropna()
            is_integer_like = bool((series % 1 == 0).all())
            schema.append(
                {
                    "name": col,
                    "kind": "int" if is_integer_like and col in ("age", "trestbps", "chol", "thalach", "ca") else "float",
                    "min": float(series.min()),
                    "max": float(series.max()),
                    "median": float(series.median()),
                    "mean": float(series.mean()),
                    "std": float(series.std()),
                }
            )

    return schema


def format_single_patient_input(
    disease_key: str,
    user_values: dict[str, Any],
    feature_cols: list[str] | None = None,
) -> pd.DataFrame:
    """
    Convert a user input dictionary into a single-row DataFrame with columns
    ordered and typed identically to X_train used during training.
    """
    config = DISEASE_CONFIGS[disease_key]
    if feature_cols is None:
        raw_df = load_raw_dataset(disease_key)
        drop_set = set(config.drop_cols) | {config.target_col}
        feature_cols = [c for c in raw_df.columns if c not in drop_set]

    row: dict[str, Any] = {}
    for col in feature_cols:
        if col not in user_values:
            raise KeyError(f"Missing required feature {col!r} for disease {disease_key!r}")
        val = user_values[col]
        if col in config.numeric_cols or col in config.binary_cols:
            row[col] = float(val) if col not in ("sex", "fbs", "exang") else int(val)
        elif col in config.categorical_cols and not config.ordinal_categories:
            row[col] = int(val)
        else:
            row[col] = str(val)

    return pd.DataFrame([row], columns=feature_cols)


if __name__ == "__main__":
    # Quick verification of preprocessing on all three datasets
    for key in DISEASE_CONFIGS:
        bundle = prepare_train_test_data(key)
        summary = bundle["cleaning_summary"]
        pre = bundle["preprocessor"]
        X_train_t = pre.fit_transform(bundle["X_train"], bundle["y_train"])
        X_test_t = pre.transform(bundle["X_test"])
        print(
            f"[{key}] raw={summary['raw_rows']} clean={summary['clean_rows']} "
            f"dups_removed={summary['duplicates_removed']} missing={summary['total_missing_cells']} "
            f"X_train_t={X_train_t.shape} X_test_t={X_test_t.shape} "
            f"pos_rate={summary['positive_rate']:.3f}"
        )
