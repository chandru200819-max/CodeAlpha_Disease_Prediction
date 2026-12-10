"""
train_model.py
--------------
End-to-end training, cross-validation, evaluation, comparison, and Joblib
persistence pipeline for the Disease Prediction project.

Trains 4 classification algorithms on each of the 3 UCI medical datasets:
1. Logistic Regression
2. Support Vector Machine (RBF kernel with probability calibration)
3. Random Forest
4. XGBoost

Every model is wrapped inside a scikit-learn Pipeline containing an unfitted
ColumnTransformer from preprocessing.py so that imputation, encoding, and
scaling are fitted strictly inside training folds (preventing data leakage).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from xgboost import XGBClassifier

from eda import generate_eda_for_disease
from preprocessing import (
    DISEASE_CONFIGS,
    RANDOM_STATE,
    build_feature_schema,
    prepare_train_test_data,
)

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"

MODEL_SPECS: list[tuple[str, str, Any]] = [
    (
        "logistic_regression",
        "Logistic Regression",
        lambda: LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
    ),
    (
        "support_vector_machine",
        "Support Vector Machine",
        lambda: CalibratedClassifierCV(
            SVC(kernel="rbf", random_state=RANDOM_STATE),
            cv=5,
            ensemble=False,
        ),
    ),
    (
        "random_forest",
        "Random Forest",
        lambda: RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE),
    ),
    (
        "xgboost",
        "XGBoost",
        lambda: XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
        ),
    ),
]


def _extract_feature_importance(pipeline: Pipeline, model_key: str) -> list[dict[str, Any]]:
    """
    Extract feature importance (or normalized absolute coefficients for linear models)
    from a fitted Pipeline so users can inspect which medical signals drive predictions.
    """
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]
    feature_names = list(preprocessor.get_feature_names_out())

    if hasattr(classifier, "feature_importances_"):
        raw_scores = np.asarray(classifier.feature_importances_, dtype=float)
    elif hasattr(classifier, "coef_"):
        raw_scores = np.abs(np.asarray(classifier.coef_, dtype=float).ravel())
        total = raw_scores.sum()
        if total > 0:
            raw_scores = raw_scores / total
    else:
        return []

    pairs = sorted(
        zip(feature_names, raw_scores),
        key=lambda item: item[1],
        reverse=True,
    )
    return [
        {"feature": str(name), "importance": round(float(score), 5)}
        for name, score in pairs
    ]


def train_and_evaluate_disease(
    disease_key: str,
    models_root: Path = MODELS_DIR,
) -> dict[str, Any]:
    """
    Train all 4 ML models on a single disease dataset, run 5-fold stratified CV,
    evaluate on the held-out stratified test set, and save all artifacts via Joblib.
    """
    bundle = prepare_train_test_data(disease_key)
    config = bundle["config"]
    X = bundle["X"]
    X_train = bundle["X_train"]
    X_test = bundle["X_test"]
    y_train = bundle["y_train"]
    y_test = bundle["y_test"]
    base_preprocessor = bundle["preprocessor"]
    cleaning_summary = bundle["cleaning_summary"]

    disease_dir = models_root / disease_key
    disease_dir.mkdir(parents=True, exist_ok=True)

    # Save a standalone fitted preprocessor (fitted ONLY on X_train)
    fitted_preprocessor = clone(base_preprocessor)
    fitted_preprocessor.fit(X_train, y_train)
    joblib.dump(fitted_preprocessor, disease_dir / "preprocessor.joblib")

    # 5-fold Stratified Cross-Validation on training data only
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }

    model_results: list[dict[str, Any]] = []
    trained_pipelines: dict[str, Pipeline] = {}

    for model_key, model_name, model_factory in MODEL_SPECS:
        # Build a fresh Pipeline with an unfitted preprocessor clone
        pipeline = Pipeline(
            steps=[
                ("preprocessor", clone(base_preprocessor)),
                ("classifier", model_factory()),
            ]
        )

        # Cross-validation (each fold fits its own preprocessor -> no data leakage)
        cv_out = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=1,
        )

        # Fit final pipeline on the full training split and evaluate on X_test
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        y_prob = pipeline.predict_proba(X_test)[:, 1]

        cm = confusion_matrix(y_test, y_pred)
        fpr, tpr, _ = roc_curve(y_test, y_prob)

        test_metrics = {
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
            "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        }

        cv_metrics = {
            "accuracy_mean": round(float(np.mean(cv_out["test_accuracy"])), 4),
            "accuracy_std": round(float(np.std(cv_out["test_accuracy"])), 4),
            "precision_mean": round(float(np.mean(cv_out["test_precision"])), 4),
            "recall_mean": round(float(np.mean(cv_out["test_recall"])), 4),
            "f1_mean": round(float(np.mean(cv_out["test_f1"])), 4),
            "roc_auc_mean": round(float(np.mean(cv_out["test_roc_auc"])), 4),
            "roc_auc_std": round(float(np.std(cv_out["test_roc_auc"])), 4),
        }

        # Persist individual model pipeline
        model_path = disease_dir / f"{model_key}.joblib"
        joblib.dump(pipeline, model_path)
        trained_pipelines[model_key] = pipeline

        model_results.append(
            {
                "model_key": model_key,
                "model_name": model_name,
                "artifact_path": str(model_path.relative_to(BASE_DIR)).replace("\\", "/"),
                "test_metrics": test_metrics,
                "cv_metrics": cv_metrics,
                "confusion_matrix": cm.tolist(),
                "roc_curve": {
                    "fpr": [round(float(x), 4) for x in fpr],
                    "tpr": [round(float(y_val), 4) for y_val in tpr],
                },
                "feature_importance": _extract_feature_importance(pipeline, model_key),
            }
        )

    # Select best model by Test ROC-AUC, tie-breaking by Test F1 and CV ROC-AUC
    best_entry = max(
        model_results,
        key=lambda m: (
            m["test_metrics"]["roc_auc"],
            m["test_metrics"]["f1_score"],
            m["cv_metrics"]["roc_auc_mean"],
        ),
    )
    best_pipeline = trained_pipelines[best_entry["model_key"]]
    joblib.dump(best_pipeline, disease_dir / "best_model.joblib")

    # Generate EDA plots & summary for this disease
    eda_summary = generate_eda_for_disease(disease_key)
    feature_schema = build_feature_schema(disease_key, X)

    metadata: dict[str, Any] = {
        "disease_key": disease_key,
        "display_name": config.display_name,
        "uci_id": config.uci_id,
        "uci_name": config.uci_name,
        "source_url": config.source_url,
        "description": config.description,
        "positive_label_name": config.positive_label_name,
        "negative_label_name": config.negative_label_name,
        "random_state": RANDOM_STATE,
        "split_summary": {
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "train_positive_rate": round(float(y_train.mean()), 4),
            "test_positive_rate": round(float(y_test.mean()), 4),
            "feature_columns": list(X.columns),
            "transformed_feature_count": int(len(fitted_preprocessor.get_feature_names_out())),
        },
        "cleaning_summary": cleaning_summary,
        "feature_schema": feature_schema,
        "best_model_key": best_entry["model_key"],
        "best_model_name": best_entry["model_name"],
        "models": model_results,
        "eda": eda_summary,
    }

    (disease_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )
    return metadata


def train_all() -> dict[str, Any]:
    """Run training and evaluation for all three UCI datasets."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    all_metadata: dict[str, Any] = {}

    for disease_key in DISEASE_CONFIGS:
        print(f"\n=== Training models for: {disease_key} ===")
        meta = train_and_evaluate_disease(disease_key)
        all_metadata[disease_key] = meta
        print(
            f"Best model: {meta['best_model_name']} | "
            f"Train={meta['split_summary']['train_rows']}, Test={meta['split_summary']['test_rows']}"
        )
        for m in meta["models"]:
            tm = m["test_metrics"]
            cm_cv = m["cv_metrics"]
            print(
                f"  - {m['model_name']:<24} "
                f"Acc={tm['accuracy']:.4f} Prec={tm['precision']:.4f} "
                f"Rec={tm['recall']:.4f} F1={tm['f1_score']:.4f} "
                f"AUC={tm['roc_auc']:.4f} (CV AUC={cm_cv['roc_auc_mean']:.4f}±{cm_cv['roc_auc_std']:.4f})"
            )

    summary_path = MODELS_DIR / "evaluation_summary.json"
    summary_path.write_text(json.dumps(all_metadata, indent=2), encoding="utf-8")
    print(f"\nSaved complete evaluation summary to {summary_path}")
    return all_metadata


if __name__ == "__main__":
    train_all()
