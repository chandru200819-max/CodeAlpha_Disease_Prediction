"""
test_suite.py
-------------
Automated test suite verifying:
1. Data cleaning, deduplication, stratified splitting, and anti-leakage guarantees.
2. Saved Joblib model and preprocessor loading and training-prediction parity.
3. Streamlit dashboard rendering, disease switching, form submission, and view navigation
   using streamlit.testing.v1.AppTest.
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import joblib
import numpy as np
from streamlit.testing.v1 import AppTest

from preprocessing import (
    DISEASE_CONFIGS,
    format_single_patient_input,
    prepare_train_test_data,
)

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"


class TestPreprocessingAndModels(unittest.TestCase):
    """Verify preprocessing integrity, model persistence, and inference parity."""

    def test_stratified_split_and_no_leakage(self) -> None:
        for disease_key in DISEASE_CONFIGS:
            bundle = prepare_train_test_data(disease_key)
            X_train = bundle["X_train"]
            X_test = bundle["X_test"]
            y_train = bundle["y_train"]
            y_test = bundle["y_test"]

            # Verify stratified class ratios are closely preserved
            self.assertAlmostEqual(float(y_train.mean()), float(y_test.mean()), delta=0.03)

            # Verify zero duplicate overlap between train and test rows
            train_tuples = set(map(tuple, X_train.fillna(-999999).to_numpy()))
            test_tuples = set(map(tuple, X_test.fillna(-999999).to_numpy()))
            self.assertEqual(
                len(train_tuples & test_tuples),
                0,
                f"Found train/test overlap in {disease_key}",
            )

    def test_saved_models_and_preprocessing_parity(self) -> None:
        summary_path = MODELS_DIR / "evaluation_summary.json"
        self.assertTrue(summary_path.exists(), "evaluation_summary.json must exist")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))

        for disease_key in DISEASE_CONFIGS:
            bundle = prepare_train_test_data(disease_key)
            meta = summary[disease_key]
            disease_dir = MODELS_DIR / disease_key

            # Verify standalone preprocessor and best model exist and load
            preprocessor = joblib.load(disease_dir / "preprocessor.joblib")
            best_model = joblib.load(disease_dir / "best_model.joblib")
            self.assertIsNotNone(preprocessor)
            self.assertIsNotNone(best_model)

            # Build a median/mode sample input matching the UI schema
            sample_values = {}
            for item in meta["feature_schema"]:
                if "median" in item:
                    sample_values[item["name"]] = item["median"]
                else:
                    sample_values[item["name"]] = item["default"]

            input_df = format_single_patient_input(
                disease_key,
                sample_values,
                feature_cols=meta["split_summary"]["feature_columns"],
            )

            # Verify every saved model predicts valid probabilities and matches manual preprocessor
            for model_entry in meta["models"]:
                model_key = model_entry["model_key"]
                pipe = joblib.load(disease_dir / f"{model_key}.joblib")

                probs = pipe.predict_proba(input_df)
                self.assertEqual(probs.shape, (1, 2))
                self.assertGreaterEqual(float(probs[0, 1]), 0.0)
                self.assertLessEqual(float(probs[0, 1]), 1.0)

                pred = int(pipe.predict(input_df)[0])
                self.assertIn(pred, (0, 1))

                # Verify standalone preprocessor matches pipeline preprocessor output exactly
                X_standalone = preprocessor.transform(input_df)
                X_pipe = pipe.named_steps["preprocessor"].transform(input_df)
                np.testing.assert_allclose(X_standalone, X_pipe, rtol=1e-7, atol=1e-7)

                # Verify test evaluation on X_test reproduces saved metrics
                y_test_pred = pipe.predict(bundle["X_test"])
                acc = float((y_test_pred == bundle["y_test"]).mean())
                self.assertAlmostEqual(
                    acc,
                    model_entry["test_metrics"]["accuracy"],
                    places=4,
                    msg=f"Accuracy mismatch for {disease_key}/{model_key}",
                )


class TestStreamlitDashboard(unittest.TestCase):
    """Verify the Streamlit app loads, switches diseases/views, and submits forms cleanly."""

    def test_app_navigation_and_predictions(self) -> None:
        at = AppTest.from_file(str(BASE_DIR / "app.py"), default_timeout=20).run()
        self.assertFalse(at.exception, f"Initial load exception: {at.exception}")

        for disease_key in DISEASE_CONFIGS:
            # Select disease in sidebar
            at.sidebar.radio(key="selected_disease").set_value(disease_key).run()
            self.assertFalse(at.exception, f"Disease switch error ({disease_key}): {at.exception}")

            # Ensure Risk prediction view is active and submit the patient form
            at.segmented_control(key="active_view").set_value("Risk prediction").run()
            self.assertFalse(at.exception)

            at.form_submit_button[0].click().run()
            self.assertFalse(at.exception, f"Form submit error ({disease_key}): {at.exception}")
            # Gauge + cross-model comparison charts should render
            self.assertGreaterEqual(len(at.echarts_chart), 2)

            # Test Model comparison view & model diagnostic selector
            at.segmented_control(key="active_view").set_value("Model comparison").run()
            self.assertFalse(at.exception, f"Model comparison error ({disease_key}): {at.exception}")
            self.assertGreaterEqual(len(at.dataframe), 1)
            self.assertGreaterEqual(len(at.echarts_chart), 3)

            at.segmented_control(key=f"inspect_model_{disease_key}").set_value("xgboost").run()
            self.assertFalse(at.exception, f"Inspect XGBoost error ({disease_key}): {at.exception}")

            # Test Exploratory analysis view
            at.segmented_control(key="active_view").set_value("Exploratory analysis").run()
            self.assertFalse(at.exception, f"EDA view error ({disease_key}): {at.exception}")
            self.assertGreaterEqual(len(at.echarts_chart), 2)

            # Test Methodology & data view
            at.segmented_control(key="active_view").set_value("Methodology & data").run()
            self.assertFalse(at.exception, f"Methodology view error ({disease_key}): {at.exception}")
            self.assertGreaterEqual(len(at.table), 1)
            self.assertGreaterEqual(len(at.dataframe), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
