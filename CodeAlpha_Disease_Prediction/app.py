"""
app.py
------
Dark-themed Streamlit interactive dashboard for CodeAlpha Task 4:
Disease Prediction from Medical Data.

Features:
- Three UCI ML Repository disease modules:
  1. Diabetes (Early Stage Risk Prediction, UCI ID: 529)
  2. Heart Disease (Cleveland, UCI ID: 45)
  3. Breast Cancer Wisconsin (Diagnostic, UCI ID: 17)
- Patient feature input form with schema-aligned preprocessing at inference
- Prediction probability gauge & multi-model consensus chart
- Model performance comparison (Accuracy, Precision, Recall, F1, ROC-AUC, CV, ROC curves, Confusion Matrix)
- Exploratory Data Analysis (interactive ECharts + saved Seaborn/Matplotlib figures)
- Clear educational medical disclaimer
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import streamlit as st

from preprocessing import DISEASE_CONFIGS, format_single_patient_input

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
SUMMARY_PATH = MODELS_DIR / "evaluation_summary.json"

st.set_page_config(
    page_title="Disease Prediction Explorer",
    page_icon=":material/medical_services:",
    layout="wide",
)

# Human-readable labels & helpful descriptions for Diabetes and Heart Disease features
DIABETES_FEATURE_HELP: dict[str, tuple[str, str]] = {
    "age": ("Age (years)", "Patient age in years"),
    "gender": ("Gender", "Biological sex recorded in dataset"),
    "polyuria": ("Polyuria", "Excessive or abnormally large urination volume"),
    "polydipsia": ("Polydipsia", "Excessive or abnormal thirst"),
    "sudden_weight_loss": ("Sudden weight loss", "Unexplained recent weight loss"),
    "weakness": ("Weakness", "Persistent physical weakness or fatigue"),
    "polyphagia": ("Polyphagia", "Excessive hunger or increased appetite"),
    "genital_thrush": ("Genital thrush", "History of yeast / fungal infection"),
    "visual_blurring": ("Visual blurring", "Blurred or unclear vision"),
    "itching": ("Itching", "Persistent skin itching"),
    "irritability": ("Irritability", "Increased irritability or mood changes"),
    "delayed_healing": ("Delayed healing", "Slow healing of cuts or wounds"),
    "partial_paresis": ("Partial paresis", "Partial weakness of voluntary movement"),
    "muscle_stiffness": ("Muscle stiffness", "Stiffness or tightness in muscles"),
    "alopecia": ("Alopecia", "Hair loss"),
    "obesity": ("Obesity", "Clinically recorded obesity"),
}

HEART_FEATURE_HELP: dict[str, tuple[str, str]] = {
    "age": ("Age (years)", "Patient age in years"),
    "sex": ("Sex", "Biological sex (0 = Female, 1 = Male)"),
    "cp": ("Chest pain type", "1: Typical angina, 2: Atypical angina, 3: Non-anginal pain, 4: Asymptomatic"),
    "trestbps": ("Resting blood pressure (mm Hg)", "Resting blood pressure on hospital admission"),
    "chol": ("Serum cholesterol (mg/dL)", "Total serum cholesterol in mg/dL"),
    "fbs": ("Fasting blood sugar > 120 mg/dL", "1 = True (> 120 mg/dL), 0 = False"),
    "restecg": ("Resting ECG results", "0: Normal, 1: ST-T wave abnormality, 2: Left ventricular hypertrophy"),
    "thalach": ("Max heart rate achieved (bpm)", "Maximum heart rate during exercise stress test"),
    "exang": ("Exercise-induced angina", "1 = Yes, 0 = No"),
    "oldpeak": ("ST depression (oldpeak)", "ST depression induced by exercise relative to rest"),
    "slope": ("Slope of peak exercise ST", "1: Upsloping, 2: Flat, 3: Downsloping"),
    "ca": ("Major vessels colored (0-3)", "Number of major vessels colored by fluoroscopy (0-3)"),
    "thal": ("Thalassemia test result", "3: Normal, 6: Fixed defect, 7: Reversible defect"),
}

HEART_OPTION_LABELS: dict[str, dict[int, str]] = {
    "sex": {0: "0 — Female", 1: "1 — Male"},
    "fbs": {0: "0 — No (<= 120 mg/dL)", 1: "1 — Yes (> 120 mg/dL)"},
    "exang": {0: "0 — No", 1: "1 — Yes"},
    "cp": {
        1: "1 — Typical angina",
        2: "2 — Atypical angina",
        3: "3 — Non-anginal pain",
        4: "4 — Asymptomatic",
    },
    "restecg": {
        0: "0 — Normal",
        1: "1 — ST-T wave abnormality",
        2: "2 — Left ventricular hypertrophy",
    },
    "slope": {
        1: "1 — Upsloping",
        2: "2 — Flat",
        3: "3 — Downsloping",
    },
    "thal": {
        3: "3 — Normal",
        6: "6 — Fixed defect",
        7: "7 — Reversible defect",
    },
}


@st.cache_data
def load_evaluation_summary() -> dict[str, Any]:
    """Load precomputed training, CV, test evaluation, and EDA metadata."""
    if not SUMMARY_PATH.exists():
        raise FileNotFoundError(
            f"Evaluation summary not found at {SUMMARY_PATH}. Run `python train_model.py` first."
        )
    return json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))


@st.cache_resource
def load_trained_pipeline(disease_key: str, model_key: str) -> Any:
    """Load a saved scikit-learn Pipeline (preprocessor + classifier) via Joblib."""
    artifact_path = MODELS_DIR / disease_key / f"{model_key}.joblib"
    if not artifact_path.exists():
        raise FileNotFoundError(f"Saved model not found at {artifact_path}")
    return joblib.load(artifact_path)


def format_breast_cancer_label(col: str) -> str:
    """Convert raw UCI Breast Cancer column names (e.g., radius1) to readable labels."""
    suffix_map = {"1": "Mean", "2": "SE", "3": "Worst"}
    for suffix, tag in suffix_map.items():
        if col.endswith(suffix):
            base = col[:-1].replace("_", " ").capitalize()
            return f"{base} ({tag})"
    return col.replace("_", " ").capitalize()


def render_patient_form(disease_key: str, meta: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    """
    Render a clean, schema-driven patient feature input form inside st.form.
    Returns (submitted, user_values_dict).
    """
    schema: list[dict[str, Any]] = meta["feature_schema"]
    user_values: dict[str, Any] = {}

    with st.form(key=f"prediction_form_{disease_key}", border=True):
        st.subheader("Patient feature inputs", icon=":material/assignment:")
        st.caption(
            "Default values are initialized to dataset medians/modes. "
            "Adjust parameters below and run prediction."
        )

        if disease_key == "diabetes":
            cols = st.columns(4)
            for idx, item in enumerate(schema):
                name = item["name"]
                label, help_txt = DIABETES_FEATURE_HELP.get(
                    name, (name.replace("_", " ").capitalize(), "")
                )
                with cols[idx % 4]:
                    if item["kind"] in ("int", "float"):
                        user_values[name] = st.number_input(
                            label,
                            min_value=int(item["min"]),
                            max_value=int(max(item["max"], 120)),
                            value=int(round(item["median"])),
                            step=1,
                            help=help_txt,
                            key=f"input_{disease_key}_{name}",
                        )
                    else:
                        options = item["options"]
                        default_idx = options.index(item["default"]) if item["default"] in options else 0
                        user_values[name] = st.selectbox(
                            label,
                            options=options,
                            index=default_idx,
                            help=help_txt,
                            key=f"input_{disease_key}_{name}",
                        )

        elif disease_key == "heart_disease":
            cols = st.columns(3)
            for idx, item in enumerate(schema):
                name = item["name"]
                label, help_txt = HEART_FEATURE_HELP.get(
                    name, (name.replace("_", " ").capitalize(), "")
                )
                with cols[idx % 3]:
                    if item["kind"] in ("nominal_int", "binary_int"):
                        options = item["options"]
                        opt_map = HEART_OPTION_LABELS.get(name, {})
                        default_idx = options.index(item["default"]) if item["default"] in options else 0
                        user_values[name] = st.selectbox(
                            label,
                            options=options,
                            index=default_idx,
                            format_func=lambda v, m=opt_map: m.get(v, str(v)),
                            help=help_txt,
                            key=f"input_{disease_key}_{name}",
                        )
                    elif item["kind"] == "int":
                        user_values[name] = st.number_input(
                            label,
                            min_value=int(item["min"]),
                            max_value=int(item["max"]),
                            value=int(round(item["median"])),
                            step=1,
                            help=help_txt,
                            key=f"input_{disease_key}_{name}",
                        )
                    else:
                        user_values[name] = st.number_input(
                            label,
                            min_value=float(item["min"]),
                            max_value=float(item["max"]),
                            value=round(float(item["median"]), 2),
                            step=0.1,
                            format="%.2f",
                            help=help_txt,
                            key=f"input_{disease_key}_{name}",
                        )

        else:
            # Breast Cancer Wisconsin has 30 continuous features grouped cleanly into 3 sections
            groups = [
                ("Mean nuclei measurements (10 features)", [s for s in schema if s["name"].endswith("1")]),
                ("Standard error measurements (10 features)", [s for s in schema if s["name"].endswith("2")]),
                ("Worst / largest measurements (10 features)", [s for s in schema if s["name"].endswith("3")]),
            ]
            for group_idx, (group_title, items) in enumerate(groups):
                with st.expander(group_title, expanded=(group_idx == 0)):
                    cols = st.columns(2)
                    for idx, item in enumerate(items):
                        name = item["name"]
                        label = format_breast_cancer_label(name)
                        step_val = max((item["max"] - item["min"]) / 100.0, 0.0001)
                        with cols[idx % 2]:
                            user_values[name] = st.number_input(
                                label,
                                min_value=float(item["min"]),
                                max_value=float(item["max"]),
                                value=round(float(item["median"]), 4),
                                step=round(step_val, 4),
                                format="%.4f",
                                key=f"input_{disease_key}_{name}",
                            )

        submitted = st.form_submit_button(
            "Run disease risk prediction",
            type="primary",
            icon=":material/analytics:",
            width="stretch",
        )

    return submitted, user_values


def render_prediction_view(
    disease_key: str,
    selected_model_key: str,
    meta: dict[str, Any],
) -> None:
    """Render the interactive patient prediction form and probability outputs."""
    submitted, user_values = render_patient_form(disease_key, meta)

    session_key = f"last_prediction_{disease_key}"
    if submitted:
        feature_cols = meta["split_summary"]["feature_columns"]
        input_df = format_single_patient_input(disease_key, user_values, feature_cols=feature_cols)

        all_model_probs: list[dict[str, Any]] = []
        for m in meta["models"]:
            pipe = load_trained_pipeline(disease_key, m["model_key"])
            prob = float(pipe.predict_proba(input_df)[0, 1])
            pred = int(pipe.predict(input_df)[0])
            all_model_probs.append(
                {
                    "model_key": m["model_key"],
                    "Model": m["model_name"],
                    "Positive Probability": round(prob, 4),
                    "Probability (%)": round(prob * 100.0, 2),
                    "Predicted Class": meta["positive_label_name"]
                    if pred == 1
                    else meta["negative_label_name"],
                }
            )

        st.session_state[session_key] = {
            "model_probs": all_model_probs,
            "input_summary": user_values,
        }

    if session_key not in st.session_state:
        st.info(
            "Enter or adjust the patient measurements above and click "
            "**Run disease risk prediction** to calculate risk probability.",
            title="Ready for prediction",
            icon=":material/info:",
        )
        return

    result = st.session_state[session_key]
    probs_df = pd.DataFrame(result["model_probs"])
    chosen_row = probs_df[probs_df["model_key"] == selected_model_key].iloc[0]
    chosen_prob = float(chosen_row["Positive Probability"])
    chosen_pct = float(chosen_row["Probability (%)"])
    chosen_name = str(chosen_row["Model"])
    chosen_label = str(chosen_row["Predicted Class"])

    with st.container(border=True):
        st.subheader("Prediction result", icon=":material/monitoring:")
        if chosen_prob >= 0.50:
            st.error(
                f"**{chosen_label}** — Estimated positive probability: **{chosen_pct:.1f}%** "
                f"(using **{chosen_name}**). This output is strictly educational and not a diagnosis.",
                title="Elevated predicted risk",
                icon=":material/warning:",
            )
        else:
            st.success(
                f"**{chosen_label}** — Estimated positive probability: **{chosen_pct:.1f}%** "
                f"(using **{chosen_name}**). This output is strictly educational and not a diagnosis.",
                title="Lower predicted risk",
                icon=":material/check_circle:",
            )

        col_gauge, col_consensus = st.columns(2)
        with col_gauge:
            with st.container(border=True):
                st.markdown(f"**{chosen_name} probability gauge**")
                st.echarts_chart(
                    {
                        "series": [
                            {
                                "type": "gauge",
                                "startAngle": 200,
                                "endAngle": -20,
                                "min": 0,
                                "max": 100,
                                "progress": {"show": True, "width": 16},
                                "axisLine": {"lineStyle": {"width": 16}},
                                "axisTick": {"show": False},
                                "splitLine": {"length": 10, "lineStyle": {"width": 2}},
                                "axisLabel": {"distance": 22, "fontSize": 11},
                                "pointer": {"show": True, "length": "55%", "width": 5},
                                "detail": {
                                    "valueAnimation": True,
                                    "formatter": "{value}%",
                                    "fontSize": 22,
                                    "offsetCenter": [0, "55%"],
                                },
                                "data": [{"value": round(chosen_pct, 1), "name": "Risk Probability"}],
                            }
                        ]
                    },
                    height=290,
                    alt=f"Predicted risk probability gauge showing {chosen_pct:.1f} percent for {chosen_name}",
                )

        with col_consensus:
            with st.container(border=True):
                st.markdown("**Cross-model probability comparison**")
                st.echarts_chart(
                    {
                        "tooltip": {"trigger": "axis", "valueFormatter": "percent"},
                        "dataset": {"source": probs_df[["Model", "Positive Probability"]]},
                        "xAxis": {"type": "value", "min": 0, "max": 1, "axisLabel": {"formatter": "percent"}},
                        "yAxis": {"type": "category", "inverse": True},
                        "grid": {"left": 165, "right": 30, "top": 20, "bottom": 35},
                        "series": [
                            {
                                "type": "bar",
                                "encode": {"x": "Positive Probability", "y": "Model"},
                                "markLine": {
                                    "symbol": "none",
                                    "data": [{"xAxis": 0.5, "name": "Decision threshold (50%)"}],
                                },
                            }
                        ],
                    },
                    height=290,
                    alt=f"Comparison of predicted risk probabilities across all four trained models, selected model at {chosen_pct:.1f} percent",
                )

        st.dataframe(
            probs_df[["Model", "Probability (%)", "Predicted Class"]],
            column_config={
                "Model": st.column_config.TextColumn("Algorithm"),
                "Probability (%)": st.column_config.ProgressColumn(
                    "Predicted probability",
                    min_value=0,
                    max_value=100,
                    format="%.2f%%",
                ),
                "Predicted Class": st.column_config.TextColumn("Predicted class"),
            },
            hide_index=True,
            alt="Model-by-model predicted probabilities and classifications for the entered patient profile",
        )


def render_model_comparison_view(meta: dict[str, Any]) -> None:
    """Render evaluation metrics table, grouped metric chart, ROC curves, and confusion matrix."""
    models = meta["models"]

    rows = []
    for m in models:
        tm = m["test_metrics"]
        cvm = m["cv_metrics"]
        rows.append(
            {
                "model_key": m["model_key"],
                "Model": m["model_name"],
                "Accuracy": tm["accuracy"],
                "Precision": tm["precision"],
                "Recall": tm["recall"],
                "F1-Score": tm["f1_score"],
                "Test ROC-AUC": tm["roc_auc"],
                "5-Fold CV AUC": f"{cvm['roc_auc_mean']:.4f} ± {cvm['roc_auc_std']:.4f}",
                "Best": "Recommended" if m["model_key"] == meta["best_model_key"] else "Trained",
            }
        )
    metrics_df = pd.DataFrame(rows)

    with st.container(border=True):
        st.subheader("Held-out test set & cross-validation metrics", icon=":material/leaderboard:")
        st.caption(
            f"Evaluated on stratified 20% test split ({meta['split_summary']['test_rows']} records) "
            f"and 5-fold stratified cross-validation on training split ({meta['split_summary']['train_rows']} records)."
        )
        st.dataframe(
            metrics_df.drop(columns=["model_key"]),
            column_config={
                "Accuracy": st.column_config.NumberColumn("Accuracy", format="%.4f"),
                "Precision": st.column_config.NumberColumn("Precision", format="%.4f"),
                "Recall": st.column_config.NumberColumn("Recall", format="%.4f"),
                "F1-Score": st.column_config.NumberColumn("F1-score", format="%.4f"),
                "Test ROC-AUC": st.column_config.NumberColumn("Test ROC-AUC", format="%.4f"),
            },
            hide_index=True,
            alt="Test accuracy, precision, recall, F1-score, and ROC-AUC across all four trained classifiers",
        )

    col_bar, col_roc = st.columns(2)
    with col_bar:
        with st.container(border=True):
            st.markdown("**Test metric comparison by algorithm**")
            chart_df = metrics_df[["Model", "Accuracy", "Precision", "Recall", "F1-Score", "Test ROC-AUC"]]
            st.echarts_chart(
                {
                    "legend": {"top": 0},
                    "tooltip": {"trigger": "axis", "valueFormatter": "percent"},
                    "dataset": {"source": chart_df},
                    "xAxis": {"type": "category", "axisLabel": {"rotate": 12}},
                    "yAxis": {"type": "value", "min": 0.5, "max": 1.0, "axisLabel": {"formatter": "percent"}},
                    "grid": {"left": 55, "right": 20, "top": 45, "bottom": 55},
                    "series": [
                        {"type": "bar", "name": metric}
                        for metric in ["Accuracy", "Precision", "Recall", "F1-Score", "Test ROC-AUC"]
                    ],
                },
                height=340,
                alt=f"Grouped bar chart comparing model evaluation metrics for {meta['display_name']}",
            )

    with col_roc:
        with st.container(border=True):
            st.markdown("**ROC curves (held-out test set)**")
            roc_series: list[dict[str, Any]] = []
            for m in models:
                pts = [[x, y] for x, y in zip(m["roc_curve"]["fpr"], m["roc_curve"]["tpr"])]
                roc_series.append(
                    {
                        "type": "line",
                        "name": f"{m['model_name']} (AUC={m['test_metrics']['roc_auc']:.3f})",
                        "showSymbol": False,
                        "data": pts,
                    }
                )
            roc_series.append(
                {
                    "type": "line",
                    "name": "Random baseline (0.500)",
                    "showSymbol": False,
                    "lineStyle": {"type": "dashed", "width": 1.5},
                    "data": [[0, 0], [1, 1]],
                }
            )
            st.echarts_chart(
                {
                    "legend": {"top": 0, "type": "scroll"},
                    "tooltip": {"trigger": "axis"},
                    "xAxis": {"type": "value", "name": "False Positive Rate", "min": 0, "max": 1},
                    "yAxis": {"type": "value", "name": "True Positive Rate", "min": 0, "max": 1},
                    "grid": {"left": 55, "right": 25, "top": 50, "bottom": 45},
                    "series": roc_series,
                },
                height=340,
                alt=f"ROC curves comparing all four classifiers for {meta['display_name']}, best AUC {max(m['test_metrics']['roc_auc'] for m in models):.3f}",
            )

    # Model-specific Confusion Matrix and Feature Importance
    with st.container(border=True):
        st.subheader("Inspect individual model diagnostics", icon=":material/troubleshoot:")
        model_options = {m["model_key"]: m["model_name"] for m in models}
        inspect_key = st.segmented_control(
            "Select model to inspect",
            options=list(model_options.keys()),
            default=meta["best_model_key"],
            format_func=lambda k: model_options[k],
            required=True,
            key=f"inspect_model_{meta['disease_key']}",
        )
        selected_entry = next(m for m in models if m["model_key"] == inspect_key)

        cm = selected_entry["confusion_matrix"]
        tn, fp = cm[0][0], cm[0][1]
        fn, tp = cm[1][0], cm[1][1]

        col_cm, col_fi = st.columns(2)
        with col_cm:
            st.markdown(f"**Confusion matrix — {selected_entry['model_name']}**")
            cm_data = [
                [0, 1, tn],
                [1, 1, fp],
                [0, 0, fn],
                [1, 0, tp],
            ]
            max_cm = max(tn, fp, fn, tp, 1)
            st.echarts_chart(
                {
                    "tooltip": {"position": "top"},
                    "grid": {"left": 115, "right": 35, "top": 20, "bottom": 55},
                    "xAxis": {
                        "type": "category",
                        "data": ["Predicted: Neg", "Predicted: Pos"],
                        "splitArea": {"show": True},
                    },
                    "yAxis": {
                        "type": "category",
                        "data": ["Actual: Pos", "Actual: Neg"],
                        "splitArea": {"show": True},
                    },
                    "visualMap": {
                        "min": 0,
                        "max": max_cm,
                        "calculable": False,
                        "show": False,
                        "inRange": {"color": ["#1E293B", "#2563EB", "#60A5FA"]},
                    },
                    "series": [
                        {
                            "name": "Confusion Matrix",
                            "type": "heatmap",
                            "data": cm_data,
                            "label": {"show": True, "fontSize": 15, "fontWeight": "bold"},
                        }
                    ],
                },
                height=300,
                alt=f"Confusion matrix for {selected_entry['model_name']}: TN={tn}, FP={fp}, FN={fn}, TP={tp}",
            )
            st.caption(f"True Negatives: {tn} | False Positives: {fp} | False Negatives: {fn} | True Positives: {tp}")

        with col_fi:
            fi_list = selected_entry.get("feature_importance", [])
            st.markdown(f"**Top predictive features — {selected_entry['model_name']}**")
            if fi_list:
                fi_df = pd.DataFrame(fi_list[:10])
                st.echarts_chart(
                    {
                        "tooltip": {"trigger": "axis"},
                        "dataset": {"source": fi_df},
                        "xAxis": {"type": "value"},
                        "yAxis": {"type": "category", "inverse": True},
                        "grid": {"left": 165, "right": 25, "top": 20, "bottom": 35},
                        "series": [{"type": "bar", "encode": {"x": "importance", "y": "feature"}}],
                    },
                    height=300,
                    alt=f"Top 10 feature importances for {selected_entry['model_name']}, led by {fi_df.iloc[0]['feature']}",
                )
            else:
                st.info(
                    "RBF kernel Support Vector Machine does not expose linear feature coefficients. "
                    "Switch to Random Forest, XGBoost, or Logistic Regression to inspect feature weights, "
                    "or view Mutual Information rankings in Exploratory Analysis.",
                    title="Model-agnostic feature note",
                    icon=":material/info:",
                )


def render_eda_view(meta: dict[str, Any]) -> None:
    """Render interactive EDA charts and saved Seaborn/Matplotlib visual figures."""
    cleaning = meta["cleaning_summary"]
    eda = meta["eda"]

    with st.container(border=True):
        st.subheader("Dataset quality & target balance", icon=":material/query_stats:")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Raw records", f"{cleaning['raw_rows']:,}", border=True, height="stretch")
        c2.metric("Duplicates removed", f"{cleaning['duplicates_removed']:,}", border=True, height="stretch")
        c3.metric("Clean records", f"{cleaning['clean_rows']:,}", border=True, height="stretch")
        c4.metric(
            "Missing cells imputed",
            f"{cleaning['total_missing_cells']:,}",
            border=True,
            height="stretch",
        )

    col_target, col_mi = st.columns(2)
    with col_target:
        with st.container(border=True):
            st.markdown("**Target class distribution**")
            target_df = pd.DataFrame(
                [
                    {"Class": meta["negative_label_name"], "Count": cleaning["negative_count"]},
                    {"Class": meta["positive_label_name"], "Count": cleaning["positive_count"]},
                ]
            )
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "item"},
                    "dataset": {"source": target_df},
                    "xAxis": {"type": "category"},
                    "yAxis": {"type": "value"},
                    "grid": {"left": 55, "right": 20, "top": 25, "bottom": 45},
                    "series": [{"type": "bar", "encode": {"x": "Class", "y": "Count"}}],
                },
                height=310,
                alt=f"Target class counts for {meta['display_name']}: {cleaning['positive_count']} positive vs {cleaning['negative_count']} negative",
            )

    with col_mi:
        with st.container(border=True):
            st.markdown("**Top features by Mutual Information (training split)**")
            mi_df = pd.DataFrame(eda["mutual_information"][:10])
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis"},
                    "dataset": {"source": mi_df},
                    "xAxis": {"type": "value"},
                    "yAxis": {"type": "category", "inverse": True},
                    "grid": {"left": 155, "right": 25, "top": 25, "bottom": 35},
                    "series": [{"type": "bar", "encode": {"x": "score", "y": "feature"}}],
                },
                height=310,
                alt=f"Top 10 features ranked by mutual information for {meta['display_name']}, led by {mi_df.iloc[0]['feature']}",
            )

    with st.container(border=True):
        st.subheader("Generated Matplotlib & Seaborn EDA plots", icon=":material/image:")
        st.caption(
            "Generated by `eda.py` during pipeline execution and saved under `notebooks/eda_plots/`."
        )
        p1, p2 = st.columns(2)
        with p1:
            st.image(
                str(BASE_DIR / eda["correlation_heatmap_plot"]),
                caption="Feature correlation heatmap",
                alt=f"Correlation heatmap of top medical features and target for {meta['display_name']}",
            )
        with p2:
            st.image(
                str(BASE_DIR / eda["feature_distributions_plot"]),
                caption="Top 6 feature distributions split by target outcome",
                alt=f"Distribution plots of the six highest-ranked features split by outcome for {meta['display_name']}",
            )


def render_methodology_view(meta: dict[str, Any]) -> None:
    """Render UCI dataset metadata, preprocessing anti-leakage steps, and feature schema."""
    with st.container(border=True):
        st.subheader("UCI Machine Learning Repository source", icon=":material/menu_book:")
        st.table(
            {
                "Dataset": meta["uci_name"],
                "UCI ID": str(meta["uci_id"]),
                "Source URL": meta["source_url"],
                "Description": meta["description"],
                "Split strategy": (
                    f"80% Train ({meta['split_summary']['train_rows']}) / "
                    f"20% Test ({meta['split_summary']['test_rows']}), Stratified, random_state={meta['random_state']}"
                ),
                "Transformed features": str(meta["split_summary"]["transformed_feature_count"]),
            },
            border="horizontal",
            width="content",
            alt=f"UCI source metadata and split summary for {meta['display_name']}",
        )

    with st.container(border=True):
        st.subheader("Anti-leakage preprocessing pipeline", icon=":material/security:")
        st.markdown(
            """
            1. **Deduplication before splitting:** Exact duplicate rows are dropped before `train_test_split` so identical patient records never appear in both training and evaluation sets.
            2. **Identifier removal:** Non-predictive IDs (such as patient `ID` in Breast Cancer Wisconsin) are dropped prior to modeling.
            3. **In-pipeline imputation, encoding, and scaling:** `SimpleImputer`, `OrdinalEncoder` / `OneHotEncoder`, and `StandardScaler` are encapsulated inside a scikit-learn `ColumnTransformer` + `Pipeline`, fitted strictly on training folds during 5-fold cross-validation and on `X_train` before final evaluation.
            4. **Training-prediction parity:** Saved `.joblib` files store the entire fitted `Pipeline`, guaranteeing identical transformations at prediction time.
            """
        )

    with st.container(border=True):
        st.subheader("Feature schema summary", icon=":material/table_chart:")
        schema_rows = []
        for item in meta["feature_schema"]:
            if item["kind"] in ("int", "float"):
                details = f"Range: {item['min']:.2f} – {item['max']:.2f} (median {item['median']:.2f})"
            else:
                details = f"Options: {', '.join(str(o) for o in item['options'])}"
            schema_rows.append(
                {
                    "Feature": item["name"],
                    "Type": item["kind"],
                    "Summary": details,
                }
            )
        st.dataframe(
            pd.DataFrame(schema_rows),
            hide_index=True,
            alt=f"Feature schema and value ranges for {meta['display_name']}",
        )


def main() -> None:
    """Entry point for the Streamlit dashboard."""
    summary = load_evaluation_summary()

    # Sidebar: global disease selector & model selector
    with st.sidebar:
        st.title("Clinical ML Explorer", icon=":material/biotech:")
        st.caption("CodeAlpha Internship — Task 4")

        disease_keys = list(DISEASE_CONFIGS.keys())
        selected_disease = st.radio(
            "Select disease module",
            options=disease_keys,
            format_func=lambda k: DISEASE_CONFIGS[k].display_name,
            key="selected_disease",
        )

        meta = summary[selected_disease]
        model_options = [m["model_key"] for m in meta["models"]]
        model_names = {m["model_key"]: m["model_name"] for m in meta["models"]}
        best_key = meta["best_model_key"]

        default_idx = model_options.index(best_key) if best_key in model_options else 0
        selected_model = st.selectbox(
            "Select trained classifier",
            options=model_options,
            index=default_idx,
            format_func=lambda k: (
                f"{model_names[k]} (Recommended)" if k == best_key else model_names[k]
            ),
            key=f"selected_model_{selected_disease}",
        )

        st.space("small")
        st.caption(
            f"UCI ID: {meta['uci_id']} · Clean records: {meta['cleaning_summary']['clean_rows']}"
        )
        st.caption("Reproducibility seed: random_state=42")

    # Main header & mandatory educational disclaimer
    st.title(f"{meta['display_name']}", icon=":material/medical_services:")
    st.caption(meta["description"])

    st.warning(
        "This application is built strictly for educational machine learning demonstration using "
        "public UCI Machine Learning Repository datasets. Predictions are statistical estimates, "
        "lack clinical validation, and must never be used for medical diagnosis or treatment decisions.",
        title="Educational medical disclaimer — not a clinical diagnosis",
        icon=":material/health_and_safety:",
    )

    # KPI summary strip
    selected_metrics = next(
        m for m in meta["models"] if m["model_key"] == selected_model
    )["test_metrics"]
    with st.grid(4):
        st.metric(
            "Clean dataset size",
            f"{meta['cleaning_summary']['clean_rows']:,}",
            border=True,
            height="stretch",
        )
        st.metric(
            "Selected classifier",
            model_names[selected_model],
            border=True,
            height="stretch",
        )
        st.metric(
            "Test accuracy",
            f"{selected_metrics['accuracy'] * 100:.2f}%",
            border=True,
            height="stretch",
        )
        st.metric(
            "Test ROC-AUC",
            f"{selected_metrics['roc_auc']:.4f}",
            border=True,
            height="stretch",
        )

    # View navigation toolbar
    active_view = st.segmented_control(
        "Dashboard section",
        options=["Risk prediction", "Model comparison", "Exploratory analysis", "Methodology & data"],
        default="Risk prediction",
        required=True,
        label_visibility="collapsed",
        key="active_view",
    )

    if active_view == "Risk prediction":
        render_prediction_view(selected_disease, selected_model, meta)
    elif active_view == "Model comparison":
        render_model_comparison_view(meta)
    elif active_view == "Exploratory analysis":
        render_eda_view(meta)
    else:
        render_methodology_view(meta)


if __name__ == "__main__":
    main()
