# CodeAlpha Internship — Task 4: Disease Prediction from Medical Data

An end-to-end, reproducible Machine Learning application that predicts the risk probability of three medical conditions using legitimate datasets from the **UCI Machine Learning Repository**, complete with leak-free preprocessing, exploratory data analysis (EDA), multi-model evaluation, Joblib model persistence, automated tests, and a dark-themed interactive **Streamlit** dashboard.

> **Educational Medical Disclaimer:** This project is built strictly for educational and machine learning demonstration purposes. None of the models have clinical validation, and predicted probabilities must **never** be used for medical diagnosis, clinical screening, or treatment decisions.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Objectives](#objectives)
- [Technologies Used](#technologies-used)
- [Dataset Sources](#dataset-sources)
- [Project Structure](#project-structure)
- [Installation Instructions](#installation-instructions)
- [How to Run](#how-to-run)
- [Model Evaluation Results](#model-evaluation-results)
- [Exploratory Data Analysis & Visuals](#exploratory-data-analysis--visuals)
- [Limitations & Disclaimer](#limitations--disclaimer)

---

## Project Overview

Early risk estimation from structured clinical measurements and symptom questionnaires is a foundational problem in healthcare machine learning. This project implements a complete workflow across three distinct medical tabular datasets:

1. **Diabetes (Early Stage Risk Prediction)** — mixed numeric and categorical symptom features, with pre-split duplicate removal.
2. **Heart Disease (Cleveland)** — clinical vitals, nominal categories, and real missing values (`ca`, `thal`) handled inside the scikit-learn pipeline.
3. **Breast Cancer Wisconsin (Diagnostic)** — 30 continuous fine-needle aspirate morphological features with patient ID removal.

Four classifiers (**Logistic Regression**, **Support Vector Machine**, **Random Forest**, and **XGBoost**) are trained inside scikit-learn `Pipeline` objects with `random_state=42`, evaluated with both **5-fold stratified cross-validation** and a **stratified 80/20 held-out test split**, saved with **Joblib**, and served through an interactive dark-themed **Streamlit** web application.

---

## Objectives

- Collect and document legitimate public datasets from the UCI Machine Learning Repository.
- Build a leak-free preprocessing pipeline handling duplicates, missing values, categorical encoding, and feature scaling.
- Perform Exploratory Data Analysis (target distributions, correlation heatmaps, feature distributions, and Mutual Information rankings).
- Train, cross-validate, and compare four ML classifiers using Accuracy, Precision, Recall, F1-score, Confusion Matrices, and ROC-AUC.
- Persist trained pipelines and preprocessors with Joblib and verify training–prediction preprocessing parity.
- Deliver an accessible, dark-themed Streamlit dashboard with interactive patient forms, risk probability gauges, model comparison charts, and clear educational disclaimers.

---

## Technologies Used

| Category | Tools & Libraries |
| :--- | :--- |
| **Language** | Python 3.14 |
| **Data Manipulation** | Pandas, NumPy, `ucimlrepo` |
| **Visualization** | Matplotlib, Seaborn, Apache ECharts (via `st.echarts_chart`) |
| **Machine Learning** | Scikit-learn (`LogisticRegression`, `CalibratedClassifierCV` + `SVC`, `RandomForestClassifier`, `ColumnTransformer`, `Pipeline`), XGBoost (`XGBClassifier`) |
| **Persistence** | Joblib |
| **Web Dashboard** | Streamlit (`>= 1.68.0`) |
| **Testing** | Python `unittest`, `streamlit.testing.v1.AppTest`, Streamlit Agent API |

---

## Dataset Sources

All three datasets were obtained directly from the **UCI Machine Learning Repository** via `ucimlrepo`:

| Disease Module | UCI ID | Official Dataset Name | Raw Rows | Clean Rows | Features | Missing Cells | Target Mapping | Source Link |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| **Diabetes** | `529` | Early Stage Diabetes Risk Prediction | 520 | 251 *(269 exact duplicates removed before split)* | 16 (1 numeric, 15 categorical) | 0 | `Positive` -> `1` (173), `Negative` -> `0` (78) | [UCI ID 529](https://archive.ics.uci.edu/dataset/529/early+stage+diabetes+risk+prediction+dataset) |
| **Heart Disease** | `45` | Heart Disease (Cleveland) | 303 | 303 | 13 (6 numeric, 3 binary, 4 nominal categorical) | 6 (`ca`: 4, `thal`: 2) | `num > 0` -> `1` (139), `num == 0` -> `0` (164) | [UCI ID 45](https://archive.ics.uci.edu/dataset/45/heart+disease) |
| **Breast Cancer** | `17` | Breast Cancer Wisconsin (Diagnostic) | 569 | 569 | 30 continuous (`ID` dropped) | 0 | `M` -> `1` (212), `B` -> `0` (357) | [UCI ID 17](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic) |

### Anti-Data-Leakage Design
- **Pre-split Deduplication:** In UCI ID 529, 269 rows are exact duplicates. Removing duplicates *before* `train_test_split` ensures identical records never appear in both training and test splits.
- **In-Pipeline Imputation, Encoding & Scaling:** `SimpleImputer`, `OrdinalEncoder` / `OneHotEncoder`, and `StandardScaler` are wrapped inside each model's `ColumnTransformer` + `Pipeline`, fitted strictly inside each cross-validation training fold and on `X_train`.
- **Reproducibility:** All splits, 5-fold `StratifiedKFold`, and classifiers use `random_state=42`.

---

## Project Structure

```text
CodeAlpha_Disease_Prdiction/
├── .streamlit/
│   └── config.toml                 # Dark-themed Streamlit configuration
├── datasets/
│   ├── diabetes.csv                # UCI ID 529 raw CSV
│   ├── heart_disease.csv           # UCI ID 45 raw CSV
│   ├── breast_cancer.csv           # UCI ID 17 raw CSV
│   └── dataset_metadata.json       # Official UCI metadata & variable catalog
├── models/
│   ├── evaluation_summary.json     # Combined CV, test, ROC, and EDA summary
│   ├── diabetes/                   # preprocessor.joblib, 4 models, best_model.joblib, metadata.json
│   ├── heart_disease/              # preprocessor.joblib, 4 models, best_model.joblib, metadata.json
│   └── breast_cancer/              # preprocessor.joblib, 4 models, best_model.joblib, metadata.json
├── notebooks/
│   ├── eda_analysis.ipynb          # Interactive Jupyter notebook for dataset EDA
│   └── eda_plots/                  # Generated Matplotlib/Seaborn PNG plots per disease
├── src/
│   └── download_data.py            # Existing UCI download helper script
├── app.py                          # Streamlit dark-themed web application
├── eda.py                          # Exploratory Data Analysis plot generator
├── preprocessing.py                # Cleaning, encoding, scaling, and stratified splitting
├── train_model.py                  # Training, 5-fold CV, evaluation, and Joblib saving
├── test_suite.py                   # Automated preprocessing, model parity, and AppTest suite
├── requirements.txt                # Project Python dependencies
└── README.md                       # Project documentation
```

---

## Installation Instructions

1. **Clone or open the project folder:**
   ```bash
   cd CodeAlpha_Disease_Prdiction
   ```

2. **(Recommended) Create and activate a virtual environment:**
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # macOS / Linux:
   source .venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
   *(If you are on a CPU-only environment and prefer a smaller download for XGBoost, `pip install xgboost-cpu` provides the same `xgboost` Python API.)*

---

## How to Run

### 1. Run Preprocessing Verification (Optional)
```bash
python preprocessing.py
```

### 2. Generate EDA Plots Only (Optional)
```bash
python eda.py
```

### 3. Train, Cross-Validate, Evaluate & Save All Models
```bash
python train_model.py
```
This trains all 12 pipelines (4 models × 3 diseases), generates all EDA plots in `notebooks/eda_plots/`, and saves all `.joblib` artifacts and `evaluation_summary.json` under `models/`.

### 4. Run Automated Tests
```bash
python test_suite.py
```

### 5. Launch the Streamlit Dashboard
```bash
streamlit run app.py
```
Open the local URL printed by Streamlit (typically `http://localhost:8501`) in your browser.

---

## Model Evaluation Results

All metrics below were measured on the **held-out stratified 20% test set** alongside **5-fold stratified cross-validation** on the training set (`random_state=42`).

### 1. Diabetes — Early Stage Risk (Train: 200 | Test: 51)

| Model | Accuracy | Precision | Recall | F1-Score | Test ROC-AUC | 5-Fold CV ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 0.8039 | 0.9310 | 0.7714 | 0.8438 | 0.9196 | 0.9674 ± 0.0074 |
| Support Vector Machine | 0.9020 | 0.9688 | 0.8857 | 0.9254 | 0.9589 | 0.9829 ± 0.0116 |
| **Random Forest (Best)** | **0.9412** | **1.0000** | **0.9143** | **0.9552** | **0.9679** | 0.9789 ± 0.0128 |
| XGBoost | 0.8824 | 1.0000 | 0.8286 | 0.9062 | 0.9571 | 0.9762 ± 0.0089 |

### 2. Heart Disease — Cleveland (Train: 242 | Test: 61)

| Model | Accuracy | Precision | Recall | F1-Score | Test ROC-AUC | 5-Fold CV ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 0.8689 | 0.8125 | 0.9286 | 0.8667 | 0.9578 | 0.9069 ± 0.0177 |
| **Support Vector Machine (Best)** | **0.9016** | **0.8667** | **0.9286** | **0.8966** | **0.9600** | 0.8860 ± 0.0176 |
| Random Forest | 0.8689 | 0.8125 | 0.9286 | 0.8667 | 0.9529 | 0.8926 ± 0.0289 |
| XGBoost | 0.8852 | 0.8387 | 0.9286 | 0.8814 | 0.9481 | 0.8679 ± 0.0281 |

### 3. Breast Cancer Wisconsin — Diagnostic (Train: 455 | Test: 114)

| Model | Accuracy | Precision | Recall | F1-Score | Test ROC-AUC | 5-Fold CV ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression (Best)** | 0.9649 | 0.9750 | 0.9286 | 0.9512 | **0.9960** | **0.9958 ± 0.0047** |
| Support Vector Machine | **0.9737** | 0.9756 | **0.9524** | **0.9639** | 0.9947 | 0.9949 ± 0.0050 |
| Random Forest | 0.9649 | **1.0000** | 0.9048 | 0.9500 | 0.9942 | 0.9889 ± 0.0070 |
| XGBoost | 0.9649 | **1.0000** | 0.9048 | 0.9500 | 0.9940 | 0.9928 ± 0.0046 |

---

## Exploratory Data Analysis & Visuals

Generated Matplotlib & Seaborn charts are stored under `notebooks/eda_plots/` for each disease (`target_distribution.png`, `correlation_heatmap.png`, `feature_distributions.png`, `feature_importance.png`) and are also embedded inside the dashboard's **Exploratory analysis** tab.

### Sample Generated EDA Charts

| Diabetes Correlation Heatmap | Heart Disease Feature Distributions | Breast Cancer Feature Importance |
| :---: | :---: | :---: |
| ![Diabetes Correlation Heatmap](notebooks/eda_plots/diabetes/correlation_heatmap.png) | ![Heart Disease Distributions](notebooks/eda_plots/heart_disease/feature_distributions.png) | ![Breast Cancer Importance](notebooks/eda_plots/breast_cancer/feature_importance.png) |

### Streamlit Dashboard Views
When running `streamlit run app.py`, the dark-themed dashboard provides four views:
1. **Risk prediction** — Schema-validated patient input form, predicted risk probability gauge, and cross-model consensus bar chart.
2. **Model comparison** — Evaluation table, grouped metric chart, multi-model ROC curves, confusion matrix heatmap, and feature importance weights.
3. **Exploratory analysis** — Data quality metrics, target class balance, Mutual Information rankings, and generated Seaborn/Matplotlib plots.
4. **Methodology & data** — Official UCI citations, anti-leakage pipeline documentation, and complete feature schema ranges.

---

## Limitations & Disclaimer

- **Small Sample Sizes:** After deduplication, Diabetes contains 251 unique records, Heart Disease contains 303 records, and Breast Cancer contains 569 records. Small tabular benchmarks can exhibit variance across random splits.
- **Population & Feature Scope:** Each dataset reflects the specific cohort, measurement protocol, and historical context of its original study and does not represent general clinical populations.
- **No Clinical Validity:** This software is not a medical device, has not undergone clinical trials or regulatory review, and provides statistical pattern estimates for **educational purposes only**. Always consult qualified healthcare professionals for medical evaluation or diagnosis.
