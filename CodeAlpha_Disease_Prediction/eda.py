"""
eda.py
------
Exploratory Data Analysis (EDA) module for all three UCI medical datasets.

Generates publication-quality Matplotlib and Seaborn charts saved under
notebooks/eda_plots/<disease_key>/ for:
1. Target class distribution
2. Feature correlation heatmap
3. Top feature distributions split by target class
4. Feature importance ranking (Mutual Information on training data)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend so script runs cleanly anywhere
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_selection import mutual_info_classif

from preprocessing import DISEASE_CONFIGS, RANDOM_STATE, prepare_train_test_data

BASE_DIR = Path(__file__).resolve().parent
EDA_PLOTS_DIR = BASE_DIR / "notebooks" / "eda_plots"

# Dark-slate palette matching the Streamlit dashboard theme
DARK_BG = "#0F172A"
CARD_BG = "#1E293B"
TEXT_COLOR = "#F1F5F9"
MUTED_COLOR = "#94A3B8"
GRID_COLOR = "#334155"
PRIMARY_BLUE = "#60A5FA"
ACCENT_RED = "#F87171"
ACCENT_GREEN = "#34D399"


def _apply_dark_style() -> None:
    """Configure Matplotlib/Seaborn styling to match the dark dashboard."""
    plt.rcParams.update(
        {
            "figure.facecolor": DARK_BG,
            "axes.facecolor": CARD_BG,
            "axes.edgecolor": GRID_COLOR,
            "axes.labelcolor": TEXT_COLOR,
            "axes.titlecolor": TEXT_COLOR,
            "xtick.color": MUTED_COLOR,
            "ytick.color": MUTED_COLOR,
            "text.color": TEXT_COLOR,
            "grid.color": GRID_COLOR,
            "grid.alpha": 0.4,
            "legend.facecolor": CARD_BG,
            "legend.edgecolor": GRID_COLOR,
        }
    )


def _encode_for_eda(disease_key: str, X: pd.DataFrame) -> pd.DataFrame:
    """Convert categorical Yes/No and Gender columns into numeric 0/1 for correlation/MI."""
    df_num = X.copy()
    config = DISEASE_CONFIGS[disease_key]
    for col, cats in config.ordinal_categories.items():
        if col in df_num.columns:
            mapping = {cat: idx for idx, cat in enumerate(cats)}
            df_num[col] = df_num[col].map(mapping)
    for col in df_num.columns:
        df_num[col] = pd.to_numeric(df_num[col], errors="coerce")
        if df_num[col].isnull().any():
            df_num[col] = df_num[col].fillna(df_num[col].median())
    return df_num


def generate_eda_for_disease(
    disease_key: str, output_root: Path = EDA_PLOTS_DIR
) -> dict[str, Any]:
    """Generate and save all 4 EDA plots for a single disease dataset."""
    _apply_dark_style()
    bundle = prepare_train_test_data(disease_key)
    config = bundle["config"]
    X = bundle["X"]
    y = bundle["y"]
    X_train = bundle["X_train"]
    y_train = bundle["y_train"]

    out_dir = output_root / disease_key
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Target Distribution Plot
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    counts = y.value_counts().sort_index()
    labels = [config.negative_label_name, config.positive_label_name]
    colors = [ACCENT_GREEN, ACCENT_RED]
    bars = ax.bar(labels, [counts.get(0, 0), counts.get(1, 0)], color=colors, width=0.52)
    ax.set_title(f"{config.display_name} — Target Class Distribution", fontsize=13, pad=12)
    ax.set_ylabel("Number of Unique Records")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    total = len(y)
    for bar in bars:
        height = bar.get_height()
        pct = 100.0 * height / total if total else 0.0
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + max(total * 0.015, 1),
            f"{int(height)} ({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    ax.set_ylim(0, max(counts.values) * 1.18)
    fig.tight_layout()
    target_path = out_dir / "target_distribution.png"
    fig.savefig(target_path, dpi=150, facecolor=DARK_BG)
    plt.close(fig)

    # Numeric encoded dataframe for correlation and MI
    X_num = _encode_for_eda(disease_key, X)
    X_train_num = _encode_for_eda(disease_key, X_train)

    # Compute Mutual Information on X_train only (no test leakage)
    mi_scores = mutual_info_classif(
        X_train_num, y_train, random_state=RANDOM_STATE
    )
    mi_series = pd.Series(mi_scores, index=X_train_num.columns).sort_values(ascending=False)

    # 2. Correlation Heatmap
    corr_df = X_num.copy()
    corr_df["target"] = y.values
    corr_matrix = corr_df.corr()

    # For high-dimensional datasets (>16 features), show top 12 features correlated with target
    if corr_matrix.shape[0] > 18:
        top_cols = (
            corr_matrix["target"]
            .drop("target")
            .abs()
            .sort_values(ascending=False)
            .head(12)
            .index.tolist()
        )
        plot_corr = corr_df[top_cols + ["target"]].corr()
        heatmap_title = f"{config.display_name} — Top 12 Correlated Features Heatmap"
        fig_size = (10, 8)
    else:
        plot_corr = corr_matrix
        heatmap_title = f"{config.display_name} — Feature Correlation Heatmap"
        fig_size = (10.5, 8.5)

    fig, ax = plt.subplots(figsize=fig_size)
    sns.heatmap(
        plot_corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        linewidths=0.4,
        linecolor=DARK_BG,
        cbar_kws={"shrink": 0.8},
        annot_kws={"size": 8},
        ax=ax,
    )
    ax.set_title(heatmap_title, fontsize=13, pad=12)
    plt.xticks(rotation=45, ha="right", fontsize=9)
    plt.yticks(rotation=0, fontsize=9)
    fig.tight_layout()
    heatmap_path = out_dir / "correlation_heatmap.png"
    fig.savefig(heatmap_path, dpi=150, facecolor=DARK_BG)
    plt.close(fig)

    # 3. Top 6 Feature Distributions Split by Target Class
    top_6_features = mi_series.head(6).index.tolist()
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
    axes_flat = axes.flatten()
    plot_df = X.copy()
    plot_df["Outcome"] = y.map({0: config.negative_label_name, 1: config.positive_label_name})
    palette = {
        config.negative_label_name: ACCENT_GREEN,
        config.positive_label_name: ACCENT_RED,
    }

    for idx, feat in enumerate(top_6_features):
        ax = axes_flat[idx]
        if feat in config.ordinal_categories or X[feat].nunique() <= 5:
            sns.countplot(
                data=plot_df,
                x=feat,
                hue="Outcome",
                palette=palette,
                ax=ax,
            )
            ax.set_ylabel("Count")
        else:
            sns.histplot(
                data=plot_df,
                x=feat,
                hue="Outcome",
                palette=palette,
                kde=True,
                element="step",
                stat="density",
                common_norm=False,
                ax=ax,
            )
            ax.set_ylabel("Density")
        ax.set_title(f"{feat}", fontsize=11)
        ax.set_xlabel("")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        if idx != 0 and ax.get_legend() is not None:
            ax.get_legend().remove()

    fig.suptitle(
        f"{config.display_name} — Top 6 Informative Feature Distributions",
        fontsize=14,
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    dist_path = out_dir / "feature_distributions.png"
    fig.savefig(dist_path, dpi=150, facecolor=DARK_BG)
    plt.close(fig)

    # 4. Feature Importance (Mutual Information) Plot
    top_mi = mi_series.head(12).sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    ax.barh(top_mi.index, top_mi.values, color=PRIMARY_BLUE)
    ax.set_title(
        f"{config.display_name} — Top Predictive Features (Mutual Information on Train Set)",
        fontsize=12.5,
        pad=12,
    )
    ax.set_xlabel("Mutual Information Score")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    fig.tight_layout()
    importance_path = out_dir / "feature_importance.png"
    fig.savefig(importance_path, dpi=150, facecolor=DARK_BG)
    plt.close(fig)

    return {
        "disease_key": disease_key,
        "target_distribution_plot": str(target_path.relative_to(BASE_DIR)).replace("\\", "/"),
        "correlation_heatmap_plot": str(heatmap_path.relative_to(BASE_DIR)).replace("\\", "/"),
        "feature_distributions_plot": str(dist_path.relative_to(BASE_DIR)).replace("\\", "/"),
        "feature_importance_plot": str(importance_path.relative_to(BASE_DIR)).replace("\\", "/"),
        "mutual_information": [
            {"feature": str(k), "score": round(float(v), 5)}
            for k, v in mi_series.items()
        ],
        "correlation_matrix": {
            "columns": list(plot_corr.columns),
            "values": [
                [round(float(val), 3) for val in row]
                for row in plot_corr.values
            ],
        },
    }


def generate_all_eda() -> dict[str, Any]:
    """Run EDA generation for all configured diseases."""
    results: dict[str, Any] = {}
    for key in DISEASE_CONFIGS:
        print(f"Generating EDA plots for {key}...")
        results[key] = generate_eda_for_disease(key)
    return results


if __name__ == "__main__":
    summary = generate_all_eda()
    for k, v in summary.items():
        print(f"[{k}] top 3 MI features: {v['mutual_information'][:3]}")
