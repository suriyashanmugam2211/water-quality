"""Evaluation, feature importance, EDA summary, and publication-grade visualizations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.preprocessing import (
    FEATURE_COLUMNS,
    FEATURE_METADATA,
    TARGET_COLUMN,
    clean_and_split_data,
    compute_iqr_outliers,
    explore_dataset,
    load_dataset,
)
from src.train import MODEL_SPECS

plt.rcParams.update(
    {
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "axes.edgecolor": "#CBD5E1",
        "axes.labelcolor": "#0F172A",
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "text.color": "#0F172A",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
    }
)


def _compute_histogram_bins(df: pd.DataFrame) -> dict[str, Any]:
    """Compute binned histograms per feature (overall and split by Potability) for interactive charts."""
    histograms: dict[str, Any] = {}
    for col in FEATURE_COLUMNS:
        valid = df[[col, TARGET_COLUMN]].dropna()
        vals = valid[col].to_numpy()
        counts_all, bin_edges = np.histogram(vals, bins=16)
        vals_0 = valid.loc[valid[TARGET_COLUMN] == 0, col].to_numpy()
        vals_1 = valid.loc[valid[TARGET_COLUMN] == 1, col].to_numpy()
        counts_0, _ = np.histogram(vals_0, bins=bin_edges)
        counts_1, _ = np.histogram(vals_1, bins=bin_edges)
        histograms[col] = {
            "bins": [
                {
                    "bin_start": round(float(bin_edges[i]), 2),
                    "bin_end": round(float(bin_edges[i + 1]), 2),
                    "label": f"{bin_edges[i]:.1f}-{bin_edges[i + 1]:.1f}",
                    "total": int(counts_all[i]),
                    "non_potable": int(counts_0[i]),
                    "potable": int(counts_1[i]),
                }
                for i in range(len(counts_all))
            ]
        }
    return histograms


def _compute_boxplot_stats(df: pd.DataFrame) -> dict[str, Any]:
    """Compute five-number summary comparing Non-potable (0) vs Potable (1) samples."""
    stats: dict[str, Any] = {}
    for col in FEATURE_COLUMNS:
        col_stats: dict[str, Any] = {}
        for label_val, label_key in [(0, "non_potable"), (1, "potable")]:
            s = df.loc[df[TARGET_COLUMN] == label_val, col].dropna()
            q1 = float(s.quantile(0.25))
            q3 = float(s.quantile(0.75))
            iqr = q3 - q1
            low_whisker = float(s[s >= q1 - 1.5 * iqr].min())
            high_whisker = float(s[s <= q3 + 1.5 * iqr].max())
            col_stats[label_key] = {
                "count": int(len(s)),
                "min": round(float(s.min()), 3),
                "whisker_low": round(low_whisker, 3),
                "q1": round(q1, 3),
                "median": round(float(s.median()), 3),
                "mean": round(float(s.mean()), 3),
                "q3": round(q3, 3),
                "whisker_high": round(high_whisker, 3),
                "max": round(float(s.max()), 3),
            }
        stats[col] = col_stats
    return stats


def _generate_eda_visualizations(df: pd.DataFrame, viz_dir: Path) -> None:
    """Create Phase 3 Exploratory Data Analysis visualizations."""
    palette_map = {0: "#DC2626", 1: "#059669"}

    # 1. Potability Distribution Bar Chart
    fig, ax = plt.subplots(figsize=(7, 4.5))
    counts = df[TARGET_COLUMN].value_counts().sort_index()
    bars = ax.bar(
        ["Non-potable (0)", "Potable (1)"],
        [counts.get(0, 0), counts.get(1, 0)],
        color=["#DC2626", "#059669"],
        width=0.52,
        edgecolor="#0F172A",
        linewidth=0.6,
    )
    for bar in bars:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + 30,
            f"{int(height):,}",
            ha="center",
            va="bottom",
            fontweight="bold",
        )
    ax.set_title("Water Potability Class Distribution")
    ax.set_ylabel("Number of Water Samples")
    ax.set_ylim(0, max(counts.values) * 1.15)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(viz_dir / "01_potability_distribution_bar.png", dpi=150)
    plt.close(fig)

    # 2. Potability Percentage Pie Chart
    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.pie(
        [counts.get(0, 0), counts.get(1, 0)],
        labels=["Non-potable (Unsafe)", "Potable (Safe)"],
        autopct="%1.1f%%",
        startangle=90,
        colors=["#DC2626", "#059669"],
        wedgeprops={"edgecolor": "#FFFFFF", "linewidth": 2},
        textprops={"fontsize": 11, "fontweight": "bold"},
    )
    ax.set_title("Water Potability Share (%)")
    fig.tight_layout()
    fig.savefig(viz_dir / "02_potability_percentage_pie.png", dpi=150)
    plt.close(fig)

    # 3. Missing-Value Analysis
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    missing = df[FEATURE_COLUMNS].isnull().sum().sort_values(ascending=True)
    missing_pct = (missing / len(df) * 100.0).round(2)
    colors = ["#0284C7" if v > 0 else "#CBD5E1" for v in missing.values]
    bars = ax.barh(missing.index, missing.values, color=colors, edgecolor="#0F172A", linewidth=0.5)
    for bar, pct in zip(bars, missing_pct.values):
        w = bar.get_width()
        ax.text(
            w + 15,
            bar.get_y() + bar.get_height() / 2,
            f"{int(w)} ({pct:.1f}%)" if w > 0 else "0 (0.0%)",
            va="center",
            fontsize=9,
        )
    ax.set_title("Missing Values by Chemical & Physical Parameter")
    ax.set_xlabel("Missing Record Count")
    ax.set_xlim(0, max(missing.values) * 1.25 if max(missing.values) > 0 else 10)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(viz_dir / "03_missing_values_analysis.png", dpi=150)
    plt.close(fig)

    # 4. Feature Distribution Histograms
    fig, axes = plt.subplots(3, 3, figsize=(13, 10))
    for idx, col in enumerate(FEATURE_COLUMNS):
        ax = axes.flat[idx]
        sns.histplot(
            data=df,
            x=col,
            hue=TARGET_COLUMN,
            palette=palette_map,
            bins=24,
            kde=True,
            ax=ax,
            alpha=0.45,
            legend=(idx == 0),
        )
        ax.set_title(f"{FEATURE_METADATA[col]['display_name']} ({FEATURE_METADATA[col]['unit']})")
        ax.set_xlabel(col)
        ax.set_ylabel("Count")
        if idx == 0 and ax.get_legend():
            ax.get_legend().set_title("Potability")
    fig.suptitle("Feature Distributions Split by Potability", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(viz_dir / "04_feature_distributions.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 5. Boxplots Comparing Potable vs Non-potable Samples
    fig, axes = plt.subplots(3, 3, figsize=(13, 10))
    for idx, col in enumerate(FEATURE_COLUMNS):
        ax = axes.flat[idx]
        sns.boxplot(
            data=df,
            x=TARGET_COLUMN,
            y=col,
            hue=TARGET_COLUMN,
            palette=palette_map,
            legend=False,
            ax=ax,
            fliersize=2.5,
        )
        ax.set_title(f"{FEATURE_METADATA[col]['display_name']} by Potability")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Non-potable (0)", "Potable (1)"])
        ax.set_xlabel("")
        ax.set_ylabel(FEATURE_METADATA[col]["unit"])
    fig.suptitle(
        "Boxplots Comparing Potable vs Non-Potable Water Samples",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(viz_dir / "05_feature_boxplots_by_potability.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 6. Feature Correlation Heatmap
    fig, ax = plt.subplots(figsize=(10, 8))
    corr = df[FEATURE_COLUMNS + [TARGET_COLUMN]].corr()
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Water Quality Parameters & Potability Correlation Matrix")
    fig.tight_layout()
    fig.savefig(viz_dir / "06_correlation_heatmap.png", dpi=150)
    plt.close(fig)

    # 7. Outlier Analysis (IQR Percentage by Feature)
    outliers = compute_iqr_outliers(df)
    outlier_df = pd.DataFrame(outliers).sort_values("outlier_pct", ascending=True)
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    bars = ax.barh(
        outlier_df["display_name"],
        outlier_df["outlier_pct"],
        color="#D97706",
        edgecolor="#0F172A",
        linewidth=0.5,
    )
    for bar, count in zip(bars, outlier_df["outlier_count"]):
        w = bar.get_width()
        ax.text(
            w + 0.12,
            bar.get_y() + bar.get_height() / 2,
            f"{w:.2f}% ({int(count)} rows)",
            va="center",
            fontsize=9,
        )
    ax.set_title("Outlier Rate per Feature (1.5 x IQR Rule)")
    ax.set_xlabel("Percentage of Records Outside IQR Fences (%)")
    ax.set_xlim(0, max(outlier_df["outlier_pct"].max() * 1.35, 2.0))
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(viz_dir / "07_outlier_analysis.png", dpi=150)
    plt.close(fig)


def evaluate_and_report(
    csv_path: str | Path | None = None,
    models_dir: str | Path | None = None,
    viz_dir: str | Path | None = None,
    reports_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate all serialized models on the held-out test set and write reports & charts."""
    project_root = Path(__file__).resolve().parent.parent
    target_models_dir = Path(models_dir) if models_dir else project_root / "models"
    target_viz_dir = Path(viz_dir) if viz_dir else project_root / "visualizations"
    target_reports_dir = Path(reports_dir) if reports_dir else project_root / "reports"

    target_viz_dir.mkdir(parents=True, exist_ok=True)
    target_reports_dir.mkdir(parents=True, exist_ok=True)

    df = load_dataset(csv_path)
    eda_summary = explore_dataset(df)
    outliers_summary = compute_iqr_outliers(df)
    histograms = _compute_histogram_bins(df)
    boxplots = _compute_boxplot_stats(df)

    _, X_test, _, y_test, split_summary = clean_and_split_data(df)

    with open(target_models_dir / "model_metadata.json", "r", encoding="utf-8") as fh:
        model_metadata = json.load(fh)

    _generate_eda_visualizations(df, target_viz_dir)

    evaluation_rows = []
    detailed_models: dict[str, Any] = {}
    feature_importances: dict[str, list[dict[str, Any]]] = {}

    for key, spec in MODEL_SPECS.items():
        model = joblib.load(target_models_dir / spec["filename"])
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

        acc = float(accuracy_score(y_test, y_pred))
        prec_potable = float(precision_score(y_test, y_pred, pos_label=1, zero_division=0))
        rec_potable = float(recall_score(y_test, y_pred, pos_label=1, zero_division=0))
        f1_potable = float(f1_score(y_test, y_pred, pos_label=1, zero_division=0))

        prec_unsafe = float(precision_score(y_test, y_pred, pos_label=0, zero_division=0))
        rec_unsafe = float(recall_score(y_test, y_pred, pos_label=0, zero_division=0))
        f1_unsafe = float(f1_score(y_test, y_pred, pos_label=0, zero_division=0))

        f1_macro = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
        f1_weighted = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))
        roc_auc = float(roc_auc_score(y_test, y_proba))

        cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
        cls_report_dict = classification_report(
            y_test,
            y_pred,
            target_names=["Non-potable (0)", "Potable (1)"],
            output_dict=True,
            zero_division=0,
        )
        cls_report_text = classification_report(
            y_test,
            y_pred,
            target_names=["Non-potable (0)", "Potable (1)"],
            zero_division=0,
        )

        evaluation_rows.append(
            {
                "model_key": key,
                "model_name": spec["name"],
                "accuracy": round(acc, 4),
                "precision_potable": round(prec_potable, 4),
                "recall_potable": round(rec_potable, 4),
                "f1_potable": round(f1_potable, 4),
                "precision_unsafe": round(prec_unsafe, 4),
                "recall_unsafe": round(rec_unsafe, 4),
                "f1_unsafe": round(f1_unsafe, 4),
                "f1_macro": round(f1_macro, 4),
                "f1_weighted": round(f1_weighted, 4),
                "roc_auc": round(roc_auc, 4),
                "tn": int(cm[0, 0]),
                "fp": int(cm[0, 1]),
                "fn": int(cm[1, 0]),
                "tp": int(cm[1, 1]),
            }
        )

        detailed_models[key] = {
            "model_key": key,
            "model_name": spec["name"],
            "pipeline": spec["pipeline_desc"],
            "accuracy": round(acc, 4),
            "precision_potable": round(prec_potable, 4),
            "recall_potable": round(rec_potable, 4),
            "f1_potable": round(f1_potable, 4),
            "precision_unsafe": round(prec_unsafe, 4),
            "recall_unsafe": round(rec_unsafe, 4),
            "f1_unsafe": round(f1_unsafe, 4),
            "f1_macro": round(f1_macro, 4),
            "f1_weighted": round(f1_weighted, 4),
            "roc_auc": round(roc_auc, 4),
            "confusion_matrix": cm.tolist(),
            "classification_report": cls_report_dict,
            "classification_report_text": cls_report_text,
        }

        classifier = model.named_steps["classifier"]
        if hasattr(classifier, "feature_importances_"):
            importances = classifier.feature_importances_
            ranked = sorted(
                [
                    {
                        "feature": feat,
                        "display_name": FEATURE_METADATA[feat]["display_name"],
                        "unit": FEATURE_METADATA[feat]["unit"],
                        "importance": round(float(imp), 6),
                        "importance_pct": round(float(imp * 100.0), 2),
                    }
                    for feat, imp in zip(FEATURE_COLUMNS, importances)
                ],
                key=lambda item: item["importance"],
                reverse=True,
            )
            feature_importances[key] = ranked

    perf_df = pd.DataFrame(evaluation_rows)
    perf_df.to_csv(target_reports_dir / "model_performance.csv", index=False)

    # 8. Model Performance Comparison Chart
    fig, ax = plt.subplots(figsize=(10, 5.2))
    metrics_to_plot = [
        ("accuracy", "Accuracy"),
        ("precision_potable", "Precision (Potable)"),
        ("recall_potable", "Recall (Potable)"),
        ("f1_potable", "F1-Score (Potable)"),
        ("recall_unsafe", "Recall (Non-potable / Safety)"),
    ]
    x = np.arange(len(perf_df))
    bar_width = 0.15
    palette = ["#0F172A", "#0284C7", "#0EA5E9", "#059669", "#D97706"]

    for i, (col, label) in enumerate(metrics_to_plot):
        offset = (i - 2) * bar_width
        bars = ax.bar(x + offset, perf_df[col], width=bar_width, label=label, color=palette[i])
        for b in bars:
            h = b.get_height()
            ax.text(
                b.get_x() + b.get_width() / 2,
                h + 0.012,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                rotation=90,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(perf_df["model_name"], fontweight="bold")
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score (0.0 - 1.0)")
    ax.set_title("Held-Out Test Set Performance Comparison Across Models")
    ax.legend(loc="upper right", ncol=2, frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(target_viz_dir / "08_model_performance_comparison.png", dpi=150)
    plt.close(fig)

    # 9. Confusion Matrices Comparison
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
    for idx, (key, spec) in enumerate(MODEL_SPECS.items()):
        cm = np.array(detailed_models[key]["confusion_matrix"])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            ax=axes[idx],
            xticklabels=["Pred Non-potable", "Pred Potable"],
            yticklabels=["Actual Non-potable", "Actual Potable"],
            annot_kws={"size": 12, "fontweight": "bold"},
        )
        axes[idx].set_title(spec["name"])
    fig.suptitle("Confusion Matrices on 20% Stratified Test Split", fontsize=13, fontweight="bold", y=1.03)
    fig.tight_layout()
    fig.savefig(target_viz_dir / "09_confusion_matrices.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 10. Feature Importance Comparison (Decision Tree vs Random Forest)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    for idx, (model_key, title, color) in enumerate(
        [
            ("decision_tree", "Decision Tree Feature Importance", "#0284C7"),
            ("random_forest", "Random Forest Feature Importance", "#059669"),
        ]
    ):
        ranked = sorted(feature_importances[model_key], key=lambda item: item["importance"])
        names = [item["display_name"] for item in ranked]
        vals = [item["importance"] for item in ranked]
        bars = axes[idx].barh(names, vals, color=color, edgecolor="#0F172A", linewidth=0.5)
        for b in bars:
            w = b.get_width()
            axes[idx].text(
                w + 0.003,
                b.get_y() + b.get_height() / 2,
                f"{w:.3f}",
                va="center",
                fontsize=8.5,
            )
        axes[idx].set_title(title)
        axes[idx].set_xlabel("Gini Importance")
        axes[idx].set_xlim(0, max(vals) * 1.22)
        axes[idx].grid(axis="x", linestyle="--", alpha=0.35)
    fig.suptitle("Ranked Water Quality Feature Importances", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(target_viz_dir / "10_feature_importance_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    corr_matrix = df[FEATURE_COLUMNS + [TARGET_COLUMN]].corr().round(4).to_dict()

    analysis_summary = {
        "dataset": eda_summary,
        "split": split_summary,
        "outliers": outliers_summary,
        "histograms": histograms,
        "boxplots": boxplots,
        "correlation_matrix": corr_matrix,
        "feature_metadata": FEATURE_METADATA,
        "feature_columns": FEATURE_COLUMNS,
        "best_model_key": model_metadata["best_model_key"],
        "best_model_name": model_metadata["best_model_name"],
        "models": detailed_models,
        "feature_importances": feature_importances,
    }

    with open(target_reports_dir / "analysis_summary.json", "w", encoding="utf-8") as fh:
        json.dump(analysis_summary, fh, indent=2)

    return analysis_summary


if __name__ == "__main__":
    result = evaluate_and_report()
    print("Evaluation & visualizations generated successfully.")
    for row_key, m in result["models"].items():
        print(
            f"  - {m['model_name']}: Acc={m['accuracy']:.4f}, "
            f"Prec(1)={m['precision_potable']:.4f}, Rec(1)={m['recall_potable']:.4f}, "
            f"F1(1)={m['f1_potable']:.4f}, Rec(0/Unsafe)={m['recall_unsafe']:.4f}, "
            f"AUC={m['roc_auc']:.4f}"
        )
