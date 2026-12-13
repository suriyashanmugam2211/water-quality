"""Streamlit Dashboard: Water Quality Prediction and Analysis Using Machine Learning."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

from src.preprocessing import (
    FEATURE_COLUMNS,
    FEATURE_METADATA,
    TARGET_COLUMN,
    load_dataset,
)
from src.predict import SAFETY_DISCLAIMER, predict_water_quality

PROJECT_ROOT = Path(__file__).resolve().parent
REPORTS_DIR = PROJECT_ROOT / "reports"
VIZ_DIR = PROJECT_ROOT / "visualizations"

st.set_page_config(
    page_title="Water Quality Prediction & Analysis",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .metric-card {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 1rem 1.15rem;
    }
    .result-potable {
        background-color: #ECFDF5;
        border: 2px solid #059669;
        color: #065F46;
        border-radius: 10px;
        padding: 1.25rem;
    }
    .result-nonpotable {
        background-color: #FEF2F2;
        border: 2px solid #DC2626;
        color: #991B1B;
        border-radius: 10px;
        padding: 1.25rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_analysis_summary() -> dict:
    summary_path = REPORTS_DIR / "analysis_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(
            "analysis_summary.json not found. Run `python -m src.train` and `python -m src.evaluate` first."
        )
    with open(summary_path, "r", encoding="utf-8") as fh:
        return json.load(fh)


@st.cache_data
def load_raw_df() -> pd.DataFrame:
    return load_dataset(PROJECT_ROOT / "water_potability.csv")


@st.cache_data
def load_performance_df() -> pd.DataFrame:
    return pd.read_csv(REPORTS_DIR / "model_performance.csv")


summary = load_analysis_summary()
df = load_raw_df()
perf_df = load_performance_df()

st.sidebar.title("HydroLab ML")
st.sidebar.caption("Water Quality Prediction & Analysis")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard Home",
        "Data Analysis",
        "Model Performance",
        "Feature Importance",
        "Water Prediction",
    ],
)

st.sidebar.divider()
st.sidebar.markdown(
    f"**Selected Best Model:**  \n`{summary['best_model_name']}`"
)
st.sidebar.caption(
    "Trained with leakage-free scikit-learn pipelines (80/20 stratified split) and persisted with Joblib."
)

if page == "Dashboard Home":
    st.title("Water Quality Prediction and Analysis Using Machine Learning")
    st.markdown(
        "End-to-end machine learning classification system evaluating nine chemical and physical "
        "water parameters to determine sample potability (**0 = Non-potable**, **1 = Potable**)."
    )

    dataset_info = summary["dataset"]
    target_dist = dataset_info["target_distribution"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Dataset Records", f"{dataset_info['rows']:,}")
    c2.metric("Input Features", str(dataset_info["feature_count"]))
    c3.metric(
        "Potable Samples (1)",
        f"{target_dist['potable_count']:,}",
        f"{target_dist['potable_pct']}%",
    )
    c4.metric(
        "Non-potable Samples (0)",
        f"{target_dist['non_potable_count']:,}",
        f"{target_dist['non_potable_pct']}%",
    )

    st.subheader("Machine Learning Workflow Overview")
    steps = [
        ("1. Exploration", f"Inspected {dataset_info['rows']:,} water records across {dataset_info['feature_count']} features and verified {dataset_info['duplicate_count']} duplicates."),
        ("2. Preprocessing", f"Stratified 80/20 split ({summary['split']['train_rows']:,} train / {summary['split']['test_rows']:,} test) with median imputation fitted strictly on training data."),
        ("3. Exploratory Analysis", "Generated class balance, missing-value, histogram, boxplot, correlation heatmap, and IQR outlier diagnostics."),
        ("4. Model Training", "Trained Logistic Regression (with StandardScaler), Decision Tree Classifier, and Random Forest Classifier pipelines."),
        ("5. Evaluation", f"Evaluated Accuracy, Precision, Recall, F1-score, and Confusion Matrices; selected {summary['best_model_name']}."),
        ("6. Feature Importance", "Ranked chemical and physical drivers across tree ensembles to explain potability decisions."),
        ("7. Interactive Prediction", "Validated live user inputs against physical bounds and scored samples via serialized Joblib models."),
    ]
    cols = st.columns(2)
    for idx, (title, desc) in enumerate(steps):
        with cols[idx % 2]:
            st.markdown(f"**{title}**  \n{desc}")

    st.divider()
    col_left, col_right = st.columns(2)
    with col_left:
        st.image(str(VIZ_DIR / "01_potability_distribution_bar.png"), width="stretch")
    with col_right:
        st.image(str(VIZ_DIR / "02_potability_percentage_pie.png"), width="stretch")

elif page == "Data Analysis":
    st.title("Exploratory Data Analysis")
    st.markdown("Inspect raw water quality records, missingness, feature distributions, correlations, and outliers.")

    tab1, tab2, tab3, tab4 = st.tabs(
        ["Dataset Preview & Missingness", "Feature Distributions", "Correlations", "Outlier Analysis"]
    )

    with tab1:
        st.subheader("First 10 Records")
        st.dataframe(df.head(10), width="stretch")

        st.subheader("Missing-Value Statistics")
        missing_rows = [
            {
                "Column": col,
                "Missing Count": info["count"],
                "Missing (%)": info["percentage"],
                "Data Type": summary["dataset"]["dtypes"][col],
            }
            for col, info in summary["dataset"]["missing_by_column"].items()
        ]
        st.dataframe(pd.DataFrame(missing_rows), width="stretch", hide_index=True)
        st.image(str(VIZ_DIR / "03_missing_values_analysis.png"), width="stretch")

        st.subheader("Descriptive Statistics")
        st.dataframe(df.describe().round(3), width="stretch")

    with tab2:
        selected_feature = st.selectbox(
            "Select Parameter to Inspect Distribution",
            FEATURE_COLUMNS,
            format_func=lambda c: f"{FEATURE_METADATA[c]['display_name']} ({FEATURE_METADATA[c]['unit']})",
        )
        col_a, col_b = st.columns(2)
        with col_a:
            fig, ax = plt.subplots(figsize=(6.5, 4))
            sns.histplot(
                data=df,
                x=selected_feature,
                hue=TARGET_COLUMN,
                bins=24,
                kde=True,
                palette={0: "#DC2626", 1: "#059669"},
                ax=ax,
            )
            ax.set_title(f"{FEATURE_METADATA[selected_feature]['display_name']} Distribution")
            st.pyplot(fig)
            plt.close(fig)
        with col_b:
            fig, ax = plt.subplots(figsize=(6.5, 4))
            sns.boxplot(
                data=df,
                x=TARGET_COLUMN,
                y=selected_feature,
                hue=TARGET_COLUMN,
                palette={0: "#DC2626", 1: "#059669"},
                legend=False,
                ax=ax,
            )
            ax.set_xticks([0, 1])
            ax.set_xticklabels(["Non-potable (0)", "Potable (1)"])
            ax.set_title(f"{FEATURE_METADATA[selected_feature]['display_name']} by Potability")
            st.pyplot(fig)
            plt.close(fig)

        st.subheader("All Parameter Distributions & Boxplots")
        st.image(str(VIZ_DIR / "04_feature_distributions.png"), width="stretch")
        st.image(str(VIZ_DIR / "05_feature_boxplots_by_potability.png"), width="stretch")

    with tab3:
        st.subheader("Correlation Heatmap")
        st.image(str(VIZ_DIR / "06_correlation_heatmap.png"), width="stretch")

    with tab4:
        st.subheader("IQR Outlier Analysis")
        st.dataframe(pd.DataFrame(summary["outliers"]), width="stretch", hide_index=True)
        st.image(str(VIZ_DIR / "07_outlier_analysis.png"), width="stretch")

elif page == "Model Performance":
    st.title("Model Training & Evaluation Results")
    st.markdown(
        f"Evaluated on the stratified 20% held-out test set ({summary['split']['test_rows']} samples). "
        f"**Best Performing Model:** `{summary['best_model_name']}`."
    )

    display_perf = perf_df[
        [
            "model_name",
            "accuracy",
            "precision_potable",
            "recall_potable",
            "f1_potable",
            "recall_unsafe",
            "f1_macro",
            "roc_auc",
        ]
    ].rename(
        columns={
            "model_name": "Algorithm",
            "accuracy": "Accuracy",
            "precision_potable": "Precision (Potable)",
            "recall_potable": "Recall (Potable)",
            "f1_potable": "F1-Score (Potable)",
            "recall_unsafe": "Recall (Unsafe / 0)",
            "f1_macro": "Macro F1",
            "roc_auc": "ROC-AUC",
        }
    )
    st.dataframe(display_perf, width="stretch", hide_index=True)

    st.image(str(VIZ_DIR / "08_model_performance_comparison.png"), width="stretch")
    st.image(str(VIZ_DIR / "09_confusion_matrices.png"), width="stretch")

    st.subheader("Detailed Classification Reports")
    chosen_model_key = st.selectbox(
        "Inspect Classification Report",
        list(summary["models"].keys()),
        format_func=lambda k: summary["models"][k]["model_name"],
    )
    st.code(summary["models"][chosen_model_key]["classification_report_text"], language="text")

elif page == "Feature Importance":
    st.title("Feature Importance Analysis")
    st.markdown(
        "Ranked Gini feature importances extracted from the trained Decision Tree and Random Forest pipelines."
    )
    st.image(str(VIZ_DIR / "10_feature_importance_comparison.png"), width="stretch")

    col_dt, col_rf = st.columns(2)
    with col_dt:
        st.subheader("Decision Tree Importance")
        st.dataframe(
            pd.DataFrame(summary["feature_importances"]["decision_tree"])[
                ["display_name", "unit", "importance", "importance_pct"]
            ],
            width="stretch",
            hide_index=True,
        )
    with col_rf:
        st.subheader("Random Forest Importance")
        st.dataframe(
            pd.DataFrame(summary["feature_importances"]["random_forest"])[
                ["display_name", "unit", "importance", "importance_pct"]
            ],
            width="stretch",
            hide_index=True,
        )

    st.subheader("Physical Interpretation")
    st.markdown(
        "- **pH & Sulfate**: Strongest combined split drivers; extreme acidity/alkalinity or elevated sulfate minerals disrupt water balance.\n"
        "- **Hardness & Total Dissolved Solids**: Govern dissolved mineral load and taste stability.\n"
        "- **Chloramines & Trihalomethanes**: Capture disinfection concentration and chlorination byproduct risk."
    )

elif page == "Water Prediction":
    st.title("Interactive Water Potability Prediction")
    st.markdown(
        "Enter chemical and physical water measurements below to predict potability using the persisted Joblib pipeline."
    )

    preset_col1, preset_col2, preset_col3 = st.columns(3)
    if "inputs" not in st.session_state:
        st.session_state["inputs"] = {
            col: FEATURE_METADATA[col]["default"] for col in FEATURE_COLUMNS
        }

    if preset_col1.button("Load Dataset Mean Profile"):
        st.session_state["inputs"] = {
            col: FEATURE_METADATA[col]["default"] for col in FEATURE_COLUMNS
        }
    if preset_col2.button("Load Potable Test Sample"):
        st.session_state["inputs"] = {
            "ph": 7.27,
            "Hardness": 155.16,
            "Solids": 31161.37,
            "Chloramines": 3.18,
            "Sulfate": 244.80,
            "Conductivity": 506.01,
            "Organic_carbon": 17.39,
            "Trihalomethanes": 73.12,
            "Turbidity": 3.79,
        }
    if preset_col3.button("Load Non-potable Test Sample"):
        st.session_state["inputs"] = {
            "ph": 9.52,
            "Hardness": 199.08,
            "Solids": 9082.82,
            "Chloramines": 5.98,
            "Sulfate": 367.23,
            "Conductivity": 501.45,
            "Organic_carbon": 12.88,
            "Trihalomethanes": 55.77,
            "Turbidity": 3.81,
        }

    model_choice = st.selectbox(
        "Select Persisted Model",
        ["best_model", "random_forest", "decision_tree", "logistic_regression"],
        format_func=lambda k: (
            f"Best Model ({summary['best_model_name']})"
            if k == "best_model"
            else summary["models"][k]["model_name"]
        ),
    )

    with st.form("prediction_form"):
        form_cols = st.columns(3)
        user_inputs = {}
        for idx, col in enumerate(FEATURE_COLUMNS):
            meta = FEATURE_METADATA[col]
            with form_cols[idx % 3]:
                user_inputs[col] = st.number_input(
                    f"{meta['display_name']} ({meta['unit']})",
                    min_value=float(meta["min_valid"]),
                    max_value=float(meta["max_valid"]),
                    value=float(st.session_state["inputs"][col]),
                    step=0.1 if meta["max_valid"] <= 100 else 10.0,
                    help=f"Guideline: {meta['guideline']}",
                )
        submitted = st.form_submit_button("Predict Water Potability", type="primary")

    if submitted:
        st.session_state["inputs"] = user_inputs
        try:
            result = predict_water_quality(user_inputs, model_key=model_choice)
            potable_pct = result["probabilities"]["potable"] * 100.0
            non_potable_pct = result["probabilities"]["non_potable"] * 100.0

            if result["is_potable"]:
                st.markdown(
                    f"""
                    <div class="result-potable">
                        <h3>POTABLE (Predicted Safe for Drinking)</h3>
                        <p><strong>Model:</strong> {result['model_name']} &nbsp;|&nbsp;
                        <strong>Potable Probability:</strong> {potable_pct:.2f}%</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"""
                    <div class="result-nonpotable">
                        <h3>NON-POTABLE (Predicted Unsafe for Drinking)</h3>
                        <p><strong>Model:</strong> {result['model_name']} &nbsp;|&nbsp;
                        <strong>Non-potable Probability:</strong> {non_potable_pct:.2f}%</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.subheader("Predicted Class Probabilities")
            prob_df = pd.DataFrame(
                {
                    "Class": ["Non-potable (0)", "Potable (1)"],
                    "Probability (%)": [non_potable_pct, potable_pct],
                }
            )
            fig, ax = plt.subplots(figsize=(7, 2.4))
            bars = ax.barh(
                prob_df["Class"],
                prob_df["Probability (%)"],
                color=["#DC2626", "#059669"],
                height=0.5,
            )
            for b in bars:
                w = b.get_width()
                ax.text(w + 1.2, b.get_y() + b.get_height() / 2, f"{w:.2f}%", va="center", fontweight="bold")
            ax.set_xlim(0, 112)
            ax.set_xlabel("Probability (%)")
            ax.grid(axis="x", linestyle="--", alpha=0.35)
            st.pyplot(fig)
            plt.close(fig)

            if result["guideline_notes"]:
                st.warning("Guideline Advisory Notes:\n- " + "\n- ".join(result["guideline_notes"]))

            st.info(SAFETY_DISCLAIMER)
        except ValueError as exc:
            st.error(f"Input Validation Error: {exc}")
    else:
        st.info(SAFETY_DISCLAIMER)
