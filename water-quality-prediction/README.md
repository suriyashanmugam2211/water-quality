# Water Quality Prediction and Analysis Using Machine Learning

An end-to-end machine learning classification system that predicts whether a drinking water sample is **Potable (`1`)** or **Non-potable (`0`)** from nine chemical and physical laboratory measurements.

---

## 1. Project Overview

Safe drinking water monitoring requires rapid screening across multiple chemical and physical indicators. This project implements a complete, leakage-free machine learning pipeline:

1. **Data Collection & Exploration**: Audits `3,276` records across `9` input features (`ph`, `Hardness`, `Solids`, `Chloramines`, `Sulfate`, `Conductivity`, `Organic_carbon`, `Trihalomethanes`, `Turbidity`) and binary `Potability` (`1,998` Non-potable / `60.99%`, `1,278` Potable / `39.01%`).
2. **Data Cleaning & Preprocessing**: Removes missing target rows (`0` found) and duplicates (`0` found), then performs a **stratified 80/20 split** (`2,620` train / `656` test). Missing feature values (`ph`: `491`, `Sulfate`: `781`, `Trihalomethanes`: `162`) are imputed with training-set medians inside scikit-learn `Pipeline` objects to prevent data leakage.
3. **Exploratory Data Analysis (EDA)**: Generates class balance bar/pie charts, missingness diagnostics, feature distributions, class-split boxplots, correlation heatmaps, and `1.5 × IQR` outlier tables.
4. **Model Development**: Trains and compares **Logistic Regression** (`SimpleImputer` + `StandardScaler` + `LogisticRegression`), **Decision Tree Classifier**, and **Random Forest Classifier**.
5. **Model Evaluation**: Evaluates all models on the held-out stratified test split using Accuracy, Precision, Recall, F1-score, Unsafe-Water Recall (Class `0`), ROC-AUC, and Confusion Matrices.
6. **Feature Importance**: Ranks Gini feature importances across Decision Tree and Random Forest models.
7. **Interactive Prediction & Persistence**: Serializes all trained pipelines via `joblib` (`models/*.pkl`) and serves predictions with class probabilities and a safety disclaimer.

---

## 2. Verified Model Evaluation Results (Held-Out 20% Test Split, n = 656)

| Algorithm | Accuracy | Precision (Potable) | Recall (Potable) | F1-Score (Potable) | Recall (Unsafe / 0) | Macro F1 | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest Classifier** | **0.6677** | **0.6484** | **0.3242** | **0.4323** | **0.8875** | **0.5987** | **0.6636** |
| Decision Tree Classifier | 0.6479 | 0.6050 | 0.2812 | 0.3840 | 0.8825 | 0.5687 | 0.6166 |
| Logistic Regression | 0.6098 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.3788 | 0.5481 |

**Best Model Selected:** `Random Forest Classifier` (`models/best_model.pkl`)
- Achieves the highest Potable F1-score (`0.4323`), highest Accuracy (`0.6677`), and strongest ROC-AUC (`0.6636`), while preserving `88.75%` recall on Non-potable (unsafe) samples (`TN=355, FP=45`).
- Logistic Regression collapses to predicting the majority class (`0`) because linear correlations between individual parameters and `Potability` are near zero; tree-based ensembles capture non-linear feature interactions (such as `pH`, `Sulfate`, `Hardness`, `Solids`, and `Chloramines`).

---

## 3. Project Structure

```
water-quality-prediction/
├── app.py                              # Multi-page Streamlit dashboard
├── requirements.txt                    # Python dependencies
├── README.md                           # Project documentation
├── water_potability.csv                # Source dataset (3,276 samples)
├── notebooks/
│   └── water_quality_analysis.ipynb    # Executed end-to-end ML notebook
├── src/
│   ├── __init__.py
│   ├── preprocessing.py                # Data loading, exploration, stratified split
│   ├── train.py                        # Pipeline training & Joblib persistence
│   ├── evaluate.py                     # Metrics, reports, & EDA/model charts
│   └── predict.py                      # Input validation & inference API
├── models/
│   ├── logistic_regression.pkl
│   ├── decision_tree.pkl
│   ├── random_forest.pkl
│   ├── best_model.pkl
│   └── model_metadata.json
├── visualizations/                     # Exported Matplotlib/Seaborn PNG figures
└── reports/
    ├── model_performance.csv
    └── analysis_summary.json
```

---

## 4. Setup and Running Instructions

```bash
cd water-quality-prediction
pip install -r requirements.txt

# 1. Train & serialize all models
python -m src.train

# 2. Evaluate models & regenerate charts/reports
python -m src.evaluate

# 3. Run single-sample CLI prediction
python -m src.predict --json '{"ph":7.27,"Hardness":155.16,"Solids":31161.37,"Chloramines":3.18,"Sulfate":244.8,"Conductivity":506.01,"Organic_carbon":17.39,"Trihalomethanes":73.12,"Turbidity":3.79}'

# 4. Launch Streamlit dashboard
streamlit run app.py
```

---

## 5. Limitations & Future Enhancements

- **No Microbiological Features**: The dataset records chemical and physical properties only; pathogens (bacteria, viruses, protozoa) are not measured.
- **Class Imbalance & Moderate Recall**: While Random Forest catches `88.75%` of unsafe samples, Potable class recall (`32.42%`) reflects overlapping feature distributions across classes.
- **Future Enhancements**: Hyperparameter optimization (`GridSearchCV` / `RandomizedSearchCV`), probability threshold calibration tailored to safety-critical recall targets, gradient boosted ensembles (`XGBoost`/`LightGBM`), and SHAP local sample explanations.

> **Safety Disclaimer:** Machine learning predictions are analytical screening aids based on historical tabular measurements and are **not** a substitute for certified laboratory water quality testing.
