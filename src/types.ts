export type FeatureKey =
  | "ph"
  | "Hardness"
  | "Solids"
  | "Chloramines"
  | "Sulfate"
  | "Conductivity"
  | "Organic_carbon"
  | "Trihalomethanes"
  | "Turbidity";

export interface FeatureMeta {
  display_name: string;
  unit: string;
  min_valid: number;
  max_valid: number;
  default: number;
  guideline: string;
  description: string;
}

export interface MissingInfo {
  count: number;
  percentage: number;
}

export interface OutlierInfo {
  feature: FeatureKey;
  display_name: string;
  q1: number;
  median: number;
  q3: number;
  iqr: number;
  lower_fence: number;
  upper_fence: number;
  outlier_count: number;
  outlier_pct: number;
}

export interface HistogramBin {
  bin_start: number;
  bin_end: number;
  label: string;
  total: number;
  non_potable: number;
  potable: number;
}

export interface BoxplotGroupStats {
  count: number;
  min: number;
  whisker_low: number;
  q1: number;
  median: number;
  mean: number;
  q3: number;
  whisker_high: number;
  max: number;
}

export interface ModelMetrics {
  model_key: string;
  model_name: string;
  pipeline: string;
  accuracy: number;
  precision_potable: number;
  recall_potable: number;
  f1_potable: number;
  precision_unsafe: number;
  recall_unsafe: number;
  f1_unsafe: number;
  f1_macro: number;
  f1_weighted: number;
  roc_auc: number;
  confusion_matrix: [[number, number], [number, number]];
  classification_report_text: string;
}

export interface FeatureImportanceItem {
  feature: FeatureKey;
  display_name: string;
  unit: string;
  importance: number;
  importance_pct: number;
}

export interface AnalysisSummary {
  dataset: {
    rows: number;
    columns: number;
    feature_count: number;
    column_names: string[];
    dtypes: Record<string, string>;
    duplicate_count: number;
    missing_target_count: number;
    total_missing_cells: number;
    missing_by_column: Record<string, MissingInfo>;
    target_distribution: {
      non_potable_count: number;
      potable_count: number;
      non_potable_pct: number;
      potable_pct: number;
    };
    head_records: Record<string, number | null>[];
    descriptive_stats: Record<string, Record<string, number>>;
  };
  split: {
    initial_rows: number;
    rows_dropped_missing_target: number;
    duplicate_rows_dropped: number;
    cleaned_rows: number;
    train_rows: number;
    test_rows: number;
    train_potable_pct: number;
    test_potable_pct: number;
    train_medians: Record<FeatureKey, number>;
  };
  outliers: OutlierInfo[];
  histograms: Record<FeatureKey, { bins: HistogramBin[] }>;
  boxplots: Record<FeatureKey, { non_potable: BoxplotGroupStats; potable: BoxplotGroupStats }>;
  correlation_matrix: Record<string, Record<string, number>>;
  feature_metadata: Record<FeatureKey, FeatureMeta>;
  feature_columns: FeatureKey[];
  best_model_key: string;
  best_model_name: string;
  models: Record<string, ModelMetrics>;
  feature_importances: {
    decision_tree: FeatureImportanceItem[];
    random_forest: FeatureImportanceItem[];
  };
}

export interface PredictionResult {
  prediction: number;
  label: "Potable" | "Non-potable";
  is_potable: boolean;
  probabilities: {
    non_potable: number;
    potable: number;
  };
  confidence: number;
  model_key: string;
  model_name: string;
  validated_inputs: Record<FeatureKey, number>;
  guideline_notes: string[];
  disclaimer: string;
}

export type DashboardPage =
  | "home"
  | "analysis"
  | "performance"
  | "importance"
  | "predict";
