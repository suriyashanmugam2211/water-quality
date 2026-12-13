import React from "react";
import { ArrowRight, CheckCircle2, Database, FlaskConical, Layers, ShieldAlert } from "lucide-react";
import type { AnalysisSummary, DashboardPage } from "../types";

interface DashboardHomeProps {
  data: AnalysisSummary;
  onNavigate: (page: DashboardPage) => void;
}

export const DashboardHome: React.FC<DashboardHomeProps> = ({ data, onNavigate }) => {
  const { dataset, split, best_model_name, models, best_model_key } = data;
  const { target_distribution } = dataset;
  const bestModel = models[best_model_key];

  const nonPotablePct = target_distribution.non_potable_pct;
  const potablePct = target_distribution.potable_pct;
  const maxCount = Math.max(
    target_distribution.non_potable_count,
    target_distribution.potable_count,
  );

  // SVG Donut geometry
  const radius = 56;
  const circumference = 2 * Math.PI * radius;
  const potableArc = (potablePct / 100) * circumference;
  const nonPotableArc = circumference - potableArc;

  const workflowStages = [
    {
      step: "01",
      title: "Data Collection & Audit",
      detail: `Ingested ${dataset.rows.toLocaleString()} water records with ${dataset.feature_count} physicochemical measurements; verified ${dataset.duplicate_count} exact duplicates.`,
    },
    {
      step: "02",
      title: "Leakage-Free Preprocessing",
      detail: `Stratified 80/20 split (${split.train_rows.toLocaleString()} train / ${split.test_rows.toLocaleString()} test). Median imputation fitted strictly inside training pipelines.`,
    },
    {
      step: "03",
      title: "Exploratory Data Analysis",
      detail: `Quantified missingness across pH (${dataset.missing_by_column.ph.count}), Sulfate (${dataset.missing_by_column.Sulfate.count}), and Trihalomethanes (${dataset.missing_by_column.Trihalomethanes.count}), plus IQR outliers.`,
    },
    {
      step: "04",
      title: "Model Training & Selection",
      detail: `Benchmarked Logistic Regression, Decision Tree, and Random Forest pipelines. Selected ${best_model_name} on F1-score (${bestModel.f1_potable.toFixed(4)}) and unsafe recall (${(bestModel.recall_unsafe * 100).toFixed(1)}%).`,
    },
    {
      step: "05",
      title: "Feature Attribution",
      detail: "Extracted Gini split importances across tree models confirming pH, Sulfate, Hardness, Solids, and Chloramines as primary drivers.",
    },
    {
      step: "06",
      title: "Serialized Inference",
      detail: "Persisted all scikit-learn pipelines via Joblib (.pkl) to score new validated water samples with class probabilities.",
    },
  ];

  return (
    <div className="space-y-6">
      {/* Header Banner */}
      <section className="bg-white border border-slate-200 rounded-md p-6">
        <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">
          <div className="space-y-2 max-w-3xl">
            <div className="text-xs font-mono uppercase tracking-wider text-sky-700 font-semibold">
              Classification Pipeline Overview
            </div>
            <h1 className="text-2xl sm:text-3xl font-bold tracking-tight text-slate-900">
              Water Quality Prediction and Analysis Using Machine Learning
            </h1>
            <p className="text-sm text-slate-600 leading-relaxed">
              End-to-end supervised learning workbench evaluating nine chemical and physical water
              measurements—including pH, Hardness, Total Dissolved Solids, Chloramines, Sulfate,
              Conductivity, Organic Carbon, Trihalomethanes, and Turbidity—to classify samples as{" "}
              <span className="font-semibold text-emerald-700">Potable (1)</span> or{" "}
              <span className="font-semibold text-red-700">Non-potable (0)</span>.
            </p>
          </div>
          <div className="flex flex-wrap gap-3 shrink-0">
            <button
              type="button"
              onClick={() => onNavigate("predict")}
              className="inline-flex items-center gap-2 px-4 py-2.5 bg-sky-700 hover:bg-sky-800 text-white text-sm font-semibold rounded transition-colors cursor-pointer whitespace-nowrap"
            >
              <FlaskConical className="w-4 h-4" />
              Run Water Prediction
              <ArrowRight className="w-4 h-4" />
            </button>
            <button
              type="button"
              onClick={() => onNavigate("performance")}
              className="inline-flex items-center gap-2 px-4 py-2.5 bg-white hover:bg-slate-50 text-slate-800 border border-slate-300 text-sm font-semibold rounded transition-colors cursor-pointer whitespace-nowrap"
            >
              Inspect Model Metrics
            </button>
          </div>
        </div>
      </section>

      {/* Primary KPI Grid */}
      <section className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
        <div className="bg-white border border-slate-200 rounded-md p-5">
          <div className="flex items-center justify-between text-xs font-mono uppercase tracking-wider text-slate-500">
            <span>Total Dataset Records</span>
            <Database className="w-4 h-4 text-slate-400" />
          </div>
          <div className="mt-2 text-3xl font-bold font-mono tabular-nums text-slate-900">
            {dataset.rows.toLocaleString()}
          </div>
          <div className="mt-1.5 text-xs font-mono text-slate-500">
            {split.train_rows.toLocaleString()} train / {split.test_rows.toLocaleString()} test (80/20)
          </div>
        </div>

        <div className="bg-white border border-slate-200 rounded-md p-5">
          <div className="flex items-center justify-between text-xs font-mono uppercase tracking-wider text-slate-500">
            <span>Input Features</span>
            <Layers className="w-4 h-4 text-slate-400" />
          </div>
          <div className="mt-2 text-3xl font-bold font-mono tabular-nums text-slate-900">
            {dataset.feature_count}
          </div>
          <div className="mt-1.5 text-xs font-mono text-slate-500">
            Chemical &amp; physical measurements
          </div>
        </div>

        <div className="bg-white border border-slate-200 rounded-md p-5">
          <div className="flex items-center justify-between text-xs font-mono uppercase tracking-wider text-emerald-700">
            <span>Potable Samples (1)</span>
            <CheckCircle2 className="w-4 h-4 text-emerald-600" />
          </div>
          <div className="mt-2 flex items-baseline gap-2">
            <span className="text-3xl font-bold font-mono tabular-nums text-slate-900">
              {target_distribution.potable_count.toLocaleString()}
            </span>
            <span className="text-xs font-mono tabular-nums font-semibold text-emerald-700">
              {potablePct.toFixed(2)}%
            </span>
          </div>
          <div className="mt-1.5 text-xs font-mono text-slate-500">
            Classified safe in source dataset
          </div>
        </div>

        <div className="bg-white border border-slate-200 rounded-md p-5">
          <div className="flex items-center justify-between text-xs font-mono uppercase tracking-wider text-red-700">
            <span>Non-potable Samples (0)</span>
            <ShieldAlert className="w-4 h-4 text-red-600" />
          </div>
          <div className="mt-2 flex items-baseline gap-2">
            <span className="text-3xl font-bold font-mono tabular-nums text-slate-900">
              {target_distribution.non_potable_count.toLocaleString()}
            </span>
            <span className="text-xs font-mono tabular-nums font-semibold text-red-700">
              {nonPotablePct.toFixed(2)}%
            </span>
          </div>
          <div className="mt-1.5 text-xs font-mono text-slate-500">
            Unsafe / requires treatment
          </div>
        </div>
      </section>

      {/* Class Distribution Charts */}
      <section className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div className="bg-white border border-slate-200 rounded-md p-5">
          <div className="flex items-center justify-between mb-4">
            <div>
              <h2 className="text-base font-semibold text-slate-900">
                Potability Class Distribution
              </h2>
              <p className="text-xs text-slate-500">
                Sample counts across target classes (N = {dataset.rows.toLocaleString()})
              </p>
            </div>
            <span className="text-xs font-mono text-slate-500">Target: Potability</span>
          </div>

          <div className="space-y-4 pt-2">
            <div>
              <div className="flex items-center justify-between text-sm mb-1.5">
                <span className="font-medium text-slate-800">Non-potable (Class 0)</span>
                <span className="font-mono tabular-nums text-xs font-semibold text-red-700">
                  {target_distribution.non_potable_count.toLocaleString()} ({nonPotablePct.toFixed(2)}%)
                </span>
              </div>
              <div className="w-full h-7 bg-slate-100 rounded-sm overflow-hidden border border-slate-200">
                <div
                  className="h-full bg-red-600 transition-all duration-300"
                  style={{
                    width: `${(target_distribution.non_potable_count / maxCount) * 100}%`,
                  }}
                />
              </div>
            </div>

            <div>
              <div className="flex items-center justify-between text-sm mb-1.5">
                <span className="font-medium text-slate-800">Potable (Class 1)</span>
                <span className="font-mono tabular-nums text-xs font-semibold text-emerald-700">
                  {target_distribution.potable_count.toLocaleString()} ({potablePct.toFixed(2)}%)
                </span>
              </div>
              <div className="w-full h-7 bg-slate-100 rounded-sm overflow-hidden border border-slate-200">
                <div
                  className="h-full bg-emerald-600 transition-all duration-300"
                  style={{
                    width: `${(target_distribution.potable_count / maxCount) * 100}%`,
                  }}
                />
              </div>
            </div>
          </div>

          <div className="mt-5 pt-4 border-t border-slate-100 grid grid-cols-2 gap-4 text-xs">
            <div>
              <span className="text-slate-500 block">Training Split (80%)</span>
              <span className="font-mono tabular-nums font-semibold text-slate-900">
                {split.train_rows.toLocaleString()} samples ({split.train_potable_pct}% potable)
              </span>
            </div>
            <div>
              <span className="text-slate-500 block">Held-out Test Split (20%)</span>
              <span className="font-mono tabular-nums font-semibold text-slate-900">
                {split.test_rows.toLocaleString()} samples ({split.test_potable_pct}% potable)
              </span>
            </div>
          </div>
        </div>

        <div className="bg-white border border-slate-200 rounded-md p-5 flex flex-col justify-between">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Class Proportion &amp; Active Best Model
            </h2>
            <p className="text-xs text-slate-500">
              Stratified sampling preserves class balance across training and testing splits
            </p>
          </div>

          <div className="flex flex-col sm:flex-row items-center gap-6 my-4">
            <svg viewBox="0 0 150 150" className="w-36 h-36 shrink-0" role="img" aria-label="Potability proportion chart">
              <circle
                cx="75"
                cy="75"
                r={radius}
                fill="none"
                stroke="#DC2626"
                strokeWidth="18"
                strokeDasharray={`${nonPotableArc} ${circumference}`}
                transform="rotate(-90 75 75)"
              />
              <circle
                cx="75"
                cy="75"
                r={radius}
                fill="none"
                stroke="#059669"
                strokeWidth="18"
                strokeDasharray={`${potableArc} ${circumference}`}
                strokeDashoffset={-nonPotableArc}
                transform="rotate(-90 75 75)"
              />
              <text
                x="75"
                y="71"
                textAnchor="middle"
                className="fill-slate-900 font-mono font-bold text-lg"
              >
                {potablePct.toFixed(1)}%
              </text>
              <text
                x="75"
                y="88"
                textAnchor="middle"
                className="fill-slate-500 font-mono text-[9px] uppercase"
              >
                Potable
              </text>
            </svg>

            <div className="space-y-3 flex-1 w-full">
              <div className="p-3 bg-slate-50 border border-slate-200 rounded">
                <div className="text-xs font-mono uppercase tracking-wider text-slate-500">
                  Selected Production Model
                </div>
                <div className="mt-1 text-sm font-bold text-slate-900">
                  {best_model_name}
                </div>
                <div className="mt-2 grid grid-cols-3 gap-2 text-xs font-mono tabular-nums">
                  <div>
                    <span className="text-slate-500 block">Accuracy</span>
                    <span className="font-semibold text-slate-900">
                      {(bestModel.accuracy * 100).toFixed(2)}%
                    </span>
                  </div>
                  <div>
                    <span className="text-slate-500 block">F1 (Potable)</span>
                    <span className="font-semibold text-sky-700">
                      {bestModel.f1_potable.toFixed(4)}
                    </span>
                  </div>
                  <div>
                    <span className="text-slate-500 block">Unsafe Recall</span>
                    <span className="font-semibold text-emerald-700">
                      {(bestModel.recall_unsafe * 100).toFixed(2)}%
                    </span>
                  </div>
                </div>
              </div>

              <div className="flex items-center gap-4 text-xs text-slate-600">
                <span className="inline-flex items-center gap-1.5">
                  <span className="w-2.5 h-2.5 bg-red-600 inline-block" /> Non-potable ({nonPotablePct}%)
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="w-2.5 h-2.5 bg-emerald-600 inline-block" /> Potable ({potablePct}%)
                </span>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Workflow Architecture */}
      <section className="bg-white border border-slate-200 rounded-md p-5">
        <div className="flex items-center justify-between mb-4">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              End-to-End Machine Learning Workflow
            </h2>
            <p className="text-xs text-slate-500">
              Reproducible pipeline with Joblib model persistence and zero train/test leakage
            </p>
          </div>
          <button
            type="button"
            onClick={() => onNavigate("analysis")}
            className="text-xs font-semibold text-sky-700 hover:text-sky-800 cursor-pointer"
          >
            Explore Dataset →
          </button>
        </div>
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
          {workflowStages.map((stage) => (
            <div key={stage.step} className="p-4 bg-slate-50 border border-slate-200 rounded">
              <div className="text-xs font-mono font-bold text-sky-700 mb-1">
                PHASE {stage.step}
              </div>
              <div className="text-sm font-semibold text-slate-900 mb-1.5">{stage.title}</div>
              <p className="text-xs text-slate-600 leading-relaxed">{stage.detail}</p>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
};
