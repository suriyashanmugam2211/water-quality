import React, { useState } from "react";
import { AlertTriangle, CheckCircle2, FlaskConical, Info, RotateCcw, ShieldAlert } from "lucide-react";
import type { AnalysisSummary, FeatureKey, PredictionResult } from "../types";

interface WaterPredictionViewProps {
  data: AnalysisSummary;
}

const PRESETS: Record<string, { label: string; values: Record<FeatureKey, number> }> = {
  mean: {
    label: "Dataset Mean Profile",
    values: {
      ph: 7.08,
      Hardness: 196.37,
      Solids: 22014.09,
      Chloramines: 7.12,
      Sulfate: 333.78,
      Conductivity: 426.21,
      Organic_carbon: 14.28,
      Trihalomethanes: 66.4,
      Turbidity: 3.97,
    },
  },
  potable: {
    label: "Potable Test Sample",
    values: {
      ph: 7.27,
      Hardness: 155.16,
      Solids: 31161.37,
      Chloramines: 3.18,
      Sulfate: 244.8,
      Conductivity: 506.01,
      Organic_carbon: 17.39,
      Trihalomethanes: 73.12,
      Turbidity: 3.79,
    },
  },
  non_potable: {
    label: "Non-potable Test Sample",
    values: {
      ph: 9.52,
      Hardness: 199.08,
      Solids: 9082.82,
      Chloramines: 5.98,
      Sulfate: 367.23,
      Conductivity: 501.45,
      Organic_carbon: 12.88,
      Trihalomethanes: 55.77,
      Turbidity: 3.81,
    },
  },
};

export const WaterPredictionView: React.FC<WaterPredictionViewProps> = ({ data }) => {
  const [formValues, setFormValues] = useState<Record<FeatureKey, string>>(() => {
    const initial = {} as Record<FeatureKey, string>;
    for (const col of data.feature_columns) {
      initial[col] = String(PRESETS.potable.values[col]);
    }
    return initial;
  });
  const [modelKey, setModelKey] = useState<string>("best_model");
  const [isPredicting, setIsPredicting] = useState<boolean>(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [result, setResult] = useState<PredictionResult | null>(null);

  const applyPreset = (presetKey: keyof typeof PRESETS) => {
    const next = {} as Record<FeatureKey, string>;
    for (const col of data.feature_columns) {
      next[col] = String(PRESETS[presetKey].values[col]);
    }
    setFormValues(next);
    setErrorMsg(null);
  };

  const handleFieldChange = (col: FeatureKey, value: string) => {
    setFormValues((prev) => ({ ...prev, [col]: value }));
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setErrorMsg(null);

    const numericSample: Record<string, number> = {};
    for (const col of data.feature_columns) {
      const raw = formValues[col]?.trim();
      const parsed = Number(raw);
      const meta = data.feature_metadata[col];
      if (!raw || Number.isNaN(parsed) || !Number.isFinite(parsed)) {
        setErrorMsg(`Please enter a valid numeric value for ${meta.display_name}.`);
        return;
      }
      if (parsed < meta.min_valid || parsed > meta.max_valid) {
        setErrorMsg(
          `${meta.display_name} must be between ${meta.min_valid} and ${meta.max_valid} ${meta.unit}.`,
        );
        return;
      }
      numericSample[col] = parsed;
    }

    setIsPredicting(true);
    try {
      const response = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ sample: numericSample, modelKey }),
      });
      const payload = await response.json();
      if (!response.ok) {
        setErrorMsg(payload.error || "Prediction request failed.");
        return;
      }
      setResult(payload as PredictionResult);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Network error while predicting.");
    } finally {
      setIsPredicting(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col md:flex-row md:items-end md:justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-slate-900">Water Potability Prediction System</h1>
          <p className="text-sm text-slate-600 mt-1">
            Validate chemical and physical measurements and score samples directly against the
            serialized Joblib machine learning pipeline.
          </p>
        </div>

        <div className="flex flex-wrap gap-2">
          {Object.entries(PRESETS).map(([key, preset]) => (
            <button
              key={key}
              type="button"
              onClick={() => applyPreset(key)}
              className="px-3 py-1.5 text-xs font-semibold bg-white border border-slate-300 hover:bg-slate-50 text-slate-700 rounded cursor-pointer transition-colors"
            >
              {preset.label}
            </button>
          ))}
        </div>
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6">
        {/* Left: Input Form */}
        <form
          onSubmit={handleSubmit}
          className="xl:col-span-7 bg-white border border-slate-200 rounded-md p-5 space-y-5"
        >
          <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3 pb-4 border-b border-slate-100">
            <div>
              <h2 className="text-base font-semibold text-slate-900">
                Sample Measurements (9 Parameters)
              </h2>
              <p className="text-xs text-slate-500">All fields validated within physical ranges</p>
            </div>
            <div className="flex items-center gap-2">
              <label htmlFor="model-select" className="text-xs font-mono text-slate-500 uppercase">
                Model:
              </label>
              <select
                id="model-select"
                value={modelKey}
                onChange={(e) => setModelKey(e.target.value)}
                className="px-2.5 py-1.5 bg-white border border-slate-300 rounded text-xs font-semibold text-slate-900"
              >
                <option value="best_model">Best Model ({data.best_model_name})</option>
                <option value="random_forest">Random Forest Classifier</option>
                <option value="decision_tree">Decision Tree Classifier</option>
                <option value="logistic_regression">Logistic Regression</option>
              </select>
            </div>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
            {data.feature_columns.map((col) => {
              const meta = data.feature_metadata[col];
              return (
                <div key={col} className="space-y-1">
                  <label
                    htmlFor={`input-${col}`}
                    className="flex items-baseline justify-between text-xs font-semibold text-slate-800"
                  >
                    <span>{meta.display_name}</span>
                    <span className="font-mono text-[11px] font-normal text-slate-400">
                      {meta.unit}
                    </span>
                  </label>
                  <input
                    id={`input-${col}`}
                    type="number"
                    step="any"
                    min={meta.min_valid}
                    max={meta.max_valid}
                    value={formValues[col]}
                    onChange={(e) => handleFieldChange(col, e.target.value)}
                    required
                    className="w-full px-3 py-2 bg-slate-50 border border-slate-300 rounded text-sm font-mono tabular-nums text-slate-900 focus:bg-white focus:outline-none focus:ring-2 focus:ring-sky-600 focus:border-sky-600"
                  />
                  <div className="text-[11px] text-slate-500 truncate" title={meta.guideline}>
                    Ref: {meta.guideline}
                  </div>
                </div>
              );
            })}
          </div>

          {errorMsg && (
            <div
              role="alert"
              className="p-3 bg-red-50 border border-red-200 rounded text-xs text-red-800 font-medium"
            >
              {errorMsg}
            </div>
          )}

          <div className="flex flex-wrap items-center justify-between gap-3 pt-2 border-t border-slate-100">
            <button
              type="button"
              onClick={() => applyPreset("mean")}
              className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-semibold text-slate-600 hover:text-slate-900 cursor-pointer"
            >
              <RotateCcw className="w-3.5 h-3.5" /> Reset to Dataset Mean
            </button>
            <button
              type="submit"
              disabled={isPredicting}
              className="inline-flex items-center gap-2 px-5 py-2.5 bg-sky-700 hover:bg-sky-800 disabled:bg-sky-400 text-white text-sm font-semibold rounded transition-colors cursor-pointer"
            >
              <FlaskConical className="w-4 h-4" />
              {isPredicting ? "Scoring Sample..." : "Predict Water Potability"}
            </button>
          </div>
        </form>

        {/* Right: Prediction Output & Probability Visual */}
        <div className="xl:col-span-5 space-y-4">
          {result ? (
            <div className="bg-white border border-slate-200 rounded-md p-5 space-y-5">
              {/* Green or Red Status Card */}
              <div
                className={`p-5 rounded border-2 ${
                  result.is_potable
                    ? "bg-emerald-50 border-emerald-600 text-emerald-950"
                    : "bg-red-50 border-red-600 text-red-950"
                }`}
              >
                <div className="flex items-start justify-between gap-3">
                  <div>
                    <div className="text-xs font-mono uppercase tracking-wider font-semibold">
                      Prediction Classification Result
                    </div>
                    <div className="mt-1 flex items-center gap-2.5">
                      {result.is_potable ? (
                        <CheckCircle2 className="w-7 h-7 text-emerald-600 shrink-0" />
                      ) : (
                        <ShieldAlert className="w-7 h-7 text-red-600 shrink-0" />
                      )}
                      <span className="text-2xl font-bold tracking-tight">
                        {result.is_potable ? "POTABLE" : "NON-POTABLE"}
                      </span>
                    </div>
                    <p className="mt-1.5 text-xs">
                      {result.is_potable
                        ? "Sample matches chemical profile of safe drinking water in training distribution."
                        : "Sample matches non-potable water profile and is predicted unsafe without treatment."}
                    </p>
                  </div>
                </div>

                <div className="mt-4 pt-3 border-t border-black/10 flex items-center justify-between text-xs font-mono">
                  <span>Model: {result.model_name}</span>
                  <span className="font-bold tabular-nums">
                    Confidence: {(result.confidence * 100).toFixed(2)}%
                  </span>
                </div>
              </div>

              {/* Class Probability Visualization */}
              <div>
                <h3 className="text-xs font-mono font-semibold uppercase tracking-wider text-slate-600 mb-3">
                  Predicted Class Probabilities
                </h3>
                <div className="space-y-3">
                  <div>
                    <div className="flex justify-between text-xs mb-1">
                      <span className="font-semibold text-emerald-800">Potable (Class 1)</span>
                      <span className="font-mono tabular-nums font-bold text-emerald-700">
                        {(result.probabilities.potable * 100).toFixed(2)}%
                      </span>
                    </div>
                    <div className="w-full h-5 bg-slate-100 rounded-sm overflow-hidden border border-slate-200">
                      <div
                        className="h-full bg-emerald-600 transition-all duration-300"
                        style={{ width: `${result.probabilities.potable * 100}%` }}
                      />
                    </div>
                  </div>

                  <div>
                    <div className="flex justify-between text-xs mb-1">
                      <span className="font-semibold text-red-800">Non-potable (Class 0)</span>
                      <span className="font-mono tabular-nums font-bold text-red-700">
                        {(result.probabilities.non_potable * 100).toFixed(2)}%
                      </span>
                    </div>
                    <div className="w-full h-5 bg-slate-100 rounded-sm overflow-hidden border border-slate-200">
                      <div
                        className="h-full bg-red-600 transition-all duration-300"
                        style={{ width: `${result.probabilities.non_potable * 100}%` }}
                      />
                    </div>
                  </div>
                </div>
              </div>

              {/* Guideline Advisory Notes */}
              {result.guideline_notes.length > 0 && (
                <div className="p-3.5 bg-amber-50 border border-amber-200 rounded space-y-1.5">
                  <div className="flex items-center gap-1.5 text-xs font-semibold text-amber-900">
                    <AlertTriangle className="w-4 h-4 text-amber-700 shrink-0" />
                    Reference Guideline Advisories
                  </div>
                  <ul className="list-disc pl-4 space-y-1 text-xs text-amber-800">
                    {result.guideline_notes.map((note, idx) => (
                      <li key={idx}>{note}</li>
                    ))}
                  </ul>
                </div>
              )}
            </div>
          ) : (
            <div className="bg-white border border-slate-200 rounded-md p-6 text-center space-y-3">
              <FlaskConical className="w-8 h-8 text-sky-700 mx-auto" />
              <h3 className="text-sm font-semibold text-slate-900">Ready for Sample Scoring</h3>
              <p className="text-xs text-slate-500 max-w-sm mx-auto leading-relaxed">
                Adjust the 9 chemical and physical parameters or load one of the dataset presets on
                the left, then click <strong>Predict Water Potability</strong> to score the sample.
              </p>
            </div>
          )}

          {/* Mandatory Safety Disclaimer */}
          <div className="bg-slate-100 border border-slate-300 rounded-md p-4 flex items-start gap-3">
            <Info className="w-4 h-4 text-slate-600 shrink-0 mt-0.5" />
            <div className="text-xs text-slate-700 leading-relaxed">
              <strong className="text-slate-900 block mb-0.5">Laboratory Testing Disclaimer</strong>
              {result?.disclaimer ??
                "Machine learning predictions are statistical screening outputs based on historical physicochemical data and are NOT a substitute for certified laboratory microbiological, chemical, or regulatory water quality testing."}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
