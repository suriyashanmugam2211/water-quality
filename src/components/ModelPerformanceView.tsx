import React, { useState } from "react";
import { Award, CheckCircle2 } from "lucide-react";
import type { AnalysisSummary } from "../types";

interface ModelPerformanceViewProps {
  data: AnalysisSummary;
}

export const ModelPerformanceView: React.FC<ModelPerformanceViewProps> = ({ data }) => {
  const modelList = Object.values(data.models);
  const [selectedReportKey, setSelectedReportKey] = useState<string>(data.best_model_key);

  const metricSeries = [
    { key: "accuracy", label: "Accuracy", color: "#0F172A" },
    { key: "precision_potable", label: "Precision (1)", color: "#0284C7" },
    { key: "recall_potable", label: "Recall (1)", color: "#0EA5E9" },
    { key: "f1_potable", label: "F1-Score (1)", color: "#059669" },
    { key: "recall_unsafe", label: "Unsafe Recall (0)", color: "#D97706" },
  ] as const;

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-end sm:justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-slate-900">Model Performance &amp; Evaluation</h1>
          <p className="text-sm text-slate-600 mt-1">
            Held-out 20% stratified test set benchmark ({data.split.test_rows} samples) across all
            three scikit-learn classification pipelines.
          </p>
        </div>

        <div className="inline-flex items-center gap-2 px-3.5 py-2 bg-emerald-50 border border-emerald-200 rounded text-xs font-semibold text-emerald-800">
          <Award className="w-4 h-4 text-emerald-600" />
          Best Model: {data.best_model_name}
        </div>
      </div>

      {/* Comparison Table */}
      <section className="bg-white border border-slate-200 rounded-md p-5">
        <h2 className="text-base font-semibold text-slate-900 mb-3">
          Quantitative Evaluation Comparison
        </h2>
        <div className="overflow-x-auto border border-slate-200 rounded">
          <table className="w-full text-xs text-left">
            <thead className="bg-slate-100 font-mono uppercase text-slate-700">
              <tr>
                <th className="px-3 py-2.5 border-b border-slate-200">Algorithm</th>
                <th className="px-3 py-2.5 border-b border-slate-200 text-right">Accuracy</th>
                <th className="px-3 py-2.5 border-b border-slate-200 text-right">Precision (1)</th>
                <th className="px-3 py-2.5 border-b border-slate-200 text-right">Recall (1)</th>
                <th className="px-3 py-2.5 border-b border-slate-200 text-right">F1 (Potable)</th>
                <th className="px-3 py-2.5 border-b border-slate-200 text-right">Recall (Unsafe / 0)</th>
                <th className="px-3 py-2.5 border-b border-slate-200 text-right">Macro F1</th>
                <th className="px-3 py-2.5 border-b border-slate-200 text-right">ROC-AUC</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
              {modelList.map((m) => {
                const isBest = m.model_key === data.best_model_key;
                return (
                  <tr key={m.model_key} className={isBest ? "bg-emerald-50/50" : "hover:bg-slate-50"}>
                    <td className="px-3 py-3 font-sans">
                      <div className="flex items-center gap-2">
                        <span className="font-semibold text-slate-900">{m.model_name}</span>
                        {isBest && (
                          <span className="inline-flex items-center gap-1 text-[11px] font-mono font-semibold text-emerald-700">
                            <CheckCircle2 className="w-3.5 h-3.5" /> SELECTED
                          </span>
                        )}
                      </div>
                      <div className="text-[11px] font-mono text-slate-500 mt-0.5">{m.pipeline}</div>
                    </td>
                    <td className="px-3 py-3 text-right font-semibold">{m.accuracy.toFixed(4)}</td>
                    <td className="px-3 py-3 text-right">{m.precision_potable.toFixed(4)}</td>
                    <td className="px-3 py-3 text-right">{m.recall_potable.toFixed(4)}</td>
                    <td className="px-3 py-3 text-right font-bold text-sky-700">
                      {m.f1_potable.toFixed(4)}
                    </td>
                    <td className="px-3 py-3 text-right font-semibold text-amber-700">
                      {m.recall_unsafe.toFixed(4)}
                    </td>
                    <td className="px-3 py-3 text-right">{m.f1_macro.toFixed(4)}</td>
                    <td className="px-3 py-3 text-right">{m.roc_auc.toFixed(4)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>

        <div className="mt-4 p-3.5 bg-slate-50 border border-slate-200 rounded text-xs text-slate-700 leading-relaxed">
          <strong className="text-slate-900">Selection Rationale:</strong>{" "}
          {data.best_model_name} achieves the strongest F1-score on potable classification (
          <span className="font-mono font-semibold">
            {data.models[data.best_model_key].f1_potable.toFixed(4)}
          </span>
          ), highest overall accuracy (
          <span className="font-mono font-semibold">
            {(data.models[data.best_model_key].accuracy * 100).toFixed(2)}%
          </span>
          ), and highest ROC-AUC (
          <span className="font-mono font-semibold">
            {data.models[data.best_model_key].roc_auc.toFixed(4)}
          </span>
          ) while maintaining{" "}
          <span className="font-mono font-semibold">
            {(data.models[data.best_model_key].recall_unsafe * 100).toFixed(2)}%
          </span>{" "}
          recall on unsafe (Non-potable) water samples. Logistic Regression defaults to predicting
          only the majority class due to non-linear decision boundaries in chemical interactions.
        </div>
      </section>

      {/* Visual Metric Comparison Chart */}
      <section className="bg-white border border-slate-200 rounded-md p-5">
        <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3 mb-4">
          <h2 className="text-base font-semibold text-slate-900">
            Metric Breakdown by Classification Algorithm
          </h2>
          <div className="flex flex-wrap gap-3 text-xs text-slate-600">
            {metricSeries.map((s) => (
              <span key={s.key} className="inline-flex items-center gap-1.5">
                <span
                  className="w-2.5 h-2.5 inline-block"
                  style={{ backgroundColor: s.color }}
                />
                {s.label}
              </span>
            ))}
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          {modelList.map((m) => (
            <div key={m.model_key} className="p-4 border border-slate-200 rounded bg-slate-50">
              <div className="text-sm font-semibold text-slate-900 mb-3">{m.model_name}</div>
              <div className="space-y-2.5">
                {metricSeries.map((s) => {
                  const val = m[s.key];
                  return (
                    <div key={s.key}>
                      <div className="flex justify-between text-xs mb-1">
                        <span className="text-slate-600">{s.label}</span>
                        <span className="font-mono tabular-nums font-semibold text-slate-900">
                          {(val * 100).toFixed(1)}%
                        </span>
                      </div>
                      <div className="w-full h-2.5 bg-slate-200 rounded-sm overflow-hidden">
                        <div
                          className="h-full transition-all duration-300"
                          style={{ width: `${val * 100}%`, backgroundColor: s.color }}
                        />
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          ))}
        </div>
      </section>

      {/* Confusion Matrices */}
      <section className="bg-white border border-slate-200 rounded-md p-5">
        <h2 className="text-base font-semibold text-slate-900 mb-1">
          Confusion Matrices (Held-out Test Split, n = {data.split.test_rows})
        </h2>
        <p className="text-xs text-slate-500 mb-4">
          Rows represent actual labels; columns represent model predictions. Minimizing False
          Positives (top-right) prevents unsafe water from being misclassified as potable.
        </p>

        <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
          {modelList.map((m) => {
            const [[tn, fp], [fn, tp]] = m.confusion_matrix;
            return (
              <div key={m.model_key} className="border border-slate-200 rounded p-4">
                <div className="text-sm font-semibold text-slate-900 mb-3">{m.model_name}</div>
                <div className="grid grid-cols-3 gap-1.5 text-center text-xs font-mono">
                  <div />
                  <div className="py-1 text-[11px] font-semibold text-slate-500">Pred 0</div>
                  <div className="py-1 text-[11px] font-semibold text-slate-500">Pred 1</div>

                  <div className="flex items-center justify-end pr-2 text-[11px] font-semibold text-slate-500">
                    Actual 0
                  </div>
                  <div className="p-3 bg-sky-50 border border-sky-200 rounded">
                    <div className="text-lg font-bold tabular-nums text-slate-900">{tn}</div>
                    <div className="text-[10px] text-slate-500">TN</div>
                  </div>
                  <div className="p-3 bg-red-50 border border-red-200 rounded">
                    <div className="text-lg font-bold tabular-nums text-red-700">{fp}</div>
                    <div className="text-[10px] text-red-600">FP</div>
                  </div>

                  <div className="flex items-center justify-end pr-2 text-[11px] font-semibold text-slate-500">
                    Actual 1
                  </div>
                  <div className="p-3 bg-amber-50 border border-amber-200 rounded">
                    <div className="text-lg font-bold tabular-nums text-amber-800">{fn}</div>
                    <div className="text-[10px] text-amber-700">FN</div>
                  </div>
                  <div className="p-3 bg-emerald-50 border border-emerald-200 rounded">
                    <div className="text-lg font-bold tabular-nums text-emerald-700">{tp}</div>
                    <div className="text-[10px] text-emerald-600">TP</div>
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      </section>

      {/* Classification Report Inspector */}
      <section className="bg-white border border-slate-200 rounded-md p-5">
        <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3 mb-3">
          <h2 className="text-base font-semibold text-slate-900">Classification Report</h2>
          <select
            aria-label="Select model classification report"
            value={selectedReportKey}
            onChange={(e) => setSelectedReportKey(e.target.value)}
            className="px-3 py-1.5 bg-white border border-slate-300 rounded text-xs font-semibold text-slate-800"
          >
            {modelList.map((m) => (
              <option key={m.model_key} value={m.model_key}>
                {m.model_name}
              </option>
            ))}
          </select>
        </div>
        <pre className="p-4 bg-slate-900 text-slate-100 rounded text-xs font-mono overflow-x-auto leading-relaxed">
          {data.models[selectedReportKey]?.classification_report_text}
        </pre>
      </section>
    </div>
  );
};
