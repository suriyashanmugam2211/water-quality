import React from "react";
import type { AnalysisSummary } from "../types";

interface FeatureImportanceViewProps {
  data: AnalysisSummary;
}

export const FeatureImportanceView: React.FC<FeatureImportanceViewProps> = ({ data }) => {
  const rfRanked = data.feature_importances.random_forest;
  const dtRanked = data.feature_importances.decision_tree;

  const maxRf = Math.max(...rfRanked.map((item) => item.importance), 0.01);
  const maxDt = Math.max(...dtRanked.map((item) => item.importance), 0.01);

  const dtMap = new Map(dtRanked.map((item) => [item.feature, item]));

  const parameterGuidance: Record<string, string> = {
    ph: "Controls acid-base equilibrium and heavy metal solubility; extreme pH sharply increases non-potability probability in tree splits.",
    Sulfate: "High sulfate concentration alters ionic balance and palatability, ranking second in Random Forest importance.",
    Hardness: "Measures dissolved calcium and magnesium salts; exhibits strong interaction thresholds with pH and Solids.",
    Solids: "Total Dissolved Solids (TDS) captures overall mineral saturation across water sources.",
    Chloramines: "Reflects disinfection dosage; insufficient or excessive chloramines influence treatment quality.",
    Conductivity: "Tracks total ionic strength and correlates tightly with dissolved inorganic content.",
    Turbidity: "Measures optical scattering from suspended particulates that can harbor pathogens or absorb disinfectants.",
    Trihalomethanes: "Chlorination byproducts linked to organic precursor concentration and residence time.",
    Organic_carbon: "Quantifies organic precursors available to react with disinfectants during treatment.",
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-slate-900">Feature Importance Analysis</h1>
        <p className="text-sm text-slate-600 mt-1">
          Ranked Gini impurity reductions comparing how Decision Tree and Random Forest models
          weight the nine physicochemical measurements.
        </p>
      </div>

      {/* Side-by-side Ranked Bar Charts */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <section className="bg-white border border-slate-200 rounded-md p-5">
          <div className="flex items-center justify-between mb-4">
            <div>
              <h2 className="text-base font-semibold text-slate-900">
                Random Forest Feature Importance
              </h2>
              <p className="text-xs text-slate-500">Ensemble average across 200 decision trees</p>
            </div>
            <span className="text-xs font-mono font-semibold text-emerald-700">BEST MODEL</span>
          </div>

          <div className="space-y-3">
            {rfRanked.map((item, idx) => (
              <div key={item.feature}>
                <div className="flex items-center justify-between text-xs mb-1">
                  <span className="font-medium text-slate-800">
                    <span className="font-mono text-slate-400 mr-1.5">#{idx + 1}</span>
                    {item.display_name}{" "}
                    <span className="font-mono text-[11px] text-slate-400">({item.unit})</span>
                  </span>
                  <span className="font-mono tabular-nums font-semibold text-emerald-700">
                    {item.importance_pct.toFixed(2)}%
                  </span>
                </div>
                <div className="w-full h-3 bg-slate-100 rounded-sm overflow-hidden border border-slate-200">
                  <div
                    className="h-full bg-emerald-600"
                    style={{ width: `${(item.importance / maxRf) * 100}%` }}
                  />
                </div>
              </div>
            ))}
          </div>
        </section>

        <section className="bg-white border border-slate-200 rounded-md p-5">
          <div className="flex items-center justify-between mb-4">
            <div>
              <h2 className="text-base font-semibold text-slate-900">
                Decision Tree Feature Importance
              </h2>
              <p className="text-xs text-slate-500">Single tree (max depth 10, min leaf 5)</p>
            </div>
            <span className="text-xs font-mono text-slate-500">GINI SPLIT SHARE</span>
          </div>

          <div className="space-y-3">
            {dtRanked.map((item, idx) => (
              <div key={item.feature}>
                <div className="flex items-center justify-between text-xs mb-1">
                  <span className="font-medium text-slate-800">
                    <span className="font-mono text-slate-400 mr-1.5">#{idx + 1}</span>
                    {item.display_name}{" "}
                    <span className="font-mono text-[11px] text-slate-400">({item.unit})</span>
                  </span>
                  <span className="font-mono tabular-nums font-semibold text-sky-700">
                    {item.importance_pct.toFixed(2)}%
                  </span>
                </div>
                <div className="w-full h-3 bg-slate-100 rounded-sm overflow-hidden border border-slate-200">
                  <div
                    className="h-full bg-sky-600"
                    style={{ width: `${(item.importance / maxDt) * 100}%` }}
                  />
                </div>
              </div>
            ))}
          </div>
        </section>
      </div>

      {/* Ranked Table + Physical Explanation */}
      <section className="bg-white border border-slate-200 rounded-md p-5">
        <h2 className="text-base font-semibold text-slate-900 mb-3">
          Parameter Contributions &amp; Water Chemistry Interpretation
        </h2>
        <div className="overflow-x-auto border border-slate-200 rounded">
          <table className="w-full text-xs text-left">
            <thead className="bg-slate-100 font-mono uppercase text-slate-700">
              <tr>
                <th className="px-3 py-2.5 border-b border-slate-200">Rank</th>
                <th className="px-3 py-2.5 border-b border-slate-200">Parameter</th>
                <th className="px-3 py-2.5 border-b border-slate-200 text-right">
                  Random Forest (%)
                </th>
                <th className="px-3 py-2.5 border-b border-slate-200 text-right">
                  Decision Tree (%)
                </th>
                <th className="px-3 py-2.5 border-b border-slate-200">Analytical Significance</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {rfRanked.map((item, idx) => {
                const dtItem = dtMap.get(item.feature);
                return (
                  <tr key={item.feature} className="hover:bg-slate-50">
                    <td className="px-3 py-2.5 font-mono font-semibold text-slate-500">
                      #{idx + 1}
                    </td>
                    <td className="px-3 py-2.5 font-semibold text-slate-900 whitespace-nowrap">
                      {item.display_name}{" "}
                      <span className="font-mono font-normal text-slate-400">({item.unit})</span>
                    </td>
                    <td className="px-3 py-2.5 text-right font-mono tabular-nums font-semibold text-emerald-700">
                      {item.importance_pct.toFixed(2)}%
                    </td>
                    <td className="px-3 py-2.5 text-right font-mono tabular-nums font-semibold text-sky-700">
                      {dtItem ? `${dtItem.importance_pct.toFixed(2)}%` : "—"}
                    </td>
                    <td className="px-3 py-2.5 text-slate-600 leading-relaxed">
                      {parameterGuidance[item.feature]}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
};
