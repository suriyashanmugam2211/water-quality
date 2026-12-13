import React, { useEffect, useState } from "react";
import type { AnalysisSummary, FeatureKey } from "../types";

interface DataAnalysisViewProps {
  data: AnalysisSummary;
}

type SubTab = "preview" | "distributions" | "correlations" | "outliers";
type RecordFilter = "all" | "potable" | "non_potable" | "missing";

interface RecordsResponse {
  total: number;
  records: Record<string, number | null>[];
}

export const DataAnalysisView: React.FC<DataAnalysisViewProps> = ({ data }) => {
  const [activeTab, setActiveTab] = useState<SubTab>("preview");
  const [selectedFeature, setSelectedFeature] = useState<FeatureKey>("ph");
  const [recordFilter, setRecordFilter] = useState<RecordFilter>("all");
  const [records, setRecords] = useState<Record<string, number | null>[]>(
    data.dataset.head_records,
  );
  const [totalFiltered, setTotalFiltered] = useState<number>(data.dataset.rows);
  const [loadingRecords, setLoadingRecords] = useState<boolean>(false);
  const [hoveredCorr, setHoveredCorr] = useState<{
    row: string;
    col: string;
    value: number;
  } | null>(null);

  useEffect(() => {
    let active = true;
    const fetchRecords = async () => {
      setLoadingRecords(true);
      try {
        const res = await fetch(`/api/dataset-records?filter=${recordFilter}&limit=15`);
        if (!res.ok) return;
        const json: RecordsResponse = await res.json();
        if (active) {
          setRecords(json.records);
          setTotalFiltered(json.total);
        }
      } finally {
        if (active) setLoadingRecords(false);
      }
    };
    fetchRecords();
    return () => {
      active = false;
    };
  }, [recordFilter]);

  const featureMeta = data.feature_metadata[selectedFeature];
  const histBins = data.histograms[selectedFeature]?.bins ?? [];
  const boxData = data.boxplots[selectedFeature];
  const maxBinTotal = Math.max(...histBins.map((b) => Math.max(b.non_potable, b.potable)), 1);

  const corrColumns = [...data.feature_columns, "Potability"];

  const getCorrColor = (val: number): string => {
    if (val >= 0.5) return "#0369A1";
    if (val >= 0.2) return "#38BDF8";
    if (val >= 0.05) return "#E0F2FE";
    if (val <= -0.5) return "#B91C1C";
    if (val <= -0.2) return "#FCA5A5";
    if (val <= -0.05) return "#FEE2E2";
    return "#F8FAFC";
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-end sm:justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-slate-900">Exploratory Data Analysis</h1>
          <p className="text-sm text-slate-600 mt-1">
            Inspect raw dataset records, missingness, feature distributions, Pearson correlations, and
            IQR outliers.
          </p>
        </div>

        {/* Sub-navigation Tabs */}
        <div className="flex flex-wrap border border-slate-200 bg-white rounded p-1 gap-1">
          {[
            { id: "preview", label: "Preview & Missingness" },
            { id: "distributions", label: "Distributions & Boxplots" },
            { id: "correlations", label: "Correlation Matrix" },
            { id: "outliers", label: "Outlier Analysis" },
          ].map((tab) => (
            <button
              key={tab.id}
              type="button"
              onClick={() => setActiveTab(tab.id as SubTab)}
              className={`px-3 py-1.5 text-xs font-semibold rounded transition-colors cursor-pointer whitespace-nowrap ${
                activeTab === tab.id
                  ? "bg-slate-900 text-white"
                  : "text-slate-600 hover:bg-slate-100"
              }`}
            >
              {tab.label}
            </button>
          ))}
        </div>
      </div>

      {activeTab === "preview" && (
        <div className="space-y-6">
          {/* Missing Values Analysis */}
          <div className="bg-white border border-slate-200 rounded-md p-5">
            <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2 mb-4">
              <div>
                <h2 className="text-base font-semibold text-slate-900">
                  Missing-Value Diagnostics &amp; Leakage-Free Imputation
                </h2>
                <p className="text-xs text-slate-500">
                  Total missing cells: {data.dataset.total_missing_cells.toLocaleString()} across 3
                  columns. Median values are fitted strictly on X_train inside pipelines.
                </p>
              </div>
              <span className="text-xs font-mono text-slate-600">
                Duplicates: {data.dataset.duplicate_count}
              </span>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-3 gap-4 mb-5">
              {Object.entries(data.dataset.missing_by_column)
                .filter(([, info]) => info.count > 0)
                .map(([col, info]) => (
                  <div key={col} className="p-4 bg-slate-50 border border-slate-200 rounded">
                    <div className="flex items-center justify-between text-xs font-mono text-slate-500 uppercase">
                      <span>{col}</span>
                      <span>{info.percentage.toFixed(2)}% missing</span>
                    </div>
                    <div className="mt-1 text-2xl font-bold font-mono tabular-nums text-slate-900">
                      {info.count.toLocaleString()} rows
                    </div>
                    <div className="mt-2 w-full h-2 bg-slate-200 rounded-sm overflow-hidden">
                      <div
                        className="h-full bg-sky-600"
                        style={{ width: `${Math.min(info.percentage, 100)}%` }}
                      />
                    </div>
                    <div className="mt-2 text-xs font-mono text-slate-600">
                      Train median:{" "}
                      {data.split.train_medians[col as FeatureKey]?.toFixed(2) ?? "—"}
                    </div>
                  </div>
                ))}
            </div>
          </div>

          {/* Dataset Explorer Table */}
          <div className="bg-white border border-slate-200 rounded-md p-5">
            <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3 mb-4">
              <div>
                <h2 className="text-base font-semibold text-slate-900">
                  Water Potability Records Explorer
                </h2>
                <p className="text-xs font-mono text-slate-500">
                  Showing {records.length} of {totalFiltered.toLocaleString()} matching records
                </p>
              </div>
              <div className="flex flex-wrap gap-1.5">
                {[
                  { id: "all", label: "All Records" },
                  { id: "potable", label: "Potable (1)" },
                  { id: "non_potable", label: "Non-potable (0)" },
                  { id: "missing", label: "Has Missing Values" },
                ].map((f) => (
                  <button
                    key={f.id}
                    type="button"
                    onClick={() => setRecordFilter(f.id as RecordFilter)}
                    className={`px-2.5 py-1 text-xs font-medium border rounded cursor-pointer transition-colors ${
                      recordFilter === f.id
                        ? "bg-sky-700 text-white border-sky-700"
                        : "bg-white text-slate-700 border-slate-300 hover:bg-slate-50"
                    }`}
                  >
                    {f.label}
                  </button>
                ))}
              </div>
            </div>

            <div className="overflow-x-auto border border-slate-200 rounded">
              <table className="w-full text-xs text-left">
                <thead className="bg-slate-100 text-slate-700 font-mono uppercase">
                  <tr>
                    {data.dataset.column_names.map((col) => (
                      <th key={col} className="px-3 py-2.5 whitespace-nowrap border-b border-slate-200">
                        {col}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                  {loadingRecords ? (
                    <tr>
                      <td
                        colSpan={data.dataset.column_names.length}
                        className="px-3 py-6 text-center text-slate-500"
                      >
                        Loading dataset rows...
                      </td>
                    </tr>
                  ) : (
                    records.map((row, idx) => (
                      <tr key={idx} className="hover:bg-slate-50">
                        {data.dataset.column_names.map((col) => {
                          const val = row[col];
                          if (col === "Potability") {
                            return (
                              <td key={col} className="px-3 py-2 whitespace-nowrap">
                                <span
                                  className={`font-semibold ${
                                    val === 1 ? "text-emerald-700" : "text-red-700"
                                  }`}
                                >
                                  {val === 1 ? "1 (Potable)" : "0 (Non-potable)"}
                                </span>
                              </td>
                            );
                          }
                          return (
                            <td key={col} className="px-3 py-2 whitespace-nowrap text-slate-700">
                              {val === null ? (
                                <span className="text-amber-700 font-semibold">NaN</span>
                              ) : (
                                Number(val).toFixed(2)
                              )}
                            </td>
                          );
                        })}
                      </tr>
                    ))
                  )}
                </tbody>
              </table>
            </div>
          </div>

          {/* Descriptive Statistics Table */}
          <div className="bg-white border border-slate-200 rounded-md p-5">
            <h2 className="text-base font-semibold text-slate-900 mb-3">
              Descriptive Statistics Summary
            </h2>
            <div className="overflow-x-auto border border-slate-200 rounded">
              <table className="w-full text-xs text-left">
                <thead className="bg-slate-100 font-mono uppercase text-slate-700">
                  <tr>
                    <th className="px-3 py-2.5 border-b border-slate-200">Feature</th>
                    <th className="px-3 py-2.5 border-b border-slate-200 text-right">Count</th>
                    <th className="px-3 py-2.5 border-b border-slate-200 text-right">Mean</th>
                    <th className="px-3 py-2.5 border-b border-slate-200 text-right">Std Dev</th>
                    <th className="px-3 py-2.5 border-b border-slate-200 text-right">Min</th>
                    <th className="px-3 py-2.5 border-b border-slate-200 text-right">Median (50%)</th>
                    <th className="px-3 py-2.5 border-b border-slate-200 text-right">Max</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                  {data.feature_columns.map((col) => {
                    const stats = data.dataset.descriptive_stats[col];
                    return (
                      <tr key={col} className="hover:bg-slate-50">
                        <td className="px-3 py-2 font-sans font-medium text-slate-900">
                          {data.feature_metadata[col].display_name}{" "}
                          <span className="font-mono text-[11px] text-slate-400">
                            ({data.feature_metadata[col].unit})
                          </span>
                        </td>
                        <td className="px-3 py-2 text-right">{stats.count.toFixed(0)}</td>
                        <td className="px-3 py-2 text-right">{stats.mean.toFixed(2)}</td>
                        <td className="px-3 py-2 text-right">{stats.std.toFixed(2)}</td>
                        <td className="px-3 py-2 text-right">{stats.min.toFixed(2)}</td>
                        <td className="px-3 py-2 text-right font-semibold">{stats["50%"].toFixed(2)}</td>
                        <td className="px-3 py-2 text-right">{stats.max.toFixed(2)}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}

      {activeTab === "distributions" && (
        <div className="space-y-6">
          {/* Interactive Feature Selector */}
          <div className="bg-white border border-slate-200 rounded-md p-5">
            <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-4 mb-5">
              <div>
                <h2 className="text-base font-semibold text-slate-900">
                  Interactive Parameter Histogram &amp; Class Comparison
                </h2>
                <p className="text-xs text-slate-500">
                  {featureMeta.description} Guideline: {featureMeta.guideline}
                </p>
              </div>
              <select
                aria-label="Select water quality feature"
                value={selectedFeature}
                onChange={(e) => setSelectedFeature(e.target.value as FeatureKey)}
                className="px-3 py-2 bg-white border border-slate-300 rounded text-sm font-medium text-slate-900 focus:outline-none focus:ring-2 focus:ring-sky-600"
              >
                {data.feature_columns.map((col) => (
                  <option key={col} value={col}>
                    {data.feature_metadata[col].display_name} ({data.feature_metadata[col].unit})
                  </option>
                ))}
              </select>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
              {/* Interactive Histogram SVG */}
              <div className="lg:col-span-2 border border-slate-200 rounded p-4 bg-slate-50">
                <div className="flex items-center justify-between mb-3">
                  <span className="text-xs font-mono font-semibold text-slate-700 uppercase">
                    Distribution Histogram ({featureMeta.unit})
                  </span>
                  <div className="flex items-center gap-4 text-xs text-slate-600">
                    <span className="inline-flex items-center gap-1.5">
                      <span className="w-2.5 h-2.5 bg-red-500 inline-block" /> Non-potable (0)
                    </span>
                    <span className="inline-flex items-center gap-1.5">
                      <span className="w-2.5 h-2.5 bg-emerald-600 inline-block" /> Potable (1)
                    </span>
                  </div>
                </div>
                <svg viewBox="0 0 640 240" className="w-full h-56">
                  {histBins.map((bin, i) => {
                    const groupWidth = 600 / histBins.length;
                    const x0 = 28 + i * groupWidth;
                    const barW = Math.max(groupWidth * 0.38, 4);
                    const h0 = (bin.non_potable / maxBinTotal) * 180;
                    const h1 = (bin.potable / maxBinTotal) * 180;
                    return (
                      <g key={i}>
                        <rect
                          x={x0}
                          y={195 - h0}
                          width={barW}
                          height={h0}
                          fill="#EF4444"
                          opacity={0.85}
                        >
                          <title>{`${bin.label}: ${bin.non_potable} Non-potable`}</title>
                        </rect>
                        <rect
                          x={x0 + barW + 1}
                          y={195 - h1}
                          width={barW}
                          height={h1}
                          fill="#059669"
                          opacity={0.85}
                        >
                          <title>{`${bin.label}: ${bin.potable} Potable`}</title>
                        </rect>
                        {i % 3 === 0 && (
                          <text
                            x={x0 + barW}
                            y={214}
                            textAnchor="middle"
                            className="fill-slate-500 font-mono text-[9px]"
                          >
                            {bin.bin_start.toFixed(0)}
                          </text>
                        )}
                      </g>
                    );
                  })}
                  <line x1="24" y1="195" x2="628" y2="195" stroke="#94A3B8" strokeWidth="1" />
                </svg>
              </div>

              {/* Boxplot Summary Card */}
              <div className="border border-slate-200 rounded p-4 bg-white flex flex-col justify-between">
                <div>
                  <h3 className="text-xs font-mono font-semibold uppercase text-slate-700 mb-3">
                    Potable vs Non-potable Quartiles
                  </h3>
                  {boxData && (
                    <div className="space-y-4 text-xs font-mono tabular-nums">
                      <div className="p-3 bg-emerald-50/70 border border-emerald-200 rounded">
                        <div className="font-sans font-semibold text-emerald-800 mb-1.5">
                          Potable (1) — n = {boxData.potable.count}
                        </div>
                        <div className="grid grid-cols-2 gap-1 text-slate-700">
                          <span>Mean: {boxData.potable.mean.toFixed(2)}</span>
                          <span>Median: {boxData.potable.median.toFixed(2)}</span>
                          <span>Q1: {boxData.potable.q1.toFixed(2)}</span>
                          <span>Q3: {boxData.potable.q3.toFixed(2)}</span>
                        </div>
                      </div>

                      <div className="p-3 bg-red-50/70 border border-red-200 rounded">
                        <div className="font-sans font-semibold text-red-800 mb-1.5">
                          Non-potable (0) — n = {boxData.non_potable.count}
                        </div>
                        <div className="grid grid-cols-2 gap-1 text-slate-700">
                          <span>Mean: {boxData.non_potable.mean.toFixed(2)}</span>
                          <span>Median: {boxData.non_potable.median.toFixed(2)}</span>
                          <span>Q1: {boxData.non_potable.q1.toFixed(2)}</span>
                          <span>Q3: {boxData.non_potable.q3.toFixed(2)}</span>
                        </div>
                      </div>
                    </div>
                  )}
                </div>
                <div className="mt-4 pt-3 border-t border-slate-100 text-xs text-slate-500">
                  Training imputation median:{" "}
                  <span className="font-mono font-semibold text-slate-800">
                    {data.split.train_medians[selectedFeature]?.toFixed(2)} {featureMeta.unit}
                  </span>
                </div>
              </div>
            </div>
          </div>

          {/* Exported Matplotlib Multi-Panel Figures */}
          <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
            <div className="bg-white border border-slate-200 rounded-md p-4">
              <h3 className="text-sm font-semibold text-slate-900 mb-2">
                All 9 Feature Distributions (Seaborn Grid)
              </h3>
              <img
                src="/visualizations/04_feature_distributions.png"
                alt="Feature distribution histograms split by potability"
                className="w-full h-auto border border-slate-100 rounded"
              />
            </div>
            <div className="bg-white border border-slate-200 rounded-md p-4">
              <h3 className="text-sm font-semibold text-slate-900 mb-2">
                All 9 Feature Boxplots (Potable vs Non-potable)
              </h3>
              <img
                src="/visualizations/05_feature_boxplots_by_potability.png"
                alt="Boxplots comparing potable and non-potable samples"
                className="w-full h-auto border border-slate-100 rounded"
              />
            </div>
          </div>
        </div>
      )}

      {activeTab === "correlations" && (
        <div className="bg-white border border-slate-200 rounded-md p-5 space-y-4">
          <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2">
            <div>
              <h2 className="text-base font-semibold text-slate-900">
                Pearson Feature Correlation Matrix
              </h2>
              <p className="text-xs text-slate-500">
                Near-zero linear correlation with Potability explains why linear classifiers
                underperform non-linear tree ensembles.
              </p>
            </div>
            {hoveredCorr && (
              <div className="px-3 py-1.5 bg-slate-100 border border-slate-200 rounded text-xs font-mono tabular-nums text-slate-800">
                {hoveredCorr.row} × {hoveredCorr.col}: r = {hoveredCorr.value.toFixed(4)}
              </div>
            )}
          </div>

          <div className="overflow-x-auto">
            <table className="border-collapse text-xs font-mono tabular-nums mx-auto">
              <thead>
                <tr>
                  <th className="p-2 text-left text-slate-500">Parameter</th>
                  {corrColumns.map((col) => (
                    <th key={col} className="p-2 text-center text-slate-700 font-semibold">
                      {col === "Organic_carbon"
                        ? "Org_C"
                        : col === "Trihalomethanes"
                          ? "THMs"
                          : col === "Conductivity"
                            ? "Cond"
                            : col === "Chloramines"
                              ? "Chlor"
                              : col}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {corrColumns.map((rowKey) => (
                  <tr key={rowKey}>
                    <td className="p-2 font-semibold text-slate-800 whitespace-nowrap">
                      {rowKey}
                    </td>
                    {corrColumns.map((colKey) => {
                      const val = data.correlation_matrix[rowKey]?.[colKey] ?? 0;
                      const bg = getCorrColor(val);
                      const isDark = Math.abs(val) >= 0.45;
                      return (
                        <td
                          key={colKey}
                          onMouseEnter={() =>
                            setHoveredCorr({ row: rowKey, col: colKey, value: val })
                          }
                          style={{ backgroundColor: bg }}
                          className={`p-2.5 text-center border border-slate-200 cursor-crosshair min-w-[58px] ${
                            isDark ? "text-white font-semibold" : "text-slate-800"
                          }`}
                        >
                          {val.toFixed(2)}
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {activeTab === "outliers" && (
        <div className="bg-white border border-slate-200 rounded-md p-5 space-y-5">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              IQR Outlier Analysis (1.5 × Interquartile Range)
            </h2>
            <p className="text-xs text-slate-500">
              Outliers are retained during tree-based modeling as extreme chemical concentrations
              often signal genuine contamination events.
            </p>
          </div>

          <div className="overflow-x-auto border border-slate-200 rounded">
            <table className="w-full text-xs text-left">
              <thead className="bg-slate-100 font-mono uppercase text-slate-700">
                <tr>
                  <th className="px-3 py-2.5 border-b border-slate-200">Parameter</th>
                  <th className="px-3 py-2.5 border-b border-slate-200 text-right">Q1</th>
                  <th className="px-3 py-2.5 border-b border-slate-200 text-right">Median</th>
                  <th className="px-3 py-2.5 border-b border-slate-200 text-right">Q3</th>
                  <th className="px-3 py-2.5 border-b border-slate-200 text-right">Lower Fence</th>
                  <th className="px-3 py-2.5 border-b border-slate-200 text-right">Upper Fence</th>
                  <th className="px-3 py-2.5 border-b border-slate-200 text-right">Outliers</th>
                  <th className="px-3 py-2.5 border-b border-slate-200 text-right">Outlier %</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                {data.outliers.map((row) => (
                  <tr key={row.feature} className="hover:bg-slate-50">
                    <td className="px-3 py-2.5 font-sans font-medium text-slate-900">
                      {row.display_name}
                    </td>
                    <td className="px-3 py-2.5 text-right">{row.q1.toFixed(2)}</td>
                    <td className="px-3 py-2.5 text-right">{row.median.toFixed(2)}</td>
                    <td className="px-3 py-2.5 text-right">{row.q3.toFixed(2)}</td>
                    <td className="px-3 py-2.5 text-right">{row.lower_fence.toFixed(2)}</td>
                    <td className="px-3 py-2.5 text-right">{row.upper_fence.toFixed(2)}</td>
                    <td className="px-3 py-2.5 text-right font-semibold text-amber-700">
                      {row.outlier_count}
                    </td>
                    <td className="px-3 py-2.5 text-right font-semibold">{row.outlier_pct.toFixed(2)}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
};
