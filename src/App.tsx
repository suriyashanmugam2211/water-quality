import { useEffect, useState } from "react";
import {
  BarChart3,
  Droplets,
  FlaskConical,
  LayoutDashboard,
  ListOrdered,
  Menu,
  Scale,
  X,
} from "lucide-react";
import { DashboardHome } from "./components/DashboardHome";
import { DataAnalysisView } from "./components/DataAnalysisView";
import { FeatureImportanceView } from "./components/FeatureImportanceView";
import { ModelPerformanceView } from "./components/ModelPerformanceView";
import { WaterPredictionView } from "./components/WaterPredictionView";
import type { AnalysisSummary, DashboardPage } from "./types";

const NAV_ITEMS: { id: DashboardPage; label: string; icon: typeof LayoutDashboard }[] = [
  { id: "home", label: "Dashboard Home", icon: LayoutDashboard },
  { id: "analysis", label: "Data Analysis", icon: BarChart3 },
  { id: "performance", label: "Model Performance", icon: Scale },
  { id: "importance", label: "Feature Importance", icon: ListOrdered },
  { id: "predict", label: "Water Prediction", icon: FlaskConical },
];

export default function App() {
  const [activePage, setActivePage] = useState<DashboardPage>("home");
  const [analysisData, setAnalysisData] = useState<AnalysisSummary | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);
  const [mobileMenuOpen, setMobileMenuOpen] = useState<boolean>(false);

  useEffect(() => {
    let active = true;
    const loadAnalysis = async () => {
      setLoading(true);
      try {
        const res = await fetch("/api/analysis");
        if (!res.ok) {
          throw new Error(`Server returned ${res.status}`);
        }
        const json = (await res.json()) as AnalysisSummary;
        if (active) {
          setAnalysisData(json);
          setError(null);
        }
      } catch (err) {
        if (active) {
          setError(err instanceof Error ? err.message : "Failed to load ML analysis.");
        }
      } finally {
        if (active) {
          setLoading(false);
        }
      }
    };
    loadAnalysis();
    return () => {
      active = false;
    };
  }, []);

  const currentNav = NAV_ITEMS.find((item) => item.id === activePage) ?? NAV_ITEMS[0];

  const handleSelectPage = (page: DashboardPage) => {
    setActivePage(page);
    setMobileMenuOpen(false);
  };

  return (
    <div className="min-h-screen flex bg-slate-50 text-slate-900">
      {/* Mobile Sidebar Backdrop */}
      {mobileMenuOpen && (
        <div
          className="fixed inset-0 bg-slate-900/40 z-30 lg:hidden"
          onClick={() => setMobileMenuOpen(false)}
        />
      )}

      {/* Left Sidebar Navigation (240px) */}
      <aside
        className={`fixed lg:sticky top-0 left-0 z-40 h-screen w-60 shrink-0 bg-white border-r border-slate-200 flex flex-col justify-between transition-transform duration-200 ${
          mobileMenuOpen ? "translate-x-0" : "-translate-x-full lg:translate-x-0"
        }`}
      >
        <div>
          <div className="h-14 px-4 border-b border-slate-200 flex items-center justify-between">
            <div className="flex items-center gap-2.5">
              <div className="w-7 h-7 bg-sky-700 text-white rounded flex items-center justify-center">
                <Droplets className="w-4 h-4" />
              </div>
              <div>
                <div className="text-sm font-bold tracking-tight text-slate-900 leading-none">
                  HydroLab ML
                </div>
                <div className="text-[10px] font-mono uppercase tracking-wider text-slate-500 mt-0.5">
                  Potability Analytics
                </div>
              </div>
            </div>
            <button
              type="button"
              aria-label="Close navigation menu"
              onClick={() => setMobileMenuOpen(false)}
              className="lg:hidden p-1 text-slate-500 hover:text-slate-900"
            >
              <X className="w-4 h-4" />
            </button>
          </div>

          <nav className="p-3 space-y-1" aria-label="Primary Navigation">
            {NAV_ITEMS.map((item) => {
              const Icon = item.icon;
              const isActive = activePage === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => handleSelectPage(item.id)}
                  className={`w-full flex items-center gap-2.5 px-3 py-2 text-xs font-semibold rounded transition-colors cursor-pointer ${
                    isActive
                      ? "bg-slate-900 text-white"
                      : "text-slate-600 hover:bg-slate-100 hover:text-slate-900"
                  }`}
                >
                  <Icon className={`w-4 h-4 ${isActive ? "text-sky-400" : "text-slate-400"}`} />
                  <span>{item.label}</span>
                </button>
              );
            })}
          </nav>
        </div>

        <div className="p-4 border-t border-slate-200 bg-slate-50/60 space-y-2 text-xs">
          <div className="font-mono text-[10px] uppercase tracking-wider text-slate-500">
            Serialized Model
          </div>
          <div className="font-semibold text-slate-800 truncate">
            {analysisData ? analysisData.best_model_name : "Loading..."}
          </div>
          <div className="font-mono text-[11px] text-slate-500 tabular-nums">
            {analysisData
              ? `Split: ${analysisData.split.train_rows} / ${analysisData.split.test_rows}`
              : "80/20 Stratified"}
          </div>
        </div>
      </aside>

      {/* Main Content Shell */}
      <div className="flex-1 flex flex-col min-w-0">
        {/* Top Bar */}
        <header className="sticky top-0 z-20 h-14 bg-white border-b border-slate-200 px-4 sm:px-6 flex items-center justify-between gap-4">
          <div className="flex items-center gap-3 min-w-0">
            <button
              type="button"
              aria-label="Open navigation menu"
              onClick={() => setMobileMenuOpen(true)}
              className="lg:hidden p-1.5 border border-slate-200 rounded text-slate-600 hover:text-slate-900"
            >
              <Menu className="w-4 h-4" />
            </button>
            <div className="flex items-center gap-2 text-xs font-mono text-slate-500 truncate">
              <span>Water Quality ML</span>
              <span>/</span>
              <span className="font-semibold text-slate-900">{currentNav.label}</span>
            </div>
          </div>

          <div className="flex items-center gap-3 shrink-0">
            {analysisData && (
              <span className="hidden sm:inline-block text-xs font-mono tabular-nums text-slate-600">
                N = {analysisData.dataset.rows.toLocaleString()} samples
              </span>
            )}
            <button
              type="button"
              onClick={() => handleSelectPage("predict")}
              className="px-3 py-1.5 bg-sky-700 hover:bg-sky-800 text-white text-xs font-semibold rounded transition-colors cursor-pointer whitespace-nowrap"
            >
              Score Sample
            </button>
          </div>
        </header>

        {/* Main Viewport */}
        <main className="flex-1 p-4 sm:p-6 max-w-7xl w-full mx-auto">
          {loading && (
            <div className="space-y-4">
              <div className="h-28 bg-white border border-slate-200 rounded-md animate-pulse" />
              <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
                {[0, 1, 2, 3].map((i) => (
                  <div
                    key={i}
                    className="h-24 bg-white border border-slate-200 rounded-md animate-pulse"
                  />
                ))}
              </div>
            </div>
          )}

          {!loading && error && (
            <div className="p-6 bg-red-50 border border-red-200 rounded-md text-sm text-red-800">
              <strong>Failed to load analysis data:</strong> {error}
            </div>
          )}

          {!loading && !error && analysisData && (
            <>
              {activePage === "home" && (
                <DashboardHome data={analysisData} onNavigate={handleSelectPage} />
              )}
              {activePage === "analysis" && <DataAnalysisView data={analysisData} />}
              {activePage === "performance" && <ModelPerformanceView data={analysisData} />}
              {activePage === "importance" && <FeatureImportanceView data={analysisData} />}
              {activePage === "predict" && <WaterPredictionView data={analysisData} />}
            </>
          )}
        </main>
      </div>
    </div>
  );
}
