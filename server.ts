import { execFile } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { promisify } from "node:util";
import express from "express";
import { createServer as createViteServer } from "vite";

const execFileAsync = promisify(execFile);

const PORT = Number(process.env.PORT || 3000);
const ROOT_DIR = process.cwd();
const ML_DIR = path.resolve(ROOT_DIR, "water-quality-prediction");
const SUMMARY_PATH = path.join(ML_DIR, "reports", "analysis_summary.json");
const CSV_PATH = path.join(ML_DIR, "water_potability.csv");
const VIZ_DIR = path.join(ML_DIR, "visualizations");

const ALLOWED_MODELS = new Set([
  "best_model",
  "random_forest",
  "decision_tree",
  "logistic_regression",
]);

interface CsvRow {
  [key: string]: number | null;
}

let cachedCsvRows: CsvRow[] | null = null;

function loadCsvRows(): CsvRow[] {
  if (cachedCsvRows) {
    return cachedCsvRows;
  }
  const raw = fs.readFileSync(CSV_PATH, "utf-8").trim();
  const lines = raw.split(/\r?\n/);
  if (lines.length < 2) {
    return [];
  }
  const headers = lines[0].split(",");
  const rows: CsvRow[] = [];
  for (let i = 1; i < lines.length; i += 1) {
    const parts = lines[i].split(",");
    if (parts.length !== headers.length) continue;
    const row: CsvRow = {};
    for (let j = 0; j < headers.length; j += 1) {
      const val = parts[j].trim();
      row[headers[j]] = val === "" ? null : Number(val);
    }
    rows.push(row);
  }
  cachedCsvRows = rows;
  return rows;
}

async function startServer() {
  const app = express();
  app.use(express.json({ limit: "1mb" }));

  app.get("/api/health", (_req, res) => {
    res.json({ status: "ok" });
  });

  app.get("/api/analysis", (_req, res) => {
    try {
      if (!fs.existsSync(SUMMARY_PATH)) {
        res.status(404).json({ error: "Analysis summary not generated yet." });
        return;
      }
      const raw = fs.readFileSync(SUMMARY_PATH, "utf-8");
      res.type("application/json").send(raw);
    } catch (error) {
      res.status(500).json({
        error: error instanceof Error ? error.message : "Failed to load analysis summary.",
      });
    }
  });

  app.get("/api/dataset-records", (req, res) => {
    try {
      const rows = loadCsvRows();
      const filterParam = String(req.query.filter || "all");
      const limitParam = Math.min(Math.max(Number(req.query.limit || 25), 1), 100);
      const offsetParam = Math.max(Number(req.query.offset || 0), 0);

      let filtered = rows;
      if (filterParam === "potable") {
        filtered = rows.filter((r) => r.Potability === 1);
      } else if (filterParam === "non_potable") {
        filtered = rows.filter((r) => r.Potability === 0);
      } else if (filterParam === "missing") {
        filtered = rows.filter(
          (r) => r.ph === null || r.Sulfate === null || r.Trihalomethanes === null,
        );
      }

      res.json({
        total: filtered.length,
        offset: offsetParam,
        limit: limitParam,
        records: filtered.slice(offsetParam, offsetParam + limitParam),
      });
    } catch (error) {
      res.status(500).json({
        error: error instanceof Error ? error.message : "Failed to read dataset records.",
      });
    }
  });

  app.post("/api/predict", async (req, res) => {
    try {
      const body = req.body as { sample?: Record<string, unknown>; modelKey?: string };
      const sample = body?.sample ?? (req.body as Record<string, unknown>);
      const modelKey =
        typeof body?.modelKey === "string" && ALLOWED_MODELS.has(body.modelKey)
          ? body.modelKey
          : "best_model";

      if (!sample || typeof sample !== "object" || Array.isArray(sample)) {
        res.status(400).json({ error: "Request must contain a valid feature sample object." });
        return;
      }

      const { stdout } = await execFileAsync(
        "python3",
        ["-m", "src.predict", "--json", JSON.stringify(sample), "--model", modelKey],
        {
          cwd: ML_DIR,
          timeout: 15000,
          maxBuffer: 1024 * 1024,
        },
      );

      const parsed = JSON.parse(stdout.trim());
      res.json(parsed);
    } catch (error: unknown) {
      const errObj = error as { stderr?: string; message?: string };
      const message = errObj?.stderr?.trim() || errObj?.message || "Prediction failed.";
      const cleanMessage = message.includes("ValueError:")
        ? message.split("ValueError:").pop()?.trim() || message
        : message;
      res.status(400).json({ error: cleanMessage });
    }
  });

  if (fs.existsSync(VIZ_DIR)) {
    app.use("/visualizations", express.static(VIZ_DIR));
  }

  if (process.env.NODE_ENV !== "production") {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(ROOT_DIR, "dist");
    app.use(express.static(distDir));
    app.get("*", (_req, res) => {
      res.sendFile(path.join(distDir, "index.html"));
    });
  }

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`Water Quality ML server running on http://0.0.0.0:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error("Failed to start server:", err);
  process.exit(1);
});
