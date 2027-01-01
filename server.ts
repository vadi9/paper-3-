import fs from 'node:fs';
import path from 'node:path';
import dotenv from 'dotenv';
import express from 'express';
import { createServer as createViteServer } from 'vite';
import { z } from 'zod';
import { runBacktest, STRATEGY_CATALOG } from './server/quant/backtester.ts';
import { runCopilotChat } from './server/quant/copilot.ts';
import {
  computeSeriesAnalytics,
  deleteCustomDataset,
  fetchCustomSeriesFromYahoo,
  getCustomDatasetAnalytics,
  listCustomDatasets,
  saveCustomDataset,
  searchMarketTickers,
} from './server/quant/customData.ts';
import { DATA_DIRS, downloadAndValidateDataset, getDb } from './server/quant/dataPipeline.ts';
import { estimateCovariance, estimateForecastAndUncertainty } from './server/quant/estimators.ts';
import { excessKurtosis, mean, pearsonCorr, skewness, std } from './server/quant/linalg.ts';
import { applyNoTradeBands } from './server/quant/noTradeBands.ts';
import { computeEfficientFrontier, solveConvexMVO, solveMinVariance, solveRiskParity } from './server/quant/optimizer.ts';
import { persistExperiment, runOrLoadResearchSuite } from './server/quant/researchRunner.ts';
import type { BacktestConfig, MarketDataset, ResearchSuiteResult } from './server/quant/types.ts';

dotenv.config();

const PORT = Number(process.env.PORT || 3000);
const isProd = process.env.NODE_ENV === 'production';

// In-memory state loaded from real validated NSE dataset + SQLite
let DATASET: MarketDataset | null = null;
let SUITE: ResearchSuiteResult | null = null;
let DEFAULT_PROPOSED: ReturnType<typeof runBacktest> | null = null;
let BOOT_ERROR: string | null = null;
let BOOT_READY = false;

async function initializeEngine(forceRefresh = false): Promise<void> {
  BOOT_ERROR = null;
  DATASET = await downloadAndValidateDataset(forceRefresh);
  const res = runOrLoadResearchSuite(DATASET, forceRefresh);
  SUITE = res.suite;
  DEFAULT_PROPOSED = res.defaultBacktests.proposed_uncertainty_band;
  BOOT_READY = true;
}

const BacktestInputSchema = z.object({
  startDate: z.string().regex(/^\d{4}-\d{2}-\d{2}$/),
  endDate: z.string().regex(/^\d{4}-\d{2}-\d{2}$/),
  symbols: z.array(z.string().min(1).max(20)).min(2).max(12),
  strategyId: z.enum([
    'ew_buy_hold', 'ew_monthly', 'min_variance', 'markowitz_mvo',
    'risk_parity', 'shrinkage_mvo', 'tc_aware_fixed', 'band_no_uncertainty',
    'proposed_uncertainty_band',
  ]),
  initialCapital: z.number().min(10000).max(1_000_000_000).default(1_000_000),
  costBps: z.number().min(0).max(200).default(10),
  rebalanceFreqDays: z.number().int().min(1).max(252).default(21),
  lookbackDays: z.number().int().min(63).max(1260).default(252),
  riskAversion: z.number().min(0.25).max(50).default(3.0),
  uncertaintyPenalty: z.number().min(0).max(20).default(1.5),
  maxWeight: z.number().min(0.1).max(1.0).default(0.25),
  minWeight: z.number().min(0).max(0.2).default(0),
  covMethod: z.enum(['sample', 'ledoit_wolf', 'ewma']).default('ledoit_wolf'),
  forecastMethod: z.enum(['historical_mean', 'ridge', 'gbrt', 'shrunk_mean']).default('shrunk_mean'),
  uncertaintyMethod: z.enum(['analytical_se', 'block_bootstrap', 'residual_conformal']).default('block_bootstrap'),
  bandMode: z.enum(['none', 'fixed', 'tc_dependent', 'uncertainty_driven']).default('uncertainty_driven'),
  uncertaintyEffect: z.enum(['widen', 'narrow', 'asymmetric']).default('widen'),
  fixedBandWidth: z.number().min(0).max(0.2).default(0.03),
  kappaC: z.number().min(0).max(3).default(0.35),
  kappaU: z.number().min(0).max(5).default(0.6),
  riskFreeRate: z.number().min(0).max(0.2).default(0.065),
  adaptiveMode: z.enum(['static', 'expanding', 'rolling', 'drift_triggered']).default('rolling'),
  executionTiming: z.enum(['next_open_proxy', 'close_t_plus_1_lag']).default('next_open_proxy'),
  sectorCap: z.number().min(0.2).max(1.0).optional(),
});

const PortfolioConstructSchema = z.object({
  symbols: z.array(z.string().min(1).max(20)).min(2).max(12),
  endDate: z.string().regex(/^\d{4}-\d{2}-\d{2}$/).optional(),
  lookbackDays: z.number().int().min(63).max(1500).default(252),
  method: z.enum(['mvo', 'min_variance', 'risk_parity', 'equal_weight', 'tc_aware']).default('mvo'),
  covMethod: z.enum(['sample', 'ledoit_wolf', 'ewma']).default('ledoit_wolf'),
  forecastMethod: z.enum(['historical_mean', 'ridge', 'gbrt', 'shrunk_mean']).default('shrunk_mean'),
  uncertaintyMethod: z.enum(['analytical_se', 'block_bootstrap', 'residual_conformal']).default('block_bootstrap'),
  riskAversion: z.number().min(0.25).max(50).default(3.0),
  uncertaintyPenalty: z.number().min(0).max(20).default(1.5),
  maxWeight: z.number().min(0.1).max(1.0).default(0.25),
  costBps: z.number().min(0).max(200).default(10),
  riskFreeRate: z.number().min(0).max(0.2).default(0.065),
  sectorCap: z.number().min(0.2).max(1.0).optional(),
});

const BandSimSchema = z.object({
  date: z.string().regex(/^\d{4}-\d{2}-\d{2}$/).optional(),
  mode: z.enum(['none', 'fixed', 'tc_dependent', 'uncertainty_driven']).default('uncertainty_driven'),
  effect: z.enum(['widen', 'narrow', 'asymmetric']).default('widen'),
  costBps: z.number().min(0).max(200).default(10),
  riskAversion: z.number().min(0.25).max(50).default(3.0),
  uncertaintyPenalty: z.number().min(0).max(20).default(1.5),
  fixedBandWidth: z.number().min(0).max(0.2).default(0.03),
  kappaC: z.number().min(0).max(3).default(0.35),
  kappaU: z.number().min(0).max(5).default(0.6),
  maxWeight: z.number().min(0.15).max(1.0).default(0.25),
  lookbackDays: z.number().int().min(63).max(1260).default(252),
  driftNoisePct: z.number().min(0).max(15).default(4.0),
  uncertaintyScale: z.number().min(0.25).max(4.0).default(1.0),
});

const AddCustomTickerSchema = z.object({
  ticker: z.string().regex(/^[A-Za-z0-9.\-^=]{1,20}$/),
  startDate: z.string().regex(/^\d{4}-\d{2}-\d{2}$/).default('2020-01-01'),
  endDate: z.string().regex(/^\d{4}-\d{2}-\d{2}$/).optional(),
  note: z.string().max(240).default(''),
});

const UploadCustomCsvSchema = z.object({
  symbol: z.string().regex(/^[A-Za-z0-9.\-_]{1,20}$/),
  name: z.string().min(1).max(100),
  currency: z.string().min(3).max(6).default('INR'),
  note: z.string().max(240).default(''),
  rows: z.array(z.object({
    date: z.string().regex(/^\d{4}-\d{2}-\d{2}$/),
    price: z.number().positive().finite(),
  })).min(20).max(10000),
});

const CopilotChatSchema = z.object({
  message: z.string().min(1).max(2000),
  history: z.array(z.object({
    role: z.enum(['user', 'assistant']),
    text: z.string().max(8000),
  })).max(20).default([]),
  enableWebSearch: z.boolean().default(false),
});

async function startServer() {
  const app = express();
  app.use(express.json({ limit: '1mb' }));

  app.use((_req, res, next) => {
    res.setHeader('X-Content-Type-Options', 'nosniff');
    next();
  });

  // Ensure engine is initialized before serving API requests
  const requireReady: express.RequestHandler = (_req, res, next) => {
    if (!BOOT_READY || !DATASET || !SUITE) {
      res.status(503).json({
        error: BOOT_ERROR || 'Quantitative engine is initializing real NSE market data. Please retry shortly.',
        ready: false,
      });
      return;
    }
    next();
  };

  app.get('/api/health', (_req, res) => {
    res.json({
      ready: BOOT_READY,
      error: BOOT_ERROR,
      datasetVersion: DATASET?.version ?? null,
      alignedDays: DATASET?.validation.alignedTradingDays ?? 0,
      dateRange: DATASET ? [DATASET.validation.dateStart, DATASET.validation.dateEnd] : null,
    });
  });

  app.get('/api/overview', requireReady, (_req, res) => {
    const bibPath = path.join(DATA_DIRS.metadata, 'bibliography.json');
    const bib = fs.existsSync(bibPath) ? JSON.parse(fs.readFileSync(bibPath, 'utf-8')) : { references: [], count: 0 };
    const db = getDb();
    const expCount = (db.prepare('SELECT COUNT(*) as c FROM experiments').get() as { c: number }).c;
    const decisions = db.prepare('SELECT id, created_at, phase, decision, evidence FROM decision_log ORDER BY id DESC LIMIT 10').all();
    db.close();

    res.json({
      datasetValidation: DATASET!.validation,
      assets: DATASET!.assets,
      strategies: STRATEGY_CATALOG,
      suite: SUITE,
      bibliographyCount: bib.count ?? bib.references?.length ?? 0,
      experimentCount: expCount,
      decisionLog: decisions,
    });
  });

  app.get('/api/bibliography', (_req, res) => {
    const bibPath = path.join(DATA_DIRS.metadata, 'bibliography.json');
    if (!fs.existsSync(bibPath)) {
      res.json({ references: [], count: 0 });
      return;
    }
    res.json(JSON.parse(fs.readFileSync(bibPath, 'utf-8')));
  });

  app.get('/api/data-explorer', requireReady, (req, res) => {
    const ds = DATASET!;
    const rawSymbols = typeof req.query.symbols === 'string' ? req.query.symbols.split(',').map((s) => s.trim()).filter(Boolean) : ds.symbols;
    const start = typeof req.query.start === 'string' && /^\d{4}-\d{2}-\d{2}$/.test(req.query.start) ? req.query.start : ds.dates[0];
    const end = typeof req.query.end === 'string' && /^\d{4}-\d{2}-\d{2}$/.test(req.query.end) ? req.query.end : ds.dates[ds.dates.length - 1];

    const colIdxs = rawSymbols.map((s) => ds.symbols.indexOf(s)).filter((i) => i >= 0);
    const chosenIdxs = colIdxs.length > 0 ? Array.from(new Set(colIdxs)) : ds.symbols.map((_, i) => i);
    const chosenSymbols = chosenIdxs.map((i) => ds.symbols[i]);

    const pIdxStart = Math.max(0, ds.dates.findIndex((d) => d >= start));
    let pIdxEnd = ds.dates.length - 1;
    for (let i = ds.dates.length - 1; i >= pIdxStart; i--) {
      if (ds.dates[i] <= end) { pIdxEnd = i; break; }
    }

    // Downsample price curves smoothly if > 900 points for snappy browser rendering while keeping exact endpoints
    const totalPts = pIdxEnd - pIdxStart + 1;
    const step = totalPts > 900 ? Math.ceil(totalPts / 900) : 1;
    const normDates: string[] = [];
    const normPrices: Record<string, number[]> = {};
    chosenSymbols.forEach((s) => { normPrices[s] = []; });
    const normBenchmark: number[] = [];
    const vixSlice: number[] = [];

    for (let t = pIdxStart; t <= pIdxEnd; t += step) {
      normDates.push(ds.dates[t]);
      chosenIdxs.forEach((ci, k) => {
        const base = ds.prices[pIdxStart][ci];
        normPrices[chosenSymbols[k]].push((ds.prices[t][ci] / base) * 100);
      });
      normBenchmark.push((ds.benchmarkPrices[t] / ds.benchmarkPrices[pIdxStart]) * 100);
      vixSlice.push(ds.indiaVix[t]);
    }

    // Returns stats (full resolution within window)
    const rStart = Math.max(0, pIdxStart);
    const rEnd = Math.min(ds.returns.length - 1, pIdxEnd - 1);
    const returnCols = chosenIdxs.map((ci) => {
      const col: number[] = [];
      for (let t = rStart; t <= rEnd; t++) col.push(ds.returns[t][ci]);
      return col;
    });

    const stats = chosenSymbols.map((sym, k) => {
      const col = returnCols[k];
      const m = mean(col);
      const s = std(col, 1);
      const annRet = m * 252;
      const annVol = s * Math.sqrt(252);
      const startP = ds.prices[pIdxStart][chosenIdxs[k]];
      const endP = ds.prices[pIdxEnd][chosenIdxs[k]];
      const yrs = Math.max(1 / 252, (pIdxEnd - pIdxStart) / 252);
      const cagr = Math.pow(endP / startP, 1 / yrs) - 1;
      const asset = ds.assets[chosenIdxs[k]];
      return {
        symbol: sym,
        name: asset.name,
        sector: asset.sector,
        startPrice: startP,
        endPrice: endP,
        cagr,
        annReturn: annRet,
        annVol,
        sharpe: (annRet - 0.065) / Math.max(1e-8, annVol),
        skew: skewness(col),
        excessKurtosis: excessKurtosis(col),
        minDaily: Math.min(...col),
        maxDaily: Math.max(...col),
        obs: col.length,
      };
    });

    const corrMatrix = chosenIdxs.map((_, i) =>
      chosenIdxs.map((__, j) => (i === j ? 1 : pearsonCorr(returnCols[i], returnCols[j]))),
    );

    // Return distribution histogram bins for first selected asset
    const focusCol = returnCols[0] || [];
    const nBins = 40;
    const lo = -0.06;
    const hi = 0.06;
    const bw = (hi - lo) / nBins;
    const bins = Array.from({ length: nBins }, (_, b) => ({ x: lo + (b + 0.5) * bw, count: 0 }));
    for (const r of focusCol) {
      const idx = Math.floor((r - lo) / bw);
      if (idx >= 0 && idx < nBins) bins[idx].count++;
    }

    // Rolling 63-day annualized volatility of benchmark & average stock
    const rollingVolDates: string[] = [];
    const rollingBenchVol: number[] = [];
    const rollingAssetVol: number[] = [];
    for (let t = Math.max(63, rStart); t <= rEnd; t += Math.max(1, step)) {
      rollingVolDates.push(ds.returnDates[t]);
      rollingBenchVol.push(std(ds.benchmarkReturns.slice(t - 63, t), 1) * Math.sqrt(252));
      const aVols = chosenIdxs.map((ci) => std(ds.returns.slice(t - 63, t).map((r) => r[ci]), 1) * Math.sqrt(252));
      rollingAssetVol.push(mean(aVols));
    }

    res.json({
      validation: ds.validation,
      assets: ds.assets,
      chosenSymbols,
      dates: normDates,
      normalizedPrices: normPrices,
      normalizedBenchmark: normBenchmark,
      indiaVix: vixSlice,
      stats,
      corrMatrix,
      distributionFocus: { symbol: chosenSymbols[0], bins, obs: focusCol.length },
      rollingVol: { dates: rollingVolDates, benchmark: rollingBenchVol, avgAsset: rollingAssetVol },
    });
  });

  app.post('/api/portfolio/construct', requireReady, (req, res) => {
    const parsed = PortfolioConstructSchema.safeParse(req.body);
    if (!parsed.success) {
      res.status(400).json({ error: 'Invalid portfolio parameters', details: parsed.error.flatten() });
      return;
    }
    const p = parsed.data;
    const ds = DATASET!;
    const colIdxs = Array.from(new Set(p.symbols.map((s) => ds.symbols.indexOf(s)).filter((i) => i >= 0)));
    if (colIdxs.length < 2) {
      res.status(400).json({ error: 'Select at least 2 valid NSE assets.' });
      return;
    }
    const symbols = colIdxs.map((i) => ds.symbols[i]);
    const sectors = colIdxs.map((i) => ds.assets[i].sector);

    let endIdx = ds.returns.length - 1;
    if (p.endDate) {
      for (let i = ds.returnDates.length - 1; i >= 0; i--) {
        if (ds.returnDates[i] <= p.endDate) { endIdx = i; break; }
      }
    }
    const startIdx = Math.max(0, endIdx - p.lookbackDays + 1);
    const winRet = ds.returns.slice(startIdx, endIdx + 1).map((r) => colIdxs.map((ci) => r[ci]));
    const winBench = ds.benchmarkReturns.slice(startIdx, endIdx + 1);
    const winVix = ds.indiaVix.slice(startIdx, endIdx + 1);

    const covRes = estimateCovariance(winRet, p.covMethod);
    const fc = estimateForecastAndUncertainty(winRet, winBench, winVix, covRes.covDaily, p.forecastMethod, p.uncertaintyMethod, 4242);

    const wEq = new Array(symbols.length).fill(1 / symbols.length);
    let opt;
    if (p.method === 'equal_weight') {
      opt = solveConvexMVO({ muAnnual: fc.muAnnual, covAnnual: covRes.covAnnual, riskAversion: p.riskAversion, minWeight: 1 / symbols.length, maxWeight: 1 / symbols.length }, p.riskFreeRate);
    } else if (p.method === 'min_variance') {
      opt = solveMinVariance(covRes.covAnnual, 0, p.maxWeight, fc.muAnnual, p.riskFreeRate, sectors, p.sectorCap);
    } else if (p.method === 'risk_parity') {
      opt = solveRiskParity(covRes.covAnnual, 0, p.maxWeight, fc.muAnnual, p.riskFreeRate);
    } else if (p.method === 'tc_aware') {
      opt = solveConvexMVO({
        muAnnual: fc.muAnnual, covAnnual: covRes.covAnnual, forecastCovAnnual: fc.forecastCovAnnual,
        wPre: wEq, riskAversion: p.riskAversion, uncertaintyPenalty: p.uncertaintyPenalty,
        costBps: p.costBps, minWeight: 0, maxWeight: p.maxWeight, sectors, sectorCap: p.sectorCap,
      }, p.riskFreeRate);
    } else {
      opt = solveConvexMVO({
        muAnnual: fc.muAnnual, covAnnual: covRes.covAnnual, forecastCovAnnual: fc.forecastCovAnnual,
        wPre: wEq, riskAversion: p.riskAversion, uncertaintyPenalty: p.uncertaintyPenalty,
        costBps: 0, minWeight: 0, maxWeight: p.maxWeight, sectors, sectorCap: p.sectorCap,
      }, p.riskFreeRate);
    }

    const frontier = computeEfficientFrontier(fc.muAnnual, covRes.covAnnual, 0, p.maxWeight, p.riskFreeRate, 20);
    const assetTable = symbols.map((sym, i) => ({
      symbol: sym,
      sector: sectors[i],
      weight: opt.weights[i],
      expectedReturn: fc.muAnnual[i],
      forecastUncertainty: fc.uncertaintyAnnual[i],
      assetVolatility: fc.assetVolAnnual[i],
      riskContributionPct: opt.riskContributionsPct[i],
      mrc: opt.mrc[i],
    }));

    res.json({
      asOfDate: ds.returnDates[endIdx],
      windowStartDate: ds.returnDates[startIdx],
      windowDays: winRet.length,
      portfolio: opt,
      assets: assetTable,
      frontier,
      covDiagnostics: {
        method: covRes.method,
        shrinkageIntensity: covRes.shrinkageIntensity,
        conditionNumber: covRes.conditionNumber,
        minEigenvalueRaw: covRes.minEigenvalueRaw,
        wasProjectedPSD: covRes.wasProjectedPSD,
      },
      covMatrixAnnual: covRes.covAnnual,
      symbols,
    });
  });

  app.post('/api/backtest/run', requireReady, (req, res) => {
    const parsed = BacktestInputSchema.safeParse(req.body);
    if (!parsed.success) {
      res.status(400).json({ error: 'Invalid backtest configuration', details: parsed.error.flatten() });
      return;
    }
    const cfg = parsed.data as BacktestConfig;
    if (cfg.startDate >= cfg.endDate) {
      res.status(400).json({ error: 'Start date must be strictly earlier than end date.' });
      return;
    }
    if (cfg.maxWeight * cfg.symbols.length < 1.001) {
      res.status(400).json({ error: `Infeasible max weight: ${cfg.symbols.length} assets × ${(cfg.maxWeight * 100).toFixed(0)}% < 100%. Increase max weight or add assets.` });
      return;
    }

    try {
      const result = runBacktest(DATASET!, cfg);
      persistExperiment(DATASET!.version, result);
      res.json(result);
    } catch (err) {
      res.status(422).json({ error: err instanceof Error ? err.message : 'Backtest calculation failed' });
    }
  });

  app.get('/api/portfolio/default-evolution', requireReady, (_req, res) => {
    res.json(DEFAULT_PROPOSED);
  });

  app.post('/api/bands/simulate', requireReady, (req, res) => {
    const parsed = BandSimSchema.safeParse(req.body);
    if (!parsed.success) {
      res.status(400).json({ error: 'Invalid band simulation parameters', details: parsed.error.flatten() });
      return;
    }
    const p = parsed.data;
    const ds = DATASET!;
    let endIdx = ds.returns.length - 1;
    if (p.date) {
      for (let i = ds.returnDates.length - 1; i >= 0; i--) {
        if (ds.returnDates[i] <= p.date) { endIdx = i; break; }
      }
    }
    const startIdx = Math.max(0, endIdx - p.lookbackDays + 1);
    const winRet = ds.returns.slice(startIdx, endIdx + 1);
    const winBench = ds.benchmarkReturns.slice(startIdx, endIdx + 1);
    const winVix = ds.indiaVix.slice(startIdx, endIdx + 1);

    const covRes = estimateCovariance(winRet, 'ledoit_wolf');
    const fc = estimateForecastAndUncertainty(winRet, winBench, winVix, covRes.covDaily, 'shrunk_mean', 'block_bootstrap', 2026);
    const scaledUnc = fc.uncertaintyAnnual.map((u) => u * p.uncertaintyScale);
    const scaledFcCov = fc.forecastCovAnnual.map((row) => row.map((v) => v * p.uncertaintyScale * p.uncertaintyScale));

    const optTarget = solveConvexMVO({
      muAnnual: fc.muAnnual,
      covAnnual: covRes.covAnnual,
      forecastCovAnnual: scaledFcCov,
      riskAversion: p.riskAversion,
      uncertaintyPenalty: p.uncertaintyPenalty,
      costBps: 0,
      minWeight: 0,
      maxWeight: p.maxWeight,
    }, 0.065);

    // Build realistic pre-trade drifted weights relative to target
    const N = ds.symbols.length;
    const driftAmt = p.driftNoisePct / 100;
    const rawPre = optTarget.weights.map((w, i) => {
      const wave = Math.sin(i * 1.9 + endIdx * 0.05) * 0.65 + Math.cos(i * 3.1) * 0.35;
      return Math.max(0.005, w + driftAmt * wave);
    });
    const sumPre = rawPre.reduce((a, b) => a + b, 0);
    const wPre = rawPre.map((w) => w / sumPre);

    const baseArgs = {
      date: ds.returnDates[endIdx],
      symbols: ds.symbols,
      wPre,
      wTarget: optTarget.weights,
      muAnnual: fc.muAnnual,
      uncertaintyAnnual: scaledUnc,
      covAnnual: covRes.covAnnual,
      costBps: p.costBps,
      riskAversion: p.riskAversion,
      minWeight: 0,
      maxWeight: p.maxWeight,
      effect: p.effect,
      fixedBandWidth: p.fixedBandWidth,
      kappaC: p.kappaC,
      kappaU: p.kappaU,
    };

    const proposedSnap = applyNoTradeBands({ ...baseArgs, mode: p.mode });
    const fixedSnap = applyNoTradeBands({ ...baseArgs, mode: 'fixed' });
    const tcSnap = applyNoTradeBands({ ...baseArgs, mode: 'tc_dependent' });
    const noBandSnap = applyNoTradeBands({ ...baseArgs, mode: 'none' });

    res.json({
      asOfDate: ds.returnDates[endIdx],
      selected: proposedSnap,
      comparisons: {
        none: noBandSnap,
        fixed: fixedSnap,
        tc_dependent: tcSnap,
        uncertainty_driven: applyNoTradeBands({ ...baseArgs, mode: 'uncertainty_driven' }),
      },
      ensembleDrawsPreview: fc.ensembleDrawsAnnual ? fc.ensembleDrawsAnnual.map((d) => d.slice(0, N)) : [],
    });
  });

  app.get('/api/experiments', requireReady, (_req, res) => {
    const db = getDb();
    const rows = db.prepare(`
      SELECT id, label, strategy_id, created_at, dataset_version, config_json, metrics_json
      FROM experiments ORDER BY created_at DESC LIMIT 40
    `).all() as Array<Record<string, string>>;
    db.close();
    res.json(rows.map((r) => ({
      id: r.id,
      label: r.label,
      strategyId: r.strategy_id,
      createdAt: r.created_at,
      datasetVersion: r.dataset_version,
      config: JSON.parse(r.config_json),
      metrics: JSON.parse(r.metrics_json),
    })));
  });

  app.post('/api/suite/rerun', requireReady, async (req, res) => {
    const refreshData = Boolean(req.body?.refreshData);
    try {
      await initializeEngine(refreshData);
      res.json({ ok: true, suite: SUITE, datasetValidation: DATASET?.validation });
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : 'Failed to rerun research suite' });
    }
  });

  app.get('/api/dataset/export-returns', requireReady, (_req, res) => {
    const csvPath = path.join(DATA_DIRS.validated, 'aligned_returns.csv');
    if (!fs.existsSync(csvPath)) {
      res.status(404).json({ error: 'Validated returns archive not found' });
      return;
    }
    res.setHeader('Content-Type', 'text/csv; charset=utf-8');
    res.setHeader('Content-Disposition', `attachment; filename="quantrebalance_nse_returns_${DATASET!.version}.csv"`);
    fs.createReadStream(csvPath).pipe(res);
  });

  app.get('/api/suite/export-json', requireReady, (_req, res) => {
    res.setHeader('Content-Type', 'application/json; charset=utf-8');
    res.setHeader('Content-Disposition', `attachment; filename="quantrebalance_results_${SUITE!.datasetVersion}.json"`);
    res.send(JSON.stringify({ datasetValidation: DATASET!.validation, suite: SUITE }, null, 2));
  });

  // Live Yahoo Finance Ticker Search & Custom Dataset Studio
  app.get('/api/datasets/search', requireReady, async (req, res) => {
    const q = typeof req.query.q === 'string' ? req.query.q.trim() : '';
    if (!q) {
      res.json({ query: q, results: [] });
      return;
    }
    try {
      const results = await searchMarketTickers(q);
      res.json({ query: q, results });
    } catch (err) {
      res.status(502).json({ error: err instanceof Error ? err.message : 'Ticker search unavailable' });
    }
  });

  app.get('/api/datasets/custom', requireReady, (_req, res) => {
    res.json({ items: listCustomDatasets() });
  });

  app.post('/api/datasets/custom/add', requireReady, async (req, res) => {
    const parsed = AddCustomTickerSchema.safeParse(req.body);
    if (!parsed.success) {
      res.status(400).json({ error: 'Invalid ticker parameters', details: parsed.error.flatten() });
      return;
    }
    try {
      const analytics = await fetchCustomSeriesFromYahoo(
        parsed.data.ticker,
        parsed.data.startDate,
        parsed.data.endDate,
        DATASET,
        parsed.data.note,
      );
      saveCustomDataset(analytics);
      res.json(analytics);
    } catch (err) {
      res.status(422).json({ error: err instanceof Error ? err.message : 'Failed to fetch ticker history' });
    }
  });

  app.post('/api/datasets/custom/upload', requireReady, (req, res) => {
    const parsed = UploadCustomCsvSchema.safeParse(req.body);
    if (!parsed.success) {
      res.status(400).json({ error: 'CSV must contain at least 20 valid (YYYY-MM-DD, positive price) rows.', details: parsed.error.flatten() });
      return;
    }
    const byDate = new Map<string, number>();
    for (const r of parsed.data.rows) byDate.set(r.date, r.price);
    const sorted = Array.from(byDate.entries()).sort((a, b) => a[0].localeCompare(b[0]));
    if (sorted.length < 20) {
      res.status(400).json({ error: 'Need at least 20 unique trading dates in CSV.' });
      return;
    }
    const analytics = computeSeriesAnalytics(
      parsed.data.symbol.toUpperCase(),
      parsed.data.name,
      'csv_upload',
      parsed.data.currency.toUpperCase(),
      sorted.map((e) => e[0]),
      sorted.map((e) => e[1]),
      DATASET,
      parsed.data.note,
    );
    saveCustomDataset(analytics);
    res.json(analytics);
  });

  app.get('/api/datasets/custom/:id/analytics', requireReady, (req, res) => {
    const id = String(req.params.id || '');
    if (!/^[a-zA-Z0-9_\-]{3,80}$/.test(id)) {
      res.status(400).json({ error: 'Invalid dataset ID' });
      return;
    }
    const analytics = getCustomDatasetAnalytics(id, DATASET);
    if (!analytics) {
      res.status(404).json({ error: 'Custom dataset not found' });
      return;
    }
    res.json(analytics);
  });

  app.delete('/api/datasets/custom/:id', requireReady, (req, res) => {
    const id = String(req.params.id || '');
    if (!/^[a-zA-Z0-9_\-]{3,80}$/.test(id)) {
      res.status(400).json({ error: 'Invalid dataset ID' });
      return;
    }
    const ok = deleteCustomDataset(id);
    res.json({ deleted: ok });
  });

  // Server-side Gemini AI Research Copilot (Function Calling + Live Plotly Graphs)
  app.post('/api/copilot/chat', requireReady, async (req, res) => {
    const parsed = CopilotChatSchema.safeParse(req.body);
    if (!parsed.success) {
      res.status(400).json({ error: 'Invalid chat request', details: parsed.error.flatten() });
      return;
    }
    try {
      const response = await runCopilotChat(
        parsed.data.message,
        parsed.data.history,
        DATASET!,
        SUITE!,
        parsed.data.enableWebSearch,
      );
      res.json(response);
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'AI Copilot request failed';
      res.status(500).json({ error: msg });
    }
  });

  // Mount Vite middleware in development or serve built SPA in production
  if (!isProd) {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(process.cwd(), 'dist');
    app.use(express.static(distDir));
    app.use((req, res) => {
      if (req.path.startsWith('/api/')) {
        res.status(404).json({ error: 'Not found' });
        return;
      }
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`[QuantRebalance Lab] Server listening on http://localhost:${PORT}`);
  });

  // Bootstrap real Yahoo Finance NSE dataset + run canonical experimental suite asynchronously
  initializeEngine(false)
    .then(() => {
      console.log(`[QuantRebalance Lab] Ready: ${DATASET?.validation.datasetVersion} (${DATASET?.validation.alignedTradingDays} aligned days, ${DATASET?.validation.dateStart} to ${DATASET?.validation.dateEnd})`);
    })
    .catch((err) => {
      BOOT_ERROR = err instanceof Error ? err.message : String(err);
      console.error('[QuantRebalance Lab] Initialization error:', BOOT_ERROR);
    });
}

startServer();
