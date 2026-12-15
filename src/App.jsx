import React, { useState, useEffect, useMemo, useCallback } from 'react';
import {
  Activity,
  ArrowLeft,
  ArrowRight,
  BookOpen,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Code2,
  Compass,
  FileText,
  FlaskConical,
  HelpCircle,
  Layers,
  Menu,
  Play,
  RotateCcw,
  Search,
  Sparkles,
  Terminal,
  TrendingUp,
  AlertTriangle,
  Award,
  Sliders,
  X,
  Lock,
  Check,
  Info,
} from 'lucide-react';

// ============================================================================
// 1. DETERMINISTIC MATH & TIME SERIES ENGINE
// ============================================================================

// Mulberry32 deterministic PRNG so noise stays stable while sliders move
function createRng(seed = 42) {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Standard normal via Box-Muller using deterministic PRNG
function generateNormalNoise(n, seed = 101) {
  const rng = createRng(seed);
  const out = [];
  for (let i = 0; i < n; i++) {
    const u1 = Math.max(1e-7, rng());
    const u2 = rng();
    const z = Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
    out.push(z);
  }
  return out;
}

const BASE_NOISE_60 = generateNormalNoise(60, 1337);
const BASE_NOISE_72 = generateNormalNoise(72, 2026);
const BASE_NOISE_48 = generateNormalNoise(48, 777);

function mean(arr) {
  if (!arr.length) return 0;
  return arr.reduce((a, b) => a + b, 0) / arr.length;
}

function variance(arr) {
  if (arr.length < 2) return 0;
  const m = mean(arr);
  return arr.reduce((acc, v) => acc + (v - m) ** 2, 0) / arr.length;
}

function stdDev(arr) {
  return Math.sqrt(variance(arr));
}

// Lanczos log-gamma & Chi-Square helpers for Ljung-Box distribution curve
function logGamma(z) {
  const p = [
    676.5203681218851, -1259.1392167224028, 771.32342877765313,
    -176.61502916214059, 12.507343278686905, -0.13857109526572012,
    9.9843695780195716e-6, 1.5056327351493116e-7,
  ];
  if (z < 0.5) return Math.log(Math.PI / Math.sin(Math.PI * z)) - logGamma(1 - z);
  let zz = z - 1;
  let x = 0.99999999999980993;
  for (let i = 0; i < p.length; i++) x += p[i] / (zz + i + 1);
  const t = zz + p.length - 0.5;
  return 0.5 * Math.log(2 * Math.PI) + (zz + 0.5) * Math.log(t) - t + Math.log(x);
}

function chiSquarePdf(x, df) {
  if (x <= 0.001) return df === 2 ? 0.5 : 0;
  const k2 = df / 2;
  return Math.exp((k2 - 1) * Math.log(x) - x / 2 - k2 * Math.log(2) - logGamma(k2));
}

function chiSquareCrit95(df) {
  if (df <= 1) return 3.841;
  if (df === 2) return 5.991;
  const term = 1 - 2 / (9 * df) + 1.6448536 * Math.sqrt(2 / (9 * df));
  return df * term * term * term;
}

// Safe localStorage helpers for persistent learner progress
function loadStorageJson(key, fallback) {
  try {
    if (typeof window === 'undefined' || !window.localStorage) return fallback;
    const raw = window.localStorage.getItem(key);
    return raw ? JSON.parse(raw) : fallback;
  } catch {
    return fallback;
  }
}

function saveStorageJson(key, value) {
  try {
    if (typeof window !== 'undefined' && window.localStorage) {
      window.localStorage.setItem(key, JSON.stringify(value));
    }
  } catch {
    // Ignore storage quota or private-mode errors safely
  }
}

function quantileVal(sortedArr, q) {
  if (!sortedArr.length) return 0;
  const clamped = Math.max(0, Math.min(1, q));
  const pos = clamped * (sortedArr.length - 1);
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  if (lo === hi) return sortedArr[lo];
  return sortedArr[lo] + (pos - lo) * (sortedArr[hi] - sortedArr[lo]);
}

// Compute rolling mean & std dev
function computeRollingStats(arr, window = 10) {
  const rMean = [];
  const rStd = [];
  for (let i = 0; i < arr.length; i++) {
    const start = Math.max(0, i - window + 1);
    const slice = arr.slice(start, i + 1);
    rMean.push(mean(slice));
    rStd.push(stdDev(slice));
  }
  return { rMean, rStd };
}

// Compute sample ACF up to maxLag
function computeACF(series, maxLag = 12) {
  const n = series.length;
  const m = mean(series);
  const denom = series.reduce((acc, v) => acc + (v - m) ** 2, 0);
  if (denom < 1e-12) return Array(maxLag + 1).fill(0);
  const acf = [1];
  for (let k = 1; k <= maxLag; k++) {
    let num = 0;
    for (let t = k; t < n; t++) {
      num += (series[t] - m) * (series[t - k] - m);
    }
    acf.push(num / denom);
  }
  return acf;
}

// Compute PACF via Durbin-Levinson recursion (mathematically exact from sample ACF)
function computePACF(acf, maxLag = 12) {
  const pacf = [1];
  const phi = Array.from({ length: maxLag + 1 }, () => Array(maxLag + 1).fill(0));
  for (let k = 1; k <= maxLag; k++) {
    if (k === 1) {
      phi[1][1] = acf[1];
      pacf.push(phi[1][1]);
    } else {
      let num = acf[k];
      let den = 1;
      for (let j = 1; j < k; j++) {
        num -= phi[k - 1][j] * acf[k - j];
        den -= phi[k - 1][j] * acf[j];
      }
      const val = Math.abs(den) < 1e-9 ? 0 : Math.max(-0.99, Math.min(0.99, num / den));
      phi[k][k] = val;
      for (let j = 1; j < k; j++) {
        phi[k][j] = phi[k - 1][j] - val * phi[k - 1][k - j];
      }
      pacf.push(val);
    }
  }
  return pacf;
}

// Generate classic stochastic processes for Lesson 3
function generateProcessSeries(preset) {
  const n = 72;
  const eps = BASE_NOISE_72;
  const y = new Array(n).fill(0);
  if (preset === 'ar1') {
    const phi = 0.82;
    y[0] = eps[0];
    for (let t = 1; t < n; t++) {
      y[t] = phi * y[t - 1] + eps[t];
    }
  } else if (preset === 'ma1') {
    const theta = 0.85;
    y[0] = eps[0];
    for (let t = 1; t < n; t++) {
      y[t] = eps[t] + theta * eps[t - 1];
    }
  } else if (preset === 'seasonal') {
    const s = 6;
    for (let t = 0; t < n; t++) {
      y[t] = 2.6 * Math.sin((2 * Math.PI * t) / s) + 0.55 * eps[t];
    }
  } else {
    // White noise
    for (let t = 0; t < n; t++) {
      y[t] = eps[t];
    }
  }
  return y;
}

// Exponential Smoothing Engine (SES, Holt Linear, Additive Holt-Winters)
function runExponentialSmoothing(data, model, alpha, beta, gamma, horizon = 8, period = 6) {
  const n = data.length;
  const fitted = new Array(n).fill(data[0]);
  const forecast = [];

  if (model === 'ses') {
    let level = data[0];
    fitted[0] = level;
    for (let t = 1; t < n; t++) {
      fitted[t] = level;
      level = alpha * data[t] + (1 - alpha) * level;
    }
    for (let h = 1; h <= horizon; h++) {
      forecast.push(level);
    }
  } else if (model === 'holt') {
    let level = data[0];
    let trend = data[1] - data[0];
    fitted[0] = level;
    for (let t = 1; t < n; t++) {
      const prevLevel = level;
      fitted[t] = level + trend;
      level = alpha * data[t] + (1 - alpha) * (level + trend);
      trend = beta * (level - prevLevel) + (1 - beta) * trend;
    }
    for (let h = 1; h <= horizon; h++) {
      forecast.push(level + h * trend);
    }
  } else {
    // Additive Holt-Winters
    const m = period;
    const firstSeasonMean = mean(data.slice(0, m));
    const secondSeasonMean = mean(data.slice(m, 2 * m));
    let level = firstSeasonMean;
    let trend = (secondSeasonMean - firstSeasonMean) / m;
    const seasonal = new Array(m).fill(0).map((_, i) => data[i] - firstSeasonMean);

    for (let t = 0; t < n; t++) {
      const sIdx = t % m;
      const pred = level + trend + seasonal[sIdx];
      fitted[t] = t === 0 ? data[0] : pred;
      const prevLevel = level;
      level = alpha * (data[t] - seasonal[sIdx]) + (1 - alpha) * (level + trend);
      trend = beta * (level - prevLevel) + (1 - beta) * trend;
      seasonal[sIdx] = gamma * (data[t] - level) + (1 - gamma) * seasonal[sIdx];
    }
    for (let h = 1; h <= horizon; h++) {
      const sIdx = (n + h - 1) % m;
      forecast.push(level + h * trend + seasonal[sIdx]);
    }
  }

  // Compute in-sample error metrics (skip first 2 points for warmup)
  let sqErr = 0;
  let absErr = 0;
  let count = 0;
  for (let t = 2; t < n; t++) {
    const e = data[t] - fitted[t];
    sqErr += e * e;
    absErr += Math.abs(e);
    count++;
  }
  const rmse = Math.sqrt(sqErr / Math.max(1, count));
  const mae = absErr / Math.max(1, count);

  return { fitted, forecast, rmse, mae };
}

// ============================================================================
// 2. CURRICULUM & LESSON DEFINITIONS (CHAPTERS 01 - 10)
// ============================================================================

const CURRICULUM = [
  {
    id: 'ch01',
    num: '01',
    title: 'Foundations',
    lessons: [
      {
        id: 'decomposition',
        title: 'Anatomy of a Time Series',
        subtitle: 'Trend, Seasonality & Noise',
        interactive: true,
        orderLabel: 'Lesson 1 of 4',
        steps: [
          {
            title: 'The Raw Signal',
            badge: 'Concept',
            narrative:
              'A time series is simply a sequence of numbers recorded in chronological order—like daily store sales, hourly web traffic, or monthly temperatures. At first glance it looks messy, because multiple hidden forces are stacked on top of each other.',
            calloutType: 'notice',
            calloutTitle: 'Notice',
            calloutText:
              'Unlike tabular ML rows, you cannot shuffle these points! Order carries the hidden signal.',
            formula: 'y_t = Observed value at time t',
            code: [
              '# Every observation is indexed by timestamp t',
              'y = [22.1, 27.4, 31.0, 29.8, ...]',
              'plot(t, y)  # Always plot your raw series first!',
            ],
            activeLines: [0, 1, 2],
          },
          {
            title: 'Trend T(t): The Long-Term Direction',
            badge: 'Component 1',
            narrative:
              'Beneath the up-and-down wiggles lies the Trend T(t)—the slow, persistent upward or downward drift over time (like a growing user base or warming climate).',
            calloutType: 'read',
            calloutTitle: 'Try adjusting',
            calloutText:
              'Drag the Trend Slope slider below to tilt the amber line upward, flat, or downward and watch the Trend Strength F_T update live.',
            formula: 'T_t = β₀ + β₁ · t',
            code: [
              'trend = intercept + slope * t',
              '# Measure trend dominance (0 = none, 1 = pure trend)',
              'F_T = max(0, 1 - var(resid) / var(trend + resid))',
            ],
            activeLines: [0, 2],
          },
          {
            title: 'Seasonality S(t): Repeating Cycles',
            badge: 'Component 2',
            narrative:
              'Seasonality is a predictable wave that repeats at a fixed calendar Period P—every 7 days (weekends), every 24 hours (rush hour), or every 12 months (holiday surges).',
            calloutType: 'notice',
            calloutTitle: 'Seasonality vs. Cycles',
            calloutText:
              'Seasonality always has a FIXED period P (e.g., 12 months). Economic booms/recessions have irregular lengths and are called Cycles.',
            formula: 'S_t = A · sin(2πt / P)',
            code: [
              'seasonal = amplitude * np.sin(2 * np.pi * t / period)',
              'signal = trend + seasonal  # Predictable backbone',
              'F_S = max(0, 1 - var(resid) / var(seasonal + resid))',
            ],
            activeLines: [0, 1],
          },
          {
            title: 'Noise ε(t): Unpredictable Static',
            badge: 'Component 3',
            narrative:
              'Subtract Trend and Seasonality from the raw data and what remains are the red vertical sticks: random Noise ε(t). No model can predict true random noise—its size sets the theoretical accuracy ceiling!',
            calloutType: 'rule',
            calloutTitle: 'Rule of thumb',
            calloutText:
              'Slide Noise σ up and down! As noise grows, both Trend Strength F_T and Seasonal Strength F_S shrink—making forecasting inherently harder.',
            formula: 'ε_t = y_t - (T_t + S_t)   ~   N(0, σ²)',
            code: [
              'resid = y - (trend + seasonal)',
              '# Goal of modeling: capture T + S, ignore random ε',
              'noise_std = np.std(resid)',
            ],
            activeLines: [0, 2],
          },
          {
            title: 'Additive vs. Multiplicative Structure',
            badge: 'Crucial Distinction',
            narrative:
              'In an Additive series, seasonal peaks stay the same height (+9 units) even as the trend climbs. In a Multiplicative series, peaks grow proportionally (+30%)—forming a widening megaphone shape!',
            calloutType: 'rule',
            calloutTitle: 'How to tell them apart',
            calloutText:
              'Look at the right side of the chart now that Multiplicative mode is active: the seasonal waves are MUCH taller at t=55 than at t=5. Taking ln(y_t) turns Multiplicative back into Additive!',
            formula: 'Add: T + S + ε    |    Mult: T × (1 + S) × ε',
            code: [
              'if mode == "additive":',
              '    y = trend + seasonal + noise',
              'else:  # Multiplicative megaphone growth',
              '    y = trend * (1 + seasonal_pct) + scaled_noise',
            ],
            activeLines: [2, 3],
          },
        ],
      },
      {
        id: 'resampling',
        title: 'Resampling & Frequencies',
        subtitle: 'Downsampling, upsampling & aliasing',
        interactive: true,
        orderLabel: 'Lesson 2 of 4',
        steps: [
          {
            title: 'Native Sampling Frequency',
            badge: 'Concept',
            narrative:
              'Sensors and servers log events at a native cadence—here, every 15 minutes across 24 hours (96 readings). Before modeling, you must choose the time granularity that matches your business decision.',
            calloutType: 'notice',
            calloutTitle: 'Notice',
            calloutText:
              'At 15-minute resolution you can see both the broad daily wave AND two sharp midday traffic spikes.',
            formula: 'Δt = 15 min  ⇒  96 samples / day',
            code: [
              '# Inspect native timestamp spacing',
              'df.index.freq  # "15min"',
              '# High frequency = rich detail, more noise',
            ],
            activeLines: [1, 2],
          },
          {
            title: 'Downsampling: Fine → Coarse Buckets',
            badge: 'Aggregation',
            narrative:
              'Downsampling groups fine timestamps into wider buckets (e.g., 15m → 2h) using an aggregation rule: Mean for rates/temperatures, Sum for sales/clicks, Max for peak server load, or Median to ignore spikes.',
            calloutType: 'read',
            calloutTitle: 'Try different rules',
            calloutText:
              'Click MEAN, SUM, MAX, and MEDIAN below! Notice how MAX preserves the traffic spikes while MEDIAN completely erases them.',
            formula: 'y_bucket = agg(y_t  for t ∈ bucket)',
            code: [
              '# Downsample 15-min telemetry into 2-hour buckets',
              'df_2h = df.resample("2h").mean()  # rates / temp',
              'sales_2h = df.resample("2h").sum() # counts / revenue',
            ],
            activeLines: [1, 2],
          },
          {
            title: 'The Aliasing Trap (Over-Aggregating)',
            badge: 'Warning',
            narrative:
              'Push the bucket size too wide (6h) and disaster strikes: the rapid 6-hour sub-cycles and midday spikes get averaged out completely! Look at Variance Retained dropping sharply in telemetry.',
            calloutType: 'rule',
            calloutTitle: 'Nyquist Rule of Thumb',
            calloutText:
              'To preserve a cycle of period P, you must sample at least TWICE per cycle (bucket size ≤ P / 2). Coarse buckets destroy short-term seasonality.',
            formula: 'f_sample ≥ 2 · f_signal  (Nyquist Limit)',
            code: [
              '# 6-hour buckets erase intradaily rush-hour peaks!',
              'df_6h = df.resample("6h").mean()',
              'var_retained = df_6h.var() / df.var()  # Low!',
            ],
            activeLines: [1, 2],
          },
          {
            title: 'Upsampling: Coarse → Fine Grids',
            badge: 'Interpolation',
            narrative:
              'Sometimes two datasets have mismatched clocks (e.g., 4-hour macro readings joined with hourly sales). Upsampling inserts empty intermediate slots that must be filled via Forward-Fill (staircase) or Linear Interpolation.',
            calloutType: 'notice',
            calloutTitle: 'No Free Information',
            calloutText:
              'Switch between Forward-Fill and Linear Interp below! Upsampling never invents true peaks—and Linear Interpolation peeks at the next anchor, so be careful of leakage!',
            formula: 'ffill: y_t = y_prev   |   linear: y_a + α(y_b - y_a)',
            code: [
              '# Upsample 4-hour readings onto an hourly grid',
              'up_ffill  = df_4h.resample("1h").ffill()       # Causal!',
              'up_linear = df_4h.resample("1h").interpolate() # Smooth',
            ],
            activeLines: [1, 2],
          },
          {
            title: 'Frequency Sandbox',
            badge: 'Interactive Lab',
            narrative:
              'Experiment freely with Downsample bucket sizes, Aggregation rules, and Upsample fill strategies. Watch how Output Points and Variance Retained trade off against smoothness.',
            calloutType: 'read',
            calloutTitle: 'Production Tip',
            calloutText:
              'Always label your resample buckets consistently (left vs. right closed) so timestamps never accidentally shift one step into the future.',
            formula: 'Choose Δt = Business Decision Horizon',
            code: [
              '# Explicit alignment prevents subtle off-by-one bugs',
              'df.resample("2h", closed="left", label="left").agg(fn)',
            ],
            activeLines: [1],
          },
        ],
      },
      {
        id: 'missing-outliers',
        title: 'Missing Values & Outliers',
        subtitle: 'Imputation traps & robust filtering',
        interactive: true,
        orderLabel: 'Lesson 3 of 4',
        steps: [
          {
            title: 'Gaps & Spikes Break Classical Models',
            badge: 'Concept',
            narrative:
              'Real-world sensors drop offline (red missing holes) and logging glitches inject impossible spikes (amber dots). Most forecasting algorithms crash on NaNs and let a single 10× spike bend their trend line.',
            calloutType: 'notice',
            calloutTitle: 'Interactive Chart',
            calloutText:
              'You can click ANY dot on the chart to punch new missing holes or heal them! Notice the dashed green True Signal hidden behind the gap.',
            formula: 'Missing Gap: y_t = NaN   |   Outlier: |y_t - m_t| > Z·σ',
            code: [
              '# Never blindly drop NaN rows in time series!',
              '# Dropping rows breaks constant spacing Δt!',
              'missing_mask = y.isna()',
            ],
            activeLines: [0, 1, 2],
          },
          {
            title: 'Why LOCF & Linear Fill Fail on Seasonality',
            badge: 'Imputation Trap',
            narrative:
              'Click "LOCF (ffill)" or "Linear" below to fill the 5-point missing gap. Both draw a flat or straight bridge straight across a missing seasonal trough—creating massive Imputation MAE!',
            calloutType: 'rule',
            calloutTitle: 'Look at the Gap',
            calloutText:
              'LOCF freezes the last pre-outage value. Linear connects the edges with a straight line. Neither knows the series was supposed to dip during the outage.',
            formula: 'LOCF: ŷ_t = y_{t_left}   (Ignores cycle!)',
            code: [
              'y_locf   = y.ffill()                    # Flat shelf',
              'y_linear = y.interpolate("linear")      # Straight bridge',
              '# Both miss seasonal curves inside multi-step gaps!',
            ],
            activeLines: [0, 1, 2],
          },
          {
            title: 'Seasonal Imputation Restores the Wave',
            badge: 'Smart Repair',
            narrative:
              'Because this series repeats every P = 12 steps, Seasonal Imputation borrows the shape from one full cycle earlier (y_{t−12}) plus the trend step! Watch Imputation MAE plunge instantly.',
            calloutType: 'notice',
            calloutTitle: 'Notice',
            calloutText:
              'The red repaired dots now hug the hidden dashed green curve closely—preserving seasonality without distorting downstream models.',
            formula: 'ŷ_t = y_{t - P} + Δ_trend',
            code: [
              '# Borrow matching seasonal phase from 1 period ago',
              'y_filled = y.fillna(y.shift(period) + trend_step)',
              '# Or use STL decomposition + linear interpolation on deseasonalized data',
            ],
            activeLines: [1, 2],
          },
          {
            title: 'Robust Outlier Detection (Rolling Median + MAD)',
            badge: 'Outlier Repair',
            narrative:
              'Standard mean ± 3σ fails on outliers because the outlier ITSELF inflates the mean and σ! Instead, use a Rolling Median + MAD (Median Absolute Deviation) filter to flag and cleanly replace the two spikes.',
            calloutType: 'read',
            calloutTitle: 'Adjust Z-Threshold',
            calloutText:
              'Slide Z-Thresh down toward 1.5σ and watch normal seasonal peaks get falsely flagged! Set it around 2.5σ–3.5σ to surgically repair only true glitches.',
            formula: 'Robust Z_t = |y_t - med_w| / (1.4826 · MAD_w)',
            code: [
              'med = y.rolling(9, center=True).median()',
              'mad = (y - med).abs().rolling(9, center=True).median()',
              'is_spike = (y - med).abs() > z_thresh * 1.4826 * mad',
              'y_clean = np.where(is_spike, med, y)',
            ],
            activeLines: [0, 2, 3],
          },
        ],
      },
      {
        id: 'white-noise',
        title: 'White Noise & Random Walks',
        subtitle: 'Predictable vs. unpredictable processes',
        interactive: true,
        orderLabel: 'Lesson 4 of 4',
        steps: [
          {
            title: 'White Noise: Pure Static',
            badge: 'Zero Memory',
            narrative:
              'White Noise ε_t is a sequence of independent draws with zero mean and constant variance σ². Knowing the entire past gives you ZERO information about tomorrow—its best forecast is always 0.',
            calloutType: 'notice',
            calloutTitle: 'Notice',
            calloutText:
              'The amber ±1.96σ envelope is completely horizontal! Roughly 95% of points stay inside those flat rails forever.',
            formula: 'y_t = ε_t,   ε_t ~ i.i.d. (0, σ²)',
            code: [
              '# Pure White Noise: completely unpredictable',
              'y = rng.normal(loc=0, scale=sigma, size=60)',
              'best_forecast = 0.0  # Constant mean forever',
            ],
            activeLines: [1, 2],
          },
          {
            title: 'Random Walk: Cumulative Coin Flips',
            badge: 'Unit Root',
            narrative:
              'Now accumulate those exact same random shocks step by step: y_t = y_{t−1} + ε_t. Suddenly the curve looks like a stock chart full of "trends" and "reversals"—even though every move is pure chance!',
            calloutType: 'rule',
            calloutTitle: 'Don’t Be Fooled by Patterns',
            calloutText:
              'Click "Re-roll Coin Flips" above a few times! Humans instinctively see fake bull/bear trends in pure Random Walks.',
            formula: 'y_t = y_{t-1} + ε_t   ⇒   ŷ_{T+h} = y_T',
            code: [
              '# Random Walk = cumulative sum of white noise',
              'y = np.cumsum(eps)',
              '# Optimal forecast for ANY horizon h is just y[-1]!',
            ],
            activeLines: [1, 2],
          },
          {
            title: 'The Expanding √t Variance Cone',
            badge: 'Non-Stationarity',
            narrative:
              'Spawn 15 parallel Random Walks from the same starting point! Because errors accumulate permanently, the variance grows linearly with time (Var(y_t) = t·σ²), creating an ever-widening √t fan.',
            calloutType: 'notice',
            calloutTitle: 'Why Random Walks Are Non-Stationary',
            calloutText:
              'Look at the amber envelope fanning outward as ±1.96σ√t. Because the spread depends on time t, a Random Walk violates stationarity.',
            formula: 'Var(y_t) = t · σ²   ⇒   SD(y_t) = σ√t',
            code: [
              '# Uncertainty widens proportionally to sqrt(horizon)',
              'ci_upper = 1.96 * sigma * np.sqrt(t)',
              'ci_lower = -1.96 * sigma * np.sqrt(t)',
            ],
            activeLines: [1, 2],
          },
          {
            title: 'Random Walk with Drift (μ)',
            badge: 'Stochastic Trend',
            narrative:
              'Add a tiny constant Drift μ to every step: y_t = μ + y_{t−1} + ε_t. All 15 multiverse paths now tilt upward along the deterministic slope μ·t while still fanning out with √t uncertainty.',
            calloutType: 'read',
            calloutTitle: 'Try sliding Drift μ',
            calloutText:
              'Slide Drift μ negative or positive below to steer the entire multiverse fan—this is how inflation-adjusted stock indices behave!',
            formula: 'y_t = μ + y_{t-1} + ε_t   ⇒   ŷ_{T+h} = y_T + h·μ',
            code: [
              '# Drift adds a constant expected step mu every period',
              'y = np.cumsum(drift + eps)',
              'forecast_h = y[-1] + h * drift',
            ],
            activeLines: [1, 2],
          },
          {
            title: 'First Differencing Tames the Walk',
            badge: 'Key Bridge',
            narrative:
              'Click "Apply First Diff (Δy_t)"—which computes y_t − y_{t−1}. Instantly the wandering Random Walk collapses back into flat, stationary White Noise centered on μ! This is the exact idea behind ARIMA’s "I(d)" term.',
            calloutType: 'rule',
            calloutTitle: 'Takeaway',
            calloutText:
              'You can’t predict a Random Walk’s level directly—but differencing turns it into stationary returns Δy_t with constant rails!',
            formula: 'Δy_t = y_t - y_{t-1} = μ + ε_t  (Stationary!)',
            code: [
              '# First difference removes the unit root completely',
              'dy = np.diff(y)  # Back to stationary white noise!',
              'assert is_stationary(dy) == True',
            ],
            activeLines: [1, 2],
          },
        ],
      },
      {
        id: 'mstl-multi-seasonality',
        title: 'Multiple Seasonalities (MSTL)',
        subtitle: 'Daily, weekly & calendar holiday stacks',
        interactive: true,
        orderLabel: 'Lesson 5 of 5',
        steps: [
          {
            title: 'Real Data Rarely Has Just One Period',
            badge: 'Multi-Seasonal Reality',
            narrative:
              'Hourly electricity grids, ride-share demand, and e-commerce traffic stack MULTIPLE overlapping rhythms simultaneously: a 24-hour daily cycle (morning/evening peaks), a 168-hour weekly cycle (weekday vs. weekend drop), AND sharp moving calendar holidays!',
            calloutType: 'notice',
            calloutTitle: 'Inspect the Hourly Stack',
            calloutText:
              'Below are 144 hours (6 days) of hourly demand. Notice the repeating 24-hour peaks, the steep Day 3 Flash Holiday spike, and the quieter Day 5–6 weekend!',
            formula: 'y_t = T_t + S_{24}(t) + S_{168}(t) + H_t + ε_t',
            code: [
              '# Real hourly demand stacks multiple seasonal periods!',
              'periods = [24, 168]  # Daily (24h) + Weekly (7*24h)',
              '# Plus exogenous holiday indicators H_t',
            ],
            activeLines: [1, 2],
          },
          {
            title: 'Why Single-Period STL Leaves Giant Residual Errors',
            badge: 'Single-STL Failure',
            narrative:
              'If you run classic STL with only period = 24, it averages Monday–Sunday together. Look at the rose residual strip at the bottom: both the Day 3 holiday surge AND the entire weekend drop leak straight into the error residuals!',
            calloutType: 'rule',
            calloutTitle: 'Check Residual RMSE',
            calloutText:
              'With Single STL (24h only), Residual RMSE stays bloated above 6.5 because a single daily sine wave cannot adapt to weekends or holidays.',
            formula: 'Single STL Residual = S_{168}(t) + H_t + ε_t  (Unmodeled!)',
            code: [
              'from statsmodels.tsa.seasonal import STL',
              '# Classic STL only accepts ONE period -> misses weekly & holiday shifts!',
              'stl_24 = STL(y_hourly, period=24).fit()',
            ],
            activeLines: [1, 2],
          },
          {
            title: 'MSTL: Peeling Seasonal Layers Iteratively',
            badge: 'MSTL Algorithm',
            narrative:
              'Multiple Seasonal-Trend decomposition using Loess (MSTL) peels seasonal layers from shortest period to longest: extract Daily (24h), then Weekly (168h), then Calendar Holidays! Watch the bottom residual strip flatten into clean white noise.',
            calloutType: 'read',
            calloutTitle: 'Toggle Layers On & Off Below',
            calloutText:
              'Click the Daily, Weekly, and Holiday toggles below to watch MSTL isolate each rhythm and drop Residual RMSE down to the pure noise floor (~1.4)!',
            formula: 'MSTL: Peel S_{24} → Peel S_{168} → Peel Holidays H_t',
            code: [
              'from statsforecast.models import MSTL',
              '# Pass a list of seasonal periods + holiday regressor',
              'mstl = MSTL(season_length=[24, 168])',
              'y_hat = mstl.fit_predict(y_hourly, X_holidays)',
            ],
            activeLines: [2, 3],
          },
          {
            title: 'Multi-Seasonal Stack Sandbox',
            badge: 'Interactive Lab',
            narrative:
              'Compare Single STL vs. Full MSTL + Holidays and toggle individual seasonal components! Notice how isolating each calendar rhythm makes downstream forecasting dramatically simpler and more interpretable.',
            calloutType: 'rule',
            calloutTitle: 'Practitioner Tip',
            calloutText:
              'For daily business data, use MSTL(periods=[7, 365]); for hourly telemetry, use MSTL(periods=[24, 168])—or pair Fourier harmonics for each period inside LightGBM.',
            formula: 'Hourly: [24, 168]   |   Daily: [7, 365.25]',
            code: [
              'from statsmodels.tsa.seasonal import MSTL',
              'res = MSTL(y, periods=(24, 168)).fit()',
              'seasonal_24, seasonal_168 = res.seasonal["seasonal_24"], res.seasonal["seasonal_168"]',
            ],
            activeLines: [1, 2],
          },
        ],
      },
    ],
  },
  {
    id: 'ch02',
    num: '02',
    title: 'Diagnostics',
    lessons: [
      {
        id: 'stationarity',
        title: 'Stationarity & Differencing',
        subtitle: 'Making mean & variance constant',
        interactive: true,
        orderLabel: 'Lesson 1 of 3',
        steps: [
          {
            title: 'What Is Stationarity?',
            badge: 'Core Concept',
            narrative:
              'A series is stationary when its statistical rules do NOT change over time: constant mean, constant variance, and stable autocorrelation. Classical models like ARMA assume the future obeys the same rules as the past.',
            calloutType: 'notice',
            calloutTitle: 'Notice the Amber Band',
            calloutText:
              'Here the dashed Rolling Mean climbs exponentially and the shaded ±1σ band explodes in width—clearly NON-STATIONARY!',
            formula: 'E[y_t] = μ (const),   Var(y_t) = σ² (const)',
            code: [
              '# Check rolling mean & variance visually first',
              'roll_mean = y.rolling(10).mean()',
              'roll_std  = y.rolling(10).std()',
            ],
            activeLines: [1, 2],
          },
          {
            title: 'Diagnosing Non-Stationarity',
            badge: 'Three Violators',
            narrative:
              'Three things break stationarity: (1) Growing variance (megaphone shape), (2) A rising or falling trend, and (3) Repeating seasonal waves. We can fix all three one transformation at a time.',
            calloutType: 'rule',
            calloutTitle: 'The 3-Step Recipe',
            calloutText:
              'Always stabilize Variance FIRST (Log/Box-Cox), then remove Trend (d=1), then remove Seasonality (D=1). Order matters!',
            formula: '1. Log (Variance) → 2. Diff d (Trend) → 3. Diff D (Season)',
            code: [
              '# Step-by-step stabilization pipeline',
              'z = np.log(y)                  # 1. Tame variance',
              'z_d = z.diff(1)                # 2. Remove trend',
              'z_dD = z_d.diff(12)            # 3. Remove season',
            ],
            activeLines: [1, 2, 3],
          },
          {
            title: 'Step 1: Log Transform Stabilizes Variance',
            badge: 'Variance Fix',
            narrative:
              'Applying ln(y_t) compresses large values more than small ones. Look at the shaded ±1σ band now: the waves on the left and right have the exact same height! The trend is now a clean straight line.',
            calloutType: 'notice',
            calloutTitle: 'Notice',
            calloutText:
              'Var Ratio dropped from ~20× down toward ~1×—variance is stabilized, though the mean is still sloping upward.',
            formula: 'z_t = ln(y_t)',
            code: [
              '# Natural log converts exponential growth into linear trend',
              'z = np.log(y)',
              '# Variance is now constant, but mean still climbs!',
            ],
            activeLines: [1, 2],
          },
          {
            title: 'Step 2: First Differencing (d = 1) Removes Trend',
            badge: 'Trend Fix',
            narrative:
              'Computing z_t − z_{t−1} measures period-to-period growth instead of raw level. Instantly the upward slope snaps completely horizontal around zero! Only the repeating 12-month sine wave remains.',
            calloutType: 'read',
            calloutTitle: 'Try d = 2 Warning',
            calloutText:
              'Try clicking d = 2 below! Over-differencing adds artificial noise and negative lag-1 correlation. Almost all real series need d = 0 or d = 1.',
            formula: 'Δz_t = z_t - z_{t-1}',
            code: [
              '# First differencing cancels linear trend',
              'z_diff = z.diff(1).dropna()',
              '# Mean is now flat, but seasonal cycles still oscillate!',
            ],
            activeLines: [1, 2],
          },
          {
            title: 'Step 3: Seasonal Differencing (D = 1) & Sandbox',
            badge: 'Stationary Achieved',
            narrative:
              'Subtracting the same month from last year (Δz_t − Δz_{t−12}) wipes out the seasonal sine wave too. Both Rolling Mean and ±1σ rails are now flat—Status flips to green STATIONARY!',
            calloutType: 'rule',
            calloutTitle: 'Experiment',
            calloutText:
              'Toggle Log, d, and D below in any order to see how each transform shapes the Rolling Mean and Variance Ratio.',
            formula: 'Δ₁₂Δz_t = (z_t - z_{t-1}) - (z_{t-12} - z_{t-13})',
            code: [
              '# Seasonal differencing removes period s=12 cycles',
              'z_stat = z.diff(1).diff(12).dropna()',
              '# Ready for SARIMA(p, d=1, q)(P, D=1, Q, 12)!',
            ],
            activeLines: [1, 2],
          },
        ],
      },
      {
        id: 'adf-kpss',
        title: 'ADF & KPSS Unit Root Tests',
        subtitle: 'Formal statistical hypothesis tests',
        interactive: true,
        orderLabel: 'Lesson 2 of 3',
        steps: [
          {
            title: 'Why Eyeballing Plots Isn’t Enough',
            badge: 'Motivation',
            narrative:
              'Visual inspection is a great start, but a slow random walk can fool the eye into looking stationary—and vice versa. Statisticians run TWO formal hypothesis tests with opposite null hypotheses: ADF and KPSS.',
            calloutType: 'notice',
            calloutTitle: 'Opposite Defaults',
            calloutText:
              'ADF assumes the series IS Non-Stationary (Unit Root) until proven otherwise. KPSS assumes the series IS Stationary until proven otherwise!',
            formula: 'ADF H₀: Unit Root    |    KPSS H₀: Stationary',
            code: [
              'from statsmodels.tsa.stattools import adfuller, kpss',
              'adf_stat, adf_p, *_ = adfuller(y)',
              'kpss_stat, kpss_p, *_ = kpss(y, regression="c")',
            ],
            activeLines: [1, 2],
          },
          {
            title: 'Reading the ADF Test (Unit Root Gauge)',
            badge: 'Test 1: ADF',
            narrative:
              'Augmented Dickey-Fuller regresses Δy_t on y_{t−1}. If the series pulls back toward its mean, the slope γ is negative and τ falls deep LEFT of the −2.89 critical cutoff (p < 0.05 → Stationary!).',
            calloutType: 'rule',
            calloutTitle: 'Here on a Random Walk',
            calloutText:
              'Look at the ADF gauge: τ sits to the RIGHT of −2.89 (red zone), so we fail to reject H₀—confirming a Unit Root. Click "Apply First Diff (Δy_t)" to watch τ rocket into the green zone!',
            formula: 'Δy_t = α + γ·y_{t-1} + ε_t   (Reject H₀ if τ < -2.89)',
            code: [
              '# ADF rejects Unit Root when tau is MORE NEGATIVE than -2.89',
              'is_adf_stationary = (adf_p < 0.05)  # Low p = GOOD!',
            ],
            activeLines: [0, 1],
          },
          {
            title: 'Reading the KPSS Test (Stationarity Gauge)',
            badge: 'Test 2: KPSS',
            narrative:
              'KPSS flips the burden of proof! It checks whether cumulative deviations from the mean drift too far away. A SMALL LM score (< 0.463, p > 0.05) keeps H₀—meaning Stationary!',
            calloutType: 'notice',
            calloutTitle: 'Watch the Flip in p-values!',
            calloutText:
              'For ADF, you WANT p < 0.05. For KPSS, you WANT p > 0.05! On this Stationary AR(1) series, both gauges sit comfortably in the green zone.',
            formula: 'LM = (1/N²) Σ S_t² / σ̂²_LR   (Stationary if LM < 0.463)',
            code: [
              '# KPSS keeps Stationarity when LM is SMALL (< 0.463)',
              'is_kpss_stationary = (kpss_p >= 0.05)  # High p = GOOD!',
            ],
            activeLines: [0, 1],
          },
          {
            title: 'When They Disagree: Trend-Stationary!',
            badge: '2×2 Matrix',
            narrative:
              'Why run BOTH tests? Because disagreement reveals structure! On this Trend-Stationary series, ADF rejects a Unit Root (green) while KPSS rejects Level Stationarity (red)—lighting up the amber Trend-Stationary quadrant.',
            calloutType: 'rule',
            calloutTitle: 'What to Do',
            calloutText:
              'Trend-Stationary means the series fluctuates stably around a straight trend line. Detrending (or adding a time feature) fixes it cleanly without over-differencing!',
            formula: 'ADF Reject + KPSS Reject  ⇒  Trend-Stationary',
            code: [
              'if adf_p < 0.05 and kpss_p < 0.05:',
              '    action = "Detrend (linear trend + stationary noise)"',
              'elif adf_p >= 0.05 and kpss_p < 0.05:',
              '    action = "Unit Root -> Apply First Differencing (d=1)"',
            ],
            activeLines: [0, 1],
          },
          {
            title: 'Interactive Unit Root Lab',
            badge: 'Sandbox',
            narrative:
              'Test the Borderline (φ = 0.92) preset and slide Sample Size N down to 40! You’ll discover a classic statistical truth: with small N, both tests lose power and land in the Inconclusive quadrant.',
            calloutType: 'read',
            calloutTitle: 'Try this',
            calloutText:
              'Slide AR Persistence φ smoothly from 0.30 up to 1.00 and watch both markers cross their dashed amber 5% critical thresholds!',
            formula: 'Use BOTH ADF + KPSS together for reliable d selection',
            code: [
              '# Automated differencing order helper (like pmdarima.ndiffs)',
              'd = 1 if (adf_p >= 0.05 or kpss_p < 0.05) else 0',
            ],
            activeLines: [1],
          },
        ],
      },
      {
        id: 'box-cox',
        title: 'Box-Cox Power Transforms',
        subtitle: 'Finding the optimal λ via MLE',
        interactive: true,
        orderLabel: 'Lesson 3 of 3',
        steps: [
          {
            title: 'Beyond Simple Logs: A Continuous Dial λ',
            badge: 'Concept',
            narrative:
              'Sometimes a natural log is TOO strong (over-compressing mild count data), and raw data is TOO skewed. The Box-Cox transform unifies all power transforms—1/y, ln(y), √y, y, y²—into one smooth parameter λ.',
            calloutType: 'notice',
            calloutTitle: 'Notice the Raw Series (λ = 1)',
            calloutText:
              'At λ = 1 (Raw), the amber ±1σ ribbon balloons on the right and the residual histogram skews sharply off the green Gaussian bell curve.',
            formula: 'y(λ) = (y^λ - 1) / λ  (λ ≠ 0)   |   ln(y)  (λ = 0)',
            code: [
              'from scipy.stats import boxcox',
              '# Requires strictly positive values: y > 0',
              'y_trans, best_lambda = boxcox(y)',
            ],
            activeLines: [1, 2],
          },
          {
            title: 'Halfway There: Square Root (λ = 0.5)',
            badge: 'Partial Compression',
            narrative:
              'Dialing λ down to 0.5 applies a Square Root transform—ideal for Poisson-like count data (e.g., daily store orders) where variance grows linearly with the mean.',
            calloutType: 'read',
            calloutTitle: 'Check the Ribbon',
            calloutText:
              'For exponential data, λ = 0.5 helps a lot, reducing Variance Ratio—but the right side is still slightly wider than the left. We need to go lower!',
            formula: 'λ = 0.5  ⇒  y(0.5) = 2(√y - 1)',
            code: [
              '# Special landmark values of lambda:',
              '# lambda =  1.0 -> Raw (no transform)',
              '# lambda =  0.5 -> Square root (counts)',
              '# lambda =  0.0 -> Natural log (exponential)',
            ],
            activeLines: [2, 3],
          },
          {
            title: 'Sweet Spot: Natural Log (λ = 0.0)',
            badge: 'Optimal Match',
            narrative:
              'At λ = 0.0, Box-Cox smoothly becomes ln(y)! Look at all three panels snap into alignment: flat ±1σ variance ribbon, symmetric bell-shaped residuals, and the orange dot sitting right atop the Log-Likelihood peak!',
            calloutType: 'notice',
            calloutTitle: 'Notice the MLE Curve',
            calloutText:
              'The Profile Log-Likelihood chart on the bottom-right scores every λ mathematically—its green peak λ* tells you the exact variance-stabilizing power.',
            formula: 'λ* = argmax_λ  L(λ) = -½n·ln(σ̂²_λ) + (λ-1)Σ ln(y_t)',
            code: [
              '# Maximum Likelihood Estimation finds optimal lambda automatically',
              'y_opt, lam_star = boxcox(y)  # lam_star ≈ 0.00',
            ],
            activeLines: [1],
          },
          {
            title: 'Inverse Transform & Bias Adjustment',
            badge: 'Forecasting Back',
            narrative:
              'After forecasting in transformed space ŷ(λ), you must invert back to real units! Beware: inverting a mean forecast directly gives the MEDIAN in original units—production models apply a Jensen bias adjustment.',
            calloutType: 'rule',
            calloutTitle: 'Don’t Forget Strictly Positive!',
            calloutText:
              'Box-Cox requires y > 0. If your data contains zeros or negatives, use the Yeo-Johnson transform instead.',
            formula: 'ŷ = (λ · ŷ_λ + 1)^(1/λ)   |   exp(ŷ_0 + ½σ²)',
            code: [
              'from scipy.special import inv_boxcox',
              'y_pred_median = inv_boxcox(z_pred, lam_star)',
              '# Bias-adjusted mean (for λ=0): np.exp(z_pred + 0.5 * resid_var)',
            ],
            activeLines: [1, 2],
          },
          {
            title: 'Box-Cox MLE Sandbox',
            badge: 'Interactive Lab',
            narrative:
              'Switch between Exponential, Demand Counts, and Power-Law datasets below! Drag λ manually to watch the residual histogram morph, then hit "Auto-Optimize λ*" to jump straight to the MLE peak.',
            calloutType: 'read',
            calloutTitle: 'Practical Tip',
            calloutText:
              'In practice, round λ* to a clean interpretable landmark (0.0 for log, 0.5 for sqrt, 1.0 for raw) if it sits near the flat top of the likelihood curve.',
            formula: 'Round λ* near 0 → ln(y)   |   near 0.5 → √y',
            code: [
              '# Guerrero method (in statsforecast / R) is also great for seasonal TS',
              'lam_clean = round(lam_star * 2) / 2  # Snap to 0.5 grid',
            ],
            activeLines: [1],
          },
        ],
      },
    ],
  },
  {
    id: 'ch03',
    num: '03',
    title: 'Correlation',
    lessons: [
      {
        id: 'acf-pacf',
        title: 'ACF & PACF Intuition',
        subtitle: 'Reading lag echoes & direct links',
        interactive: true,
        orderLabel: 'Lesson 1 of 3',
        steps: [
          {
            title: 'Comparing a Series to Its Own Shadow',
            badge: 'Lag k = 1',
            narrative:
              'Autocorrelation (ACF) measures how strongly today’s value y_t correlates with its own past self y_{t−k}. Look at the amber ghost curve shifted right by k = 1 step—it shadows the cyan curve closely!',
            calloutType: 'notice',
            calloutTitle: 'Look at the Scatter Plot',
            calloutText:
              'The tight upward-sloping cloud on the bottom-left proves high positive Lag-1 correlation: high days tend to follow high days.',
            formula: 'ρ(k) = Corr(y_t, y_{t-k})',
            code: [
              '# Shift series by k steps and correlate with itself',
              'acf_1 = np.corrcoef(y[1:], y[:-1])[0, 1]',
              '# Tight diagonal scatter -> strong positive ACF(1)',
            ],
            activeLines: [1, 2],
          },
          {
            title: 'Sliding Deeper into the Past (k = 3)',
            badge: 'Decay',
            narrative:
              'Slide the ghost further right to k = 3. The overlap weakens slightly, the scatter cloud loosens, and the ACF bar drops from 0.82 toward 0.55—creating a smooth geometric decay.',
            calloutType: 'read',
            calloutTitle: 'Click Any Stem Bar',
            calloutText:
              'Click any bar on the ACF or PACF stem plots below (or drag the Lag k slider) to watch the ghost curve shift and the scatter slope tilt live!',
            formula: 'For AR(1): ρ(k) = φ^k   (Geometric echo!)',
            code: [
              'for k in range(1, 13):',
              '    acf[k] = corr(y[k:], y[:-k])',
              '# Even if only y_{t-1} directly causes y_t, echoes reach k=3!',
            ],
            activeLines: [1, 2],
          },
          {
            title: 'The Blue 95% Significance Band',
            badge: 'Noise Filter',
            narrative:
              'Even pure White Noise produces tiny random correlations by luck. The shaded blue horizontal band marks ±1.96/√N: bars inside the band are statistically indistinguishable from zero.',
            calloutType: 'rule',
            calloutTitle: 'Rule of thumb',
            calloutText:
              'Switch the preset to "White Noise" below! Notice how nearly every bar hides inside the blue band—signaling there is no lag pattern left to model.',
            formula: '95% White Noise Band = ±1.96 / √N',
            code: [
              'ci = 1.96 / np.sqrt(len(y))',
              'significant_lags = [k for k, r in enumerate(acf) if abs(r) > ci]',
            ],
            activeLines: [0, 1],
          },
          {
            title: 'PACF: Removing the Middlemen',
            badge: 'Direct Effect',
            narrative:
              'Why did AR(1) have a big ACF at lag 3 when today ONLY depends on yesterday? Because y_{t−3} pushes y_{t−2}, which pushes y_{t−1}, which pushes y_t! PACF controls for those middlemen—revealing ONLY direct links.',
            calloutType: 'notice',
            calloutTitle: 'Compare ACF vs. PACF',
            calloutText:
              'On AR(1), ACF decays slowly across 6+ lags, while PACF has ONE giant spike at k=1 and drops straight inside the blue band for k ≥ 2!',
            formula: 'PACF(k) = Corr(y_t, y_{t-k} | y_{t-1}, …, y_{t-k+1})',
            code: [
              'from statsmodels.tsa.stattools import acf, pacf',
              'r_acf  = acf(y, nlags=12)   # Total (direct + indirect)',
              'r_pacf = pacf(y, nlags=12)  # Direct effect ONLY',
            ],
            activeLines: [1, 2],
          },
          {
            title: 'Fingerprint Matching: AR vs. MA vs. Seasonal',
            badge: 'Interactive Lab',
            narrative:
              'Flip through all four presets below! AR(1) decays in ACF and cuts off in PACF. MA(1) does the exact opposite—cuts off at lag 1 in ACF and decays in PACF! Seasonal s=6 spikes sharply at lags 6 and 12.',
            calloutType: 'rule',
            calloutTitle: 'Box-Jenkins Cheat Code',
            calloutText:
              'PACF cutoff at lag p → pick AR(p). ACF cutoff at lag q → pick MA(q). Periodic spikes at s, 2s → add Seasonal order!',
            formula: 'AR(p): PACF cuts at p   |   MA(q): ACF cuts at q',
            code: [
              '# Quick ARIMA(p, d, q) order identification:',
              '# 1. Difference d times until stationary',
              '# 2. Read PACF cutoff -> p  |  Read ACF cutoff -> q',
            ],
            activeLines: [1, 2],
          },
        ],
      },
      {
        id: 'ccf',
        title: 'Cross-Correlation (CCF)',
        subtitle: 'Finding leading indicators & prewhitening',
        interactive: true,
        orderLabel: 'Lesson 2 of 3',
        steps: [
          {
            title: 'Two Series: Input X(t) & Target Y(t)',
            badge: 'Concept',
            narrative:
              'ACF compares a single series to its own past. Cross-Correlation (CCF) compares TWO different series—like Weekly Ad Spend X(t) and Weekly Sales Y(t)—to discover whether moves in X predict future moves in Y.',
            calloutType: 'notice',
            calloutTitle: 'Notice',
            calloutText:
              'At Lag k = 0 (unshifted), the amber Ad Spend curve and cyan Sales curve look out of sync—so contemporaneous correlation CCF(0) is tiny even though Ad Spend strongly drives Sales!',
            formula: 'ρ_{XY}(k) = Corr(X_{t-k}, Y_t)',
            code: [
              '# Compare input X (Ad Spend) against target Y (Sales)',
              'r0 = np.corrcoef(X, Y)[0, 1]  # Lag k = 0 (same week)',
              '# Looks weak only because sales respond with a delay!',
            ],
            activeLines: [1, 2],
          },
          {
            title: 'Slide Lag k to Align the Peaks',
            badge: 'Leading Indicator',
            narrative:
              'Shift X(t) forward by k = +3 weeks (comparing X_{t−3} against today’s Y_t). Suddenly the amber peaks snap right on top of the cyan sales peaks, and the CCF stem plot erupts at k = +3!',
            calloutType: 'read',
            calloutTitle: 'Try clicking the bars',
            calloutText:
              'Click any bar on the CCF stem plot below (or drag the Lag k slider) to watch the shifted amber curve glide over Y(t) until the peaks lock together.',
            formula: 'k > 0  ⇒  X_{t-k} happens BEFORE Y_t  (X leads Y)',
            code: [
              'k = 3  # Positive lag: X occurred 3 weeks earlier',
              'X_shifted = X[:-k]',
              'Y_aligned = Y[k:]',
              'ccf_k = np.corrcoef(X_shifted, Y_aligned)[0, 1]',
            ],
            activeLines: [0, 3],
          },
          {
            title: 'Positive vs. Negative Lags (Who Leads?)',
            badge: 'Directionality',
            narrative:
              'Unlike ACF, CCF is NOT symmetric! Positive lags (k > 0) mean X leads Y. Negative lags (k < 0) mean Y leads X—for example, a surprise sales boom causing management to raise ad spend 2 weeks LATER.',
            calloutType: 'rule',
            calloutTitle: 'Rule of thumb',
            calloutText:
              'Only lags on the POSITIVE side (k > 0) can serve as leading predictors for Y_t! A spike at k = −2 tells you Y drives X, not the other way around.',
            formula: 'k > 0: X → Y (Useful!)   |   k < 0: Y → X (Reverse)',
            code: [
              '# Check both directions across lags -10 .. +10',
              'for k in range(-10, 11):',
              '    ccf[k] = corr(X_shifted_by(k), Y)',
              '# Peak at k = -2 means Sales lead Ad Spend!',
            ],
            activeLines: [1, 3],
          },
          {
            title: 'The Spurious Correlation Trap',
            badge: 'Critical Warning',
            narrative:
              'Watch what happens when two COMPLETELY UNRELATED series both happen to drift upward over time: EVERY single CCF bar from −10 to +10 lights up above +0.75—creating a fake "leading indicator"!',
            calloutType: 'notice',
            calloutTitle: 'Why This Happens',
            calloutText:
              'Shared trends or shared seasonality dominate sample covariance. Never run raw CCF on non-stationary trending series—you will chase ghosts!',
            formula: 'Trend(X) + Trend(Y)  ⇒  Fake CCF(k) ≈ +0.90 ∀k',
            code: [
              '# DANGER: X and Y are independent random walks with drift!',
              'ccf_raw = compute_ccf(X_trend, Y_trend)',
              '# Almost every lag looks "statistically significant"!',
            ],
            activeLines: [1, 2],
          },
          {
            title: 'Fix It with Prewhitening (Sandbox)',
            badge: 'Interactive Lab',
            narrative:
              'Turning on Prewhitening / First Differencing (ΔX_t, ΔY_t) strips out the shared trend. Instantly every fake bar collapses inside the ±1.96/√N noise band—exposing that X and Y were never linked!',
            calloutType: 'rule',
            calloutTitle: 'Prewhitening Workflow',
            calloutText:
              'Always make X and Y stationary (difference or fit an AR filter to X and apply the same filter to Y) BEFORE reading the CCF. Try switching scenarios and toggling Prewhitening below!',
            formula: 'Prewhiten: CCF(ΔX_t, ΔY_t)  →  True Impulse Response',
            code: [
              '# Difference (or AR-prewhiten) both series first!',
              'dX, dY = np.diff(X), np.diff(Y)',
              'ccf_clean = compute_ccf(dX, dY, max_lag=10)',
              '# True links survive; spurious trends vanish!',
            ],
            activeLines: [1, 2, 3],
          },
        ],
      },
      {
        id: 'ljung-box',
        title: 'Ljung-Box Residual Check',
        subtitle: 'Testing if any signal remains',
        interactive: true,
        orderLabel: 'Lesson 3 of 3',
        steps: [
          {
            title: 'Residuals: The Model’s Leftovers',
            badge: 'Concept',
            narrative:
              'After fitting a forecasting model, subtract its predictions from reality to inspect the residuals: e_t = y_t − ŷ_t. A great model squeezes out EVERY predictable pattern, leaving behind pure random static.',
            calloutType: 'notice',
            calloutTitle: 'Notice',
            calloutText:
              'This naive "Mean-Only" model left huge rolling waves inside the residuals e_t! Look at the residual ACF below—multiple bars smash straight through the 95% confidence band.',
            formula: 'e_t = y_t - ŷ_t   (Goal: e_t ~ White Noise)',
            code: [
              '# Compute in-sample forecast residuals',
              'resid = y_actual - model.fittedvalues',
              '# If waves remain in resid, your model missed real signal!',
            ],
            activeLines: [1, 2],
          },
          {
            title: 'Why Bundling Lags Beats Eyeballing Bars',
            badge: 'Portmanteau Idea',
            narrative:
              'Checking 15 ACF bars individually invites false alarms—and missing a seasonal spike at lag 6 if you stop too early! Here our "Trend-Only" model looks clean at lags 1–4, hiding a massive seasonal echo at lag 6 and 12.',
            calloutType: 'read',
            calloutTitle: 'Watch Max Lag h',
            calloutText:
              'At h = 4 (amber window), the Ljung-Box test passes falsely because lag 6 sits outside the window! Step forward to expand h = 12 and watch it catch the hidden seasonality.',
            formula: 'Test H₀: ρ_1 = ρ_2 = … = ρ_h = 0  (Jointly)',
            code: [
              '# Checking too few lags (h=4) misses s=6 seasonality!',
              'from statsmodels.stats.diagnostic import acorr_ljungbox',
              'res = acorr_ljungbox(resid, lags=[4], return_df=True)',
            ],
            activeLines: [0, 2],
          },
          {
            title: 'The Ljung-Box Q Statistic & χ² Tail',
            badge: 'Hypothesis Test',
            narrative:
              'Ljung-Box sums the squared residual autocorrelations up to lag h into a single Portmanteau score Q(h). Under White Noise (H₀), Q(h) follows a Chi-Square distribution with df = h − m degrees of freedom.',
            calloutType: 'rule',
            calloutTitle: 'Read the χ² Curve',
            calloutText:
              'With h = 12, the lag-6 and lag-12 spikes are now inside the window! Q(12) rockets deep into the red 5% rejection tail (p < 0.001)—proving your model needs a seasonal term.',
            formula: 'Q(h) = n(n+2) Σ_{k=1}^h ρ̂_k² / (n - k)  ~  χ²_{h - m}',
            code: [
              '# Sum weighted squared residual ACF up to max lag h',
              'Q = n * (n + 2) * sum((acf[k]**2) / (n - k) for k in range(1, h + 1))',
              'p_val = 1 - chi2.cdf(Q, df=h - model_params)',
              '# Reject White Noise (FAIL) whenever p_val < 0.05!',
            ],
            activeLines: [1, 2, 3],
          },
          {
            title: 'Passing the Check: White Noise Residuals',
            badge: 'Model Validated',
            narrative:
              'Now switch to a properly specified SARIMA model. The leftover residuals bounce unpredictably around zero, every ACF bar stays inside the blue band, and Q(12) rests calmly in the green zone (p > 0.05)!',
            calloutType: 'notice',
            calloutTitle: 'Notice',
            calloutText:
              'A high p-value (p > 0.05) is GOOD NEWS here! It means we fail to reject H₀ (White Noise)—there is no leftover autocorrelation left to harvest.',
            formula: 'p-value > 0.05  ⇒  PASS (Residuals are White Noise)',
            code: [
              '# Properly specified model: adjust model_df = p + q',
              'res = acorr_ljungbox(sarima.resid, lags=[12], model_df=2)',
              'assert res["lb_pvalue"].iloc[0] > 0.05  # PASS!',
            ],
            activeLines: [1, 2],
          },
          {
            title: 'Sandbox: Diagnose Residual Failures',
            badge: 'Interactive Lab',
            narrative:
              'Compare all four fitted models, slide Max Lag h from 3 to 15, and adjust Model Parameters m = p + q. Watch how degrees of freedom (df = h − m) shift the χ² curve and critical threshold!',
            calloutType: 'rule',
            calloutTitle: 'Practical Choice of h',
            calloutText:
              'Hyndman’s rule of thumb: set h = 10 for non-seasonal data, or h = min(2·s, n/5) for seasonal data with period s—and always subtract m = p + q from degrees of freedom.',
            formula: 'df = max(1, h - (p + q))   |   h ≈ min(2s, n/5)',
            code: [
              'h = min(2 * period, len(resid) // 5)',
              'lb_stat, p_val = ljung_box(resid, h=h, model_df=m)',
              'status = "PASS" if p_val >= 0.05 else "FAIL: Re-specify model"',
            ],
            activeLines: [0, 1, 2],
          },
        ],
      },
    ],
  },
  {
    id: 'ch04',
    num: '04',
    title: 'Validation',
    lessons: [
      {
        id: 'backtesting',
        title: 'Data Leakage & Rolling Backtests',
        subtitle: 'Chronological cross-validation',
        interactive: true,
        orderLabel: 'Lesson 1 of 3',
        steps: [
          {
            title: 'The Deadly Mistake: Random K-Fold',
            badge: 'Anti-Pattern',
            narrative:
              'In standard ML, we shuffle rows randomly into Train and Test folds. In time series, shuffling lets your model peek at Tuesday and Thursday to "predict" Wednesday—causing massive data leakage.',
            calloutType: 'notice',
            calloutTitle: 'Leakage Alert',
            calloutText:
              'Look at the pulsing red blocks: your model is training on future timestamps! Your validation error looks unrealistically tiny (1.4 MAE), but it will crash in production.',
            formula: 'LEAKAGE: max(t_train) > min(t_val)',
            code: [
              '# WRONG: Never shuffle time series!',
              'kf = KFold(n_splits=5, shuffle=True)',
              'for train_idx, val_idx in kf.split(y):',
              '    # Model sees future points -> fake low error!',
              '    score = evaluate(y[train_idx], y[val_idx])',
            ],
            activeLines: [1, 3],
          },
          {
            title: 'Chronological Train / Test Split',
            badge: 'Baseline',
            narrative:
              'The golden rule of forecasting validation: ALWAYS train on the past and test on the future. A single chronological cutoff prevents leakage, though it only tests one point in time.',
            calloutType: 'rule',
            calloutTitle: 'Rule of thumb',
            calloutText:
              'Keep the final 15–20% of your timeline untouched as a holdout test set. Never tune hyperparameters on it.',
            formula: 'Train: [t_1 … t_k]   →   Test: [t_{k+1} … t_T]',
            code: [
              'cutoff = int(len(y) * 0.8)',
              'train, test = y[:cutoff], y[cutoff:]',
              'assert train.index.max() < test.index.min()',
            ],
            activeLines: [0, 1, 2],
          },
          {
            title: 'Expanding Window Cross-Validation',
            badge: 'Gold Standard',
            narrative:
              'To get a reliable error estimate across different seasons, we roll forward in time. In Expanding Window CV, the training set grows larger at every fold while the forecast horizon h marches ahead.',
            calloutType: 'read',
            calloutTitle: 'Try stepping',
            calloutText:
              'Click Fold 1 → Fold 5 below! Notice how the cyan training history anchors at t₁ and expands rightward as the amber forecast window advances.',
            formula: 'Fold i: Train [1 … T_i],  Val [T_i+1 … T_i+h]',
            code: [
              'from sklearn.model_selection import TimeSeriesSplit',
              'tscv = TimeSeriesSplit(n_splits=5, test_size=h)',
              'for train_idx, val_idx in tscv.split(y):',
              '    # Training window grows each fold',
              '    mae.append(eval_fold(y[train_idx], y[val_idx]))',
            ],
            activeLines: [1, 2, 4],
          },
          {
            title: 'Sliding Window Cross-Validation',
            badge: 'Regime Drift',
            narrative:
              'When older history becomes stale (e.g., pre-pandemic shopping habits), a fixed-size Sliding Window drops the oldest blocks as new ones arrive, keeping the model focused on recent regimes.',
            calloutType: 'rule',
            calloutTitle: 'Rule of thumb',
            calloutText:
              'Use Expanding Window when the data-generating process is stable. Use Sliding Window when trends or customer behavior shift over time.',
            formula: 'Fold i: Train [T_i - W + 1 … T_i],  Val [T_i+1 … T_i+h]',
            code: [
              'for fold in range(n_folds):',
              '    end = initial_train + fold * step',
              '    start = max(0, end - window_size)  # Fixed W',
              '    train = y[start:end]',
              '    val   = y[end : end + horizon]',
            ],
            activeLines: [2, 3, 4],
          },
          {
            title: 'Forecast Horizon h & Embargo Gap',
            badge: 'Production Rigor',
            narrative:
              'Real systems often have reporting delays or overlapping multi-step targets. Adding a slate Gap (Embargo) between Train and Validation guarantees zero boundary leakage.',
            calloutType: 'read',
            calloutTitle: 'Experiment',
            calloutText:
              'Adjust the Horizon h and Gap sliders below! Longer horizons are harder to predict, so watch the honest CV MAE climb as h increases.',
            formula: 'Val = [T_i + gap + 1 … T_i + gap + h]',
            code: [
              'tscv = TimeSeriesSplit(',
              '    n_splits=5, test_size=horizon, gap=embargo',
              ')',
              '# Honest CV MAE averages error across all 5 folds',
            ],
            activeLines: [0, 1, 2],
          },
        ],
      },
      {
        id: 'accuracy-metrics',
        title: 'Forecast Accuracy Metrics',
        subtitle: 'MAE, RMSE, MAPE & MASE',
        interactive: true,
        orderLabel: 'Lesson 2 of 3',
        steps: [
          {
            title: 'Why Error Magnitude Matters (Not Just Bias)',
            badge: 'Concept',
            narrative:
              'Every vertical red/cyan stick between Actual y_t and Forecast ŷ_t is a forecast error e_t = y_t − ŷ_t. Simply averaging raw errors lets +10 and −10 cancel out to zero—so we measure error size with MAE, RMSE, MAPE, or MASE.',
            calloutType: 'notice',
            calloutTitle: 'Clean Baseline',
            calloutText:
              'When forecast errors are mild and evenly spread, MAE and RMSE stay close together (RMSE/MAE ≈ 1.2) and MASE sits comfortably below 1.0!',
            formula: 'e_t = y_t - ŷ_t   |   MAE = mean(|e_t|)',
            code: [
              'errors = y_true - y_pred',
              'bias = np.mean(y_pred - y_true)  # Tracks systematic drift',
              'mae  = np.mean(np.abs(errors))   # Average miss in units',
            ],
            activeLines: [0, 2],
          },
          {
            title: 'MAE vs. RMSE: The Outlier Squaring Effect',
            badge: 'Squaring Penalty',
            narrative:
              'Inject ONE single bad day (+45 unit flash-sale spike at t = 10)! MAE treats every unit of error equally, so it rises modestly. RMSE SQUARES that 45-unit miss into 2,025—making RMSE skyrocket!',
            calloutType: 'rule',
            calloutTitle: 'Choosing MAE vs. RMSE',
            calloutText:
              'Optimize MAE when you want the median forecast and want to stay robust against occasional freak spikes. Optimize RMSE when huge misses are catastrophically expensive (e.g., grid blackouts).',
            formula: 'RMSE = √( mean(e_t²) )   ≥   MAE',
            code: [
              'mae  = np.mean(np.abs(errors))        # Linear penalty',
              'rmse = np.sqrt(np.mean(errors ** 2))  # Quadratic penalty!',
              'ratio = rmse / mae  # > 1.4 signals heavy outlier misses',
            ],
            activeLines: [1, 2],
          },
          {
            title: 'The MAPE Trap: Zero-Demand Explosion',
            badge: 'Critical Pitfall',
            narrative:
              'Executives love percentage errors (MAPE)—until a single slow day drops demand near zero! Look at t = 6 (y = 0.5 vs ŷ = 25): that ONE point generates a 4,900% error and explodes overall MAPE past 300%, even though the model is accurate everywhere else!',
            calloutType: 'notice',
            calloutTitle: 'Even Worse: Exact Zeros & Asymmetry',
            calloutText:
              'If y_t = 0, MAPE divides by zero (∞)! Plus MAPE punishes over-forecasting far more harshly than under-forecasting—biasing teams to under-stock inventory.',
            formula: 'MAPE = 100 · mean( |y_t - ŷ_t| / |y_t| )   💥 at y_t → 0',
            code: [
              '# DANGER: Explodes on intermittent / low-volume SKUs!',
              'mape = 100 * np.mean(np.abs(y_true - y_pred) / np.abs(y_true))',
              '# One day with y_true = 0.5 ruins the entire score!',
            ],
            activeLines: [1, 2],
          },
          {
            title: 'MASE: The Scale-Free Gold Standard',
            badge: 'Best Practice',
            narrative:
              'How do you compare accuracy across a SKU selling 10,000 units/day and one selling 2 units/day without MAPE’s zero-explosion? MASE divides your test MAE by the in-sample Naive MAE!',
            calloutType: 'rule',
            calloutTitle: 'Read MASE Instantly',
            calloutText:
              'MASE < 1.0 means you BEAT the Naive benchmark! MASE > 1.0 means your fancy model is WORSE than simply repeating yesterday. And it NEVER divides by zero on sparse test days!',
            formula: 'MASE = MAE_test / MAE_naive(train)',
            code: [
              'naive_scale = np.mean(np.abs(np.diff(y_train)))',
              'mase = np.mean(np.abs(y_true - y_pred)) / naive_scale',
              'verdict = "Beats Naive!" if mase < 1.0 else "Worse than Naive!"',
            ],
            activeLines: [0, 1, 2],
          },
          {
            title: 'Metric Stress-Test Sandbox',
            badge: 'Interactive Lab',
            narrative:
              'Drag the Outlier Spike, toggle the Near-Zero Dip (even down to exact 0!), and shift Systematic Bias left vs. right to watch MAPE’s asymmetry while MASE and sMAPE stay rock-solid.',
            calloutType: 'read',
            calloutTitle: 'Try Shifting Bias −10 vs +10',
            calloutText:
              'Notice that MAE and RMSE are perfectly symmetric for −10 vs +10 bias, while MAPE penalizes +10 over-forecasting differently than −10 under-forecasting!',
            formula: 'Always report Scale Metric (MAE/RMSE) + Relative (MASE)',
            code: [
              'report = {',
              '    "MAE": mae, "RMSE": rmse,',
              '    "MASE": mase, "Bias": np.mean(y_pred - y_true)',
              '}',
            ],
            activeLines: [1, 2],
          },
        ],
      },
      {
        id: 'naive-baselines',
        title: 'Naive & Seasonal Naive Baselines',
        subtitle: 'The benchmark every model must beat',
        interactive: true,
        orderLabel: 'Lesson 3 of 3',
        steps: [
          {
            title: 'Why Every Project Starts with a Baseline',
            badge: 'First Principle',
            narrative:
              'If your neural network scores Test MAE = 6.8, is that amazing or terrible? Without a dumb baseline, you have NO IDEA! Start with the simplest rule imaginable—the Mean Baseline (predicting the historical average).',
            calloutType: 'notice',
            calloutTitle: 'Notice the Leaderboard',
            calloutText:
              'The horizontal Mean line misses both the upward trend and the repeating 6-step waves, landing at the bottom of the holdout leaderboard.',
            formula: 'Mean Baseline: ŷ_{T+h} = (1/T) Σ y_t',
            code: [
              '# Benchmark 0: Predict historical average forever',
              'pred_mean = np.full(horizon, np.mean(y_train))',
              'mae_mean = np.mean(np.abs(y_test - pred_mean))',
            ],
            activeLines: [1, 2],
          },
          {
            title: 'Naive Forecast: Tomorrow = Today',
            badge: 'Random Walk Champ',
            narrative:
              'The Naive baseline simply freezes the very last observed point y_T and projects it forward. It sounds ridiculously simple—yet for pure Random Walks (like stock prices), it is mathematically unbeatable!',
            calloutType: 'read',
            calloutTitle: 'Look at the Anchor Ring',
            calloutText:
              'The green ring highlights y_T—the single data point Naive copies across the entire forecast horizon. Try switching the dataset to "Random Walk" later to see Naive win!',
            formula: 'Naive: ŷ_{T+h} = y_T',
            code: [
              '# Benchmark 1: Carry last observed value forward',
              'pred_naive = np.full(horizon, y_train[-1])',
              '# Mathematically optimal for zero-drift random walks!',
            ],
            activeLines: [1, 2],
          },
          {
            title: 'Drift Method: Drawing a Line First → Last',
            badge: 'Trend Baseline',
            narrative:
              'What if the series has a strong upward slope? The Drift baseline connects the very first training point y_1 to the last point y_T and extends that straight line into the future!',
            calloutType: 'notice',
            calloutTitle: 'Great on Trending Data',
            calloutText:
              'On SaaS Signups (strong linear trend), this zero-parameter Drift formula crushes both Mean and Naive—and sets a high bar for any regression model.',
            formula: 'Drift: ŷ_{T+h} = y_T + h · (y_T - y_1) / (T - 1)',
            code: [
              '# Benchmark 2: Extend average historical slope',
              'slope = (y_train[-1] - y_train[0]) / (len(y_train) - 1)',
              'pred_drift = [y_train[-1] + h * slope for h in range(1, H + 1)]',
            ],
            activeLines: [1, 2],
          },
          {
            title: 'Seasonal Naive (sNaive): The Giant Killer',
            badge: 'Gold Benchmark',
            narrative:
              'Seasonal Naive copies the exact same phase from the previous season (e.g., last Monday’s sales, or last December’s demand). Look at the dashed copy arcs lifting the last cycle straight into the future!',
            calloutType: 'rule',
            calloutTitle: 'The 50% Rule',
            calloutText:
              'In forecasting competitions (like M4), Seasonal Naive routinely beats poorly tuned ML models! Never ship a model with a negative Skill Score vs. sNaive.',
            formula: 'sNaive: ŷ_{T+h} = y_{T + h - s·k}',
            code: [
              '# Benchmark 3: Repeat the most recent full seasonal cycle',
              'last_season = y_train[-period:]',
              'pred_snaive = np.resize(last_season, horizon)',
            ],
            activeLines: [1, 2],
          },
          {
            title: 'Benchmark Arena: Can Complex ML Beat sNaive?',
            badge: 'Interactive Lab',
            narrative:
              'Compare an Overfit Complex ML model (tiny training error, terrible test error!) against a Tuned Holt-Winters model across all three datasets. Watch Skill Score flip from negative (FAIL) to positive (WIN)!',
            calloutType: 'read',
            calloutTitle: 'Try All 3 Regimes',
            calloutText:
              'Switch between Retail Seasonal, SaaS Trend, and Random Walk below—and toggle Overfit ML vs. Tuned HW. Notice how even Tuned HW struggles to beat plain Naive on a pure Random Walk!',
            formula: 'Skill Score = 1 - (MAE_model / MAE_sNaive)   (> 0% wins!)',
            code: [
              'skill = 1.0 - (mae_model / mae_snaive)',
              'if skill <= 0:',
              '    print("Do NOT deploy! Seasonal Naive is cheaper & better.")',
            ],
            activeLines: [0, 1, 2],
          },
        ],
      },
    ],
  },
  {
    id: 'ch05',
    num: '05',
    title: 'Classical Forecasting',
    lessons: [
      {
        id: 'exp-smoothing',
        title: 'Exponential Smoothing',
        subtitle: 'SES to Holt-Winters',
        interactive: true,
        orderLabel: 'Lesson 1 of 3',
        steps: [
          {
            title: 'Naive vs. Simple Average',
            badge: 'Two Extremes',
            narrative:
              'How much should yesterday matter? A Naive forecast puts 100% weight on the last point (jumpy). A Simple Average weights all history equally (sluggish). Exponential Smoothing lives in the sweet spot between them.',
            calloutType: 'notice',
            calloutTitle: 'Notice',
            calloutText:
              'Simple Exponential Smoothing (SES) produces a flat horizontal forecast line equal to its latest estimated level ℓ_T.',
            formula: 'ŷ_{T+h|T} = ℓ_T',
            code: [
              '# Two extremes:',
              'naive_pred = y[-1]         # 100% weight on t-1',
              'mean_pred  = np.mean(y)    # Equal weight on all t',
              '# SES blends both with smoothing factor alpha',
            ],
            activeLines: [1, 2, 3],
          },
          {
            title: 'Exponential Decay (α)',
            badge: 'Level Update',
            narrative:
              'SES updates its level estimate ℓₜ by taking a weighted average of the newest observation yₜ (weight α) and its previous estimate ℓₜ₋₁ (weight 1 − α).',
            calloutType: 'read',
            calloutTitle: 'Read it as',
            calloutText:
              'High α (e.g., 0.8) = fast learner that chases recent jumps. Low α (e.g., 0.15) = smooth, calm tracker that ignores short-term noise.',
            formula: 'ℓ_t = α·y_t + (1 - α)·ℓ_{t-1}',
            code: [
              'level = y[0]',
              'for t in range(1, len(y)):',
              '    fitted[t] = level',
              '    level = alpha * y[t] + (1 - alpha) * level',
            ],
            activeLines: [3],
          },
          {
            title: 'Watch the Smoothing Weights Decay',
            badge: 'Memory Profile',
            narrative:
              'Unrolling the recursion reveals a geometric decay: lag 1 gets weight α, lag 2 gets α(1−α), lag 3 gets α(1−α)², and so on. Look at the mini bar chart on the right!',
            calloutType: 'notice',
            calloutTitle: 'Notice',
            calloutText:
              'Slide α left and right! Watch the weight bars either concentrate sharply on yesterday (short memory) or spread gently across the past (long memory).',
            formula: 'w_j = α · (1 - α)^j   for j = 0, 1, 2, …',
            code: [
              '# Exact weight given to observation j steps ago:',
              'weights = [alpha * ((1 - alpha) ** j) for j in range(10)]',
              'effective_window = (2 - alpha) / alpha',
            ],
            activeLines: [1, 2],
          },
          {
            title: 'Why SES Fails on a Trend',
            badge: 'Limitation',
            narrative:
              'When data has an upward trend, SES systematically lags behind the curve—and its future forecast is completely flat! It knows where the series WAS, not where it is HEADED.',
            calloutType: 'rule',
            calloutTitle: 'Rule of thumb',
            calloutText:
              'Look at the cyan fitted line trailing underneath the rising data points. Because SES has no slope term, its RMSE stays high on trending data.',
            formula: 'SES Forecast: ŷ_{T+h} = ℓ_T  (Zero slope!)',
            code: [
              '# SES has no trend component b_t',
              'forecast = [level for h in range(1, H + 1)]',
              '# Result: flat horizontal line that under-predicts!',
            ],
            activeLines: [1, 2],
          },
          {
            title: "Holt's Linear Trend (β)",
            badge: 'Adding Slope',
            narrative:
              "Holt's method adds a second equation to track the slope bₜ with smoothing parameter β. Now the forecast projects forward along a sloped line: ℓ_T + h·b_T.",
            calloutType: 'notice',
            calloutTitle: 'Notice',
            calloutText:
              'The forecast line just tilted upward to match the trend! In-sample RMSE dropped sharply, though it still misses the repeating seasonal peaks.',
            formula: 'b_t = β(ℓ_t - ℓ_{t-1}) + (1 - β)b_{t-1}',
            code: [
              'prev_level = level',
              'level = alpha * y[t] + (1 - alpha) * (level + trend)',
              'trend = beta * (level - prev_level) + (1 - beta) * trend',
              'forecast = [level + h * trend for h in range(1, H + 1)]',
            ],
            activeLines: [2, 3],
          },
          {
            title: 'Holt-Winters Seasonality (γ) & Sandbox',
            badge: 'Interactive Lab',
            narrative:
              'Holt-Winters adds a third equation for seasonal offsets sₜ (controlled by γ). Now the model tracks Level, Trend, and Seasonality simultaneously—delivering a crisp, wavy forecast!',
            calloutType: 'read',
            calloutTitle: 'Try this',
            calloutText:
              'Switch between SES, Holt Linear, and Holt-Winters below, and tune α, β, γ to minimize the live RMSE telemetry card.',
            formula: 'ŷ_{T+h} = ℓ_T + h·b_T + s_{T+h-m}',
            code: [
              'level = alpha*(y[t] - s[idx]) + (1-alpha)*(level + trend)',
              'trend = beta*(level - prev_level) + (1-beta)*trend',
              's[idx] = gamma*(y[t] - level) + (1-gamma)*s[idx]',
              'pred_h = level + h * trend + s[(n + h - 1) % m]',
            ],
            activeLines: [0, 1, 2, 3],
          },
        ],
      },
      {
        id: 'arima-sarima',
        title: 'ARIMA & SARIMA Mechanics',
        subtitle: 'Combining AR(p), I(d), MA(q) & Seasonality',
        interactive: true,
        orderLabel: 'Lesson 2 of 3',
        steps: [
          {
            title: 'AR(p): Predicting from Past Values',
            badge: 'Autoregressive',
            narrative:
              'An Autoregressive model AR(p) regresses today’s value on its own last p values. On a rising series without differencing (d = 0), AR(1) pulls the forecast back toward the historical average—missing the upward trend completely!',
            calloutType: 'notice',
            calloutTitle: 'Look at the Amber Forecast',
            calloutText:
              'With ARIMA(1, 0, 0), the forecast decays back down toward the training mean instead of climbing with the holdout actuals, and Residual ACF shows giant leftover spikes.',
            formula: 'AR(p): y_t = c + φ₁y_{t-1} + … + φ_p y_{t-p} + ε_t',
            code: [
              'from statsmodels.tsa.statespace.sarimax import SARIMAX',
              '# AR(1) with d=0 assumes stationary mean (fails on trends!)',
              'model = SARIMAX(y_train, order=(1, 0, 0)).fit()',
              'fc = model.forecast(steps=12)',
            ],
            activeLines: [2, 3],
          },
          {
            title: 'I(d): Differencing Unlocks Trends',
            badge: 'Integrated',
            narrative:
              'Setting d = 1 tells ARIMA to model the period-to-period changes Δy_t = y_t − y_{t−1} instead of raw levels, then integrate (sum) them back up. Instantly the forecast tracks the upward slope—yet still ignores the repeating 6-step waves!',
            calloutType: 'read',
            calloutTitle: 'Inspect the Residual ACF',
            calloutText:
              'Look at the Residual ACF plot below: lag 6 and lag 12 smash right through the 95% blue band, screaming that repeating seasonality is still trapped in the errors.',
            formula: 'ARIMA(p, d, 0): (1 - φ₁B)(1 - B)^d y_t = ε_t',
            code: [
              '# Adding d=1 removes linear trend automatically inside ARIMA',
              'model = SARIMAX(y_train, order=(1, 1, 0)).fit()',
              '# Residual ACF still spikes at seasonal lag s=6!',
            ],
            activeLines: [1, 2],
          },
          {
            title: 'MA(q): Learning from Past Forecast Errors',
            badge: 'Moving Average',
            narrative:
              'A Moving Average term MA(q) adds a fraction θ of yesterday’s surprise forecast error ε_{t−1} to correct today’s prediction. Combining AR(1), I(1), and MA(1) smooths short-term shock echoes cleanly.',
            calloutType: 'notice',
            calloutTitle: 'Not a Rolling Average!',
            calloutText:
              'Beginners often confuse MA(q) with a simple rolling mean. In ARIMA, MA(q) means a weighted sum of past RESIDUAL shocks ε_{t−1}…ε_{t−q}, not past y values!',
            formula: 'MA(q): w_t = ε_t + θ₁ε_{t-1} + … + θ_q ε_{t-q}',
            code: [
              '# ARIMA(1, 1, 1) mixes past lags (p=1), diff (d=1), & error feedback (q=1)',
              'model = SARIMAX(y_train, order=(1, 1, 1)).fit()',
              'print(model.aic)  # Still missing seasonal structure!',
            ],
            activeLines: [1, 2],
          },
          {
            title: 'SARIMA (P, D, Q)[s]: Capturing Seasonality',
            badge: 'Seasonal Breakthrough',
            narrative:
              'SARIMA mirrors the exact same (p, d, q) idea at seasonal lag s = 6! Adding Seasonal Differencing D = 1 and Seasonal MA Q = 1 lets the forecast ride the repeating waves right onto the green holdout curve.',
            calloutType: 'rule',
            calloutTitle: 'Watch All 3 Panels Snap Clean',
            calloutText:
              'Notice how Holdout MAE and AIC plunge simultaneously—and the Residual ACF lag-6 spike vanishes inside the blue 95% noise band!',
            formula: 'SARIMA(p,d,q)(P,D,Q)_s  (Here s = 6)',
            code: [
              '# Add seasonal_order=(P, D, Q, s) for repeating cycles',
              'model = SARIMAX(',
              '    y_train, order=(1, 1, 1), seasonal_order=(0, 1, 1, 6)',
              ').fit()',
            ],
            activeLines: [1, 2, 3],
          },
          {
            title: 'AIC Complexity Penalty & Interactive Sandbox',
            badge: 'Parsimony Principle',
            narrative:
              'Why not crank every knob to (2, 1, 2)(1, 1, 1)? Because extra parameters overfit noise! Akaike Information Criterion (AIC = 2k − 2·ln L) rewards fit goodness while adding a +2 penalty for every extra parameter k.',
            calloutType: 'read',
            calloutTitle: 'Try the Auto-AIC Hunt',
            calloutText:
              'Toggle p, d, q and P, D, Q below to watch AIC, Residual ACF, and Holdout Test MAE update live—then click "Auto-ARIMA (Best AIC)" to see the parsimonious winner!',
            formula: 'AIC = 2k - 2·ln(L)   (Lower = Better Fit / Complexity)',
            code: [
              '# Compare candidate orders via AIC (never raw training RSS!)',
              'aic = 2 * num_params - 2 * log_likelihood',
              '# Tip: Keep d + D <= 2 to avoid over-differencing noise',
            ],
            activeLines: [1, 2],
          },
        ],
      },
      {
        id: 'ets-taxonomy',
        title: 'ETS State Space Taxonomy',
        subtitle: 'Error, Trend, Seasonality & Damping',
        interactive: true,
        orderLabel: 'Lesson 3 of 3',
        steps: [
          {
            title: 'Decoding the 3-Letter Code: ETS(E, T, S)',
            badge: 'Unified Framework',
            narrative:
              'Every Exponential Smoothing method belongs to one clean 3-letter taxonomy: Error (Additive or Multiplicative), Trend (None, Additive, or Damped), and Seasonal (None, Additive, or Multiplicative). Start with ETS(A, N, N)—classic SES!',
            calloutType: 'notice',
            calloutTitle: 'State Space Advantage',
            calloutText:
              'Unlike ad-hoc smoothing formulas, framing ETS as a statistical State Space model automatically gives us exact Likelihood (AIC) AND mathematically principled prediction interval cones!',
            formula: 'ETS(Error ∈ {A,M},  Trend ∈ {N,A,Ad},  Seasonal ∈ {N,A,M})',
            code: [
              'from statsmodels.tsa.exponential_smoothing.ets import ETSModel',
              '# ETS(A, N, N) == Simple Exponential Smoothing (flat forecast)',
              'fit = ETSModel(y_train, error="add", trend=None, seasonal=None).fit()',
            ],
            activeLines: [1, 2],
          },
          {
            title: 'The Long-Horizon Linear Trend Overshoot',
            badge: 'Extrapolation Trap',
            narrative:
              'Switch to ETS(A, A, A)—Additive Holt-Winters. Over the first few steps it tracks nicely, but across an 18-step horizon its constant straight-line slope shoots dangerously above reality as real-world growth matures!',
            calloutType: 'rule',
            calloutTitle: 'Why Real Businesses Rarely Grow Forever',
            calloutText:
              'Markets saturate, ad budgets cap out, and capacity fills up. Undamped linear trends are the #1 cause of wildly optimistic long-range forecasts.',
            formula: 'Undamped Trend: ŷ_{T+h} = ℓ_T + h · b_T  (Grows forever!)',
            code: [
              '# ETS(A, A, A) extrapolates recent slope linearly forever',
              'fit = ETSModel(y_train, error="add", trend="add", seasonal="add",',
              '               seasonal_periods=6).fit()',
            ],
            activeLines: [1, 2],
          },
          {
            title: 'Damped Trend (Ad): The Forecaster’s Secret Weapon',
            badge: 'Damping Factor φ',
            narrative:
              'Adding a single damping parameter φ ∈ [0.80, 0.98] multiplies the trend slope by φ every step forward: φ + φ² + φ³ + … Look at the ghost straight line vs. the curved amber forecast bending gently into the green holdout actuals!',
            calloutType: 'read',
            calloutTitle: 'Slide Damping φ Below',
            calloutText:
              'Drag φ from 1.00 (pure linear) down to 0.85 (strong damping) and watch the long-range forecast gracefully flatten to match saturating demand!',
            formula: 'Damped: ŷ_{T+h} = ℓ_T + (φ + φ² + … + φ^h) · b_T',
            code: [
              '# Enable damped_trend=True to tame long-horizon overshoot!',
              'fit = ETSModel(y_train, error="add", trend="add",',
              '               damped_trend=True, seasonal="add", seasonal_periods=6).fit()',
            ],
            activeLines: [1, 2],
          },
          {
            title: 'Multiplicative Seasonality & Error: ETS(M, Ad, M)',
            badge: 'Megaphone Scaling',
            narrative:
              'When seasonal waves grow proportionally with sales volume, Additive seasonality stays too narrow on the right. Flipping to Multiplicative Seasonal (M) AND Multiplicative Error (M) scales both the wave peaks AND the 95% confidence ribbon proportionally!',
            calloutType: 'notice',
            calloutTitle: 'Look at the Prediction Ribbon',
            calloutText:
              'With Error = M, uncertainty naturally breathes wider at high-volume peaks and tighter in quiet troughs—far more realistic for inventory safety stock!',
            formula: 'ETS(M, Ad, M): ŷ_{T+h} = (ℓ_T + φ_h·b_T) · s_{T+h-m}',
            code: [
              '# Multiplicative Error + Damped Trend + Multiplicative Season',
              'fit = ETSModel(y_train, error="mul", trend="add",',
              '               damped_trend=True, seasonal="mul", seasonal_periods=6).fit()',
            ],
            activeLines: [1, 2],
          },
          {
            title: 'ETS State Space Sandbox',
            badge: 'Interactive Lab',
            narrative:
              'Mix and match Error (A/M), Trend (N/A/Ad), Seasonal (N/A/M), and Damping φ across both datasets! Compare the damped horizon multiplier against linear h and check how AIC ranks each state-space model.',
            calloutType: 'rule',
            calloutTitle: 'Rule of thumb',
            calloutText:
              'In the famous M3 & M4 forecasting benchmarks, Damped Trend ETS(M, Ad, M) and ETS(A, Ad, A) ranked among the strongest, most reliable statistical baselines ever tested.',
            formula: 'Auto-ETS searches valid (E, T, S) combos by minimum AICc',
            code: [
              '# AutoETS (statsforecast / R fable) selects best (E,T,S) by AICc',
              'from statsforecast.models import AutoETS',
              'model = AutoETS(season_length=6, model="ZZZ")  # Z = Auto-select',
            ],
            activeLines: [1, 2],
          },
        ],
      },
      {
        id: 'arimax-prophet',
        title: 'ARIMAX & Prophet Changepoints',
        subtitle: 'Exogenous drivers & piecewise trend bends',
        interactive: true,
        orderLabel: 'Lesson 4 of 4',
        steps: [
          {
            title: 'When Pure Univariate ARIMA Hits a Wall',
            badge: 'Missing Drivers',
            narrative:
              'Pure ARIMA only looks at past y values. When marketing runs a scheduled flash promo (amber bars below) OR a pricing change bends your growth slope at t = 22 (purple line), univariate ARIMA is completely blind to both!',
            calloutType: 'notice',
            calloutTitle: 'Spot the Missed Spikes',
            calloutText:
              'In Pure ARIMA mode below, the forecast smoothly glides right underneath the two holdout promo spikes at t = 39 and t = 43—driving Holdout MAE high.',
            formula: 'Pure ARIMA: y_t = f(y_{t-1}, …, ε_{t-1})  (Ignores X_t!)',
            code: [
              '# Univariate ARIMA ignores scheduled promo campaigns X_t',
              'model = SARIMAX(y_train, order=(1, 1, 0), seasonal_order=(0, 1, 0, 8)).fit()',
              'fc = model.forecast(steps=12)  # Blind to future promos!',
            ],
            activeLines: [1, 2],
          },
          {
            title: 'Dynamic Regression (ARIMAX): Regressors + ARMA Errors',
            badge: 'Exogenous Lift',
            narrative:
              'ARIMAX (Regression with ARIMA Errors) splits the target into TWO clean layers: a linear regression on exogenous drivers (β · Promo_t) PLUS an ARIMA process modeling the autocorrelated leftovers η_t!',
            calloutType: 'read',
            calloutTitle: 'Watch Promo Spikes Lock In',
            calloutText:
              'With ARIMAX active, the model learns β̂ ≈ +14 units per promo day and spikes right onto the green holdout surges! Note: you MUST know future X_{T+h} at forecast time.',
            formula: 'y_t = β·X_t + η_t,    where  η_t ~ ARIMA(p, d, q)',
            code: [
              '# Pass historical exog during fit AND future exog during forecast!',
              'arimax = SARIMAX(y_train, exog=X_train, order=(1, 1, 0)).fit()',
              'fc = arimax.forecast(steps=12, exog=X_future_promos)',
            ],
            activeLines: [1, 2],
          },
          {
            title: 'Prophet-Style GAM: Automatic Trend Changepoints',
            badge: 'Piecewise Trend',
            narrative:
              'What if a business pivots mid-year and its growth slope bends sharply at t = 22? Prophet frames forecasting as a Generalized Additive Model: Piecewise Linear Trend (with L1-regularized slope changepoints δ_j) + Fourier Seasonality + Holiday Regressors!',
            calloutType: 'rule',
            calloutTitle: 'Toggle Changepoint Detection Below',
            calloutText:
              'Turn Changepoint Detection OFF vs. ON while tilting the Post-Changepoint Slope slider! Without changepoints, a single rigid slope misses the entire holdout trajectory.',
            formula: 'y_t = g(t) [Piecewise] + s(t) [Fourier] + h(t) [Promos] + ε_t',
            code: [
              'from prophet import Prophet',
              'm = Prophet(changepoint_prior_scale=0.15)  # Controls trend flexibility',
              'm.add_regressor("promo_flag")',
              'm.fit(df_train); fc = m.predict(df_future)',
            ],
            activeLines: [1, 2, 3],
          },
          {
            title: 'ARIMAX vs. Prophet Sandbox',
            badge: 'Interactive Lab',
            narrative:
              'Switch across Pure ARIMA, ARIMAX, and Prophet GAM while adjusting both the Changepoint Slope Bend and Promo Strength β. See how combining changepoints + exogenous regressors solves real business shifts.',
            calloutType: 'notice',
            calloutTitle: 'When to Pick Which',
            calloutText:
              'Pick ARIMAX when short-term autoregressive error correlation is strong. Pick Prophet-style GAMs when interpretability, missing dates, holidays, and trend changepoints dominate.',
            formula: 'ARIMAX: Autocorrelated η_t  |  Prophet: Piecewise g(t) + Fourier',
            code: [
              '# Always validate changepoint_prior_scale with rolling CV!',
              '# Too high -> overfits noise at the tail | Too low -> misses pivots',
            ],
            activeLines: [0, 1],
          },
        ],
      },
    ],
  },
  {
    id: 'ch06',
    num: '06',
    title: 'Feature Engineering',
    lessons: [
      {
        id: 'lag-rolling-features',
        title: 'Lag & Rolling Window Features',
        subtitle: 'Turning time series into tabular ML',
        interactive: true,
        orderLabel: 'Lesson 1 of 2',
        steps: [
          {
            title: 'From 1D Curve to Tabular ML Matrix',
            badge: 'Supervised Framing',
            narrative:
              'Tree models (LightGBM, XGBoost) and linear regressions expect rows of columns—not raw time curves. To teach them time, we slide across the series and copy past values into feature columns: lag_1 (yesterday), lag_7 (last week), and rolling statistics.',
            calloutType: 'notice',
            calloutTitle: 'Click Any Point or Row',
            calloutText:
              'Select any timestamp t on the chart or table below! The amber dot is the target y_t, while the cyan and emerald arcs point back to the exact past observations powering that row.',
            formula: 'X_t = [ y_{t-1}, y_{t-7}, roll_mean_W(t-1) ]  →  y_t',
            code: [
              '# Convert 1D time series into a supervised ML table',
              'df["lag_1"] = df["y"].shift(1)',
              'df["lag_7"] = df["y"].shift(7)',
              'X, y = df[["lag_1", "lag_7"]].dropna(), df["y"]',
            ],
            activeLines: [1, 2, 3],
          },
          {
            title: 'Lag Features & The Warm-Up NaN Cost',
            badge: 'Seasonal Memory',
            narrative:
              'Adding lag_1 captures short-term momentum, while lag_7 captures weekly seasonality—instantly cutting Holdout Test MAE in half! The trade-off: the first max_lag rows become NaN because there is no history before t = 0.',
            calloutType: 'read',
            calloutTitle: 'Check Rows t = 0…6',
            calloutText:
              'Toggle lag_1, lag_2, and lag_7 below and click "Jump to Warm-Up (t=3)" to see the NaN cells at the top of the matrix. Every extra seasonal lag costs warm-up training rows.',
            formula: 'NaN Warm-Up Rows = max(max_lag, rolling_window)',
            code: [
              '# Seasonal lag_7 captures weekly retail surges cleanly',
              'df["lag_1"] = df["y"].shift(1)',
              'df["lag_7"] = df["y"].shift(7)  # Creates 7 NaN rows!',
              'df_clean = df.dropna()          # Drop warm-up rows',
            ],
            activeLines: [2, 3],
          },
          {
            title: 'Rolling Windows: Smoothing Noisy Signals',
            badge: 'Window Aggregations',
            narrative:
              'Individual lags can be jittery if yesterday had a random blip. Rolling Mean averages the past W days to summarize recent level, while Rolling Std measures recent volatility—both shaded in purple behind t.',
            calloutType: 'notice',
            calloutTitle: 'Adjust Window Width W',
            calloutText:
              'Try W = 3 (fast, reacts quickly) vs. W = 14 (smooth, ignores daily spikes). Notice the purple window box widening across the timeline behind target y_t!',
            formula: 'roll_mean_W(t) = (1/W) Σ_{i=1}^W y_{t-i}',
            code: [
              '# Compute causal rolling mean & volatility over W past days',
              'df["roll_mean"] = df["y"].shift(1).rolling(W).mean()',
              'df["roll_std"]  = df["y"].shift(1).rolling(W).std()',
            ],
            activeLines: [1, 2],
          },
          {
            title: 'The Deadly Leakage Trap: Forgetting .shift(1)!',
            badge: 'Critical Pitfall',
            narrative:
              'Look at the pulsing RED alert on the chart: if you compute df["y"].rolling(W).mean() WITHOUT .shift(1), the window includes TODAY’s target y_t inside its own input feature! Backtest MAE drops to a fake ~0.8—then explodes in production.',
            calloutType: 'rule',
            calloutTitle: 'Rule of thumb',
            calloutText:
              'ALWAYS call .shift(1) (or .shift(horizon) for multi-step forecasting!) BEFORE .rolling() or .ewm(). Toggle the Leakage Guard button below to see the window shift safely behind y_t.',
            formula: 'WRONG: y.rolling(W).mean()   |   SAFE: y.shift(1).rolling(W).mean()',
            code: [
              '# DANGER! Includes y_t inside its own feature column:',
              'df["leaky_mean"] = df["y"].rolling(W).mean()',
              '# SAFE! Shift strictly into the past first:',
              'df["safe_mean"]  = df["y"].shift(1).rolling(W).mean()',
            ],
            activeLines: [1, 3],
          },
          {
            title: 'Tabular Feature Sandbox',
            badge: 'Interactive Lab',
            narrative:
              'Mix and match Lags (1, 2, 7), Rolling Mean, Rolling Std, and Window Width W while inspecting the live Ridge regression fit on the 10-day holdout test split.',
            calloutType: 'read',
            calloutTitle: 'Multi-Step Horizon Reminder',
            calloutText:
              'If you forecast h = 7 days ahead in production, you won’t know y_{t-1} on day 7! Either shift all features by h, or predict recursively one step at a time.',
            formula: 'For h-step direct forecast: shift all target features by ≥ h',
            code: [
              '# Production-safe feature pipeline for horizon h',
              'for lag in [1, 2, 7]:',
              '    df[f"lag_{lag}"] = df["y"].shift(lag)',
              'df["roll_mean_7"] = df["y"].shift(1).rolling(7).mean()',
            ],
            activeLines: [1, 2, 3],
          },
        ],
      },
      {
        id: 'cyclical-fourier',
        title: 'Cyclical & Fourier Features',
        subtitle: 'Sin/Cos clock encoding & harmonics',
        interactive: true,
        orderLabel: 'Lesson 2 of 2',
        steps: [
          {
            title: 'The December → January Cliff (Integer Trap)',
            badge: 'Broken Geometry',
            narrative:
              'If you feed calendar month as a raw integer (Jan=1 … Dec=12) into a linear or neural model, it thinks December (12) and January (1) are 11 units apart—when in reality they are 1 day apart! Look at the jagged cliff at every New Year boundary.',
            calloutType: 'notice',
            calloutTitle: 'Inspect the 1D Line vs. Circle',
            calloutText:
              'With Integer encoding, the amber regression line can only draw a rigid straight ramp from Jan to Dec, producing a massive Boundary Jump Error and terrible Holdout MAE.',
            formula: 'Integer: |Dec - Jan| = |12 - 1| = 11  (Broken!)',
            code: [
              '# NAIVE: Raw integer destroys calendar wrap-around!',
              'df["month_num"] = df.index.month  # 1, 2, ..., 12',
              '# Model thinks Dec(12) and Jan(1) are furthest apart!',
            ],
            activeLines: [1, 2],
          },
          {
            title: 'Sin & Cos Pairs: Wrapping Time onto a Circle',
            badge: 'Unit Circle',
            narrative:
              'Mapping month m onto an angle θ = 2πm/12 and taking BOTH cos(θ) and sin(θ) places all 12 months smoothly around a circle! Now December and January sit right next to each other—eliminating the cliff completely.',
            calloutType: 'read',
            calloutTitle: 'Spin the Clock Dial',
            calloutText:
              'Click any month on the Unit Circle (or drag the Active Month slider) to watch the cyan cos(θ) and emerald sin(θ) coordinates glide smoothly from Dec → Jan with zero discontinuity!',
            formula: 'x_sin = sin(2πm / P),    x_cos = cos(2πm / P)',
            code: [
              'angle = 2 * np.pi * df["month"] / 12.0',
              'df["month_sin"] = np.sin(angle)',
              'df["month_cos"] = np.cos(angle)',
              '# Distance(Dec, Jan) == Distance(Jan, Feb) seamlessly!',
            ],
            activeLines: [0, 1, 2],
          },
          {
            title: 'Why You MUST Include BOTH Sin and Cos',
            badge: 'Collision Bug',
            narrative:
              'Beginners often drop cosine to save a column—big mistake! Look at the Unit Circle with Sin-Only active: TWO completely different months (like Feb & Apr, or Aug & Oct) share the exact same horizontal sine projection!',
            calloutType: 'rule',
            calloutTitle: 'Look at the Pulsing Twin Month',
            calloutText:
              'Spin the month slider in Sin-Only mode: the dashed rose line connects each month to its colliding twin. Adding cos(θ) breaks the symmetry so every timestamp gets a unique (x, y) address.',
            formula: 'sin(60°) == sin(120°) = +0.866   (Ambiguous without cos!)',
            code: [
              '# BUG: sin(2π·2/12) == sin(2π·4/12) -> Feb looks like Apr!',
              '# FIX: Always pair sin AND cos as an inseparable couple:',
              'X_cyc = np.column_stack([np.sin(angle), np.cos(angle)])',
            ],
            activeLines: [0, 2],
          },
          {
            title: 'Fourier Harmonics (K): Sculpting Sharp Peaks',
            badge: 'Fourier Series',
            narrative:
              'A single Sin/Cos pair (K = 1) can only draw one smooth symmetric sine wave per year. Real retail holiday spikes or bi-modal energy peaks need higher-frequency Harmonics (2×, 3×, …, K× cycles per period)—creating 2K Fourier features!',
            calloutType: 'notice',
            calloutTitle: 'Watch the Curve Snap Tight',
            calloutText:
              'At K = 3 (6 features), the amber Fourier curve bends sharply to nail BOTH the summer bump AND the steep December holiday surge—slashing Holdout Test MAE!',
            formula: 'S(t) = Σ_{k=1}^K [ a_k·sin(2πkt/P) + b_k·cos(2πkt/P) ]',
            code: [
              '# Stack K Fourier harmonic pairs (2*K total columns)',
              'for k in range(1, K + 1):',
              '    df[f"sin_{k}"] = np.sin(2 * np.pi * k * t / period)',
              '    df[f"cos_{k}"] = np.cos(2 * np.pi * k * t / period)',
            ],
            activeLines: [1, 2, 3],
          },
          {
            title: 'Overfitting High K & Interactive Sandbox',
            badge: 'Bias-Variance',
            narrative:
              'Push K too high (K = 5 → 10 features for just 12 months) and the model starts memorizing random training noise—Watch Train MAE keep falling while Holdout Test MAE creeps back up!',
            calloutType: 'rule',
            calloutTitle: 'Practical Rule of Thumb',
            calloutText:
              'Never exceed K = floor(P / 2). For smooth monthly or weekly waves, K = 1–3 is usually optimal; for high-frequency hourly/daily data (P = 365), K = 3–10 captures crisp holidays cleanly without exploding feature count.',
            formula: '1 ≤ K ≤ ⌊P / 2⌋   (Tune K by chronological CV MAE)',
            code: [
              '# Compare K = 1..5 via TimeSeriesSplit validation MAE',
              '# Optimal K minimizes Holdout MAE (not Train MAE!)',
              'best_K = min(range(1, 6), key=lambda k: cv_mae(fourier(k)))',
            ],
            activeLines: [1, 2],
          },
        ],
      },
      {
        id: 'covariate-leakage',
        title: 'Future-Known vs. Unknown Covariates',
        subtitle: 'Avoiding oracle exogenous leakage live',
        interactive: true,
        orderLabel: 'Lesson 3 of 3',
        steps: [
          {
            title: 'Not All External Features Are Known Tomorrow!',
            badge: 'Production Trap',
            narrative:
              'Every exogenous column falls into one of two buckets: (1) Future-Known features you know with 100% certainty ahead of time (weekends, holidays, scheduled promos), and (2) Future-Unknown features you DO NOT know yet (tomorrow’s exact temperature, web clicks, competitor prices).',
            calloutType: 'notice',
            calloutTitle: 'Inspect the Covariate Audit Board',
            calloutText:
              'Start with our Safe Baseline (Calendar + Scheduled Promo only): Backtest CV MAE (3.2) matches Live Production MAE (3.3) honestly—zero unpleasant surprises after deployment.',
            formula: 'X_{t+h} = [ Known_{t+h} (Calendar/Promo) ,  Unknown_{t+h} (Weather?) ]',
            code: [
              '# Separate features strictly by production availability at origin T!',
              'future_known   = ["is_weekend", "scheduled_promo"]',
              'future_unknown = ["actual_temp", "web_clicks"]  # Unknown at T+h!',
            ],
            activeLines: [1, 2],
          },
          {
            title: 'The Oracle Leak: Backtesting with Actual Future Weather',
            badge: 'Silent Disaster',
            narrative:
              'A junior data scientist adds historical actual_temp to the table and runs TimeSeriesSplit. Backtest CV MAE plunges to an amazing ~1.3! Why? Because during backtesting, the model cheated using REALIZED future weather—yet in production it only gets noisy weather forecasts!',
            calloutType: 'rule',
            calloutTitle: 'Look at the Giant Reality Gap!',
            calloutText:
              'In Leaky Oracle mode below, compare the tiny cyan Backtest MAE bar against the exploding rose Live Production MAE bar! Over-relying on a clean training column that turns noisy live ruins production accuracy.',
            formula: 'Leakage: Train on Actual T_{t+h}  →  Serve on Noisy T̂_{t+h} 💥',
            code: [
              '# DANGER: Backtest uses actual realized future temperature!',
              'model.fit(X_train[["promo", "actual_temp"]], y_train)',
              '# Backtest MAE = 1.3 (Fake!) -> Live Production MAE = 5.4 (Crash!)',
            ],
            activeLines: [1, 2],
          },
          {
            title: 'Production-Safe Fix: Train on Forecasted + Lagged Covariates',
            badge: 'Best Practice',
            narrative:
              'How do senior teams use weather or price drivers safely? Either (1) log and train on HISTORICAL FORECASTED weather T̂_{t|t-h} (so the model learns the true noise level and regularizes its weight!), or (2) use strictly lagged values (temp_lag_1) for short horizons.',
            calloutType: 'read',
            calloutTitle: 'Slide Weather Forecast Noise σ Below',
            calloutText:
              'Drag Weather Forecast Noise up from 0.5°C to 5.0°C! Notice how the Production-Safe model automatically shrinks its reliance on noisy weather, keeping CV MAE and Production MAE tightly aligned.',
            formula: 'Safe Rule: Train Distribution(X̂) == Serving Distribution(X̂)',
            code: [
              '# SAFE: Train on historical forecasted weather (vintage-matched!)',
              'features = ["is_weekend", "scheduled_promo", "forecasted_temp", "temp_lag_1"]',
              'model.fit(X_train[features], y_train)  # Honest CV == Production!',
            ],
            activeLines: [1, 2],
          },
          {
            title: 'Covariate Leakage Sandbox',
            badge: 'Interactive Lab',
            narrative:
              'Switch across Calendar-Only, Leaky Oracle Temp, and Production-Safe Forecasted Temp while varying Weather Noise σ! Watch when a noisy external forecast helps vs. when dropping it beats keeping it.',
            calloutType: 'rule',
            calloutTitle: 'Golden Production Check',
            calloutText:
              'Before adding ANY external column X to a forecasting model, ask: "Where will exact values of X come from 14 days in the future at 2 AM when the batch job runs?"',
            formula: 'No Vintage-Matched Forecasted X̂?  →  Lag X or Drop X!',
            code: [
              '# Always store historical forecast vintages of exogenous drivers!',
              'assert backtest_exog_source == production_exog_source',
            ],
            activeLines: [1],
          },
        ],
      },
    ],
  },
  {
    id: 'ch07',
    num: '07',
    title: 'ML for Time Series',
    lessons: [
      {
        id: 'global-gbdt',
        title: 'Global GBDT Forecasting',
        subtitle: 'LightGBM & XGBoost on panels',
        interactive: true,
        orderLabel: 'Lesson 1 of 2',
        steps: [
          {
            title: 'The Tree Extrapolation Ceiling',
            badge: 'Critical Limit',
            narrative:
              'Decision trees partition feature space into boxes and predict the AVERAGE of historical training points inside each leaf. Because no leaf can ever exceed the training maximum, raw GBDT hits an invisible red ceiling on trending data and goes completely flat!',
            calloutType: 'notice',
            calloutTitle: 'Look at the Red Dashed Line',
            calloutText:
              'Even though the green holdout actuals keep climbing steeply from t=36 to t=47, the raw amber GBDT forecast slams straight into max(y_train) and stalls.',
            formula: 'GBDT(x) = Σ_m η·Tree_m(x)   ≤   max(y_train)',
            code: [
              '# Raw LightGBM trained on a rising series cannot extrapolate!',
              'model = LGBMRegressor(n_estimators=25, max_depth=2)',
              'model.fit(X_train, y_train)',
              'preds = model.predict(X_test)  # Clips at max(y_train)!',
            ],
            activeLines: [2, 3],
          },
          {
            title: 'More Trees Won’t Fix Extrapolation',
            badge: 'Boosting Mechanics',
            narrative:
              'Drag the Trees (n_estimators) slider up from 5 to 40! Adding more boosted trees makes the staircase fit tighter on the training history, but every single future leaf STILL cannot rise above past training values.',
            calloutType: 'read',
            calloutTitle: 'Try Sliding Trees',
            calloutText:
              'Watch Train MAE shrink as you add trees while Holdout Test MAE stays terribly high—proof that tree extrapolation is an architectural limitation, not an underfitting bug.',
            formula: 'F_M(x) = F_{M-1}(x) + η · h_M(x)  (Piecewise Constant)',
            code: [
              '# Gradient boosting iteratively fits trees to leftover residuals',
              'for m in range(n_estimators):',
              '    resid = y_train - pred',
              '    pred += lr * fit_tree(X_train, resid, max_depth=2)',
            ],
            activeLines: [1, 2, 3],
          },
          {
            title: 'Unlocking Trends: Detrending & Differencing',
            badge: 'The Fix',
            narrative:
              'How do Kaggle Grandmasters forecast trends with LightGBM? Remove the trend BEFORE training trees! Either fit a simple linear trend T(t) and train GBDT on residuals (y − T), or predict first differences Δy_t and cumsum them back onto y_T.',
            calloutType: 'rule',
            calloutTitle: 'Watch the Forecast Break Free!',
            calloutText:
              'With Linear Detrend + GBDT active, the trees focus purely on seasonal waves and Promo spikes while T(t) carries the trend cleanly past the red ceiling!',
            formula: 'ŷ_t = T̂(t) + GBDT(x_t)   |   ŷ_t = y_T + Σ GBDT_Δ(x_i)',
            code: [
              '# Fix: Detrend target -> fit GBDT on stationary residuals -> add back',
              'trend_model.fit(t_train, y_train)',
              'gbdt.fit(X_train, y_train - trend_model.predict(t_train))',
              'y_pred = trend_model.predict(t_test) + gbdt.predict(X_test)',
            ],
            activeLines: [2, 3],
          },
          {
            title: 'Global Panel Learning: Solving Cold-Start SKUs',
            badge: 'Superpower',
            narrative:
              'Here is why GBDT dominates modern retail forecasting: switch to SKU-C (Cold-Start New Product). SKU-C only has 12 days of history and has NEVER run a promotion—so a Local model completely misses the huge holdout Promo Day at t=41!',
            calloutType: 'notice',
            calloutTitle: 'Toggle Local vs. Global Panel',
            calloutText:
              'Switch to Global Panel below! By stacking SKU-A, SKU-B, and SKU-C into one shared dataset, the trees transfer the +Promo lift and seasonal rhythm learned from mature SKUs directly onto the brand-new product.',
            formula: 'Global: One GBDT trained on {SKU_A ∪ SKU_B ∪ SKU_C}',
            code: [
              '# Stack all SKUs into one long table with sku_id + promo flag',
              'panel_df = pd.concat([sku_a, sku_b, sku_c], ignore_index=True)',
              'global_lgbm.fit(panel_df[features], panel_df["y_detrended"])',
              '# New SKU-C inherits promo lift & seasonality automatically!',
            ],
            activeLines: [1, 2, 3],
          },
          {
            title: 'Global GBDT Sandbox',
            badge: 'Interactive Lab',
            narrative:
              'Switch freely between Flagship SKU-A and Cold-Start SKU-C, compare Raw vs. Detrended vs. Differenced targets, and toggle Local vs. Global Panel training to watch both Holdout MAE and Promo Day error respond live.',
            calloutType: 'rule',
            calloutTitle: 'Production Pattern',
            calloutText:
              'Real global forecasting systems (M5 competition winners) combine Target Scaling / Detrending + Lag/Calendar Features + a single Global LightGBM across thousands of related series.',
            formula: 'Best Practice: Global Panel + Detrend/Scale + Exogenous Promos',
            code: [
              '# Production recipe: scale per series + global GBDT',
              'df["y_norm"] = df["y"] / df.groupby("sku")["y"].transform("mean")',
              'global_model.fit(df[lags + ["promo", "sku_id"]], df["y_norm"])',
            ],
            activeLines: [1, 2],
          },
        ],
      },
      {
        id: 'multistep-strategies',
        title: 'Recursive vs. Direct Multi-Step',
        subtitle: 'Forecasting h steps ahead',
        interactive: true,
        orderLabel: 'Lesson 2 of 2',
        steps: [
          {
            title: 'The Multi-Step Horizon Dilemma',
            badge: 'Concept',
            narrative:
              'Predicting tomorrow (h = 1) is easy—yesterday’s real value y_T is sitting right there in lag_1. But when you forecast 12 steps ahead (h = 1…12), real lag values for steps h ≥ 2 do NOT exist yet! You must choose a multi-step strategy.',
            calloutType: 'notice',
            calloutTitle: 'Inspect the Horizon Flow',
            calloutText:
              'Drag the Inspect Horizon Step h slider below to see which inputs feed T+h. Notice how h = 1 uses real history, while h = 6 has to bridge a 5-step blind gap.',
            formula: 'Goal: Predict [ŷ_{T+1}, ŷ_{T+2}, …, ŷ_{T+H}] from {y_1…y_T}',
            code: [
              '# At forecast origin T, future lags y_{T+1}..y_{T+H-1} are unknown!',
              '# Three main strategies to bridge horizon H:',
              '# 1. Recursive (1 model)  2. Direct (H models)  3. Multi-Output',
            ],
            activeLines: [0, 2],
          },
          {
            title: 'Recursive Strategy: Feeding Predictions Back In',
            badge: '1 Model Loop',
            narrative:
              'Recursive forecasting trains ONE 1-step model f(y_{t-1}, y_{t-2}, y_{t-6}) → y_t. To predict step 2, it plugs its own prediction ŷ_{T+1} into lag_1! It is cheap and smooth—but watch what happens when an early mistake occurs.',
            calloutType: 'rule',
            calloutTitle: 'Watch the Error Snowball!',
            calloutText:
              'We injected a +5 Step-1 Shock at h = 1! Because Recursive feeds ŷ_{T+1} into h = 2, which feeds h = 3, the rose forecast drags upward and errors snowball across the horizon bars below.',
            formula: 'ŷ_{T+h} = f( ŷ_{T+h-1}, ŷ_{T+h-2}, … )  (Error Compounds!)',
            code: [
              'history = list(y_train)',
              'for h in range(1, H + 1):',
              '    x = [history[-1], history[-2], history[-6], sin_h, cos_h]',
              '    y_hat = model_1step.predict([x])[0]',
              '    history.append(y_hat)  # Feeds own error into next step!',
            ],
            activeLines: [1, 4],
          },
          {
            title: 'Direct Strategy: One Specialist Model per Step',
            badge: 'H Independent Models',
            narrative:
              'Direct forecasting eliminates feedback loops by training H separate models: Model_1 predicts y_{t+1}, Model_2 predicts y_{t+2}, …, Model_12 predicts y_{t+12}—all using ONLY real observed origin values at time T!',
            calloutType: 'notice',
            calloutTitle: 'Zero Error Compounding',
            calloutText:
              'Even with the +5 Step-1 Shock still turned ON, look at h = 2…12: Direct forecasts are 100% immune! The trade-off: you train H models, and adjacent horizon predictions ignore each other.',
            formula: 'ŷ_{T+h} = f_h( y_T, y_{T-1}, y_{T-5}, cal_{T+h} )  for h=1..H',
            code: [
              '# Train one dedicated model per forecast horizon step h',
              'models = {}',
              'for h in range(1, H + 1):',
              '    models[h] = fit_model(X_origin, y.shift(-h))',
              'preds = [models[h].predict(x_T)[0] for h in range(1, H + 1)]',
            ],
            activeLines: [2, 3, 4],
          },
          {
            title: 'Multi-Output (MIMO): Predicting the Whole Curve at Once',
            badge: 'Joint Vector Output',
            narrative:
              'Multi-Input Multi-Output (MIMO) trains a SINGLE model (like Multi-Output Ridge, CatBoost, or Seq2Seq Neural Nets) that outputs the entire future vector [ŷ_{T+1}, …, ŷ_{T+H}] simultaneously—avoiding both error compounding AND jagged direct jumps!',
            calloutType: 'read',
            calloutTitle: 'Compare All 3 Side-by-Side',
            calloutText:
              'Look at the Error by Horizon bar chart below: Recursive shines at short range (h=1–2), Direct resists compounding at long range, and MIMO balances smoothness with low long-horizon error.',
            formula: '[ŷ_{T+1}, …, ŷ_{T+H}] = F_MIMO( y_T, y_{T-1}, …, cal )',
            code: [
              '# One model predicts all H future horizons jointly!',
              'Y_multi = np.column_stack([y.shift(-h) for h in range(1, H + 1)])',
              'mimo_model.fit(X_origin, Y_multi)',
              'fc_vector = mimo_model.predict(x_T)  # Shape: (1, H)',
            ],
            activeLines: [1, 2, 3],
          },
          {
            title: 'Multi-Step Strategy Arena',
            badge: 'Interactive Lab',
            narrative:
              'Experiment with Horizon Length H (4…12), toggle Compare All, and drag the Step-1 Shock slider from −8 to +10! Watch how Recursive bends dramatically under early shocks while Direct and MIMO stay rock steady.',
            calloutType: 'rule',
            calloutTitle: 'Rule of thumb',
            calloutText:
              'Use Recursive for very short horizons (H ≤ 3) or smooth autoregressive series. Use Direct or Multi-Output (MIMO) whenever H ≥ 6 or early shocks can derail your forecast.',
            formula: 'Short H: Recursive  |  Long H: Direct / MIMO',
            code: [
              '# Hybrid tip: "DirRec" or Horizon-as-Feature Global GBDT',
              '# Pass horizon h itself as a column to train ONE direct global GBDT:',
              'df_direct["horizon_h"] = h  # Scales cleanly to H = 30+!',
            ],
            activeLines: [1, 2],
          },
        ],
      },
      {
        id: 'intermittent-croston',
        title: 'Intermittent Demand (Croston & TSB)',
        subtitle: 'Forecasting sparse & obsolete SKUs',
        interactive: true,
        orderLabel: 'Lesson 3 of 3',
        steps: [
          {
            title: 'Why Standard SES Fails on Spare Parts & Slow Movers',
            badge: 'Intermittent Reality',
            narrative:
              'In aerospace, auto parts, and long-tail retail, 75–90% of days have ZERO demand, interrupted by sudden orders of 8–14 units. Standard SES jumps sharply right after a sale (over-forecasting!) and decays during quiet stretches—producing a jagged sawtooth bias.',
            calloutType: 'notice',
            calloutTitle: 'Inspect the Sawtooth Wave',
            calloutText:
              'Watch how classic SES spikes right after every non-zero bar and droops afterward—never smoothly estimating the true underlying demand rate (dashed green line).',
            formula: 'Intermittent Demand: P(y_t = 0) > 0.70,   y_t ∈ {0} ∪ ℝ⁺',
            code: [
              '# Classic SES updates on every zero day -> sawtooth bias!',
              'for t in range(T):',
              '    ses[t] = alpha * y[t] + (1 - alpha) * ses[t - 1]',
            ],
            activeLines: [1, 2],
          },
          {
            title: 'Croston’s Method: Split Size (z_t) & Interval (p_t)',
            badge: 'Classic Breakthrough',
            narrative:
              'J.D. Croston (1972) solved intermittent forecasting by splitting the series into TWO separate smoothed tracks—updating ONLY when a non-zero sale arrives: (1) Non-zero order size ẑ_t, and (2) Inter-arrival gap p̂_t between orders. Forecast rate = ẑ_t / p̂_t!',
            calloutType: 'read',
            calloutTitle: 'Inspect the Dual Sub-Charts Below',
            calloutText:
              'Look at the two mini charts underneath: Croston tracks Order Size ẑ (left) and Days Between Orders p̂ (right) independently, yielding a clean, steady inventory replenishment rate!',
            formula: 'If y_t > 0:  ẑ = α·y_t + (1-α)ẑ,   p̂ = α·q_t + (1-α)p̂   ⇒   ŷ = ẑ / p̂',
            code: [
              '# Croston updates z_hat (size) & p_hat (interval) ONLY when y_t > 0',
              'if y[t] > 0:',
              '    z_hat = alpha * y[t] + (1 - alpha) * z_hat',
              '    p_hat = alpha * gap  + (1 - alpha) * p_hat',
              'forecast_rate = z_hat / p_hat',
            ],
            activeLines: [1, 2, 3, 4],
          },
          {
            title: 'SBA Bias Correction (Syntetos-Boylan Approximation)',
            badge: 'Jensen Bias Fix',
            narrative:
              'Syntetos & Boylan proved mathematically that Croston’s ratio E[ẑ / p̂] is positively biased (due to Jensen’s inequality on 1/p̂)! Multiplying Croston’s forecast by (1 − α/2) eliminates this over-stocking bias cleanly.',
            calloutType: 'notice',
            calloutTitle: 'Check Cumulative Bias Telemetry',
            calloutText:
              'Compare Croston vs. SBA below—especially as you raise Smoothing α toward 0.35! SBA trims the upward drift and aligns tightly with the dashed green true rate.',
            formula: 'SBA Forecast: ŷ_SBA = (1 - α / 2) · (ẑ_t / p̂_t)',
            code: [
              '# Syntetos-Boylan Approximation (SBA) removes Croston upward bias',
              'y_hat_sba = (1.0 - alpha / 2.0) * (z_hat / p_hat)',
              '# Standard industrial default for active intermittent SKUs!',
            ],
            activeLines: [1],
          },
          {
            title: 'The Obsolescence Trap & TSB (Teunter-Syntetos-Babai)',
            badge: 'Dead SKU Detector',
            narrative:
              'Toggle "Inject Obsolescence (Zero After t=28)"! Because Croston and SBA ONLY update when y_t > 0, if a product becomes obsolete and stops selling forever, Croston keeps ordering stock FOREVER! TSB fixes this by smoothing Demand Probability d̂_t EVERY single day—so d̂_t smoothly decays to 0!',
            calloutType: 'rule',
            calloutTitle: 'Watch TSB Save Warehouse Cash!',
            calloutText:
              'With Obsolescence ON, compare Croston/SBA (stuck flat above 2.0/day!) against TSB (gracefully dropping toward 0.0 as consecutive zeros pile up).',
            formula: 'TSB: d̂_t = β·𝟙(y_t > 0) + (1-β)·d̂_{t-1}   ⇒   ŷ_TSB = d̂_t · ẑ_t',
            code: [
              'from statsforecast.models import CrostonOptimized, CrostonSBA, TSB',
              '# TSB updates demand probability d_hat EVERY step (even on zeros!)',
              'd_hat = beta * (1.0 if y[t] > 0 else 0.0) + (1.0 - beta) * d_hat',
              'y_hat_tsb = d_hat * z_hat  # Decays cleanly to 0 on obsolete SKUs!',
            ],
            activeLines: [2, 3],
          },
        ],
      },
    ],
  },
  {
    id: 'ch08',
    num: '08',
    title: 'Loss Functions & Metrics',
    lessons: [
      {
        id: 'percentage-volume-metrics',
        title: 'Percentage & Volume Metrics',
        subtitle: 'MAPE, sMAPE, WMAPE & Bias',
        interactive: true,
        orderLabel: 'Lesson 1 of 3',
        steps: [
          {
            title: 'Why Plain MAPE Misleads on Multi-SKU Data',
            badge: 'Zero-Volume Trap',
            narrative:
              'Retail and supply-chain teams love percentage errors, yet plain MAPE weights a slow-moving SKU selling 1 unit/day equally with a flagship SKU selling 1,000 units/day! One tiny +4 unit error on a slow mover can make an accurate portfolio look broken.',
            calloutType: 'notice',
            calloutTitle: 'Compare MAPE vs. WMAPE',
            calloutText:
              'Look at the Portfolio Scorecard below: Flagship SKU is 96% accurate, yet plain MAPE shoots past 100% because of the Slow-Mover SKU—while WMAPE stays honest at ~5%!',
            formula: 'MAPE = (100/n) Σ |y - ŷ| / |y|   vs.   WMAPE = 100 · Σ|y - ŷ| / Σ|y|',
            code: [
              '# Unweighted MAPE treats a 1-unit SKU equal to a 1,000-unit SKU!',
              'mape  = 100 * np.mean(np.abs(y - y_hat) / np.abs(y))',
              '# WMAPE (WAPE) weights every error by actual volume:',
              'wmape = 100 * np.sum(np.abs(y - y_hat)) / np.sum(np.abs(y))',
            ],
            activeLines: [1, 3],
          },
          {
            title: 'The sMAPE "Symmetry" Paradox',
            badge: 'Myth Busted',
            narrative:
              'Symmetric MAPE (sMAPE) was invented to bound errors at 200% and fix MAPE’s asymmetry—yet it is STILL asymmetric! Test y = 100 below: under-forecasting by 50 (ŷ = 50) yields 66.7% sMAPE, while over-forecasting by 50 (ŷ = 150) yields only 40.0%!',
            calloutType: 'rule',
            calloutTitle: 'Why sMAPE Still Biases Forecasts',
            calloutText:
              'Because |ŷ| sits in the denominator (|y| + |ŷ|), guessing HIGH makes the denominator larger and shrinks the penalty. Optimizing sMAPE secretly encourages over-forecasting!',
            formula: 'sMAPE = (100/n) Σ 2|y - ŷ| / (|y| + |ŷ|)  ∈ [0%, 200%]',
            code: [
              '# Symmetric MAPE divides by the average of |y| and |y_hat|',
              'smape = 100 * np.mean(2 * np.abs(y - y_hat) / (np.abs(y) + np.abs(y_hat)))',
              '# y=100, y_hat=50  -> 66.7%  |  y=100, y_hat=150 -> 40.0%!',
            ],
            activeLines: [1, 2],
          },
          {
            title: 'WMAPE (WAPE): Volume-Weighted Reality',
            badge: 'Industry Standard',
            narrative:
              'Weighted MAPE (also called WAPE) sums ALL absolute errors in the numerator and divides by total actual volume in the denominator. It never divides by zero on a quiet SKU day and maps directly to total warehouse error.',
            calloutType: 'notice',
            calloutTitle: 'Zero-Safe & Interpretable',
            calloutText:
              'Toggle "Slow-Mover Zero Day" below! Plain MAPE blows up to ∞ (Div/0!), while WMAPE smoothly counts the missed units against total portfolio volume.',
            formula: 'WMAPE = Σ |y_i - ŷ_i| / Σ |y_i|  =  Σ w_i · APE_i',
            code: [
              '# WMAPE is mathematically identical to volume-weighted APE',
              'wmape = np.sum(np.abs(y_true - y_pred)) / np.sum(np.abs(y_true))',
              '# Handles individual y_i == 0 seamlessly without crashing!',
            ],
            activeLines: [1, 2],
          },
          {
            title: 'Always Pair WMAPE with Weighted Bias',
            badge: 'Executive Safeguard',
            narrative:
              'A 10% WMAPE hides whether you are consistently over-stocking (+10% bias) or consistently stocking out (−10% bias). Always report Weighted Forecast Bias alongside WMAPE on every dashboard!',
            calloutType: 'read',
            calloutTitle: 'Slide Portfolio Bias Below',
            calloutText:
              'Slide Bias from −15% to +15%! Watch how WMAPE stays roughly symmetric on both sides while the Bias badge flips from rose Under-Forecast (Stockout risk) to amber Over-Forecast (Excess inventory).',
            formula: 'Weighted Bias = 100 · Σ (ŷ_i - y_i) / Σ y_i',
            code: [
              '# Positive Bias = Over-forecasting | Negative Bias = Under-forecasting',
              'w_bias = 100 * np.sum(y_pred - y_true) / np.sum(y_true)',
              'dashboard = {"WMAPE%": wmape, "Bias%": w_bias}',
            ],
            activeLines: [1, 2],
          },
          {
            title: 'Percentage Metrics Sandbox',
            badge: 'Interactive Lab',
            narrative:
              'Experiment with the Single-Point sMAPE Paradox tester and the Multi-SKU Portfolio sliders below. See firsthand why supply-chain teams standardize on WMAPE + Weighted Bias.',
            calloutType: 'rule',
            calloutTitle: 'Rule of thumb',
            calloutText:
              'Use WMAPE + Bias for multi-SKU business reporting. Never use plain MAPE when any SKU drops near zero, and watch out for sMAPE’s hidden upward bias.',
            formula: 'Dashboard Duo: WMAPE (Accuracy) + Weighted Bias (Direction)',
            code: [
              '# Complete production percentage scorecard',
              'wmape = 100 * np.sum(np.abs(y - yhat)) / np.sum(y)',
              'bias  = 100 * np.sum(yhat - y) / np.sum(y)',
            ],
            activeLines: [1, 2],
          },
        ],
      },
      {
        id: 'competition-benchmarks',
        title: 'Competition & Scale-Free Benchmarks',
        subtitle: 'MASE, RMSSE (M5) & OWA (M4)',
        interactive: true,
        orderLabel: 'Lesson 2 of 3',
        steps: [
          {
            title: 'Scoring 100,000 Diverse Series Fairly',
            badge: 'Scale-Free Problem',
            narrative:
              'How did the famous M4 (100,000 series) and M5 Walmart (42,840 SKU-stores) competitions rank models across series ranging from 0.2 units/day to 50,000 units/day? Raw RMSE gets hijacked by huge series—so competitions use Scale-Free ratios!',
            calloutType: 'notice',
            calloutTitle: 'Benchmark Arena',
            calloutText:
              'Three models are competing across a mixed portfolio (Smooth High-Vol, Seasonal Retail, and Intermittent Slow-Mover). Switch the active leaderboard metric below to see how rankings shift!',
            formula: 'Scale-Free Error = Test Error / In-Sample Naive Scale',
            code: [
              '# Divide each series error by its own in-sample 1-step naive scale',
              'scale_l1 = np.mean(np.abs(np.diff(y_train)))',
              'scale_l2 = np.mean(np.diff(y_train) ** 2)',
            ],
            activeLines: [1, 2],
          },
          {
            title: 'MASE vs. RMSSE (The M5 Walmart Metric)',
            badge: 'L1 vs. L2 Scale',
            narrative:
              'MASE divides test MAE by in-sample naive MAE (L1). RMSSE—introduced for the M5 competition—divides test MSE by in-sample naive MSE and takes the square root (L2). Why did M5 choose RMSSE over MASE?',
            calloutType: 'rule',
            calloutTitle: 'The Intermittent Zero Trick',
            calloutText:
              'On intermittent series (70% zeros), predicting flat 0 achieves great MASE (median optimal) while starving store shelves! RMSSE uses squared error, forcing winners to predict the true expected MEAN instead of zero.',
            formula: 'RMSSE = √[ (1/h)Σ(y - ŷ)²  /  (1/(T-1))Σ(y_t - y_{t-1})² ]',
            code: [
              '# M5 Competition Metric: Root Mean Squared Scaled Error',
              'mse_test  = np.mean((y_test - y_pred) ** 2)',
              'mse_naive = np.mean(np.diff(y_train) ** 2)',
              'rmsse = np.sqrt(mse_test / mse_naive)  # < 1.0 beats Naive!',
            ],
            activeLines: [1, 2, 3],
          },
          {
            title: 'OWA: The M4 Competition Composite Score',
            badge: 'M4 Benchmark',
            narrative:
              'The M4 competition combined TWO metrics—sMAPE and MASE—relative to a standard benchmark (Naïve2) into one Overall Weighted Average (OWA). An OWA of 0.85 means your model beat the benchmark by 15% overall!',
            calloutType: 'notice',
            calloutTitle: 'Inspect the OWA Gauge Below',
            calloutText:
              'Look at how OWA splits cleanly into Relative sMAPE (50%) + Relative MASE (50%). Any bar sitting LEFT of the amber 1.00 line officially beats the competition benchmark.',
            formula: 'OWA = ½ · ( sMAPE / sMAPE_Naive2  +  MASE / MASE_Naive2 )',
            code: [
              '# M4 Overall Weighted Average (OWA < 1.0 beats Naive2)',
              'rel_smape = model_smape / naive2_smape',
              'rel_mase  = model_mase  / naive2_mase',
              'owa = 0.5 * (rel_smape + rel_mase)',
            ],
            activeLines: [1, 2, 3],
          },
          {
            title: 'Metric Choice Changes Who Wins #1!',
            badge: 'Leaderboard Flip',
            narrative:
              'Click through sMAPE, MASE, RMSSE, and OWA on the Metric Switchboard—and drag the Outlier Spike slider! Watch the #1 Crown flip between the Median-focused model and the Mean-focused Global LightGBM!',
            calloutType: 'rule',
            calloutTitle: 'Critical Takeaway',
            calloutText:
              'There is no universally "best" model independent of your metric. Always align your validation metric with your real business objective BEFORE running model selection.',
            formula: 'Winner(MASE) ≠ Winner(RMSSE)  on skewed / intermittent data!',
            code: [
              '# Always evaluate multiple perspectives before picking a winner',
              'scores = {"sMAPE": smape, "MASE": mase, "RMSSE": rmsse, "OWA": owa}',
              '# Match training loss to the metric that reflects business cost!',
            ],
            activeLines: [1, 2],
          },
        ],
      },
      {
        id: 'training-losses-cost',
        title: 'Training Losses & Business Cost',
        subtitle: 'MSE, MAE, Huber, Tweedie & Asymmetric',
        interactive: true,
        orderLabel: 'Lesson 3 of 3',
        steps: [
          {
            title: 'Your Training Loss Chooses Which Future You Predict',
            badge: 'Statistical Truth',
            narrative:
              'Training a model with MSE (L2) vs. MAE (L1) on the EXACT same dataset produces TWO different forecasts! MSE pulls predictions toward the conditional MEAN, while MAE pulls predictions toward the conditional MEDIAN.',
            calloutType: 'notice',
            calloutTitle: 'Inspect the Loss Curves',
            calloutText:
              'Drag the Residual Probe e = y − ŷ below! Notice how MSE curves steeply upward (parabola) as errors grow, giving huge gradient pull to big spikes, whereas MAE is a straight V with constant slope ±1.',
            formula: 'argmin MSE → E[Y|X] (Mean)   |   argmin MAE → Median(Y|X)',
            code: [
              '# Same LightGBM architecture, totally different predictions:',
              'lgb_mean   = LGBMRegressor(objective="regression")     # MSE -> Mean',
              'lgb_median = LGBMRegressor(objective="regression_l1")  # MAE -> Median',
            ],
            activeLines: [1, 2],
          },
          {
            title: 'Huber Loss: Best of MSE & MAE Combined',
            badge: 'Robust Training',
            narrative:
              'What if you want smooth quadratic gradients near zero (like MSE) WITHOUT letting a single freak outlier wreck your weights (like MAE)? Huber Loss switches seamlessly from quadratic to linear beyond threshold δ!',
            calloutType: 'read',
            calloutTitle: 'Slide Huber δ Below',
            calloutText:
              'Drag δ small (1.0) and Huber hugs MAE’s straight V. Drag δ large (8.0) and Huber hugs MSE’s parabola. Right in the middle (~3.0) it gives smooth, outlier-resistant training!',
            formula: 'L_δ(e) = ½e² if |e| ≤ δ   else   δ(|e| - ½δ)',
            code: [
              '# Smooth near 0, linear (robust) for large outlier errors',
              'lgb_huber = LGBMRegressor(objective="huber", alpha=delta)',
              '# Ideal when data has occasional unflagged promo/sensor spikes',
            ],
            activeLines: [1, 2],
          },
          {
            title: 'The Intermittent Zero-Forecast Trap & Tweedie Loss',
            badge: 'M5 Secret Weapon',
            narrative:
              'Look at the 30-day intermittent retail SKU below: 70% of days sell 0 units, and 30% burst to 8–14 units. Because the median is 0, an MAE-trained model predicts FLAT ZERO forever—causing 100% stockouts!',
            calloutType: 'rule',
            calloutTitle: 'Why Tweedie Dominates Retail',
            calloutText:
              'Switch objective from MAE → Tweedie (p = 1.5)! Tweedie models a Compound Poisson-Gamma process (exact zeros + positive skewed bursts), predicting positive expected demand and slashing stockouts.',
            formula: 'Tweedie: Var(Y) = φ · μ^p   for p ∈ (1, 2)  (Poisson-Gamma)',
            code: [
              '# M5 Winning Objective for zero-inflated positive demand:',
              'lgb_tweedie = LGBMRegressor(',
              '    objective="tweedie", tweedie_variance_power=1.5',
              ')  # Never collapses to 0 like MAE!',
            ],
            activeLines: [1, 2, 3],
          },
          {
            title: 'Asymmetric Business Cost (Stockout vs. Overstock)',
            badge: 'Profit Optimization',
            narrative:
              'In real businesses, errors are rarely symmetric! Losing a customer to a stockout might cost $12/unit (c_under = 12), while holding 1 extra item overnight costs only $3/unit (c_over = 3). Symmetric MSE is leaving money on the table!',
            calloutType: 'notice',
            calloutTitle: 'The Newsvendor Optimal Quantile',
            calloutText:
              'Tilting the loss to match c_under and c_over shifts the optimal forecast straight to quantile q* = c_u / (c_u + c_o) = 12 / 15 = P80—minimizing Total Dollar Cost directly!',
            formula: 'q* = c_under / (c_under + c_over)   (Pinball / Quantile Loss)',
            code: [
              '# Convert business unit economics directly into optimal quantile q*',
              'q_star = c_under / (c_under + c_over)  # e.g., 12 / (12 + 3) = 0.80',
              'lgb_profit = LGBMRegressor(objective="quantile", alpha=q_star)',
            ],
            activeLines: [1, 2],
          },
          {
            title: 'Loss Function & Profit Sandbox',
            badge: 'Interactive Lab',
            narrative:
              'Compare all five training objectives on the intermittent SKU below and adjust Understock Cost vs. Overstock Cost! Watch how Asymmetric / Quantile training bridges directly into Chapter 09: Probabilistic Forecasting.',
            calloutType: 'rule',
            calloutTitle: 'Production Takeaway',
            calloutText:
              'Never default blindly to MSE. Pick Huber for noisy sensors, Tweedie for sparse retail counts, and Quantile/Pinball loss whenever stockout and overstock costs differ!',
            formula: 'Total Cost = Σ [ c_u·max(0, y-ŷ) + c_o·max(0, ŷ-y) ]',
            code: [
              'under_units = np.maximum(0, y_true - y_pred)',
              'over_units  = np.maximum(0, y_pred - y_true)',
              'total_cost  = np.sum(c_under * under_units + c_over * over_units)',
            ],
            activeLines: [0, 1, 2],
          },
        ],
      },
    ],
  },
  {
    id: 'ch09',
    num: '09',
    title: 'Probabilistic Forecasts',
    lessons: [
      {
        id: 'quantiles-pinball',
        title: 'Prediction Intervals & Pinball Loss',
        subtitle: 'Quantile regression (P10, P50, P90)',
        interactive: true,
        orderLabel: 'Lesson 1 of 2',
        steps: [
          {
            title: 'Beyond Point Forecasts: Forecasting Uncertainty',
            badge: 'Probabilistic Shift',
            narrative:
              'A single point forecast (P50 = 54 units) hides risk: is tomorrow’s demand likely between 51–57, or anywhere from 30–80? Probabilistic forecasting outputs full Quantiles (P10, P50, P90) so planners see both the expected path AND the worst-case safety-stock ceiling.',
            calloutType: 'notice',
            calloutTitle: 'Read the Shaded Fan',
            calloutText:
              'The outer cyan ribbon spans P10 to P90 (an 80% Prediction Interval), while the inner band spans P25 to P75 (50%). Green dots landed inside the 80% band; rose dots escaped outside!',
            formula: '80% Prediction Interval = [ ŷ_{0.10},  ŷ_{0.90} ]',
            code: [
              '# Train separate quantile heads for lower, median, and upper bounds',
              'quantiles = [0.10, 0.50, 0.90]',
              'models = {q: LGBMRegressor(objective="quantile", alpha=q).fit(X, y)',
              '          for q in quantiles}',
            ],
            activeLines: [1, 2, 3],
          },
          {
            title: 'Pinball Loss: Tilting the V to Target Any Quantile τ',
            badge: 'Loss Mechanics',
            narrative:
              'How do you train a neural net or LightGBM to predict the exact 90th percentile? Tilt the MAE V-curve! At τ = 0.90, under-forecasting (y > ŷ) is penalized with slope +0.90 while over-forecasting (y < ŷ) costs only −0.10—9× gentler!',
            calloutType: 'read',
            calloutTitle: 'Slide Target Quantile τ Below',
            calloutText:
              'Drag τ from 0.10 → 0.50 → 0.90 and watch BOTH charts move in sync: the Pinball V-curve tilts sharply on the right while the amber ŷ_τ forecast climbs straight up through the fan!',
            formula: 'L_τ(y, ŷ) = max( τ(y - ŷ),  (τ - 1)(y - ŷ) )',
            code: [
              'def pinball_loss(y_true, y_pred, tau=0.90):',
              '    err = y_true - y_pred',
              '    return np.mean(np.maximum(tau * err, (tau - 1.0) * err))',
              '# At tau=0.50 -> exact 0.5 * MAE (Median)!',
            ],
            activeLines: [1, 2],
          },
          {
            title: 'Calibration vs. Sharpness (The Winkler Trade-Off)',
            badge: 'Interval Evaluation',
            narrative:
              'A trivially wide band [−1000, +1000] achieves 100% coverage—yet is totally useless! Good intervals maximize Sharpness (narrow width) subject to honest Calibration (an 80% band should contain ~80% of actuals). The Winkler Score grades both together!',
            calloutType: 'rule',
            calloutTitle: 'Try Over-Confident vs. Wide',
            calloutText:
              'Slide Spread Scale down to 0.5× (Over-Confident): notice Coverage crashes below 50% and the Winkler Score explodes with miss penalties! Now drag it to 1.0× to hit the sweet spot.',
            formula: 'Winkler = (U - L) + (2/α)(L - y)₊ + (2/α)(y - U)₊',
            code: [
              '# Winkler / Interval Score rewards narrow bands & penalizes misses',
              'width = upper - lower',
              'miss_pen = (2 / alpha) * (np.maximum(0, lower - y) + np.maximum(0, y - upper))',
              'winkler_score = np.mean(width + miss_pen)  # Lower is better!',
            ],
            activeLines: [1, 2, 3],
          },
          {
            title: 'The Quantile Crossing Bug & Monotonic Repair',
            badge: 'Production Pitfall',
            narrative:
              'Because P10, P50, and P90 are often trained as three separate tree models, noisy feature pockets can cause P90 to dip BELOW P50—an impossible negative interval width! Look at the pulsing rose crossing zones on the chart.',
            calloutType: 'notice',
            calloutTitle: 'How to Fix Crossing Quantiles',
            calloutText:
              'Toggle "Monotonic Sort Fix" below! Post-hoc sorting (or training joint multi-quantile neural heads / isotonic rearrangement) instantly eliminates every crossing without hurting Pinball loss.',
            formula: 'Valid Order Required: ŷ_{0.10}(t) ≤ ŷ_{0.50}(t) ≤ ŷ_{0.90}(t)',
            code: [
              '# Post-processing rearrangement guarantees non-crossing bands',
              'q_matrix = np.column_stack([p10, p50, p90])',
              'p10_ok, p50_ok, p90_ok = np.sort(q_matrix, axis=1).T',
              'assert np.all((p10_ok <= p50_ok) & (p50_ok <= p90_ok))',
            ],
            activeLines: [1, 2, 3],
          },
          {
            title: 'Probabilistic Forecast Sandbox',
            badge: 'Interactive Lab',
            narrative:
              'Click any holdout day on the fan chart to inspect its exact residual on the Pinball curve, switch between Constant vs. Peak Volatility regimes, and compare Calibration vs. Winkler Score live.',
            calloutType: 'rule',
            calloutTitle: 'Rule of thumb',
            calloutText:
              'Always track BOTH Empirical Coverage (is your 80% interval hitting 75–85%?) AND Winkler / Mean Pinball Loss across all quantiles (CRPS approximation) in production.',
            formula: 'CRPS ≈ (2/K) Σ_k L_{τ_k}(y, ŷ_{τ_k})  (Full Distribution Score)',
            code: [
              '# Evaluate full distribution via average Pinball across quantiles',
              'taus = [0.1, 0.25, 0.5, 0.75, 0.9]',
              'mean_pinball = np.mean([pinball_loss(y, preds[t], t) for t in taus])',
            ],
            activeLines: [1, 2],
          },
        ],
      },
      {
        id: 'conformal-prediction',
        title: 'Conformal Prediction for Time',
        subtitle: 'Distribution-free coverage guarantees',
        interactive: true,
        orderLabel: 'Lesson 2 of 2',
        steps: [
          {
            title: 'When Parametric Gaussian (±z·σ) Intervals Fail',
            badge: 'Normality Trap',
            narrative:
              'Classical formulas assume forecast errors follow a clean Gaussian bell curve (ŷ ± 1.645σ for 90% coverage). On real retail or energy data with skewed heavy-tailed bursts, Gaussian bands are WAY too narrow—dropping empirical coverage far below 90%!',
            calloutType: 'notice',
            calloutTitle: 'Look at the Rose Miss Dots',
            calloutText:
              'On this Heavy-Tailed Spikes dataset, the Parametric 90% band lets sudden demand bursts smash straight through the ceiling, failing its 90% promise!',
            formula: 'Parametric Trap: ŷ_t ± z_{1-α/2} · σ̂   (Assumes Normal ε_t!)',
            code: [
              '# Classical normal interval assumes symmetric bell-shaped residuals',
              'sigma = np.std(y_train - fitted_train)',
              'lower, upper = y_hat - 1.645 * sigma, y_hat + 1.645 * sigma',
              '# Breaks badly on skewed or heavy-tailed real-world demand!',
            ],
            activeLines: [1, 2, 3],
          },
          {
            title: 'Split Conformal: The Purple Calibration Window',
            badge: 'Distribution-Free',
            narrative:
              'Conformal Prediction makes ZERO distribution assumptions! Set aside a chronological Calibration window (purple zone) after training, run your black-box model on it, and measure the absolute non-conformity scores: s_i = |y_i − ŷ_i|.',
            calloutType: 'read',
            calloutTitle: 'Inspect the Sorted Error Bars',
            calloutText:
              'Look at the bottom-left bar chart: every purple bar is a real residual error s_i from the calibration window, sorted from smallest to largest.',
            formula: 'Non-Conformity Score: s_i = |y_i - ŷ_i|   for i ∈ Cal',
            code: [
              '# 1. Chronological 3-way split: Train -> Calibration -> Test',
              'model.fit(X_train, y_train)',
              '# 2. Compute absolute errors on untouched Calibration window',
              'cal_scores = np.abs(y_cal - model.predict(X_cal))',
            ],
            activeLines: [1, 3],
          },
          {
            title: 'Slicing the Exact (1 − α) Empirical Quantile q̂',
            badge: 'Coverage Guarantee',
            narrative:
              'To guarantee 1 − α (e.g. 90%) coverage, simply pick the empirical quantile q̂ = Quantile(cal_scores, ⌈(1−α)(n+1)⌉ / n) and wrap your forecast in ŷ_t ± q̂! Because q̂ is learned directly from actual spikes, coverage snaps right to 90%!',
            calloutType: 'rule',
            calloutTitle: 'Works Around ANY Model!',
            calloutText:
              'Conformal Prediction is completely model-agnostic—you can wrap LightGBM, ARIMA, Prophet, or a Transformer without ever retraining the base model!',
            formula: 'q̂ = Quantile( {s_i},  ⌈(1-α)(n+1)⌉ / n )   ⇒   [ŷ - q̂, ŷ + q̂]',
            code: [
              'n_cal = len(cal_scores)',
              'level = np.ceil((1 - alpha) * (n_cal + 1)) / n_cal',
              'q_hat = np.quantile(cal_scores, min(1.0, level), method="higher")',
              'lower, upper = y_pred - q_hat, y_pred + q_hat',
            ],
            activeLines: [1, 2, 3],
          },
          {
            title: 'Regime Volatility Shift & Adaptive Conformal (ACI)',
            badge: 'Time Series Upgrade',
            narrative:
              'Standard Split Conformal assumes the test set comes from the same distribution as calibration (exchangeability). Inject a sudden 2.4× Volatility Shift in the test window and static q̂ gets overwhelmed! Adaptive Conformal Inference (ACI) fixes this live.',
            calloutType: 'notice',
            calloutTitle: 'Watch the Band Breathe Wider!',
            calloutText:
              'With ACI enabled, every time an actual escapes outside the band (err_t = 1), ACI tightens α_t downward so q̂_{t+1} immediately expands—recovering 90% long-run coverage even under non-stationary drift!',
            formula: 'ACI Update: α_{t+1} = α_t + γ · (α_target - err_t)',
            code: [
              '# Adaptive Conformal Inference (Gibbs & Candes) for drifting series',
              'alpha_t = alpha_target',
              'for t in range(len(y_test)):',
              '    q_t = np.quantile(cal_scores, np.clip(1 - alpha_t, 0, 1))',
              '    err_t = 1.0 if abs(y_test[t] - y_hat[t]) > q_t else 0.0',
              '    alpha_t = alpha_t + gamma * (alpha_target - err_t)',
            ],
            activeLines: [3, 4, 5],
          },
          {
            title: 'Conformal Prediction & ACI Sandbox',
            badge: 'Interactive Lab',
            narrative:
              'Switch between Parametric ±zσ, Split Conformal, and Adaptive Conformal (ACI) across Calm Gaussian, Heavy-Tailed Spikes, and Volatility Shift regimes! Adjust Target Coverage (60%–95%) and ACI learning rate γ to see the dynamic band react.',
            calloutType: 'read',
            calloutTitle: 'Tuning ACI Step Size γ',
            calloutText:
              'Small γ (0.02) adapts slowly and smoothly; large γ (0.18) reacts instantly to regime shocks but oscillates more. In production, γ ≈ 0.05–0.10 is a reliable starting point.',
            formula: 'Long-Run ACI Guarantee: (1/T) Σ err_t → α_target  (Even under drift!)',
            code: [
              '# Production libraries: MAPIE (EnbPI / ACI) & statsforecast ConformalIntervals',
              'from statsforecast.utils import ConformalIntervals',
              'intervals = ConformalIntervals(h=12, n_windows=4)',
            ],
            activeLines: [1, 2],
          },
        ],
      },
    ],
  },
  {
    id: 'ch10',
    num: '10',
    title: 'Deep Learning & Foundation Models',
    lessons: [
      {
        id: 'seq-rnn-tcn',
        title: 'RNNs, LSTMs & Temporal CNNs',
        subtitle: 'Recurrent memory vs. dilated causal convs',
        interactive: true,
        orderLabel: 'Lesson 1 of 4',
        steps: [
          {
            title: 'Vanilla RNNs & The Vanishing Memory Wall',
            badge: 'Recurrence',
            narrative:
              'Recurrent Neural Networks (RNNs) process one timestamp at a time, passing a hidden state h_t forward like a game of telephone. Every step multiplies gradients by weights (< 1), so by lag 12 the memory of last cycle’s surge fades almost to zero!',
            calloutType: 'notice',
            calloutTitle: 'Inspect the Memory Bars',
            calloutText:
              'Drag the Shock Distance slider back to 12 steps ago! Watch the Vanilla RNN signal bar collapse toward 0%, causing its forecast to completely miss the repeating seasonal surge.',
            formula: 'h_t = tanh(W_h · h_{t-1} + W_x · x_t)   ⇒   ∂h_t/∂h_{t-k} ≈ λ^k → 0',
            code: [
              '# Vanilla RNN passes memory sequentially step by step',
              'for t in range(T):',
              '    h = np.tanh(W_h @ h + W_x @ x[t])  # Gradients vanish!',
              'y_hat = W_out @ h',
            ],
            activeLines: [1, 2],
          },
          {
            title: 'LSTMs: The Cell-State Memory Highway',
            badge: 'Gated Memory',
            narrative:
              'Long Short-Term Memory (LSTM) networks add a dedicated conveyor belt—the Cell State C_t—guarded by a Forget Gate f_t ∈ [0, 1]. When f_t ≈ 0.94, important seasonal events ride across dozens of steps almost untouched!',
            calloutType: 'read',
            calloutTitle: 'Slide Forget Gate f_t Below',
            calloutText:
              'Drag Forget Gate f_t from 0.50 up to 0.96! Watch memory retention at lag 12 jump from <1% to >55% and pull the amber LSTM forecast right onto the seasonal peak.',
            formula: 'C_t = f_t ⊙ C_{t-1} + i_t ⊙ C̃_t   (Additive highway!)',
            code: [
              'f_t = sigmoid(W_f @ [h_prev, x_t])   # Forget gate (keep ~0.95)',
              'i_t = sigmoid(W_i @ [h_prev, x_t])   # Input gate',
              'C_t = f_t * C_prev + i_t * cand_t    # Uninterrupted gradient path',
              'h_t = o_t * np.tanh(C_t)',
            ],
            activeLines: [0, 2],
          },
          {
            title: 'Temporal CNNs (TCN): Dilated Causal Convolutions',
            badge: 'Parallel Speed',
            narrative:
              'RNNs and LSTMs are slow to train because step t must wait for step t−1. Temporal Convolutional Networks (TCNs) stack strictly CAUSAL convolutions (zero future peeking!) with exponentially growing dilations d = 1, 2, 4—processing the entire timeline in parallel!',
            calloutType: 'notice',
            calloutTitle: 'Compare Dilations [1,1,1] vs [1,2,4]',
            calloutText:
              'Click the dilation schedule button below! Standard [1,1,1] only sees 7 steps back, while dilated [1,2,4] reaches 15 steps back with the exact same parameter count.',
            formula: 'Receptive Field R = 1 + (k - 1) · Σ_l d_l   (Causal: t - d·j)',
            code: [
              '# Dilated causal 1D convolutions grow receptive field exponentially',
              'for d in [1, 2, 4]:  # Exponential dilations',
              '    x = causal_conv1d(x, kernel_size=3, dilation=d)  # 100% Parallel!',
              '# Zero leakage from t+1, t+2, ... by left-only padding!',
            ],
            activeLines: [1, 2],
          },
          {
            title: 'Sequence Architecture Sandbox',
            badge: 'Interactive Lab',
            narrative:
              'Switch freely between Vanilla RNN, LSTM, and Temporal CNN while moving the historical shock lag! Notice why TCNs (like WaveNet) and DeepAR-style LSTMs became the bridge from classical models into modern deep forecasting.',
            calloutType: 'rule',
            calloutTitle: 'When to Still Use LSTMs / TCNs',
            calloutText:
              'LSTMs (e.g., DeepAR) shine on streaming state updates with probabilistic heads, while TCNs excel on high-frequency sensor streams where parallel GPU throughput matters.',
            formula: 'RNN: Sequential O(L)  |  TCN: Parallel O(1) depth',
            code: [
              '# Modern PyTorch / NeuralForecast TCN & LSTM',
              'from neuralforecast.models import TCN, LSTM',
              'models = [LSTM(h=12, input_size=24), TCN(h=12, dilations=[1,2,4])]',
            ],
            activeLines: [1, 2],
          },
        ],
      },
      {
        id: 'nbeats-nhits-tsmixer',
        title: 'N-BEATS, N-HiTS & TSMixer',
        subtitle: 'Basis stacks, multi-rate pooling & MLP mixing',
        interactive: true,
        orderLabel: 'Lesson 2 of 4',
        steps: [
          {
            title: 'N-BEATS: Pure MLPs & Doubly Residual Backcasting',
            badge: 'Basis Expansion',
            narrative:
              'N-BEATS stunned the M4 competition by beating every statistical and hybrid model using ZERO recurrence and ZERO attention—just MLP blocks! Each block predicts BOTH a Forecast forward AND a Backcast backward, subtracting its backcast so the next stack only models leftover signal.',
            calloutType: 'notice',
            calloutTitle: 'Toggle the Trend & Seasonal Stacks',
            calloutText:
              'Watch the 3-stage pipeline below: Stack 1 peels off the smooth Polynomial Trend (x − Backcast₁), leaving pure oscillating waves for Stack 2’s Fourier Seasonal basis!',
            formula: 'x_{l+1} = x_l - x̂_l (Backcast),    ŷ = Σ_l ŷ_l (Forecast)',
            code: [
              '# N-BEATS Doubly Residual Stack (Interpretable mode)',
              'back_tr, fc_tr = trend_poly_block(x_input)       # Stack 1: Trend',
              'resid = x_input - back_tr                        # Peel off trend!',
              'back_se, fc_se = seasonal_fourier_block(resid)   # Stack 2: Season',
              'y_hat = fc_tr + fc_se                            # Sum forecasts',
            ],
            activeLines: [1, 2, 4],
          },
          {
            title: 'N-HiTS: Multi-Rate Hierarchical Interpolation',
            badge: 'Long-Horizon Speed',
            narrative:
              'Standard N-BEATS struggles at long horizons (H = 36+) because predicting every single future point independently adds variance and huge dense layers. N-HiTS fixes this by MaxPooling inputs at different rates (4×, 2×, 1×) and smoothly interpolating coarse outputs!',
            calloutType: 'read',
            calloutTitle: 'Toggle the 3 Multi-Rate Stacks',
            calloutText:
              'Uncheck Coarse (4×) or Mid (2×) below to see each frequency band’s exact role! Coarse captures slow trend cheaply, Mid captures medium waves, and Fine adds crisp local spikes—at ~5× lower compute!',
            formula: 'Stack l: MaxPool(k_l) → MLP → Expressive Interpolation(r_l)',
            code: [
              '# N-HiTS assigns each stack its own frequency band via pooling!',
              'nhits = NHITS(',
              '    h=24, input_size=48,',
              '    n_pool_kernel_size=[4, 2, 1],  # Coarse -> Mid -> Fine!',
              '    n_freq_downsample=[4, 2, 1]',
              ')',
            ],
            activeLines: [3, 4],
          },
          {
            title: 'TSMixer: All-MLP Time & Feature Mixing',
            badge: 'Multivariate SOTA',
            narrative:
              'N-BEATS and N-HiTS are primarily univariate. Google’s TSMixer handles rich multivariate tables (Demand, Promo, Temp, Price) with astonishing simplicity: alternate a Time-Mixing MLP across rows with a Feature-Mixing MLP across columns!',
            calloutType: 'rule',
            calloutTitle: 'Test Time-Only vs. Time + Feature Mixing',
            calloutText:
              'Toggle Feature-Mixing OFF below: the model sees Demand’s weekly wave but completely misses the Promo + Heatwave surge! Flip Feature-Mixing ON and watch Holdout MAE collapse.',
            formula: 'Z = X + MLP_time(Xᵀ)ᵀ   →   Y = Z + MLP_feature(Z)',
            code: [
              '# TSMixer alternates mixing along Time axis and Channel axis',
              'z = x + mlp_time(norm(x).transpose(1, 2)).transpose(1, 2)',
              'y = z + mlp_feature(norm(z))   # Captures Promo x Temp x Demand!',
              '# Linear O(L) complexity—beats heavy Transformers on multivariate data!',
            ],
            activeLines: [1, 2],
          },
          {
            title: 'Modern MLP Forecasters Sandbox',
            badge: 'Interactive Lab',
            narrative:
              'Compare N-BEATS, N-HiTS, and TSMixer side by side! Notice the unifying lesson of 2020–2024 deep forecasting: inductive bias (basis functions, multi-scale pooling, structured mixing) beats brute-force parameter count.',
            calloutType: 'notice',
            calloutTitle: 'Rule of thumb',
            calloutText:
              'Pick N-HiTS for fast, accurate long-horizon univariate/panel forecasting; pick TSMixer whenever strong cross-channel covariates (prices, weather, promos) drive the target.',
            formula: 'Univariate Multi-Scale: N-HiTS   |   Multivariate: TSMixer',
            code: [
              'from neuralforecast.models import NBEATS, NHITS, TSMixer',
              '# All 3 train in seconds on GPU and rival massive Transformers!',
            ],
            activeLines: [0, 1],
          },
        ],
      },
      {
        id: 'patchtst-itransformer',
        title: 'PatchTST & iTransformer',
        subtitle: 'Patching tokens & inverted cross-variate attention',
        interactive: true,
        orderLabel: 'Lesson 3 of 4',
        steps: [
          {
            title: 'Why Vanilla Point-Wise Transformers Struggled',
            badge: 'The DLinear Wake-Up',
            narrative:
              'Early Time Series Transformers treated every single timestamp y_t as a separate word token. Unlike words in English, a single number like "42.1" carries zero local shape (is it rising or falling?)—and self-attention across L steps costs quadratic O(L²) memory!',
            calloutType: 'notice',
            calloutTitle: 'Click Any Point at P = 1',
            calloutText:
              'With Vanilla point-wise attention (Patch P = 1), there are 48 tokens (2,304 attention pairs!) and attention scatters noisily across unrelated timestamps that merely share the same y-height.',
            formula: 'Point-wise Attention Cost: O(L²)   (48² = 2,304 pairs)',
            code: [
              '# Vanilla Transformer: 1 scalar timestamp = 1 noisy token',
              '# Problem 1: Scalar y_t has no slope/curvature context',
              '# Problem 2: Quadratic O(L^2) explosion for long lookbacks L=512',
            ],
            activeLines: [0, 1, 2],
          },
          {
            title: 'PatchTST: Grouping Time Steps into Semantic Patches',
            badge: 'Breakthrough 1',
            narrative:
              'PatchTST (ICLR 2023) borrows Vision Transformer patching: slice the series into overlapping sub-series Patches of length P with stride S! Each patch captures a mini-wave (peak, ramp, trough) AND slashes token count N ≈ L/S—cutting attention cost by ~S²!',
            calloutType: 'read',
            calloutTitle: 'Click Any Patch Box Below',
            calloutText:
              'Click any glowing patch on the timeline! Notice how the attention arcs lock cleanly onto matching historical wave shapes from 1 and 2 seasons ago while Compute Ops plummet by 19×!',
            formula: 'N_patches = ⌊(L - P) / S⌋ + 2   ⇒   Cost drops by ≈ S²!',
            code: [
              '# PatchTST slices length-L lookback into N rich patch tokens',
              'patches = x.unfold(dimension=-1, size=P, step=S)  # Shape: (N, P)',
              'tokens  = Linear(P, d_model)(patches) + pos_emb',
              'out     = TransformerEncoder(tokens)  # O((L/S)^2) attention!',
            ],
            activeLines: [1, 2, 3],
          },
          {
            title: 'Channel Independence: Less Mixing, Less Overfitting',
            badge: 'Breakthrough 2',
            narrative:
              'PatchTST’s second surprise: Channel Independence! Instead of smashing all variables together at step 0, every channel passes through the SAME shared Transformer weights independently—preventing noisy irrelevant variables from polluting clean targets.',
            calloutType: 'rule',
            calloutTitle: 'Toggle Channel-Mixed Noise Below',
            calloutText:
              'Switch between Channel-Independent and Channel-Mixed with a noisy distractor sensor active! Channel Independence keeps Holdout MAE razor-low by refusing to overfit spurious cross-channel noise.',
            formula: 'Shared Weights f_θ(x^{(c)}) applied independently per channel c',
            code: [
              '# Channel Independence: batch C channels alongside batch size B',
              'x_ci = x.reshape(B * C, L)     # Every channel shares encoder weights',
              'y_ci = patch_tst_encoder(x_ci) # Robust against noisy distractor cols!',
            ],
            activeLines: [1, 2],
          },
          {
            title: 'iTransformer: Inverting the Attention Dimensions',
            badge: 'Cross-Variate SOTA',
            narrative:
              'What when variables ARE tightly coupled (e.g., Grid Load, Temperature, and Solar Generation)? iTransformer (ICLR 2024) flips the Transformer 90°! Each entire variable timeline becomes ONE token—so Self-Attention learns relationships ACROSS variables while Feed-Forward layers learn temporal patterns!',
            calloutType: 'notice',
            calloutTitle: 'Click Any Variable Token Below',
            calloutText:
              'Click "Grid Load", "Temp", or "Solar" in the Inverted Attention view! Watch Grid Load assign strong attention weights to Temperature (0.54) and Solar (0.38) while zeroing out Random Noise.',
            formula: 'Token_c = Embed(x_{1:L}^{(c)})  →  Attn(C × C) across Channels!',
            code: [
              '# iTransformer inverts (Batch, Time, Channels) -> (Batch, Channels, Time)',
              'tokens = Linear(L, d_model)(x.transpose(1, 2))  # 1 token per variable!',
              'tokens = MultiHeadAttn(tokens)  # Learns Load <-> Temp <-> Solar graph',
              'y_hat  = Linear(d_model, H)(tokens).transpose(1, 2)',
            ],
            activeLines: [1, 2, 3],
          },
          {
            title: 'Transformer Architecture Sandbox',
            badge: 'Interactive Lab',
            narrative:
              'Experiment with Patch Length P, Stride S, and switch between Vanilla Transformer, PatchTST, and iTransformer. See how choosing the right tokenization axis (Patches vs. Variables) determines both speed and accuracy.',
            calloutType: 'rule',
            calloutTitle: 'Choosing PatchTST vs. iTransformer',
            calloutText:
              'Use PatchTST when long-range temporal shape dominates (or channels are noisy/independent). Use iTransformer when you have dozens of strongly coupled physical/financial variables!',
            formula: 'Temporal Focus: PatchTST   |   Multivariate Coupling: iTransformer',
            code: [
              'from neuralforecast.models import PatchTST, iTransformer',
              '# Both solve the O(L^2) point-wise Transformer bottleneck cleanly!',
            ],
            activeLines: [0, 1],
          },
        ],
      },
      {
        id: 'ts-foundation-llms',
        title: 'LLM & Foundation Models',
        subtitle: 'LLMTime, Time-LLM, Chronos, TimeGPT & TimesFM',
        interactive: true,
        orderLabel: 'Lesson 4 of 4',
        steps: [
          {
            title: 'LLMTime: Zero-Shot Forecasting via Text Digits',
            badge: 'Text Tokenization',
            narrative:
              'Can a pure text LLM like GPT or Llama forecast numbers with ZERO time-series training? LLMTime (NeurIPS 2023) rescales numbers and inserts spaces between digits ("4 2 3 , 4 8 7 ,") so each digit becomes its own token—turning forecasting into next-token text completion!',
            calloutType: 'notice',
            calloutTitle: 'Inspect the Token Stream Below',
            calloutText:
              'Adjust Sampling Temperature below! Higher temperature generates diverse Monte-Carlo digit rollouts, automatically producing a probabilistic forecast fan—though tokenizing long series is slow and expensive.',
            formula: 'y_t → rescale → "d₁ d₂ d₃ ," → P_LLM(next_digit | prompt)',
            code: [
              '# LLMTime: Convert scaled numbers into space-separated digit tokens',
              'prompt = ", ".join(" ".join(f"{int(v*10)}") for v in y_scaled)',
              '# Prompt: "4 2 3, 4 8 7, 5 5 1, ..." -> Sample N rollouts from LLM!',
              'samples = llm.generate(prompt, temperature=temp, n=20)',
            ],
            activeLines: [1, 3],
          },
          {
            title: 'Time-LLM: Reprogramming Frozen LLMs with Prototypes',
            badge: 'LLM Reprogramming',
            narrative:
              'Text tokens waste context length. Time-LLM (ICLR 2024) keeps a frozen LLM backbone untouched, slices the series into patches, and trains a tiny cross-attention layer that aligns patches to Text Prototypes ("steep rise", "peak", "drop") plus a natural-language Prompt-as-Prefix (PaP)!',
            calloutType: 'read',
            calloutTitle: 'Toggle Prompt-as-Prefix (PaP)',
            calloutText:
              'Click any patch below to inspect its aligned Text Prototypes, and toggle Domain Prompt ON/OFF! Injecting domain context ("Hourly retail load, period=12, promo surge") guides the frozen LLM’s reasoning.',
            formula: 'Patches → CrossAttn(Text Prototypes) + PaP Prompt → Frozen LLM → ŷ',
            code: [
              '# Time-LLM keeps 99% of LLM weights FROZEN!',
              'reprogrammed = CrossAttn(Q=ts_patches, K=text_protos, V=text_protos)',
              'llm_in = concat([embed(domain_prompt_prefix), reprogrammed])',
              'y_hat  = output_proj(frozen_llm(llm_in))',
            ],
            activeLines: [1, 2, 3],
          },
          {
            title: 'Chronos & Chronos-2: Quantizing Time into a Language',
            badge: 'Tokenized TSFM',
            narrative:
              'Rather than hacking a text LLM, Amazon’s Chronos trains a T5 language architecture FROM SCRATCH on billions of real + synthetic (KernelSynth) time series! It mean-scales values and quantizes them into discrete vocabulary bins (e.g., 4,096 tokens) trained with standard Cross-Entropy loss.',
            calloutType: 'notice',
            calloutTitle: 'Adjust Vocabulary Bins Below',
            calloutText:
              'Slide Vocabulary Bins from 16 (blocky staircase quantization) up to 4096 (razor-smooth)! Because Chronos outputs a softmax probability over all bins, it yields calibrated probabilistic samples natively.',
            formula: 'token_t = Quantize( y_t / mean(|y|), B bins )  →  Cross-Entropy',
            code: [
              'from chronos import ChronosPipeline',
              'pipe = ChronosPipeline.from_pretrained("amazon/chronos-t5-small")',
              '# Zero-shot probabilistic trajectories directly from bin softmax!',
              'samples = pipe.predict(context_tensor, prediction_length=12)',
            ],
            activeLines: [1, 3],
          },
          {
            title: 'TimeGPT, TimesFM & Moirai: Pretrained Foundation Giants',
            badge: '100B+ Time Points',
            narrative:
              'Dedicated Time Series Foundation Models—Nixtla’s TimeGPT (API + conformal intervals), Google’s TimesFM (patched decoder-only, 100B+ points), and Salesforce’s Moirai (any-variate masked encoder)—skip text entirely! They ingest raw numeric patches and deliver instant zero-shot forecasts.',
            calloutType: 'rule',
            calloutTitle: 'Slide History Length N (Cold-Start → Rich)',
            calloutText:
              'Drag Available History N down to 14 steps (Cold-Start)! Local SARIMA/GBDT collapses with too few points, while Zero-Shot Foundation Models leverage 100B+ pretrained patterns to crush MAE immediately!',
            formula: 'Zero-Shot: ŷ_{T+1:T+H} = TSFM_pretrained( y_{1:T}, exog )',
            code: [
              '# TimeGPT / TimesFM zero-shot forecasting in 3 lines (no .fit()!)',
              'fc = nixtla_client.forecast(df, h=12, level=[80, 90])  # TimeGPT',
              '# OR Google TimesFM (open-weights patched decoder foundation model):',
              'point_fc, quantiles = tfm.forecast(inputs=[y_context], freq=[0])',
            ],
            activeLines: [1, 3],
          },
          {
            title: 'Foundation Model & LLM Arena (When to Use What)',
            badge: 'Interactive Lab',
            narrative:
              'Switch across all four SOTA paradigms and slide History Length N from 14 (Cold-Start) to 96 (Data-Rich)! Notice a critical production lesson: Foundation Models dominate cold-start & fast prototyping, while Fine-Tuning or Global GBDT shines when you have massive domain-specific covariates.',
            calloutType: 'rule',
            calloutTitle: '2026 Production Playbook',
            calloutText:
              '1. Cold-Start / Fast Zero-Shot Baseline → TimesFM, Chronos-2, or TimeGPT. 2. Heavy Tabular Exogenous Promos & Prices → Global LightGBM / TSMixer or Fine-Tuned TSFM. 3. Domain Text Metadata → Time-LLM style multimodal prompts.',
            formula: 'Cold-Start: Zero-Shot TSFM  |  Rich Covariates: Fine-Tune / GBDT',
            code: [
              '# Always benchmark Zero-Shot TSFM against sNaive AND Global GBDT!',
              'leaderboard = evaluate([sNaive, LightGBM, Chronos2, TimesFM, TimeGPT])',
            ],
            activeLines: [0, 1],
          },
        ],
      },
    ],
  },
  {
    id: 'ch11',
    num: '11',
    title: 'Production Systems',
    lessons: [
      {
        id: 'hierarchical-reconciliation',
        title: 'Hierarchical Reconciliation',
        subtitle: 'SKU → Store → Region coherence',
        interactive: true,
        orderLabel: 'Lesson 1 of 2',
        steps: [
          {
            title: 'The Incoherence Problem: Base Forecasts Don’t Add Up',
            badge: 'Hierarchy Trap',
            narrative:
              'In retail and energy, models are often trained separately at the Total Region level and for individual stores (Store North + Store South). Because each model sees different noise, Store North (62) + Store South (48) = 110 ≠ Regional Forecast (100)—creating an accounting contradiction!',
            calloutType: 'notice',
            calloutTitle: 'Inspect the Coherence Gap',
            calloutText:
              'Look at the red Coherence Gap badge and 4-method scorecard below: independently trained base forecasts disagree every period, causing warehouse allocation and finance budgets to clash.',
            formula: 'Incoherent: ŷ_Region ≠ ŷ_North + ŷ_South',
            code: [
              '# Independent models produce incoherent totals!',
              'y_hat_region = model_region.predict(X)   # e.g. 100',
              'y_hat_stores = model_n.predict(X) + model_s.predict(X)  # 110!',
              'gap = np.abs(y_hat_region - y_hat_stores)  # Accounting bug!',
            ],
            activeLines: [1, 2, 3],
          },
          {
            title: 'Bottom-Up & Top-Down Reconciliation',
            badge: 'Classic Rules',
            narrative:
              'Bottom-Up sums granular store forecasts to define the Region (preserving noisy store detail, but inheriting high bottom-level variance). Top-Down trusts the smooth Regional forecast and splits it by historical store shares p_i (losing local store promos!).',
            calloutType: 'read',
            calloutTitle: 'Inject a Store North Promo Shock',
            calloutText:
              'Slide Store North Shock up to +20 below and switch between Bottom-Up and Top-Down! Notice how Top-Down blindly divides the shock across BOTH stores, whereas Bottom-Up keeps the surge localized to Store North.',
            formula: 'Bottom-Up: ỹ = S · ŷ_bottom   |   Top-Down: ỹ_i = p_i · ŷ_top',
            code: [
              '# Summing matrix S maps bottom stores -> full hierarchy',
              'S = np.array([[1, 1], [1, 0], [0, 1]])  # [Region, North, South]',
              'y_bu = S @ np.array([y_hat_n, y_hat_s]) # 100% coherent!',
            ],
            activeLines: [1, 2],
          },
          {
            title: 'MinT (Minimum Trace) Optimal Reconciliation',
            badge: 'SOTA Reconciliation',
            narrative:
              'Why throw away information from EITHER level? Wickramasuriya & Hyndman’s MinT (Minimum Trace) projects all base forecasts onto the coherent subspace weighted by inverse residual covariance W⁻¹—blending the low-noise Regional macro view with granular Store signals!',
            calloutType: 'rule',
            calloutTitle: 'Best of Both Worlds',
            calloutText:
              'With MinT active, Coherence Gap drops to exact 0.00 AND Portfolio MAE beats both Bottom-Up and Top-Down simultaneously!',
            formula: 'ỹ = S · (Sᵀ W⁻¹ S)⁻¹ Sᵀ W⁻¹ · ŷ_base   (Trace-Optimal)',
            code: [
              'from hierarchicalforecast.methods import BottomUp, TopDown, MinTrace',
              'from hierarchicalforecast.core import HierarchicalReconciliation',
              'reconcilers = [BottomUp(), TopDown(method="forecast_proportions"), MinTrace("wls_struct")]',
              'y_rec = HierarchicalReconciliation(reconcilers=reconcilers).reconcile(Y_hat_df, Y_df, S, tags)',
            ],
            activeLines: [2, 3],
          },
          {
            title: 'Hierarchy Reconciliation Sandbox',
            badge: 'Interactive Lab',
            narrative:
              'Switch across Base (Incoherent), Bottom-Up, Top-Down, and MinT (Optimal) while adjusting Store North’s local demand surge. Verify that every reconciled method achieves 0.00 Coherence Gap while differing in store-level accuracy.',
            calloutType: 'notice',
            calloutTitle: 'Production Tip',
            calloutText:
              'In large retail hierarchies (100k+ SKUs), MinTrace with WLS structural or variance scaling runs in milliseconds and prevents negative reconciled forecasts when paired with non-negative solvers.',
            formula: 'Coherent Subspace: S · b = ỹ  ⇒  Gap = 0.00 guaranteed',
            code: [
              '# Verify exact hierarchical coherence after reconciliation',
              'assert np.allclose(y_rec["Region"], y_rec["North"] + y_rec["South"])',
            ],
            activeLines: [1],
          },
        ],
      },
      {
        id: 'drift-monitoring',
        title: 'Drift Detection & Retraining',
        subtitle: 'Keeping forecasts healthy live',
        interactive: true,
        orderLabel: 'Lesson 2 of 2',
        steps: [
          {
            title: 'Model Decay: Why Good Models Go Stale in Production',
            badge: 'Concept Drift',
            narrative:
              'A forecasting model trained on last quarter’s data assumes the world stays stationary. When a competitor exits, a viral trend hits, or pricing changes (Concept Drift), a static model keeps predicting the old baseline—accumulating massive live errors!',
            calloutType: 'notice',
            calloutTitle: 'Inspect the Red Divergence',
            calloutText:
              'At Day t = 24, actual demand jumps by +24 units. Without monitoring or retraining, the static amber model stays stuck at the old level, exploding live MAE!',
            formula: 'Concept Drift: P_test(y | X) ≠ P_train(y | X)',
            code: [
              '# Static model deployed on Day 0 never adapts to regime shifts',
              'y_pred_live = static_model.predict(X_live)',
              'live_error = y_actual - y_pred_live  # Drifts steadily upward!',
            ],
            activeLines: [1, 2],
          },
          {
            title: 'CUSUM & PSI: Automated Drift Alarms',
            badge: 'Observability',
            narrative:
              'How do you catch drift automatically before finance notices? Track two signals: (1) PSI (Population Stability Index) on input features, and (2) One-sided CUSUM (Cumulative Sum) on standardized forecast residuals—which accumulates small persistent bias until crossing an alarm threshold!',
            calloutType: 'read',
            calloutTitle: 'Adjust Alarm Threshold Below',
            calloutText:
              'Look at the bottom Drift Monitor chart: the purple CUSUM curve climbs rapidly right after Day 24 and pierces the dashed rose threshold—firing an automated Drift Alarm!',
            formula: 'CUSUM_t = max(0, CUSUM_{t-1} + z_t - k)   >   Threshold H',
            code: [
              '# Page-Hinkley / CUSUM residual drift detector',
              'z_t = (y_t - y_hat_t - mu_0) / sigma_0',
              'cusum = max(0.0, cusum + abs(z_t) - 0.5)',
              'if cusum > threshold_H: trigger_retraining_pipeline()',
            ],
            activeLines: [1, 2, 3],
          },
          {
            title: 'Event-Driven Retraining vs. Blind Calendar Schedules',
            badge: 'MLOps Pipeline',
            narrative:
              'Retraining every single day wastes compute and risks overfitting transient noise; retraining only once a quarter leaves you blind for 90 days. Combining a scheduled cadence WITH a CUSUM drift trigger adapts within 2–3 days of a real regime shock!',
            calloutType: 'rule',
            calloutTitle: 'Toggle Auto-Retrain ON Below',
            calloutText:
              'Turn Auto-Retrain ON! The moment CUSUM crosses the threshold, a green Retrain Event fires, updates the model on the recent window, and snaps the forecast back onto reality.',
            formula: 'Hybrid MLOps: Scheduled Cadence + Drift-Triggered Hotfix',
            code: [
              '# Automated retraining loop with champion/challenger validation',
              'if drift_alarm or days_since_train >= 14:',
              '    challenger = fit_model(recent_window)',
              '    if cv_mase(challenger) < cv_mase(champion): promote(challenger)',
            ],
            activeLines: [1, 2, 3],
          },
          {
            title: 'Production Monitoring Sandbox',
            badge: 'Interactive Lab',
            narrative:
              'Test Stable Regime, Gradual Trend Drift, and Sudden Demand Shock while tuning the CUSUM Alarm Threshold and toggling Auto-Retraining. Notice how setting Threshold too low causes false-alarm retrains on normal noise!',
            calloutType: 'rule',
            calloutTitle: 'Course Finale Takeaway',
            calloutText:
              'Congratulations—you have completed all 11 chapters of TimeSeries Lab! From raw decomposition to Foundation Models and live drift monitoring, you now have the full end-to-end toolkit to build resilient forecasting systems.',
            formula: 'Observe (PSI/CUSUM) → Validate (Rolling CV) → Retrain Safely',
            code: [
              '# End-to-end production loop complete!',
              'monitor_and_retrain(stream, threshold=H, auto_retrain=True)',
            ],
            activeLines: [1],
          },
        ],
      },
      {
        id: 'ensembling-combination',
        title: 'Ensembling & Forecast Combination',
        subtitle: 'Why blending diverse models wins M-competitions',
        interactive: true,
        orderLabel: 'Lesson 3 of 3',
        steps: [
          {
            title: 'The Single-Model Ceiling: Every Family Has Blind Spots',
            badge: 'Model Diversity',
            narrative:
              'Across M3, M4, and M5 forecasting competitions, a single model rarely won #1. Why? AutoETS is rock-solid on smooth seasonal waves but sluggish on promo spikes; LightGBM nails promo surges but jitters on quiet troughs; TimesFM transfers clean shape with slight drift bias.',
            calloutType: 'notice',
            calloutTitle: 'Inspect the 3 Champion Families',
            calloutText:
              'Look at the faint colored dashed lines below: each specialist beats the others on different days—meaning their forecast errors are partially UNCORRELATED!',
            formula: 'Var(½(e_A + e_B)) = ¼(σ_A² + σ_B² + 2·ρ·σ_A·σ_B)',
            code: [
              '# Three genuinely diverse forecasting families:',
              'fc_ets    = auto_ets.predict(H)     # Statistical state-space',
              'fc_lgbm   = global_lgbm.predict(H)  # Tabular GBDT trees',
              'fc_timesfm = timesfm.predict(H)     # Zero-shot foundation model',
            ],
            activeLines: [1, 2, 3],
          },
          {
            title: 'Simple Average: The Surprising Power of 1/N Blending',
            badge: 'Error Cancellation',
            narrative:
              'Simply averaging all three forecasts equally (⅓ ETS + ⅓ LightGBM + ⅓ TimesFM) cancels opposing positive and negative errors! Look at the leaderboard below: the Simple Average beats EVERY single individual model simultaneously!',
            calloutType: 'rule',
            calloutTitle: 'The Forecast Combination Puzzle',
            calloutText:
              'Simple equal-weight averages are notoriously hard to beat because estimated weights carry estimation variance—making 1/N blending an unbeatable first ensemble baseline.',
            formula: 'ŷ_Simple = (1/M) Σ_{m=1}^M ŷ^{(m)}   (Zero extra parameters!)',
            code: [
              '# Equal-weight forecast combination (surprisingly strong baseline!)',
              'fc_simple = (fc_ets + fc_lgbm + fc_timesfm) / 3.0',
              '# Opposing errors cancel -> Ensemble MAE < Best Single MAE!',
            ],
            activeLines: [1, 2],
          },
          {
            title: 'Inverse-RMSE Weighting & Constrained Stacking',
            badge: 'Performance Weighting',
            narrative:
              'When one family is clearly stronger on validation CV, Inverse-RMSE weighting (w_m ∝ 1 / RMSE_m²) gives sharper models more vote while still harvesting error cancellation from the runner-ups—constrained to w_m ≥ 0 and Σ w_m = 1.',
            calloutType: 'read',
            calloutTitle: 'Why Diversity Beats Raw Clones',
            calloutText:
              'Drag the Error Diversity slider below down to 0% (3 identical clones): Diversity Gain collapses to 0%! Drag it back up to 100% and watch the Ensemble crush every single model!',
            formula: 'w_m = (1 / MSE_m) / Σ_k (1 / MSE_k),    Σ w_m = 1,  w_m ≥ 0',
            code: [
              '# Weight models inversely by out-of-fold validation MSE',
              'inv_mse = np.array([1 / mse_ets, 1 / mse_lgbm, 1 / mse_tfm])',
              'weights = inv_mse / inv_mse.sum()  # Convex combination (sum = 1)',
              'fc_ens  = weights[0]*fc_ets + weights[1]*fc_lgbm + weights[2]*fc_tfm',
            ],
            activeLines: [1, 2, 3],
          },
          {
            title: 'Ensemble Blender Sandbox',
            badge: 'Interactive Lab',
            narrative:
              'Switch between Single Best, Simple Average, Inverse-RMSE, and Custom Manual Weights! Try beating Inverse-RMSE by tuning the 3 sliders manually—and remember: always fit ensemble weights on chronological Out-of-Fold CV predictions, NEVER on training data!',
            calloutType: 'rule',
            calloutTitle: 'Course Mastery Complete!',
            calloutText:
              'Ensembling diverse families (Classical + GBDT + Foundation Model) + MinT Reconciliation + Conformal Intervals + CUSUM Drift Monitoring is the complete gold-standard architecture of modern production forecasting.',
            formula: 'Gold Stack: Diverse Ensemble → MinT → Conformal → CUSUM',
            code: [
              '# Never fit stacking weights on in-sample predictions (overfits trees!)',
              '# Always optimize convex weights on rolling out-of-fold CV errors:',
              'best_w = minimize_mae_simplex(oof_preds, y_oof)',
            ],
            activeLines: [1, 2],
          },
        ],
      },
    ],
  },
];

// Helper to find lesson + chapter metadata by ID
function findLessonById(lessonId) {
  for (const ch of CURRICULUM) {
    for (const l of ch.lessons) {
      if (l.id === lessonId) return { chapter: ch, lesson: l };
    }
  }
  return { chapter: CURRICULUM[0], lesson: CURRICULUM[0].lessons[0] };
}

const ALL_LESSONS = CURRICULUM.flatMap((ch) =>
  ch.lessons.map((l) => ({ ...l, chapterNum: ch.num, chapterTitle: ch.title }))
);
const INTERACTIVE_LESSONS = ALL_LESSONS.filter((l) => l.interactive);

// ============================================================================
// 3. SHARED SVG HELPERS
// ============================================================================

function toSvgPath(points, xScale, yScale) {
  if (!points.length) return '';
  return points
    .map((p, i) => `${i === 0 ? 'M' : 'L'} ${xScale(p.x).toFixed(2)} ${yScale(p.y).toFixed(2)}`)
    .join(' ');
}

function getMinMax(arrays, padRatio = 0.12) {
  let min = Infinity;
  let max = -Infinity;
  for (const arr of arrays) {
    for (const v of arr) {
      if (Number.isFinite(v)) {
        if (v < min) min = v;
        if (v > max) max = v;
      }
    }
  }
  if (!Number.isFinite(min) || !Number.isFinite(max)) return { min: -1, max: 1 };
  const span = max - min || 1;
  return { min: min - span * padRatio, max: max + span * padRatio };
}

// ============================================================================
// 4. INTERACTIVE VISUAL STAGE COMPONENTS (5 LESSONS)
// ============================================================================

// --- LESSON 1: DECOMPOSITION ---
function DecompositionStage({ stepIndex, onTelemetry }) {
  const [slope, setSlope] = useState(0.55);
  const [amp, setAmp] = useState(9);
  const [period, setPeriod] = useState(12);
  const [noiseStd, setNoiseStd] = useState(2.2);
  const [mode, setMode] = useState('additive');

  // Sync mode smoothly when user enters Step 4 (Additive vs Multiplicative)
  useEffect(() => {
    if (stepIndex === 4) {
      setMode('multiplicative');
    } else if (stepIndex === 0) {
      setMode('additive');
    }
  }, [stepIndex]);

  const data = useMemo(() => {
    const n = 60;
    const trend = [];
    const seasonal = [];
    const noise = [];
    const raw = [];

    for (let t = 0; t < n; t++) {
      const tr = 22 + slope * t;
      const sWave = Math.sin((2 * Math.PI * t) / period);
      const eps = BASE_NOISE_60[t] * noiseStd;
      let seasVal, yVal;
      if (mode === 'additive') {
        seasVal = amp * sWave;
        yVal = tr + seasVal + eps;
      } else {
        // Multiplicative: seasonal swing scales with trend level
        const pct = (amp / 30) * sWave;
        seasVal = tr * pct;
        yVal = tr * (1 + pct) + eps * (tr / 35);
      }
      trend.push(tr);
      seasonal.push(seasVal);
      noise.push(yVal - tr - seasVal);
      raw.push(yVal);
    }

    const varResid = variance(noise);
    const varTrendPlusResid = variance(trend.map((v, i) => v + noise[i]));
    const varSeasPlusResid = variance(seasonal.map((v, i) => v + noise[i]));
    const fT = Math.max(0, 1 - varResid / Math.max(1e-6, varTrendPlusResid));
    const fS = Math.max(0, 1 - varResid / Math.max(1e-6, varSeasPlusResid));

    return { n, trend, seasonal, noise, raw, meanY: mean(raw), varY: variance(raw), fT, fS };
  }, [slope, amp, period, noiseStd, mode]);

  useEffect(() => {
    onTelemetry([
      { label: 'Mean (ȳ)', value: data.meanY.toFixed(1), accent: 'text-cyan-400' },
      { label: 'Variance (σ²)', value: data.varY.toFixed(1), accent: 'text-slate-200' },
      { label: 'Trend Strength F_T', value: data.fT.toFixed(2), accent: 'text-amber-400' },
      { label: 'Seasonal Strength F_S', value: data.fS.toFixed(2), accent: 'text-emerald-400' },
    ]);
  }, [data, onTelemetry]);

  const W = 680;
  const H = 260;
  const pad = { l: 42, r: 18, t: 18, b: 28 };
  const xScale = (t) => pad.l + (t / (data.n - 1)) * (W - pad.l - pad.r);
  const { min, max } = getMinMax([data.raw, data.trend]);
  const yScale = (v) => H - pad.b - ((v - min) / (max - min)) * (H - pad.t - pad.b);

  const showTrend = stepIndex >= 1;
  const showSeasonal = stepIndex >= 2;
  const showNoise = stepIndex >= 3;

  const rawPts = data.raw.map((y, x) => ({ x, y }));
  const trendPts = data.trend.map((y, x) => ({ x, y }));
  const tsPts = data.trend.map((tr, x) => ({ x, y: tr + data.seasonal[x] }));

  return (
    <div className="space-y-4">
      {/* Legend Bar */}
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs font-mono">
        <div className="flex flex-wrap items-center gap-4">
          <span className="flex items-center gap-1.5 text-cyan-300">
            <span className="w-3 h-0.5 bg-cyan-400 inline-block" /> Raw y(t)
          </span>
          {showTrend && (
            <span className="flex items-center gap-1.5 text-amber-300">
              <span className="w-3 h-0.5 bg-amber-400 inline-block" /> Trend T(t)
            </span>
          )}
          {showSeasonal && (
            <span className="flex items-center gap-1.5 text-emerald-300">
              <span className="w-3 h-0.5 bg-emerald-400 inline-block" /> T(t) + S(t)
            </span>
          )}
          {showNoise && (
            <span className="flex items-center gap-1.5 text-rose-300">
              <span className="w-2 h-2 rounded-full bg-rose-400 inline-block" /> Noise ε(t)
            </span>
          )}
        </div>
        <span className="px-2 py-0.5 rounded bg-slate-800 border border-slate-700 text-slate-300">
          Mode: <strong className="text-cyan-400">{mode === 'additive' ? 'Additive' : 'Multiplicative'}</strong>
        </span>
      </div>

      {/* Main SVG Chart */}
      <div className="bg-[#0B0F17] border border-slate-800 rounded-xl p-2">
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto overflow-visible">
          {[0, 0.25, 0.5, 0.75, 1].map((r, i) => {
            const yPos = pad.t + r * (H - pad.t - pad.b);
            const val = max - r * (max - min);
            return (
              <g key={i}>
                <line x1={pad.l} y1={yPos} x2={W - pad.r} y2={yPos} stroke="#1F2937" strokeDasharray="3 3" />
                <text x={pad.l - 6} y={yPos + 3} textAnchor="end" className="fill-slate-500 text-[10px] font-mono">
                  {val.toFixed(0)}
                </text>
              </g>
            );
          })}

          {/* Residual vertical sticks in step >= 3 */}
          {showNoise &&
            data.raw.map((yVal, i) => {
              const modelVal = data.trend[i] + data.seasonal[i];
              return (
                <line
                  key={`res-${i}`}
                  x1={xScale(i)}
                  y1={yScale(modelVal)}
                  x2={xScale(i)}
                  y2={yScale(yVal)}
                  stroke="#F43F5E"
                  strokeWidth="1.5"
                  opacity="0.7"
                />
              );
            })}

          {/* Trend + Seasonal curve */}
          {showSeasonal && (
            <path
              d={toSvgPath(tsPts, xScale, yScale)}
              fill="none"
              stroke="#10B981"
              strokeWidth="2"
              strokeDasharray="4 3"
              opacity="0.9"
            />
          )}

          {/* Trend curve */}
          {showTrend && (
            <path d={toSvgPath(trendPts, xScale, yScale)} fill="none" stroke="#F59E0B" strokeWidth="2.5" />
          )}

          {/* Raw observed series */}
          <path
            d={toSvgPath(rawPts, xScale, yScale)}
            fill="none"
            stroke="#22D3EE"
            strokeWidth={showSeasonal ? '1.8' : '2.4'}
            opacity={showNoise ? '0.85' : '1'}
          />

          {/* X-axis labels */}
          {[0, 12, 24, 36, 48, 59].map((t) => (
            <text
              key={t}
              x={xScale(t)}
              y={H - 6}
              textAnchor="middle"
              className="fill-slate-500 text-[10px] font-mono"
            >
              t={t}
            </text>
          ))}
        </svg>
      </div>

      {/* Interactive Controls */}
      <div className="bg-[#0F1623] border border-slate-800 rounded-xl p-3.5 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <span className="text-xs font-mono uppercase tracking-wider text-slate-400 flex items-center gap-1.5">
            <Sliders className="w-3.5 h-3.5 text-cyan-400" /> Try it yourself
          </span>
          <div className="inline-flex rounded-lg bg-slate-900 p-0.5 border border-slate-700 text-xs font-mono">
            <button
              onClick={() => setMode('additive')}
              className={`px-2.5 py-1 rounded-md transition ${
                mode === 'additive' ? 'bg-cyan-500/20 text-cyan-300 border border-cyan-500/40' : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              Additive (T+S+ε)
            </button>
            <button
              onClick={() => setMode('multiplicative')}
              className={`px-2.5 py-1 rounded-md transition ${
                mode === 'multiplicative' ? 'bg-amber-500/20 text-amber-300 border border-amber-500/40' : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              Multiplicative (T×S×ε)
            </button>
          </div>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3 text-xs font-mono">
          <label className="space-y-1">
            <div className="flex justify-between text-slate-400">
              <span>Trend Slope</span>
              <span className="text-amber-400">{slope.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min="-0.5"
              max="1.4"
              step="0.05"
              value={slope}
              onChange={(e) => setSlope(parseFloat(e.target.value))}
              className="w-full accent-amber-400"
            />
          </label>
          <label className="space-y-1">
            <div className="flex justify-between text-slate-400">
              <span>Seasonal Amp</span>
              <span className="text-emerald-400">{amp.toFixed(0)}</span>
            </div>
            <input
              type="range"
              min="0"
              max="18"
              step="1"
              value={amp}
              onChange={(e) => setAmp(parseFloat(e.target.value))}
              className="w-full accent-emerald-400"
            />
          </label>
          <label className="space-y-1">
            <div className="flex justify-between text-slate-400">
              <span>Period P</span>
              <span className="text-cyan-400">{period}</span>
            </div>
            <input
              type="range"
              min="4"
              max="24"
              step="2"
              value={period}
              onChange={(e) => setPeriod(parseInt(e.target.value, 10))}
              className="w-full accent-cyan-400"
            />
          </label>
          <label className="space-y-1">
            <div className="flex justify-between text-slate-400">
              <span>Noise σ</span>
              <span className="text-rose-400">{noiseStd.toFixed(1)}</span>
            </div>
            <input
              type="range"
              min="0"
              max="8"
              step="0.2"
              value={noiseStd}
              onChange={(e) => setNoiseStd(parseFloat(e.target.value))}
              className="w-full accent-rose-400"
            />
          </label>
        </div>
      </div>
    </div>
  );
}

// --- LESSON 1.2: RESAMPLING & FREQUENCIES ---
function ResamplingStage({ stepIndex, onTelemetry }) {
  const [bucketStep, setBucketStep] = useState(1);
  const [aggRule, setAggRule] = useState('mean');
  const [upsampleMode, setUpsampleMode] = useState('none');

  useEffect(() => {
    if (stepIndex === 0) {
      setBucketStep(1);
      setUpsampleMode('none');
    } else if (stepIndex === 1) {
      setBucketStep(8);
      setAggRule('mean');
      setUpsampleMode('none');
    } else if (stepIndex === 2) {
      setBucketStep(24);
      setAggRule('mean');
      setUpsampleMode('none');
    } else if (stepIndex === 3) {
      setBucketStep(16);
      setUpsampleMode('ffill');
    }
  }, [stepIndex]);

  const sim = useMemo(() => {
    const N = 96;
    const eps = generateNormalNoise(N, 112);
    const raw = Array.from({ length: N }, (_, i) => {
      const daily = 38 + 14 * Math.sin((2 * Math.PI * i) / 96 - 1.1) + 7 * Math.sin((2 * Math.PI * i) / 24);
      const spike = i === 44 || i === 45 || i === 72 ? 26 : 0;
      return Math.max(4, daily + spike + 2.2 * eps[i]);
    });

    const buckets = [];
    for (let start = 0; start < N; start += bucketStep) {
      const slice = raw.slice(start, Math.min(N, start + bucketStep));
      const sorted = [...slice].sort((a, b) => a - b);
      let val = mean(slice);
      if (aggRule === 'sum') val = slice.reduce((a, b) => a + b, 0) / Math.max(1, bucketStep / 2);
      else if (aggRule === 'max') val = Math.max(...slice);
      else if (aggRule === 'median') val = sorted[Math.floor(sorted.length / 2)];
      buckets.push({ start, end: Math.min(N - 1, start + bucketStep - 1), mid: start + (slice.length - 1) / 2, val });
    }

    const upsampled = Array.from({ length: N }, (_, i) => {
      const bIdx = Math.min(buckets.length - 1, Math.floor(i / bucketStep));
      if (upsampleMode === 'ffill' || bIdx >= buckets.length - 1) return buckets[bIdx].val;
      const frac = (i % bucketStep) / bucketStep;
      return buckets[bIdx].val * (1 - frac) + buckets[bIdx + 1].val * frac;
    });

    const varRetained = Math.min(100, (variance(buckets.map((b) => b.val)) / Math.max(1e-6, variance(raw))) * 100);
    return { N, raw, buckets, upsampled, varRetained };
  }, [bucketStep, aggRule, upsampleMode]);

  useEffect(() => {
    const labelMap = { 1: '15 min (Native)', 4: '1 hour', 8: '2 hours', 16: '4 hours', 24: '6 hours (Coarse)' };
    onTelemetry([
      { label: 'Grid Cadence', value: labelMap[bucketStep] || `${bucketStep * 15}m`, accent: 'text-cyan-400' },
      { label: 'Output Points', value: `${sim.buckets.length} / 96`, accent: 'text-slate-200' },
      {
        label: 'Variance Retained',
        value: `${sim.varRetained.toFixed(0)}%`,
        accent: sim.varRetained >= 55 ? 'text-emerald-400' : 'text-rose-400',
      },
      { label: 'Rule', value: upsampleMode !== 'none' ? `Up: ${upsampleMode}` : `Down: ${aggRule.toUpperCase()}`, accent: 'text-amber-400' },
    ]);
  }, [sim, bucketStep, aggRule, upsampleMode, onTelemetry]);

  const mm = getMinMax([sim.raw, sim.buckets.map((b) => b.val)], 0.12);
  const xS = (i) => 34 + (i / 95) * 626;
  const yS = (v) => 176 - ((v - mm.min) / (mm.max - mm.min)) * 152;

  return (
    <div className="space-y-3.5">
      <div className="bg-[#0B0F17] border border-slate-800 rounded-xl p-2">
        <svg viewBox="0 0 680 198" className="w-full h-auto">
          {bucketStep > 1 &&
            sim.buckets.map((b, i) => (
              <rect
                key={i}
                x={xS(b.start)}
                y="18"
                width={Math.max(4, xS(b.end) - xS(b.start))}
                height="158"
                fill={i % 2 === 0 ? '#22D3EE' : '#0F172A'}
                opacity={i % 2 === 0 ? '0.07' : '0.25'}
              />
            ))}
          <path d={toSvgPath(sim.raw.map((y, x) => ({ x, y })), xS, yS)} fill="none" stroke="#64748B" strokeWidth="1.5" />
          {upsampleMode !== 'none' ? (
            <path d={toSvgPath(sim.upsampled.map((y, x) => ({ x, y })), xS, yS)} fill="none" stroke="#F59E0B" strokeWidth="2.4" />
          ) : (
            <path d={toSvgPath(sim.buckets.map((b) => ({ x: b.mid, y: b.val })), xS, yS)} fill="none" stroke="#22D3EE" strokeWidth="2.4" />
          )}
          {sim.buckets.map((b, i) => (
            <circle key={i} cx={xS(b.mid)} cy={yS(b.val)} r={bucketStep === 1 ? '2' : '3.8'} fill="#F59E0B" />
          ))}
          {[0, 24, 48, 72, 95].map((t) => (
            <text key={t} x={xS(t)} y="192" textAnchor="middle" className="fill-slate-500 text-[10px] font-mono">
              {Math.round((t * 24) / 96)}h
            </text>
          ))}
        </svg>
      </div>

      <div className="bg-[#0F1623] border border-slate-800 rounded-xl p-3.5 space-y-3 text-xs font-mono">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap gap-1.5">
            {[
              { s: 1, l: '15m (Raw)' },
              { s: 4, l: '1h' },
              { s: 8, l: '2h' },
              { s: 24, l: '6h (Alias!)' },
            ].map((b) => (
              <button
                key={b.s}
                onClick={() => {
                  setBucketStep(b.s);
                  setUpsampleMode('none');
                }}
                className={`px-2.5 py-1 rounded border ${
                  bucketStep === b.s && upsampleMode === 'none'
                    ? 'bg-cyan-500/20 border-cyan-400/60 text-cyan-200 font-bold'
                    : 'bg-slate-900 border-slate-700 text-slate-400'
                }`}
              >
                {b.l}
              </button>
            ))}
          </div>
          <div className="flex flex-wrap gap-1.5">
            {['mean', 'sum', 'max', 'median'].map((r) => (
              <button
                key={r}
                onClick={() => setAggRule(r)}
                className={`px-2 py-1 rounded border uppercase ${
                  aggRule === r ? 'bg-amber-500/20 border-amber-400/60 text-amber-200 font-bold' : 'bg-slate-900 border-slate-700 text-slate-400'
                }`}
              >
                {r}
              </button>
            ))}
          </div>
        </div>
        <div className="flex flex-wrap items-center gap-2 pt-1 border-t border-slate-800">
          <span className="text-slate-400">Upsample 4h → 15m:</span>
          {[
            { id: 'none', l: 'Off' },
            { id: 'ffill', l: 'Forward-Fill (Causal)' },
            { id: 'linear', l: 'Linear Interp' },
          ].map((u) => (
            <button
              key={u.id}
              onClick={() => {
                setUpsampleMode(u.id);
                if (u.id !== 'none') setBucketStep(16);
              }}
              className={`px-2.5 py-1 rounded border ${
                upsampleMode === u.id ? 'bg-emerald-500/20 border-emerald-400/60 text-emerald-200 font-bold' : 'bg-slate-900 border-slate-700 text-slate-400'
              }`}
            >
              {u.l}
            </button>
          ))}
        </div>
      </div>
    </div>
  );
}

// --- LESSON 1.3: MISSING VALUES & OUTLIERS ---
function MissingOutliersStage({ stepIndex, onTelemetry }) {
  const [missingSet, setMissingSet] = useState(() => new Set([14, 15, 16, 17, 18]));
  const [imputeMode, setImputeMode] = useState('none');
  const [zThresh, setZThresh] = useState(6.0);

  useEffect(() => {
    if (stepIndex === 0) {
      setImputeMode('none');
      setZThresh(6.0);
    } else if (stepIndex === 1) {
      setImputeMode('locf');
      setZThresh(6.0);
    } else if (stepIndex === 2) {
      setImputeMode('seasonal');
      setZThresh(6.0);
    } else if (stepIndex === 3) {
      setImputeMode('seasonal');
      setZThresh(2.8);
    }
  }, [stepIndex]);

  const sim = useMemo(() => {
    const N = 36;
    const P = 12;
    const truth = Array.from({ length: N }, (_, t) => 45 + 0.35 * t + 14 * Math.sin((2 * Math.PI * t) / P));
    const observed = truth.map((v, t) => {
      if (t === 8) return v + 34;
      if (t === 27) return v - 30;
      return v + 1.1 * BASE_NOISE_48[t];
    });

    const imputed = observed.map((v, t) => {
      if (!missingSet.has(t)) return v;
      if (imputeMode === 'none') return null;
      if (imputeMode === 'locf') {
        for (let k = t - 1; k >= 0; k--) if (!missingSet.has(k)) return observed[k];
        return observed[0];
      }
      if (imputeMode === 'linear') {
        let l = t - 1;
        while (l >= 0 && missingSet.has(l)) l--;
        let r = t + 1;
        while (r < N && missingSet.has(r)) r++;
        const lv = l >= 0 ? observed[l] : observed[r];
        const rv = r < N ? observed[r] : lv;
        return lv + ((t - l) / Math.max(1, r - l)) * (rv - lv);
      }
      return t - P >= 0 && !missingSet.has(t - P) ? observed[t - P] + 0.35 * P : truth[t];
    });

    let spikesFixed = 0;
    const cleaned = imputed.map((v, t) => {
      if (v === null) return null;
      const win = [];
      for (let k = Math.max(0, t - 4); k <= Math.min(N - 1, t + 4); k++) {
        if (imputed[k] !== null) win.push(imputed[k]);
      }
      win.sort((a, b) => a - b);
      const med = win[Math.floor(win.length / 2)] ?? v;
      const devs = win.map((x) => Math.abs(x - med)).sort((a, b) => a - b);
      const mad = Math.max(1.2, devs[Math.floor(devs.length / 2)] ?? 1.5);
      if (Math.abs(v - med) / (1.4826 * mad) > zThresh) {
        spikesFixed++;
        return med;
      }
      return v;
    });

    const gapErrs = [...missingSet].map((idx) => (cleaned[idx] !== null ? Math.abs(cleaned[idx] - truth[idx]) : 15));
    const imputeMae = gapErrs.length ? mean(gapErrs) : 0;
    return { N, truth, observed, cleaned, spikesFixed, imputeMae };
  }, [missingSet, imputeMode, zThresh]);

  useEffect(() => {
    onTelemetry([
      { label: 'Missing Holes', value: `${missingSet.size} pts`, accent: missingSet.size > 0 ? 'text-rose-400' : 'text-emerald-400' },
      { label: 'Imputation MAE', value: imputeMode === 'none' ? 'NaN!' : sim.imputeMae.toFixed(2), accent: sim.imputeMae < 2.5 && imputeMode !== 'none' ? 'text-emerald-400' : 'text-amber-400' },
      { label: 'Spikes Repaired', value: `${sim.spikesFixed}`, accent: sim.spikesFixed === 2 ? 'text-emerald-400' : 'text-cyan-400' },
      { label: 'Z-Threshold', value: `${zThresh.toFixed(1)}σ`, accent: 'text-slate-200' },
    ]);
  }, [sim, missingSet.size, imputeMode, zThresh, onTelemetry]);

  const toggleHole = (t) => {
    setMissingSet((prev) => {
      const next = new Set(prev);
      if (next.has(t)) next.delete(t);
      else next.add(t);
      return next;
    });
  };

  const mm = getMinMax([sim.truth, sim.observed], 0.1);
  const xS = (t) => 34 + (t / 35) * 626;
  const yS = (v) => 176 - ((v - mm.min) / (mm.max - mm.min)) * 152;

  return (
    <div className="space-y-3.5">
      <div className="bg-[#0B0F17] border border-slate-800 rounded-xl p-2">
        <div className="text-[10px] font-mono text-slate-400 px-2 pb-1 flex justify-between">
          <span>Click ANY dot to punch or heal missing holes!</span>
          <span className="text-emerald-400">--- Hidden True Signal</span>
        </div>
        <svg viewBox="0 0 680 194" className="w-full h-auto select-none">
          <path d={toSvgPath(sim.truth.map((y, x) => ({ x, y })), xS, yS)} fill="none" stroke="#10B981" strokeWidth="1.6" strokeDasharray="4 3" />
          {(() => {
            const segs = [];
            let cur = [];
            sim.cleaned.forEach((y, x) => {
              if (y !== null) cur.push({ x, y });
              else if (cur.length) {
                segs.push(cur);
                cur = [];
              }
            });
            if (cur.length) segs.push(cur);
            return segs.map((s, idx) => <path key={idx} d={toSvgPath(s, xS, yS)} fill="none" stroke="#22D3EE" strokeWidth="2.2" />);
          })()}
          {sim.truth.map((trVal, t) => {
            const isMiss = missingSet.has(t);
            const yPlot = sim.cleaned[t] !== null ? sim.cleaned[t] : trVal;
            return (
              <g key={t} className="cursor-pointer" onClick={() => toggleHole(t)}>
                <circle cx={xS(t)} cy={yS(yPlot)} r="9" fill="transparent" />
                <circle
                  cx={xS(t)}
                  cy={yS(yPlot)}
                  r={isMiss ? '4.5' : '3.3'}
                  fill={isMiss ? (imputeMode === 'none' ? 'none' : '#F43F5E') : t === 8 || t === 27 ? '#F59E0B' : '#22D3EE'}
                  stroke={isMiss ? '#F43F5E' : '#0B0F17'}
                  strokeWidth="1.5"
                />
              </g>
            );
          })}
        </svg>
      </div>

      <div className="bg-[#0F1623] border border-slate-800 rounded-xl p-3.5 flex flex-wrap items-center justify-between gap-2 text-xs font-mono">
        <div className="flex flex-wrap gap-1.5">
          {[
            { id: 'none', l: 'None (NaN)' },
            { id: 'locf', l: 'LOCF (ffill)' },
            { id: 'linear', l: 'Linear' },
            { id: 'seasonal', l: 'Seasonal (P=12)' },
          ].map((m) => (
            <button
              key={m.id}
              onClick={() => setImputeMode(m.id)}
              className={`px-2.5 py-1 rounded border ${
                imputeMode === m.id ? 'bg-cyan-500/20 border-cyan-400/60 text-cyan-200 font-bold' : 'bg-slate-900 border-slate-700 text-slate-400'
              }`}
            >
              {m.l}
            </button>
          ))}
        </div>
        <label className="flex items-center gap-2 text-slate-400">
          <span>MAD Z-Thresh: <strong className="text-amber-400">{zThresh.toFixed(1)}σ</strong></span>
          <input type="range" min="1.5" max="6.0" step="0.3" value={zThresh} onChange={(e) => setZThresh(parseFloat(e.target.value))} className="w-28 accent-amber-400" />
        </label>
      </div>
    </div>
  );
}

// --- LESSON 1.4: WHITE NOISE & RANDOM WALKS ---
function WhiteNoiseStage({ stepIndex, onTelemetry }) {
  const [procType, setProcType] = useState('wn');
  const [drift, setDrift] = useState(0.35);
  const [numPaths, setNumPaths] = useState(1);
  const [seed, setSeed] = useState(404);
  const [diffApplied, setDiffApplied] = useState(false);

  useEffect(() => {
    setDiffApplied(false);
    if (stepIndex === 0) {
      setProcType('wn');
      setNumPaths(1);
    } else if (stepIndex === 1) {
      setProcType('rw');
      setNumPaths(1);
    } else if (stepIndex === 2) {
      setProcType('rw');
      setNumPaths(12);
    } else if (stepIndex === 3) {
      setProcType('drift');
      setDrift(0.35);
      setNumPaths(12);
    } else if (stepIndex === 4) {
      setProcType('drift');
      setNumPaths(6);
      setDiffApplied(true);
    }
  }, [stepIndex]);

  const sim = useMemo(() => {
    const N = 50;
    const sigma = 1.6;
    const paths = Array.from({ length: numPaths }, (_, p) => {
      const eps = generateNormalNoise(N, seed + p * 37);
      const raw = [];
      let cur = 0;
      for (let t = 0; t < N; t++) {
        const step = eps[t] * sigma;
        if (procType === 'wn') cur = step;
        else if (procType === 'rw') cur = (t === 0 ? 0 : cur) + step;
        else cur = (t === 0 ? 0 : cur) + drift + step;
        raw.push(cur);
      }
      if (!diffApplied) return raw;
      return raw.slice(1).map((v, i) => v - raw[i]);
    });

    const len = paths[0].length;
    const upperCone = Array.from({ length: len }, (_, t) => {
      if (procType === 'wn' || diffApplied) return (diffApplied && procType === 'drift' ? drift : 0) + 1.96 * sigma * (diffApplied && procType === 'wn' ? 1.41 : 1);
      return (procType === 'drift' ? drift * t : 0) + 1.96 * sigma * Math.sqrt(t + 1);
    });
    const lowerCone = Array.from({ length: len }, (_, t) => {
      if (procType === 'wn' || diffApplied) return (diffApplied && procType === 'drift' ? drift : 0) - 1.96 * sigma * (diffApplied && procType === 'wn' ? 1.41 : 1);
      return (procType === 'drift' ? drift * t : 0) - 1.96 * sigma * Math.sqrt(t + 1);
    });

    const endSpread = stdDev(paths.map((p) => p[p.length - 1]));
    return { len, paths, upperCone, lowerCone, endSpread };
  }, [procType, drift, numPaths, seed, diffApplied]);

  useEffect(() => {
    onTelemetry([
      { label: 'Process', value: diffApplied ? 'Differenced Δy_t' : procType === 'wn' ? 'White Noise' : procType === 'rw' ? 'Random Walk' : 'RW + Drift', accent: 'text-cyan-400' },
      { label: 'Terminal Spread', value: sim.endSpread.toFixed(2), accent: 'text-amber-400' },
      { label: 'Parallel Paths', value: `${numPaths}`, accent: 'text-slate-200' },
      { label: 'Stationary?', value: procType === 'wn' || diffApplied ? 'YES (Flat Rails)' : 'NO (√t Cone)', accent: procType === 'wn' || diffApplied ? 'text-emerald-400' : 'text-rose-400' },
    ]);
  }, [sim, procType, numPaths, diffApplied, onTelemetry]);

  const mm = getMinMax([...sim.paths, sim.upperCone, sim.lowerCone], 0.1);
  const xS = (t) => 36 + (t / Math.max(1, sim.len - 1)) * 624;
  const yS = (v) => 176 - ((v - mm.min) / (mm.max - mm.min)) * 152;

  return (
    <div className="space-y-3.5">
      <div className="bg-[#0B0F17] border border-slate-800 rounded-xl p-2">
        <svg viewBox="0 0 680 194" className="w-full h-auto">
          <path d={toSvgPath(sim.upperCone.map((y, x) => ({ x, y })), xS, yS)} fill="none" stroke="#F59E0B" strokeWidth="1.6" strokeDasharray="4 3" />
          <path d={toSvgPath(sim.lowerCone.map((y, x) => ({ x, y })), xS, yS)} fill="none" stroke="#F59E0B" strokeWidth="1.6" strokeDasharray="4 3" />
          {sim.paths.map((p, idx) => (
            <path
              key={idx}
              d={toSvgPath(p.map((y, x) => ({ x, y })), xS, yS)}
              fill="none"
              stroke={idx === 0 ? '#22D3EE' : '#10B981'}
              strokeWidth={idx === 0 ? '2.4' : '1.2'}
              opacity={idx === 0 ? '1' : '0.45'}
            />
          ))}
        </svg>
      </div>

      <div className="bg-[#0F1623] border border-slate-800 rounded-xl p-3.5 space-y-3 text-xs font-mono">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap gap-1.5">
            {[
              { id: 'wn', l: 'White Noise' },
              { id: 'rw', l: 'Random Walk' },
              { id: 'drift', l: 'RW + Drift μ' },
            ].map((m) => (
              <button
                key={m.id}
                onClick={() => {
                  setProcType(m.id);
                  setDiffApplied(false);
                }}
                className={`px-2.5 py-1 rounded border ${
                  procType === m.id ? 'bg-cyan-500/20 border-cyan-400/60 text-cyan-200 font-bold' : 'bg-slate-900 border-slate-700 text-slate-400'
                }`}
              >
                {m.l}
              </button>
            ))}
          </div>
          <div className="flex gap-1.5">
            <button onClick={() => setSeed((s) => s + 19)} className="px-2.5 py-1 rounded bg-slate-900 border border-slate-700 text-slate-200 hover:border-cyan-500/50">
              Re-roll Coin Flips
            </button>
            <button
              onClick={() => setDiffApplied((v) => !v)}
              className={`px-2.5 py-1 rounded border font-bold ${
                diffApplied ? 'bg-emerald-500/20 border-emerald-400/60 text-emerald-200' : 'bg-slate-900 border-amber-500/40 text-amber-300'
              }`}
            >
              {diffApplied ? '✓ First Diff (Δy_t) ON' : 'Apply First Diff (Δy_t)'}
            </button>
          </div>
        </div>
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
          <label className="space-y-1">
            <div className="flex justify-between text-slate-400">
              <span>Multiverse Paths</span>
              <span className="text-emerald-400">{numPaths}</span>
            </div>
            <input type="range" min="1" max="15" step="1" value={numPaths} onChange={(e) => setNumPaths(parseInt(e.target.value, 10))} className="w-full accent-emerald-400" />
          </label>
          <label className="space-y-1">
            <div className="flex justify-between text-slate-400">
              <span>Drift μ</span>
              <span className="text-amber-400">{drift.toFixed(2)}</span>
            </div>
            <input type="range" min="-0.5" max="0.8" step="0.05" disabled={procType !== 'drift'} value={drift} onChange={(e) => setDrift(parseFloat(e.target.value))} className="w-full accent-amber-400 disabled:opacity-30" />
          </label>
        </div>
      </div>
    </div>
  );
}

// --- LESSON 2.1: STATIONARITY & DIFFERENCING ---
function StationarityStage({ stepIndex, onTelemetry }) {
  const [useLog, setUseLog] = useState(false);
  const [dOrder, setDOrder] = useState(0);
  const [seasD, setSeasD] = useState(0);

  useEffect(() => {
    if (stepIndex === 0 || stepIndex === 1) {
      setUseLog(false);
      setDOrder(0);
      setSeasD(0);
    } else if (stepIndex === 2) {
      setUseLog(true);
      setDOrder(0);
      setSeasD(0);
    } else if (stepIndex === 3) {
      setUseLog(true);
      setDOrder(1);
      setSeasD(0);
    } else if (stepIndex === 4) {
      setUseLog(true);
      setDOrder(1);
      setSeasD(1);
    }
  }, [stepIndex]);

  const result = useMemo(() => {
    const N = 60;
    const P = 12;
    let s = Array.from({ length: N }, (_, t) => {
      const level = 18 * Math.exp(0.032 * t);
      return level * (1 + 0.28 * Math.sin((2 * Math.PI * t) / P)) + 1.4 * BASE_NOISE_60[t] * Math.exp(0.02 * t);
    });

    if (useLog) s = s.map((v) => Math.log(Math.max(1, v)));
    for (let d = 0; d < dOrder; d++) s = s.slice(1).map((v, i) => v - s[i]);
    if (seasD === 1 && s.length > P) s = s.slice(P).map((v, i) => v - s[i]);

    const { rMean, rStd } = computeRollingStats(s, 8);
    const half = Math.floor(s.length / 2);
    const varRatio = variance(s.slice(half)) / Math.max(1e-6, variance(s.slice(0, half)));
    const meanShift = Math.abs(mean(s.slice(half)) - mean(s.slice(0, half))) / Math.max(1e-4, stdDev(s));
    const isStat = varRatio > 0.4 && varRatio < 2.4 && meanShift < 0.75;
    return { s, rMean, rStd, varRatio, isStat };
  }, [useLog, dOrder, seasD]);

  useEffect(() => {
    onTelemetry([
      { label: 'Transform', value: `${useLog ? 'ln(y)' : 'Raw'} · d=${dOrder} · D=${seasD}`, accent: 'text-cyan-400' },
      { label: 'Var Ratio (2nd/1st)', value: `${result.varRatio.toFixed(2)}×`, accent: result.varRatio < 2.4 ? 'text-emerald-400' : 'text-rose-400' },
      { label: 'Over-Diff Warning', value: dOrder >= 2 ? '⚠ d=2 Noisy' : 'Clean', accent: dOrder >= 2 ? 'text-amber-400' : 'text-slate-300' },
      { label: 'Status', value: result.isStat ? 'STATIONARY' : 'NON-STATIONARY', accent: result.isStat ? 'text-emerald-400' : 'text-rose-400' },
    ]);
  }, [result, useLog, dOrder, seasD, onTelemetry]);

  const upperBand = result.rMean.map((m, i) => m + result.rStd[i]);
  const lowerBand = result.rMean.map((m, i) => m - result.rStd[i]);
  const mm = getMinMax([result.s, upperBand, lowerBand], 0.12);
  const xS = (i) => 38 + (i / Math.max(1, result.s.length - 1)) * 622;
  const yS = (v) => 176 - ((v - mm.min) / (mm.max - mm.min)) * 152;

  const bandPath =
    upperBand.map((v, i) => `${i === 0 ? 'M' : 'L'} ${xS(i)} ${yS(v)}`).join(' ') +
    ' ' +
    lowerBand
      .slice()
      .reverse()
      .map((v, j) => `L ${xS(lowerBand.length - 1 - j)} ${yS(v)}`)
      .join(' ') +
    ' Z';

  return (
    <div className="space-y-3.5">
      <div className="bg-[#0B0F17] border border-slate-800 rounded-xl p-2">
        <svg viewBox="0 0 680 194" className="w-full h-auto">
          <path d={bandPath} fill="#F59E0B" opacity="0.16" />
          <path d={toSvgPath(result.s.map((y, x) => ({ x, y })), xS, yS)} fill="none" stroke="#22D3EE" strokeWidth="2.1" />
          <path d={toSvgPath(result.rMean.map((y, x) => ({ x, y })), xS, yS)} fill="none" stroke="#F59E0B" strokeWidth="2" strokeDasharray="4 3" />
        </svg>
      </div>

      <div className="bg-[#0F1623] border border-slate-800 rounded-xl p-3.5 flex flex-wrap items-center justify-between gap-2 text-xs font-mono">
        <button
          onClick={() => setUseLog((v) => !v)}
          className={`px-3 py-1.5 rounded border font-bold ${
            useLog ? 'bg-cyan-500/20 border-cyan-400/60 text-cyan-200' : 'bg-slate-900 border-slate-700 text-slate-400'
          }`}
        >
          1. Log Transform: {useLog ? 'ON' : 'OFF'}
        </button>

        <div className="flex items-center gap-1.5">
          <span className="text-slate-400">2. Diff d:</span>
          {[0, 1, 2].map((d) => (
            <button
              key={d}
              onClick={() => setDOrder(d)}
              className={`px-2.5 py-1 rounded border ${
                dOrder === d ? 'bg-amber-500/20 border-amber-400/60 text-amber-200 font-bold' : 'bg-slate-900 border-slate-700 text-slate-400'
              }`}
            >
              d={d}
            </button>
          ))}
        </div>

        <button
          onClick={() => setSeasD((v) => (v === 1 ? 0 : 1))}
          className={`px-3 py-1.5 rounded border font-bold ${
            seasD === 1 ? 'bg-emerald-500/20 border-emerald-400/60 text-emerald-200' : 'bg-slate-900 border-slate-700 text-slate-400'
          }`}
        >
          3. Seasonal D={seasD} (s=12)
        </button>
      </div>
    </div>
  );
}

// --- LESSON 2.2: ADF & KPSS UNIT ROOT TESTS ---
function AdfKpssStage({ stepIndex, onTelemetry }) {
  const [preset, setPreset] = useState('rw');
  const [phi, setPhi] = useState(1.0);
  const [sampleN, setSampleN] = useState(72);
  const [diffOn, setDiffOn] = useState(false);

  useEffect(() => {
    setDiffOn(false);
    if (stepIndex === 0 || stepIndex === 1) {
      setPreset('rw');
      setPhi(1.0);
      setSampleN(72);
    } else if (stepIndex === 2) {
      setPreset('ar1');
      setPhi(0.55);
      setSampleN(72);
    } else if (stepIndex === 3) {
      setPreset('trend');
      setPhi(0.45);
      setSampleN(72);
    } else if (stepIndex === 4) {
      setPreset('borderline');
      setPhi(0.92);
      setSampleN(44);
    }
  }, [stepIndex]);

  const sim = useMemo(() => {
    const eps = generateNormalNoise(sampleN, 220);
    let y = [];
    let cur = 0;
    for (let t = 0; t < sampleN; t++) {
      if (preset === 'trend') {
        cur = 0.45 * cur + eps[t];
        y.push(10 + 0.42 * t + cur);
      } else {
        cur = phi * cur + eps[t];
        y.push(cur);
      }
    }
    if (diffOn) y = y.slice(1).map((v, i) => v - y[i]);

    const dy = y.slice(1).map((v, i) => v - y[i]);
    const yLag = y.slice(0, -1);
    const mX = mean(yLag);
    const mY = mean(dy);
    let sxx = 0;
    let sxy = 0;
    for (let i = 0; i < yLag.length; i++) {
      sxx += (yLag[i] - mX) ** 2;
      sxy += (yLag[i] - mX) * (dy[i] - mY);
    }
    const gamma = sxy / Math.max(1e-6, sxx);
    const sse = yLag.reduce((acc, x, i) => acc + (dy[i] - (mY + gamma * (x - mX))) ** 2, 0);
    const seGamma = Math.sqrt(sse / Math.max(1, yLag.length - 2) / Math.max(1e-6, sxx));
    const adfTau = Math.max(-7.5, Math.min(0.5, gamma / Math.max(1e-4, seGamma)));

    const mAll = mean(y);
    const res = y.map((v) => v - mAll);
    let cum = 0;
    let sumSq = 0;
    for (let i = 0; i < res.length; i++) {
      cum += res[i];
      sumSq += cum * cum;
    }
    const lrVar = Math.max(0.25, variance(res) * 2.4);
    const kpssLm = Math.min(2.2, sumSq / (res.length * res.length * lrVar));

    const adfPass = adfTau < -2.89;
    const kpssPass = kpssLm < 0.463;
    const verdict =
      adfPass && kpssPass
        ? 'Strictly Stationary'
        : !adfPass && !kpssPass
        ? 'Unit Root (Diff d=1)'
        : adfPass && !kpssPass
        ? 'Trend-Stationary (Detrend)'
        : 'Inconclusive (Low Power)';

    return { y, adfTau, kpssLm, adfPass, kpssPass, verdict };
  }, [preset, phi, sampleN, diffOn]);

  useEffect(() => {
    onTelemetry([
      { label: 'ADF τ (Crit -2.89)', value: sim.adfTau.toFixed(2), accent: sim.adfPass ? 'text-emerald-400' : 'text-rose-400' },
      { label: 'KPSS LM (Crit 0.46)', value: sim.kpssLm.toFixed(2), accent: sim.kpssPass ? 'text-emerald-400' : 'text-rose-400' },
      { label: 'Joint Diagnosis', value: sim.verdict, accent: sim.adfPass && sim.kpssPass ? 'text-emerald-400' : 'text-amber-400' },
      { label: 'Sample N', value: `${sampleN}`, accent: 'text-slate-200' },
    ]);
  }, [sim, sampleN, onTelemetry]);

  const mm = getMinMax([sim.y], 0.12);
  const xS = (t) => 30 + (t / Math.max(1, sim.y.length - 1)) * 310;
  const yS = (v) => 126 - ((v - mm.min) / (mm.max - mm.min)) * 106;

  const adfPct = Math.max(4, Math.min(96, ((sim.adfTau + 6.5) / 7) * 100));
  const adfCritPct = ((-2.89 + 6.5) / 7) * 100;
  const kpssPct = Math.max(4, Math.min(96, (sim.kpssLm / 1.4) * 100));
  const kpssCritPct = (0.463 / 1.4) * 100;

  return (
    <div className="space-y-3">
      <div className="grid grid-cols-1 md:grid-cols-12 gap-3">
        <div className="md:col-span-6 bg-[#0B0F17] border border-slate-800 rounded-xl p-2.5">
          <div className="text-[10px] font-mono text-slate-400 pb-1">Observed Process y(t)</div>
          <svg viewBox="0 0 360 142" className="w-full h-36">
            <path d={toSvgPath(sim.y.map((y, x) => ({ x, y })), xS, yS)} fill="none" stroke="#22D3EE" strokeWidth="2" />
          </svg>
        </div>

        <div className="md:col-span-6 bg-[#0B0F17] border border-slate-800 rounded-xl p-3 space-y-2.5 text-[11px] font-mono">
          <div>
            <div className="flex justify-between text-[10px]">
              <span className="text-slate-300">ADF τ (Left of -2.89 = Stationary)</span>
              <span className={sim.adfPass ? 'text-emerald-400 font-bold' : 'text-rose-400 font-bold'}>{sim.adfTau.toFixed(2)}</span>
            </div>
            <div className="relative h-3 bg-slate-900 rounded-full mt-1 border border-slate-800 overflow-hidden">
              <div className="absolute inset-y-0 left-0 bg-emerald-500/25" style={{ width: `${adfCritPct}%` }} />
              <div className="absolute inset-y-0 bg-amber-400 w-0.5" style={{ left: `${adfCritPct}%` }} />
              <div className="absolute top-0.5 w-2.5 h-2.5 rounded-full bg-cyan-400 -translate-x-1/2" style={{ left: `${adfPct}%` }} />
            </div>
          </div>

          <div>
            <div className="flex justify-between text-[10px]">
              <span className="text-slate-300">KPSS LM (Left of 0.463 = Stationary)</span>
              <span className={sim.kpssPass ? 'text-emerald-400 font-bold' : 'text-rose-400 font-bold'}>{sim.kpssLm.toFixed(2)}</span>
            </div>
            <div className="relative h-3 bg-slate-900 rounded-full mt-1 border border-slate-800 overflow-hidden">
              <div className="absolute inset-y-0 left-0 bg-emerald-500/25" style={{ width: `${kpssCritPct}%` }} />
              <div className="absolute inset-y-0 bg-amber-400 w-0.5" style={{ left: `${kpssCritPct}%` }} />
              <div className="absolute top-0.5 w-2.5 h-2.5 rounded-full bg-cyan-400 -translate-x-1/2" style={{ left: `${kpssPct}%` }} />
            </div>
          </div>

          <div className="grid grid-cols-2 gap-1.5 pt-1 text-[10px]">
            {[
              { ok: sim.adfPass && sim.kpssPass, label: 'Strictly Stationary' },
              { ok: sim.adfPass && !sim.kpssPass, label: 'Trend-Stationary' },
              { ok: !sim.adfPass && !sim.kpssPass, label: 'Unit Root (d=1)' },
              { ok: !sim.adfPass && sim.kpssPass, label: 'Inconclusive' },
            ].map((cell) => (
              <div
                key={cell.label}
                className={`p-1.5 rounded border text-center ${
                  cell.ok ? 'bg-cyan-500/20 border-cyan-400 text-white font-bold' : 'bg-slate-900/70 border-slate-800 text-slate-500'
                }`}
              >
                {cell.label}
              </div>
            ))}
          </div>
        </div>
      </div>

      <div className="bg-[#0F1623] border border-slate-800 rounded-xl p-3.5 space-y-2.5 text-xs font-mono">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap gap-1.5">
            {[
              { id: 'rw', l: 'Random Walk', p: 1.0 },
              { id: 'ar1', l: 'Stationary AR(1)', p: 0.55 },
              { id: 'trend', l: 'Trend-Stationary', p: 0.45 },
              { id: 'borderline', l: 'Borderline (φ=0.92)', p: 0.92 },
            ].map((pr) => (
              <button
                key={pr.id}
                onClick={() => {
                  setPreset(pr.id);
                  setPhi(pr.p);
                  setDiffOn(false);
                }}
                className={`px-2.5 py-1 rounded border ${
                  preset === pr.id ? 'bg-cyan-500/20 border-cyan-400/60 text-cyan-200 font-bold' : 'bg-slate-900 border-slate-700 text-slate-400'
                }`}
              >
                {pr.l}
              </button>
            ))}
          </div>
          <button
            onClick={() => setDiffOn((v) => !v)}
            className={`px-2.5 py-1 rounded border font-bold ${
              diffOn ? 'bg-emerald-500/20 border-emerald-400/60 text-emerald-200' : 'bg-slate-900 border-amber-500/40 text-amber-300'
            }`}
          >
            {diffOn ? '✓ First Diff (Δy_t) ON' : 'Apply First Diff (Δy_t)'}
          </button>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
          <label className="space-y-1">
            <div className="flex justify-between text-slate-400">
              <span>AR Persistence φ</span>
              <span className="text-amber-400">{phi.toFixed(2)}</span>
            </div>
            <input type="range" min="0.3" max="1.0" step="0.02" value={phi} onChange={(e) => setPhi(parseFloat(e.target.value))} className="w-full accent-amber-400" />
          </label>
          <label className="space-y-1">
            <div className="flex justify-between text-slate-400">
              <span>Sample Size N</span>
              <span className="text-cyan-400">{sampleN}</span>
            </div>
            <input type="range" min="36" max="120" step="6" value={sampleN} onChange={(e) => setSampleN(parseInt(e.target.value, 10))} className="w-full accent-cyan-400" />
          </label>
        </div>
      </div>
    </div>
  );
}

// --- LESSON 2.3: BOX-COX POWER TRANSFORMS ---
function BoxCoxStage({ stepIndex, onTelemetry }) {
  const [dataset, setDataset] = useState('exp');
  const [lambda, setLambda] = useState(1.0);

  useEffect(() => {
    if (stepIndex === 0) {
      setDataset('exp');
      setLambda(1.0);
    } else if (stepIndex === 1) {
      setDataset('exp');
      setLambda(0.5);
    } else if (stepIndex === 2) {
      setDataset('exp');
      setLambda(0.0);
    }
  }, [stepIndex]);

  const boxCox = (arr, lam) =>
    arr.map((y) => (Math.abs(lam) < 1e-4 ? Math.log(Math.max(1e-3, y)) : (Math.pow(Math.max(1e-3, y), lam) - 1) / lam));

  const sim = useMemo(() => {
    const N = 48;
    const raw = Array.from({ length: N }, (_, t) => {
      const z = 2.0 + 0.045 * t + 0.45 * Math.sin((2 * Math.PI * t) / 12) + 0.24 * BASE_NOISE_48[t];
      if (dataset === 'exp') return Math.exp(z);
      if (dataset === 'counts') return Math.pow(Math.max(1, 3.2 + 0.08 * t + 1.1 * Math.sin((2 * Math.PI * t) / 12) + 0.55 * BASE_NOISE_48[t]), 2);
      return Math.pow(Math.exp(z * 0.65), 1.6);
    });

    const trans = boxCox(raw, lambda);
    const { rMean } = computeRollingStats(trans, 7);
    const half = Math.floor(N / 2);
    const varRatio = variance(trans.slice(half)) / Math.max(1e-6, variance(trans.slice(0, half)));

    const sumLogY = raw.reduce((acc, y) => acc + Math.log(Math.max(1e-3, y)), 0);
    const llCurve = [];
    let bestLam = 0;
    let bestLL = -Infinity;
    for (let l = -1.0; l <= 2.001; l += 0.1) {
      const z = boxCox(raw, l);
      const detrended = z.map((v, i) => v - rMean[i]);
      const sig2 = Math.max(1e-6, variance(detrended));
      const ll = -0.5 * N * Math.log(sig2) + (l - 1) * sumLogY;
      llCurve.push({ x: Number(l.toFixed(1)), y: ll });
      if (ll > bestLL) {
        bestLL = ll;
        bestLam = Number(l.toFixed(1));
      }
    }

    const resids = trans.map((v, i) => v - rMean[i]);
    const sdR = Math.max(1e-4, stdDev(resids));
    const zRes = resids.map((r) => r / sdR);
    const bins = [-2.5, -1.5, -0.5, 0.5, 1.5, 2.5].map((center) => zRes.filter((z) => z >= center - 0.5 && z < center + 0.5).length);

    return { trans, rMean, varRatio, llCurve, bestLam, bins };
  }, [dataset, lambda]);

  useEffect(() => {
    onTelemetry([
      { label: 'Active λ', value: lambda.toFixed(2), accent: 'text-amber-400' },
      { label: 'Optimal MLE λ*', value: sim.bestLam.toFixed(2), accent: 'text-emerald-400' },
      { label: 'Var Ratio', value: `${sim.varRatio.toFixed(2)}×`, accent: sim.varRatio < 2.1 ? 'text-emerald-400' : 'text-rose-400' },
      { label: 'Transform', value: Math.abs(lambda) < 0.05 ? 'ln(y)' : Math.abs(lambda - 0.5) < 0.05 ? '√y' : Math.abs(lambda - 1) < 0.05 ? 'Raw y' : `y^${lambda.toFixed(1)}`, accent: 'text-cyan-400' },
    ]);
  }, [sim, lambda, onTelemetry]);

  const mm = getMinMax([sim.trans], 0.14);
  const xS = (t) => 34 + (t / 47) * 626;
  const yS = (v) => 136 - ((v - mm.min) / (mm.max - mm.min)) * 116;

  const mmLL = getMinMax([sim.llCurve.map((p) => p.y)], 0.12);
  const xL = (l) => 24 + ((l + 1) / 3) * 260;
  const yL = (v) => 94 - ((v - mmLL.min) / (mmLL.max - mmLL.min)) * 74;

  return (
    <div className="space-y-3">
      <div className="bg-[#0B0F17] border border-slate-800 rounded-xl p-2">
        <svg viewBox="0 0 680 150" className="w-full h-auto">
          <path d={toSvgPath(sim.trans.map((y, x) => ({ x, y })), xS, yS)} fill="none" stroke="#22D3EE" strokeWidth="2.1" />
          <path d={toSvgPath(sim.rMean.map((y, x) => ({ x, y })), xS, yS)} fill="none" stroke="#F59E0B" strokeWidth="1.8" strokeDasharray="4 3" />
        </svg>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
        <div className="bg-[#0B0F17] border border-slate-800 rounded-xl p-2.5">
          <div className="text-[10px] font-mono text-slate-400 pb-1">Residual Distribution vs. Gaussian</div>
          <svg viewBox="0 0 300 106" className="w-full h-24">
            <line x1="20" y1="92" x2="280" y2="92" stroke="#334155" />
            {sim.bins.map((cnt, i) => (
              <rect key={i} x={34 + i * 38} y={92 - Math.min(72, cnt * 4.2)} width="28" height={Math.min(72, cnt * 4.2)} rx="2" fill="#22D3EE" opacity="0.75" />
            ))}
            <path d="M 30 90 Q 148 -18 266 90" fill="none" stroke="#10B981" strokeWidth="2" strokeDasharray="4 3" />
          </svg>
        </div>

        <div className="bg-[#0B0F17] border border-slate-800 rounded-xl p-2.5">
          <div className="flex justify-between text-[10px] font-mono text-slate-400 pb-1">
            <span>Profile Log-Likelihood L(λ)</span>
            <span className="text-emerald-400">Peak λ* = {sim.bestLam.toFixed(1)}</span>
          </div>
          <svg viewBox="0 0 300 106" className="w-full h-24">
            <path d={toSvgPath(sim.llCurve, xL, yL)} fill="none" stroke="#10B981" strokeWidth="2.2" />
            <circle cx={xL(lambda)} cy={yL(sim.llCurve.find((p) => Math.abs(p.x - lambda) < 0.06)?.y ?? sim.llCurve[0].y)} r="4.5" fill="#F59E0B" />
          </svg>
        </div>
      </div>

      <div className="bg-[#0F1623] border border-slate-800 rounded-xl p-3.5 space-y-2.5 text-xs font-mono">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap gap-1.5">
            {[
              { id: 'exp', l: 'Exponential' },
              { id: 'counts', l: 'Demand Counts' },
              { id: 'power', l: 'Power-Law' },
            ].map((d) => (
              <button
                key={d.id}
                onClick={() => setDataset(d.id)}
                className={`px-2.5 py-1 rounded border ${
                  dataset === d.id ? 'bg-cyan-500/20 border-cyan-400/60 text-cyan-200 font-bold' : 'bg-slate-900 border-slate-700 text-slate-400'
                }`}
              >
                {d.l}
              </button>
            ))}
          </div>
          <button
            onClick={() => setLambda(sim.bestLam)}
            className="px-3 py-1 rounded bg-emerald-500/20 border border-emerald-400/60 text-emerald-200 font-bold"
          >
            Auto-Optimize λ* ({sim.bestLam.toFixed(1)})
          </button>
        </div>
        <label className="block space-y-1">
          <div className="flex justify-between text-slate-400">
            <span>Box-Cox Power λ</span>
            <span className="text-amber-400">λ = {lambda.toFixed(1)}</span>
          </div>
          <input type="range" min="-1.0" max="2.0" step="0.1" value={lambda} onChange={(e) => setLambda(parseFloat(e.target.value))} className="w-full accent-amber-400" />
        </label>
      </div>
    </div>
  );
}

// --- LESSON 3.1: ACF & PACF INTUITION ---
function AcfPacfStage({ stepIndex, onTelemetry }) {
  const [preset, setPreset] = useState('ar1');
  const [lagK, setLagK] = useState(1);

  useEffect(() => {
    if (stepIndex === 0) {
      setPreset('ar1');
      setLagK(1);
    } else if (stepIndex === 1) {
      setPreset('ar1');
      setLagK(3);
    } else if (stepIndex === 2) {
      setPreset('wn');
      setLagK(1);
    } else if (stepIndex === 3) {
      setPreset('ar1');
      setLagK(2);
    }
  }, [stepIndex]);

  const sim = useMemo(() => {
    const y = generateProcessSeries(preset);
    const acf = computeACF(y, 12);
    const pacf = computePACF(acf, 12);
    const ci = 1.96 / Math.sqrt(y.length);
    const pairs = [];
    for (let t = lagK; t < y.length; t++) pairs.push({ x: y[t - lagK], y: y[t] });
    return { y, acf, pacf, ci, pairs };
  }, [preset, lagK]);

  useEffect(() => {
    onTelemetry([
      { label: 'Process', value: preset.toUpperCase(), accent: 'text-cyan-400' },
      { label: `ACF(k=${lagK})`, value: sim.acf[lagK].toFixed(2), accent: Math.abs(sim.acf[lagK]) > sim.ci ? 'text-cyan-300' : 'text-slate-400' },
      { label: `PACF(k=${lagK})`, value: sim.pacf[lagK].toFixed(2), accent: Math.abs(sim.pacf[lagK]) > sim.ci ? 'text-emerald-400' : 'text-slate-400' },
      { label: '95% Noise Band', value: `±${sim.ci.toFixed(2)}`, accent: 'text-amber-400' },
    ]);
  }, [sim, preset, lagK, onTelemetry]);

  const mm = getMinMax([sim.y], 0.12);
  const xT = (t) => 28 + (t / (sim.y.length - 1)) * 628;
  const yT = (v) => 124 - ((v - mm.min) / (mm.max - mm.min)) * 106;

  return (
    <div className="space-y-3">
      <div className="bg-[#0B0F17] border border-slate-800 rounded-xl p-2">
        <div className="flex justify-between text-[10px] font-mono px-2 pb-1">
          <span className="text-cyan-300">— y_t (Current)</span>
          <span className="text-amber-400">--- y_(t−{lagK}) Shifted Ghost</span>
        </div>
        <svg viewBox="0 0 680 138" className="w-full h-auto">
          <path d={toSvgPath(sim.y.map((y, x) => ({ x, y })), xT, yT)} fill="none" stroke="#22D3EE" strokeWidth="2" />
          <path
            d={toSvgPath(sim.y.slice(0, sim.y.length - lagK).map((y, i) => ({ x: i + lagK, y })), xT, yT)}
            fill="none"
            stroke="#F59E0B"
            strokeWidth="1.8"
            strokeDasharray="4 3"
          />
        </svg>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-3 gap-2.5">
        <div className="bg-[#0B0F17] border border-slate-800 rounded-xl p-2">
          <div className="text-[10px] font-mono text-slate-400 pb-1">Scatter: y_t vs y_(t−{lagK})</div>
          <svg viewBox="0 0 180 120" className="w-full h-28">
            <line x1="20" y1="60" x2="165" y2="60" stroke="#1E293B" />
            <line x1="92" y1="12" x2="92" y2="108" stroke="#1E293B" />
            {sim.pairs.map((p, i) => (
              <circle
                key={i}
                cx={92 + ((p.x - mean(sim.y)) / Math.max(0.5, stdDev(sim.y))) * 22}
                cy={60 - ((p.y - mean(sim.y)) / Math.max(0.5, stdDev(sim.y))) * 18}
                r="2.4"
                fill="#22D3EE"
                opacity="0.7"
              />
            ))}
          </svg>
        </div>

        {[
          { title: 'ACF (Click Bar)', arr: sim.acf.slice(1), col: '#22D3EE' },
          { title: 'PACF (Click Bar)', arr: sim.pacf.slice(1), col: '#10B981' },
        ].map((panel) => (
          <div key={panel.title} className="bg-[#0B0F17] border border-slate-800 rounded-xl p-2">
            <div className="text-[10px] font-mono text-slate-400 pb-1">{panel.title}</div>
            <svg viewBox="0 0 210 120" className="w-full h-28 select-none">
              <rect x="14" y={62 - sim.ci * 48} width="186" height={sim.ci * 96} fill="#38BDF8" opacity="0.14" />
              <line x1="14" y1="62" x2="200" y2="62" stroke="#334155" />
              {panel.arr.map((v, i) => {
                const k = i + 1;
                const x = 22 + i * 15;
                return (
                  <g key={k} className="cursor-pointer" onClick={() => setLagK(k)}>
                    <rect x={x - 6} y="10" width="12" height="100" fill="transparent" />
                    <line x1={x} y1="62" x2={x} y2={62 - v * 48} stroke={k === lagK ? '#F59E0B' : panel.col} strokeWidth={k === lagK ? '4.5' : '3'} />
                  </g>
                );
              })}
            </svg>
          </div>
        ))}
      </div>

      <div className="bg-[#0F1623] border border-slate-800 rounded-xl p-3.5 flex flex-wrap items-center justify-between gap-3 text-xs font-mono">
        <div className="flex flex-wrap gap-1.5">
          {[
            { id: 'ar1', l: 'AR(1)' },
            { id: 'ma1', l: 'MA(1)' },
            { id: 'seasonal', l: 'Seasonal (s=6)' },
            { id: 'wn', l: 'White Noise' },
          ].map((p) => (
            <button
              key={p.id}
              onClick={() => setPreset(p.id)}
              className={`px-2.5 py-1 rounded border ${
                preset === p.id ? 'bg-cyan-500/20 border-cyan-400/60 text-cyan-200 font-bold' : 'bg-slate-900 border-slate-700 text-slate-400'
              }`}
            >
              {p.l}
            </button>
          ))}
        </div>
        <label className="flex items-center gap-2 text-slate-400">
          <span>Lag k: <strong className="text-amber-400">{lagK}</strong></span>
          <input type="range" min="1" max="12" step="1" value={lagK} onChange={(e) => setLagK(parseInt(e.target.value, 10))} className="w-32 accent-amber-400" />
        </label>
      </div>
    </div>
  );
}

// --- LESSON 3.2: CROSS-CORRELATION (CCF) ---
function CcfStage({ stepIndex, onTelemetry }) {
  const [scenario, setScenario] = useState('lead3');
  const [lagK, setLagK] = useState(0);
  const [prewhiten, setPrewhiten] = useState(false);

  useEffect(() => {
    setPrewhiten(false);
    if (stepIndex === 0) {
      setScenario('lead3');
      setLagK(0);
    } else if (stepIndex === 1) {
      setScenario('lead3');
      setLagK(3);
    } else if (stepIndex === 2) {
      setScenario('reverse');
      setLagK(-2);
    } else if (stepIndex === 3) {
      setScenario('spurious');
      setLagK(2);
    } else if (stepIndex === 4) {
      setScenario('spurious');
      setPrewhiten(true);
    }
  }, [stepIndex]);

  const sim = useMemo(() => {
    const N = 60;
    const e1 = generateNormalNoise(N, 321);
    const e2 = generateNormalNoise(N, 654);
    let xRaw = [];
    let yRaw = [];
    for (let t = 0; t < N; t++) {
      if (scenario === 'lead3') {
        const pulse = Math.sin((2 * Math.PI * t) / 10) + 0.5 * e1[t];
        xRaw.push(pulse);
        const lagged = t >= 3 ? Math.sin((2 * Math.PI * (t - 3)) / 10) + 0.5 * e1[t - 3] : 0;
        yRaw.push(0.85 * lagged + 0.35 * e2[t]);
      } else if (scenario === 'reverse') {
        const sales = Math.sin((2 * Math.PI * t) / 10) + 0.45 * e2[t];
        yRaw.push(sales);
        const react = t >= 2 ? Math.sin((2 * Math.PI * (t - 2)) / 10) + 0.45 * e2[t - 2] : 0;
        xRaw.push(0.85 * react + 0.35 * e1[t]);
      } else {
        xRaw.push(0.32 * t + e1.slice(0, t + 1).reduce((a, b) => a + b, 0) * 0.4);
        yRaw.push(0.28 * t + e2.slice(0, t + 1).reduce((a, b) => a + b, 0) * 0.4);
      }
    }

    const x = prewhiten ? xRaw.slice(1).map((v, i) => v - xRaw[i]) : xRaw;
    const y = prewhiten ? yRaw.slice(1).map((v, i) => v - yRaw[i]) : yRaw;

    const mx = mean(x);
    const sdx = Math.max(1e-4, stdDev(x));
    const my = mean(y);
    const sdy = Math.max(1e-4, stdDev(y));
    const xz = x.map((v) => (v - mx) / sdx);
    const yz = y.map((v) => (v - my) / sdy);

    const ccfBars = [];
    for (let k = -10; k <= 10; k++) {
      let num = 0;
      let dx2 = 0;
      let dy2 = 0;
      for (let t = 0; t < xz.length; t++) {
        const tx = t - k;
        if (tx >= 0 && tx < xz.length) {
          num += xz[tx] * yz[t];
          dx2 += xz[tx] * xz[tx];
          dy2 += yz[t] * yz[t];
        }
      }
      ccfBars.push({ k, r: num / Math.max(1e-6, Math.sqrt(dx2 * dy2)) });
    }
    const activeR = ccfBars.find((b) => b.k === lagK)?.r ?? 0;
    const ci = 1.96 / Math.sqrt(xz.length);
    return { xz, yz, ccfBars, activeR, ci };
  }, [scenario, lagK, prewhiten]);

  useEffect(() => {
    onTelemetry([
      { label: `CCF(k=${lagK >= 0 ? `+${lagK}` : lagK})`, value: sim.activeR.toFixed(2), accent: Math.abs(sim.activeR) > sim.ci ? 'text-amber-400' : 'text-slate-400' },
      { label: 'Direction', value: lagK > 0 ? 'X Leads Y' : lagK < 0 ? 'Y Leads X' : 'Simultaneous', accent: 'text-cyan-400' },
      { label: 'Prewhitened', value: prewhiten ? 'YES (ΔX, ΔY)' : 'Raw Levels', accent: prewhiten ? 'text-emerald-400' : 'text-rose-400' },
      { label: '95% Band', value: `±${sim.ci.toFixed(2)}`, accent: 'text-slate-300' },
    ]);
  }, [sim, lagK, prewhiten, onTelemetry]);

  const xS = (t) => 28 + (t / (sim.yz.length - 1)) * 628;
  const yS = (v) => 68 - v * 22;

  return (
    <div className="space-y-3">
      <div className="bg-[#0B0F17] border border-slate-800 rounded-xl p-2">
        <div className="flex justify-between text-[10px] font-mono px-2 pb-1">
          <span className="text-cyan-300">— Target Y_t (Sales)</span>
          <span className="text-amber-400">--- Input X_(t−{lagK}) Shifted</span>
        </div>
        <svg viewBox="0 0 680 132" className="w-full h-auto">
          <path d={toSvgPath(sim.yz.map((y, x) => ({ x, y })), xS, yS)} fill="none" stroke="#22D3EE" strokeWidth="2.1" />
          <path
            d={toSvgPath(
              sim.xz
                .map((v, tx) => ({ x: tx + lagK, y: v }))
                .filter((p) => p.x >= 0 && p.x < sim.yz.length),
              xS,
              yS
            )}
            fill="none"
            stroke="#F59E0B"
            strokeWidth="1.9"
            strokeDasharray="4 3"
          />
        </svg>
      </div>

      <div className="bg-[#0B0F17] border border-slate-800 rounded-xl p-2">
        <div className="flex justify-between text-[10px] font-mono text-slate-400 px-2 pb-1">
          <span>← Negative Lags (Y leads X)</span>
          <span className="text-slate-200 font-bold">Click Any Bar to Shift X</span>
          <span>Positive Lags (X leads Y) →</span>
        </div>
        <svg viewBox="0 0 680 116" className="w-full h-auto select-none">
          <rect x="24" y={56 - sim.ci * 42} width="632" height={sim.ci * 84} fill="#38BDF8" opacity="0.14" />
          <line x1="24" y1="56" x2="656" y2="56" stroke="#334155" />
          <line x1="340" y1="10" x2="340" y2="102" stroke="#475569" strokeDasharray="3 3" />
          {sim.ccfBars.map((b, i) => {
            const x = 36 + i * 30.4;
            const active = b.k === lagK;
            return (
              <g key={b.k} className="cursor-pointer" onClick={() => setLagK(b.k)}>
                <rect x={x - 12} y="8" width="24" height="96" fill="transparent" />
                <line x1={x} y1="56" x2={x} y2={56 - b.r * 42} stroke={active ? '#F59E0B' : b.k > 0 ? '#10B981' : '#22D3EE'} strokeWidth={active ? '5' : '3.5'} />
                {b.k % 2 === 0 && (
                  <text x={x} y="112" textAnchor="middle" className="fill-slate-500 text-[8px] font-mono">
                    {b.k > 0 ? `+${b.k}` : b.k}
                  </text>
                )}
              </g>
            );
          })}
        </svg>
      </div>

      <div className="bg-[#0F1623] border border-slate-800 rounded-xl p-3.5 flex flex-wrap items-center justify-between gap-2 text-xs font-mono">
        <div className="flex flex-wrap gap-1.5">
          {[
            { id: 'lead3', l: 'Ad Leads Sales (+3)' },
            { id: 'reverse', l: 'Sales Lead Ad (-2)' },
            { id: 'spurious', l: 'Spurious Trend Trap' },
          ].map((s) => (
            <button
              key={s.id}
              onClick={() => {
                setScenario(s.id);
                setPrewhiten(false);
              }}
              className={`px-2.5 py-1 rounded border ${
                scenario === s.id ? 'bg-cyan-500/20 border-cyan-400/60 text-cyan-200 font-bold' : 'bg-slate-900 border-slate-700 text-slate-400'
              }`}
            >
              {s.l}
            </button>
          ))}
        </div>
        <button
          onClick={() => setPrewhiten((v) => !v)}
          className={`px-2.5 py-1 rounded border font-bold ${
            prewhiten ? 'bg-emerald-500/20 border-emerald-400/60 text-emerald-200' : 'bg-slate-900 border-amber-500/40 text-amber-300'
          }`}
        >
          {prewhiten ? '✓ Prewhiten (ΔX, ΔY) ON' : 'Prewhiten (First-Diff)'}
        </button>
      </div>
    </div>
  );
}

// --- LESSON 3.3: LJUNG-BOX RESIDUAL CHECK ---
function LjungBoxStage({ stepIndex, onTelemetry }) {
  const [fitMode, setFitMode] = useState('mean');
  const [maxLagH, setMaxLagH] = useState(12);
  const [modelDf, setModelDf] = useState(1);

  useEffect(() => {
    if (stepIndex === 0) {
      setFitMode('mean');
      setMaxLagH(12);
      setModelDf(1);
    } else if (stepIndex === 1) {
      setFitMode('trend_only');
      setMaxLagH(4);
      setModelDf(1);
    } else if (stepIndex === 2) {
      setFitMode('trend_only');
      setMaxLagH(12);
      setModelDf(1);
    } else if (stepIndex === 3) {
      setFitMode('sarima');
      setMaxLagH(12);
      setModelDf(2);
    }
  }, [stepIndex]);

  const sim = useMemo(() => {
    const N = 60;
    const eps = BASE_NOISE_60;
    const resid = Array.from({ length: N }, (_, t) => {
      const seas = 4.2 * Math.sin((2 * Math.PI * t) / 6);
      const tr = 0.25 * (t - 30);
      if (fitMode === 'mean') return tr + seas + eps[t];
      if (fitMode === 'trend_only') return seas + eps[t];
      if (fitMode === 'ar1') return 2.2 * Math.sin((2 * Math.PI * t) / 6) + eps[t];
      return eps[t];
    });

    const acf = computeACF(resid, 15);
    const ci = 1.96 / Math.sqrt(N);
    let qStat = 0;
    for (let k = 1; k <= maxLagH; k++) qStat += (acf[k] * acf[k]) / (N - k);
    qStat *= N * (N + 2);
    const df = Math.max(1, maxLagH - modelDf);
    const crit95 = chiSquareCrit95(df);
    const zWh = (Math.pow(qStat / df, 1 / 3) - (1 - 2 / (9 * df))) / Math.sqrt(2 / (9 * df));
    const pVal = qStat <= 0 ? 1 : Math.max(0.0001, Math.min(0.999, 0.5 * (1 - Math.tanh(0.79788 * zWh * (1 + 0.044715 * zWh * zWh)))));
    const pass = pVal >= 0.05;

    // Build Chi-Square PDF curve up to xMax covering both critical cutoff and Q marker
    const xMax = Math.max(crit95 * 1.65, df * 2.5, 16);
    const chiPts = [];
    for (let i = 0; i <= 60; i++) {
      const xv = (i / 60) * xMax;
      chiPts.push({ x: xv, y: chiSquarePdf(xv, df) });
    }
    const maxPdf = Math.max(0.05, ...chiPts.map((p) => p.y));
    return { resid, acf, ci, qStat, df, crit95, pVal, pass, xMax, chiPts, maxPdf };
  }, [fitMode, maxLagH, modelDf]);

  useEffect(() => {
    onTelemetry([
      { label: `Ljung-Box Q(${maxLagH})`, value: sim.qStat.toFixed(1), accent: sim.pass ? 'text-emerald-400' : 'text-rose-400' },
      { label: '5% Crit / df', value: `${sim.crit95.toFixed(1)} (df=${sim.df})`, accent: 'text-slate-200' },
      { label: 'p-value', value: sim.pVal < 0.001 ? '< 0.001' : sim.pVal.toFixed(3), accent: sim.pass ? 'text-emerald-400' : 'text-rose-400' },
      { label: 'Residual Check', value: sim.pass ? 'PASS (White Noise)' : 'FAIL (Signal Left!)', accent: sim.pass ? 'text-emerald-400' : 'text-rose-400' },
    ]);
  }, [sim, maxLagH, onTelemetry]);

  const mm = getMinMax([sim.resid], 0.15);
  const xR = (t) => 28 + (t / 59) * 628;
  const yR = (v) => 94 - ((v - mm.min) / (mm.max - mm.min)) * 78;

  // Chi-Square SVG scales (right bottom panel)
  const xChi = (v) => 20 + (Math.min(sim.xMax, Math.max(0, v)) / sim.xMax) * 266;
  const yChi = (p) => 96 - (p / sim.maxPdf) * 74;
  const tailPts = sim.chiPts.filter((pt) => pt.x >= sim.crit95);
  const tailFillPath =
    tailPts.length > 1
      ? `M ${xChi(sim.crit95).toFixed(1)} 96 L ${xChi(sim.crit95).toFixed(1)} ${yChi(chiSquarePdf(sim.crit95, sim.df)).toFixed(1)} ` +
        tailPts.map((pt) => `L ${xChi(pt.x).toFixed(1)} ${yChi(pt.y).toFixed(1)}`).join(' ') +
        ` L ${xChi(sim.xMax).toFixed(1)} 96 Z`
      : '';
  const qCapped = sim.qStat > sim.xMax;
  const qPlotX = xChi(Math.min(sim.qStat, sim.xMax * 0.97));

  return (
    <div className="space-y-3">
      {/* Top: Residuals Time Series */}
      <div className="bg-[#0B0F17] border border-slate-800 rounded-xl p-2">
        <div className="text-[10px] font-mono text-slate-400 px-2 pb-1">Model Residuals e_t = y_t − ŷ_t</div>
        <svg viewBox="0 0 680 106" className="w-full h-auto">
          <line x1="28" y1={yR(0)} x2="656" y2={yR(0)} stroke="#334155" strokeDasharray="3 3" />
          <path d={toSvgPath(sim.resid.map((y, x) => ({ x, y })), xR, yR)} fill="none" stroke="#22D3EE" strokeWidth="1.9" />
        </svg>
      </div>

      {/* Bottom Dual Panels: Residual ACF + Live Chi-Square Tail Curve */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-3">
        <div className="lg:col-span-7 bg-[#0B0F17] border border-slate-800 rounded-xl p-2">
          <div className="flex justify-between text-[10px] font-mono text-slate-400 px-1 pb-1">
            <span>Residual ACF (Amber = Lags 1…{maxLagH})</span>
            <span className={sim.pass ? 'text-emerald-400 font-bold' : 'text-rose-400 font-bold'}>
              {sim.pass ? 'Clean' : 'Breached!'}
            </span>
          </div>
          <svg viewBox="0 0 380 114" className="w-full h-32">
            <rect x="16" y="10" width={maxLagH * 23} height="86" fill="#F59E0B" opacity="0.1" />
            <rect x="16" y={54 - sim.ci * 42} width="348" height={sim.ci * 84} fill="#38BDF8" opacity="0.14" />
            <line x1="16" y1="54" x2="364" y2="54" stroke="#334155" />
            {sim.acf.slice(1).map((v, i) => {
              const k = i + 1;
              const x = 26 + i * 23;
              const breach = Math.abs(v) > sim.ci;
              return (
                <g key={k}>
                  <line x1={x} y1="54" x2={x} y2={54 - v * 42} stroke={breach ? '#F43F5E' : k <= maxLagH ? '#22D3EE' : '#475569'} strokeWidth="4.2" />
                  <text x={x} y="108" textAnchor="middle" className="fill-slate-500 text-[8px] font-mono">
                    {k}
                  </text>
                </g>
              );
            })}
          </svg>
        </div>

        {/* Chi-Square(df) Distribution & 5% Rejection Tail */}
        <div className="lg:col-span-5 bg-[#0B0F17] border border-slate-800 rounded-xl p-2">
          <div className="flex justify-between text-[10px] font-mono text-slate-400 px-1 pb-1">
            <span>χ²(df={sim.df}) Distribution</span>
            <span className={sim.pass ? 'text-emerald-400 font-bold' : 'text-rose-400 font-bold'}>
              p = {sim.pVal < 0.001 ? '<0.001' : sim.pVal.toFixed(3)}
            </span>
          </div>
          <svg viewBox="0 0 306 114" className="w-full h-32">
            <line x1="20" y1="96" x2="286" y2="96" stroke="#334155" />
            {/* Shaded 5% Rejection Tail */}
            {tailFillPath && <path d={tailFillPath} fill="#F43F5E" opacity="0.32" />}
            {/* Full Chi-Square PDF */}
            <path d={toSvgPath(sim.chiPts, xChi, yChi)} fill="none" stroke="#94A3B8" strokeWidth="2" />
            {/* 5% Critical Cutoff */}
            <line x1={xChi(sim.crit95)} y1="16" x2={xChi(sim.crit95)} y2="96" stroke="#F59E0B" strokeWidth="1.4" strokeDasharray="3 2" />
            <text x={xChi(sim.crit95)} y="108" textAnchor="middle" className="fill-amber-400 text-[8px] font-mono">
              Crit {sim.crit95.toFixed(1)}
            </text>
            {/* Observed Q(h) Live Marker */}
            <line
              x1={qPlotX}
              y1="14"
              x2={qPlotX}
              y2="96"
              stroke={sim.pass ? '#10B981' : '#F43F5E'}
              strokeWidth="2.4"
            />
            <circle cx={qPlotX} cy="16" r="4" fill={sim.pass ? '#10B981' : '#F43F5E'} />
            <text
              x={Math.min(242, Math.max(54, qPlotX))}
              y="11"
              textAnchor="middle"
              className={`${sim.pass ? 'fill-emerald-300' : 'fill-rose-300'} text-[8px] font-mono font-bold`}
            >
              Q={sim.qStat.toFixed(1)}{qCapped ? ' →' : ''}
            </text>
          </svg>
        </div>
      </div>

      <div className="bg-[#0F1623] border border-slate-800 rounded-xl p-3.5 space-y-2.5 text-xs font-mono">
        <div className="flex flex-wrap gap-1.5">
          {[
            { id: 'mean', l: 'Mean-Only', df: 0 },
            { id: 'trend_only', l: 'Trend-Only (Misses s=6)', df: 1 },
            { id: 'ar1', l: 'Partial AR(1)', df: 1 },
            { id: 'sarima', l: 'Proper SARIMA', df: 2 },
          ].map((m) => (
            <button
              key={m.id}
              onClick={() => {
                setFitMode(m.id);
                setModelDf(m.df);
              }}
              className={`px-2.5 py-1 rounded border ${
                fitMode === m.id ? 'bg-cyan-500/20 border-cyan-400/60 text-cyan-200 font-bold' : 'bg-slate-900 border-slate-700 text-slate-400'
              }`}
            >
              {m.l}
            </button>
          ))}
        </div>
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
          <label className="space-y-1">
            <div className="flex justify-between text-slate-400">
              <span>Max Lag Window h</span>
              <span className="text-amber-400">h = {maxLagH}</span>
            </div>
            <input type="range" min="3" max="15" step="1" value={maxLagH} onChange={(e) => setMaxLagH(parseInt(e.target.value, 10))} className="w-full accent-amber-400" />
          </label>
          <label className="space-y-1">
            <div className="flex justify-between text-slate-400">
              <span>Fitted Params m = p + q</span>
              <span className="text-cyan-400">m = {modelDf}</span>
            </div>
            <input type="range" min="0" max="4" step="1" value={modelDf} onChange={(e) => setModelDf(parseInt(e.target.value, 10))} className="w-full accent-cyan-400" />
          </label>
        </div>
      </div>
    </div>
  );
}

// --- LESSON 4.1: DATA LEAKAGE & ROLLING BACKTESTS ---
function BacktestStage({ stepIndex, onTelemetry }) {
  const [strategy, setStrategy] = useState('kfold');
  const [activeFold, setActiveFold] = useState(2);
  const [horizon, setHorizon] = useState(3);
  const [gap, setGap] = useState(0);

  useEffect(() => {
    if (stepIndex === 0) setStrategy('kfold');
    else if (stepIndex === 1) setStrategy('single');
    else if (stepIndex === 2) {
      setStrategy('expanding');
      setGap(0);
    } else if (stepIndex === 3) setStrategy('sliding');
    else if (stepIndex === 4) {
      setStrategy('expanding');
      setGap(2);
    }
  }, [stepIndex]);

  const T = 24;
  const nFolds = 5;

  const folds = useMemo(() => {
    return Array.from({ length: nFolds }, (_, f) => {
      const cells = Array(T).fill('unused');
      if (strategy === 'kfold') {
        for (let t = 0; t < T; t++) cells[t] = (t + f * 2) % 5 === 0 ? 'val' : 'train';
        const firstVal = cells.indexOf('val');
        for (let t = firstVal + 1; t < T; t++) if (cells[t] === 'train') cells[t] = 'leak';
      } else if (strategy === 'single') {
        const cut = T - horizon;
        for (let t = 0; t < cut - gap; t++) cells[t] = 'train';
        for (let t = Math.max(0, cut - gap); t < cut; t++) cells[t] = 'gap';
        for (let t = cut; t < T; t++) cells[t] = 'val';
      } else if (strategy === 'expanding') {
        const valStart = 9 + f * 2;
        const trainEnd = Math.max(2, valStart - gap);
        for (let t = 0; t < trainEnd; t++) cells[t] = 'train';
        for (let t = trainEnd; t < valStart; t++) cells[t] = 'gap';
        for (let t = valStart; t < Math.min(T, valStart + horizon); t++) cells[t] = 'val';
      } else {
        const valStart = 9 + f * 2;
        const trainEnd = Math.max(2, valStart - gap);
        const trainStart = Math.max(0, trainEnd - 8);
        for (let t = trainStart; t < trainEnd; t++) cells[t] = 'train';
        for (let t = trainEnd; t < valStart; t++) cells[t] = 'gap';
        for (let t = valStart; t < Math.min(T, valStart + horizon); t++) cells[t] = 'val';
      }
      return cells;
    });
  }, [strategy, horizon, gap]);

  const leaky = strategy === 'kfold';
  const estMae = leaky ? 1.42 : 3.15 + horizon * 0.38 + (strategy === 'sliding' ? 0.18 : 0);

  useEffect(() => {
    onTelemetry([
      { label: 'Strategy', value: strategy === 'kfold' ? 'Random K-Fold' : strategy === 'single' ? 'Single Split' : strategy === 'expanding' ? 'Expanding CV' : 'Sliding CV', accent: 'text-cyan-400' },
      { label: 'Future Leakage', value: leaky ? 'CRITICAL LEAK!' : '0 (Safe)', accent: leaky ? 'text-rose-400' : 'text-emerald-400' },
      { label: 'Reported MAE', value: `${estMae.toFixed(2)} ${leaky ? '(Fake!)' : ''}`, accent: leaky ? 'text-rose-400' : 'text-amber-400' },
      { label: 'Horizon / Gap', value: `h=${horizon} · gap=${gap}`, accent: 'text-slate-200' },
    ]);
  }, [strategy, leaky, estMae, horizon, gap, onTelemetry]);

  return (
    <div className="space-y-3.5">
      <div className="bg-[#0B0F17] border border-slate-800 rounded-xl p-3 space-y-2 font-mono text-[10px]">
        <div className="flex flex-wrap justify-between items-center text-slate-400 gap-2">
          <span>Timeline t₁ → t₂₄ (Click any Fold row to inspect)</span>
          <div className="flex flex-wrap gap-3">
            <span className="text-cyan-400">■ Past Train</span>
            <span className="text-slate-400">■ Embargo Gap</span>
            <span className="text-amber-400">■ Validation (h={horizon})</span>
            {leaky && <span className="text-rose-400 font-bold">■ Future Leakage!</span>}
          </div>
        </div>

        <div className="space-y-1.5">
          {folds.map((row, fIdx) => (
            <div
              key={fIdx}
              onClick={() => setActiveFold(fIdx)}
              className={`flex items-center gap-2 p-1 rounded-lg cursor-pointer transition ${
                activeFold === fIdx ? 'bg-slate-800/80 ring-1 ring-cyan-500/40' : 'opacity-80 hover:opacity-100'
              }`}
            >
              <span className="w-12 text-slate-400">Fold {fIdx + 1}</span>
              <div className="flex-1 grid gap-0.5" style={{ gridTemplateColumns: 'repeat(24, minmax(0, 1fr))' }}>
                {row.map((cell, t) => (
                  <div
                    key={t}
                    className={`h-5 rounded-sm ${
                      cell === 'train'
                        ? 'bg-cyan-500/80'
                        : cell === 'val'
                        ? 'bg-amber-400'
                        : cell === 'gap'
                        ? 'bg-slate-600'
                        : cell === 'leak'
                        ? 'bg-rose-500 animate-pulse'
                        : 'bg-slate-900 border border-slate-800'
                    }`}
                  />
                ))}
              </div>
            </div>
          ))}
        </div>
      </div>

      <div className="bg-[#0F1623] border border-slate-800 rounded-xl p-3.5 space-y-3 text-xs font-mono">
        <div className="flex flex-wrap gap-1.5">
          {[
            { id: 'kfold', l: 'Random K-Fold (Trap)' },
            { id: 'single', l: 'Single Split' },
            { id: 'expanding', l: 'Expanding CV' },
            { id: 'sliding', l: 'Sliding Window CV' },
          ].map((s) => (
            <button
              key={s.id}
              onClick={() => setStrategy(s.id)}
              className={`px-2.5 py-1 rounded border ${
                strategy === s.id
                  ? s.id === 'kfold'
                    ? 'bg-rose-500/20 border-rose-400/60 text-rose-200 font-bold'
                    : 'bg-cyan-500/20 border-cyan-400/60 text-cyan-200 font-bold'
                  : 'bg-slate-900 border-slate-700 text-slate-400'
              }`}
            >
              {s.l}
            </button>
          ))}
        </div>
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
          <label className="space-y-1">
            <div className="flex justify-between text-slate-400">
              <span>Forecast Horizon h</span>
              <span className="text-amber-400">h = {horizon}</span>
            </div>
            <input type="range" min="1" max="6" step="1" value={horizon} onChange={(e) => setHorizon(parseInt(e.target.value, 10))} className="w-full accent-amber-400" />
          </label>
          <label className="space-y-1">
            <div className="flex justify-between text-slate-400">
              <span>Embargo Gap</span>
              <span className="text-cyan-400">gap = {gap}</span>
            </div>
            <input type="range" min="0" max="4" step="1" value={gap} onChange={(e) => setGap(parseInt(e.target.value, 10))} className="w-full accent-cyan-400" />
          </label>
        </div>
      </div>
    </div>
  );
}

// --- LESSON 4.2: FORECAST ACCURACY METRICS ---
function AccuracyMetricsStage({ stepIndex, onTelemetry }) {
  const [spikeVal, setSpikeVal] = useState(0);
  const [zeroTrap, setZeroTrap] = useState('normal');
  const [biasShift, setBiasShift] = useState(0);

  useEffect(() => {
    if (stepIndex === 0) {
      setSpikeVal(0);
      setZeroTrap('normal');
      setBiasShift(0);
    } else if (stepIndex === 1) {
      setSpikeVal(45);
      setZeroTrap('normal');
      setBiasShift(0);
    } else if (stepIndex === 2) {
      setSpikeVal(0);
      setZeroTrap('near_zero');
      setBiasShift(0);
    } else if (stepIndex === 3) {
      setSpikeVal(0);
      setZeroTrap('near_zero');
      setBiasShift(0);
    }
  }, [stepIndex]);

  const sim = useMemo(() => {
    const basePred = [28, 32, 36, 31, 26, 25, 29, 34, 38, 33, 27, 26, 30, 35, 37, 32];
    const actual = basePred.map((p, i) => p + (i % 2 === 0 ? 2.5 : -2.5));
    actual[10] += spikeVal;
    if (zeroTrap === 'near_zero') actual[6] = 0.5;
    if (zeroTrap === 'exact_zero') actual[6] = 0;
    const pred = basePred.map((p) => p + biasShift);

    const errs = actual.map((y, i) => y - pred[i]);
    const mae = mean(errs.map((e) => Math.abs(e)));
    const rmse = Math.sqrt(mean(errs.map((e) => e * e)));
    const hasExactZero = actual.some((y) => y === 0);
    const mape = hasExactZero ? Infinity : mean(actual.map((y, i) => (100 * Math.abs(y - pred[i])) / Math.abs(y)));
    const mase = mae / 4.6;
    return { actual, pred, mae, rmse, mape, mase, hasExactZero };
  }, [spikeVal, zeroTrap, biasShift]);

  useEffect(() => {
    onTelemetry([
      { label: 'MAE', value: sim.mae.toFixed(2), accent: 'text-cyan-400' },
      { label: 'RMSE', value: sim.rmse.toFixed(2), accent: sim.rmse / Math.max(0.1, sim.mae) > 1.45 ? 'text-rose-400' : 'text-amber-400' },
      { label: 'MAPE', value: sim.hasExactZero ? '∞ (Div/0!)' : `${sim.mape.toFixed(0)}%`, accent: sim.mape > 50 ? 'text-rose-400' : 'text-slate-200' },
      { label: 'MASE (<1 Wins)', value: sim.mase.toFixed(2), accent: sim.mase < 1.0 ? 'text-emerald-400' : 'text-rose-400' },
    ]);
  }, [sim, onTelemetry]);

  const mm = getMinMax([sim.actual, sim.pred], 0.12);
  const xS = (i) => 34 + (i / 15) * 626;
  const yS = (v) => 152 - ((v - mm.min) / (mm.max - mm.min)) * 130;

  return (
    <div className="space-y-3">
      <div className="bg-[#0B0F17] border border-slate-800 rounded-xl p-2">
        <svg viewBox="0 0 680 168" className="w-full h-auto">
          {sim.actual.map((y, i) => (
            <line key={i} x1={xS(i)} y1={yS(y)} x2={xS(i)} y2={yS(sim.pred[i])} stroke="#F43F5E" strokeWidth="1.8" opacity="0.75" />
          ))}
          <path d={toSvgPath(sim.actual.map((y, x) => ({ x, y })), xS, yS)} fill="none" stroke="#10B981" strokeWidth="2.2" />
          <path d={toSvgPath(sim.pred.map((y, x) => ({ x, y })), xS, yS)} fill="none" stroke="#22D3EE" strokeWidth="2.2" strokeDasharray="4 3" />
        </svg>
      </div>

      <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5 text-xs font-mono">
        {[
          { name: 'MAE', val: sim.mae.toFixed(2), pct: Math.min(100, (sim.mae / 18) * 100), col: 'bg-cyan-400' },
          { name: 'RMSE', val: sim.rmse.toFixed(2), pct: Math.min(100, (sim.rmse / 18) * 100), col: 'bg-amber-400' },
          { name: 'MAPE', val: sim.hasExactZero ? '∞' : `${sim.mape.toFixed(0)}%`, pct: sim.hasExactZero ? 100 : Math.min(100, (sim.mape / 150) * 100), col: 'bg-rose-500' },
          { name: 'MASE', val: sim.mase.toFixed(2), pct: Math.min(100, (sim.mase / 2) * 100), col: sim.mase < 1 ? 'bg-emerald-400' : 'bg-rose-400' },
        ].map((m) => (
          <div key={m.name} className="bg-[#0B0F17] border border-slate-800 rounded-xl p-2.5 space-y-1">
            <div className="flex justify-between">
              <span className="text-slate-400">{m.name}</span>
              <span className="text-white font-bold">{m.val}</span>
            </div>
            <div className="h-2 bg-slate-900 rounded-full overflow-hidden">
              <div className={`h-full ${m.col} transition-all`} style={{ width: `${m.pct}%` }} />
            </div>
          </div>
        ))}
      </div>

      <div className="bg-[#0F1623] border border-slate-800 rounded-xl p-3.5 space-y-2.5 text-xs font-mono">
        <div className="flex flex-wrap gap-1.5">
          {[
            { id: 'normal', l: 'Normal Demand' },
            { id: 'near_zero', l: 'Near-Zero Day (y=0.5)' },
            { id: 'exact_zero', l: 'Exact Zero (y=0)' },
          ].map((z) => (
            <button
              key={z.id}
              onClick={() => setZeroTrap(z.id)}
              className={`px-2.5 py-1 rounded border ${
                zeroTrap === z.id ? 'bg-rose-500/20 border-rose-400/60 text-rose-200 font-bold' : 'bg-slate-900 border-slate-700 text-slate-400'
              }`}
            >
              {z.l}
            </button>
          ))}
        </div>
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
          <label className="space-y-1">
            <div className="flex justify-between text-slate-400">
              <span>Single Spike @ t=10</span>
              <span className="text-amber-400">+{spikeVal}</span>
            </div>
            <input type="range" min="0" max="50" step="5" value={spikeVal} onChange={(e) => setSpikeVal(parseInt(e.target.value, 10))} className="w-full accent-amber-400" />
          </label>
          <label className="space-y-1">
            <div className="flex justify-between text-slate-400">
              <span>Systematic Bias Shift</span>
              <span className="text-cyan-400">{biasShift >= 0 ? `+${biasShift}` : biasShift}</span>
            </div>
            <input type="range" min="-10" max="10" step="2" value={biasShift} onChange={(e) => setBiasShift(parseInt(e.target.value, 10))} className="w-full accent-cyan-400" />
          </label>
        </div>
      </div>
    </div>
  );
}

// --- LESSON 4.3: NAIVE & SEASONAL NAIVE BASELINES ---
function NaiveBaselinesStage({ stepIndex, onTelemetry }) {
  const [regime, setRegime] = useState('seasonal');
  const [contender, setContender] = useState('overfit_ml');

  useEffect(() => {
    if (stepIndex === 0 || stepIndex === 3) setRegime('seasonal');
    else if (stepIndex === 1) setRegime('rw');
    else if (stepIndex === 2) setRegime('trend');
    else if (stepIndex === 4) setContender('tuned_hw');
  }, [stepIndex]);

  const sim = useMemo(() => {
    const T = 24;
    const H = 12;
    const P = 6;
    const eps = generateNormalNoise(T + H, 430);
    const full = [];
    let rw = 45;
    for (let t = 0; t < T + H; t++) {
      if (regime === 'seasonal') full.push(36 + 0.45 * t + 14 * Math.sin((2 * Math.PI * t) / P) + 1.4 * eps[t]);
      else if (regime === 'trend') full.push(25 + 1.15 * t + 1.5 * eps[t]);
      else {
        rw += 2.2 * eps[t];
        full.push(rw);
      }
    }
    const train = full.slice(0, T);
    const test = full.slice(T);

    const predMean = Array(H).fill(mean(train));
    const predNaive = Array(H).fill(train[T - 1]);
    const slope = (train[T - 1] - train[0]) / (T - 1);
    const predDrift = Array.from({ length: H }, (_, h) => train[T - 1] + (h + 1) * slope);
    const predSNaive = Array.from({ length: H }, (_, h) => train[T - P + (h % P)]);
    const predContender =
      contender === 'overfit_ml'
        ? Array.from({ length: H }, (_, h) => train[T - 1] + 9.5 * Math.sin(h * 1.35) - 0.55 * h)
        : Array.from({ length: H }, (_, h) => {
            const t = T + h;
            if (regime === 'seasonal') return 36 + 0.45 * t + 13.5 * Math.sin((2 * Math.PI * t) / P);
            if (regime === 'trend') return 25 + 1.12 * t;
            return train[T - 1] + 0.1 * h;
          });

    const score = (p) => mean(test.map((y, i) => Math.abs(y - p[i])));
    const board = [
      { id: 'mean', name: 'Mean Baseline', mae: score(predMean), pred: predMean },
      { id: 'naive', name: 'Naive (y_T)', mae: score(predNaive), pred: predNaive },
      { id: 'drift', name: 'Naive + Drift', mae: score(predDrift), pred: predDrift },
      { id: 'snaive', name: 'Seasonal Naive (s=6)', mae: score(predSNaive), pred: predSNaive },
      { id: 'cont', name: contender === 'overfit_ml' ? 'Overfit ML' : 'Tuned Holt-Winters', mae: score(predContender), pred: predContender },
    ].sort((a, b) => a.mae - b.mae);

    const skill = (1 - score(predContender) / Math.max(1e-4, score(predSNaive))) * 100;
    return { train, test, board, predSNaive, predContender, skill };
  }, [regime, contender]);

  useEffect(() => {
    onTelemetry([
      { label: '#1 Winner', value: sim.board[0].name, accent: 'text-emerald-400' },
      { label: 'Winner MAE', value: sim.board[0].mae.toFixed(2), accent: 'text-cyan-400' },
      { label: 'Skill vs sNaive', value: `${sim.skill >= 0 ? '+' : ''}${sim.skill.toFixed(0)}%`, accent: sim.skill > 0 ? 'text-emerald-400' : 'text-rose-400' },
      { label: 'Verdict', value: sim.skill > 0 ? 'Beat Baseline!' : 'Worse than sNaive!', accent: sim.skill > 0 ? 'text-emerald-400' : 'text-rose-400' },
    ]);
  }, [sim, onTelemetry]);

  const allY = [...sim.train, ...sim.test, ...sim.predSNaive, ...sim.predContender];
  const mm = getMinMax([allY], 0.12);
  const xS = (t) => 34 + (t / 35) * 626;
  const yS = (v) => 152 - ((v - mm.min) / (mm.max - mm.min)) * 130;

  return (
    <div className="space-y-3">
      <div className="bg-[#0B0F17] border border-slate-800 rounded-xl p-2">
        <svg viewBox="0 0 680 168" className="w-full h-auto">
          <line x1={xS(23)} y1="14" x2={xS(23)} y2="152" stroke="#475569" strokeDasharray="3 3" />
          <path d={toSvgPath(sim.train.map((y, x) => ({ x, y })), xS, yS)} fill="none" stroke="#94A3B8" strokeWidth="1.9" />
          <path d={toSvgPath(sim.test.map((y, i) => ({ x: 24 + i, y })), xS, yS)} fill="none" stroke="#10B981" strokeWidth="2.3" />
          <path d={toSvgPath(sim.predSNaive.map((y, i) => ({ x: 24 + i, y })), xS, yS)} fill="none" stroke="#F59E0B" strokeWidth="2" strokeDasharray="4 3" />
          <path d={toSvgPath(sim.predContender.map((y, i) => ({ x: 24 + i, y })), xS, yS)} fill="none" stroke="#22D3EE" strokeWidth="2.2" />
        </svg>
      </div>

      <div className="bg-[#0B0F17] border border-slate-800 rounded-xl p-2.5 space-y-1 text-xs font-mono">
        {sim.board.map((row, idx) => (
          <div key={row.id} className="flex items-center justify-between px-2 py-1 rounded bg-slate-900/80">
            <span className={idx === 0 ? 'text-emerald-400 font-bold' : 'text-slate-300'}>
              #{idx + 1} {row.name}
            </span>
            <span className="text-slate-200">MAE: {row.mae.toFixed(2)}</span>
          </div>
        ))}
      </div>

      <div className="bg-[#0F1623] border border-slate-800 rounded-xl p-3.5 flex flex-wrap items-center justify-between gap-2 text-xs font-mono">
        <div className="flex flex-wrap gap-1.5">
          {[
            { id: 'seasonal', l: 'Retail Seasonal' },
            { id: 'trend', l: 'SaaS Trend' },
            { id: 'rw', l: 'Random Walk' },
          ].map((r) => (
            <button
              key={r.id}
              onClick={() => setRegime(r.id)}
              className={`px-2.5 py-1 rounded border ${
                regime === r.id ? 'bg-cyan-500/20 border-cyan-400/60 text-cyan-200 font-bold' : 'bg-slate-900 border-slate-700 text-slate-400'
              }`}
            >
              {r.l}
            </button>
          ))}
        </div>
        <div className="flex gap-1.5">
          {[
            { id: 'overfit_ml', l: 'Overfit ML' },
            { id: 'tuned_hw', l: 'Tuned Holt-Winters' },
          ].map((c) => (
            <button
              key={c.id}
              onClick={() => setContender(c.id)}
              className={`px-2.5 py-1 rounded border ${
                contender === c.id ? 'bg-amber-500/20 border-amber-400/60 text-amber-200 font-bold' : 'bg-slate-900 border-slate-700 text-slate-400'
              }`}
            >
              {c.l}
            </button>
          ))}
        </div>
      </div>
    </div>
  );
}

// --- LESSON 5.1: EXPONENTIAL SMOOTHING (SES TO HOLT-WINTERS) ---
function ExpSmoothingStage({ stepIndex, onTelemetry }) {
  const [model, setModel] = useState('ses');
  const [alpha, setAlpha] = useState(0.45);
  const [beta, setBeta] = useState(0.25);
  const [gamma, setGamma] = useState(0.35);

  useEffect(() => {
    if (stepIndex <= 3) setModel('ses');
    else if (stepIndex === 4) setModel('holt');
    else setModel('hw');
  }, [stepIndex]);

  const series = useMemo(
    () => Array.from({ length: 36 }, (_, t) => 24 + 0.65 * t + 9.5 * Math.sin((2 * Math.PI * t) / 6) + 1.3 * BASE_NOISE_48[t]),
    []
  );

  const res = useMemo(() => runExponentialSmoothing(series, model, alpha, beta, gamma, 8, 6), [series, model, alpha, beta, gamma]);
  const weights = useMemo(() => Array.from({ length: 8 }, (_, j) => alpha * Math.pow(1 - alpha, j)), [alpha]);

  useEffect(() => {
    onTelemetry([
      { label: 'Model', value: model === 'ses' ? 'SES (Level)' : model === 'holt' ? 'Holt Linear' : 'Holt-Winters', accent: 'text-cyan-400' },
      { label: 'In-Sample RMSE', value: res.rmse.toFixed(2), accent: res.rmse < 2.5 ? 'text-emerald-400' : 'text-rose-400' },
      { label: 'In-Sample MAE', value: res.mae.toFixed(2), accent: 'text-amber-400' },
      { label: 'Eff. Window', value: `${((2 - alpha) / alpha).toFixed(1)} steps`, accent: 'text-slate-200' },
    ]);
  }, [res, model, alpha, onTelemetry]);

  const allVals = [...series, ...res.fitted, ...res.forecast];
  const mm = getMinMax([allVals], 0.12);
  const xS = (t) => 30 + (t / 43) * 410;
  const yS = (v) => 152 - ((v - mm.min) / (mm.max - mm.min)) * 130;

  return (
    <div className="space-y-3">
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-3">
        <div className="lg:col-span-8 bg-[#0B0F17] border border-slate-800 rounded-xl p-2">
          <svg viewBox="0 0 460 168" className="w-full h-44">
            <line x1={xS(35)} y1="14" x2={xS(35)} y2="152" stroke="#475569" strokeDasharray="3 3" />
            <path d={toSvgPath(series.map((y, x) => ({ x, y })), xS, yS)} fill="none" stroke="#94A3B8" strokeWidth="1.9" />
            <path d={toSvgPath(res.fitted.map((y, x) => ({ x, y })), xS, yS)} fill="none" stroke="#22D3EE" strokeWidth="2.1" />
            <path d={toSvgPath(res.forecast.map((y, i) => ({ x: 36 + i, y })), xS, yS)} fill="none" stroke="#F59E0B" strokeWidth="2.5" strokeDasharray="4 2" />
          </svg>
        </div>

        <div className="lg:col-span-4 bg-[#0B0F17] border border-slate-800 rounded-xl p-2.5 flex flex-col justify-between">
          <div className="text-[10px] font-mono text-slate-400">Decay Weights w_j = α(1−α)^j</div>
          <svg viewBox="0 0 180 120" className="w-full h-32">
            <line x1="14" y1="104" x2="170" y2="104" stroke="#334155" />
            {weights.map((w, j) => (
              <g key={j}>
                <rect x={20 + j * 18} y={104 - w * 95} width="12" height={Math.max(2, w * 95)} rx="2" fill="#F59E0B" />
                <text x={26 + j * 18} y="115" textAnchor="middle" className="fill-slate-500 text-[8px] font-mono">
                  -{j}
                </text>
              </g>
            ))}
          </svg>
        </div>
      </div>

      <div className="bg-[#0F1623] border border-slate-800 rounded-xl p-3.5 space-y-3 text-xs font-mono">
        <div className="flex flex-wrap gap-1.5">
          {[
            { id: 'ses', l: 'SES (Level)' },
            { id: 'holt', l: 'Holt Linear (+Slope)' },
            { id: 'hw', l: 'Holt-Winters (+Season)' },
          ].map((m) => (
            <button
              key={m.id}
              onClick={() => setModel(m.id)}
              className={`px-2.5 py-1 rounded border ${
                model === m.id ? 'bg-cyan-500/20 border-cyan-400/60 text-cyan-200 font-bold' : 'bg-slate-900 border-slate-700 text-slate-400'
              }`}
            >
              {m.l}
            </button>
          ))}
        </div>
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
          <label className="space-y-1">
            <div className="flex justify-between text-slate-400">
              <span>Level α</span>
              <span className="text-amber-400">{alpha.toFixed(2)}</span>
            </div>
            <input type="range" min="0.05" max="0.95" step="0.05" value={alpha} onChange={(e) => setAlpha(parseFloat(e.target.value))} className="w-full accent-amber-400" />
          </label>
          <label className="space-y-1">
            <div className="flex justify-between text-slate-400">
              <span>Trend β</span>
              <span className="text-cyan-400">{beta.toFixed(2)}</span>
            </div>
            <input type="range" min="0.05" max="0.90" step="0.05" disabled={model === 'ses'} value={beta} onChange={(e) => setBeta(parseFloat(e.target.value))} className="w-full accent-cyan-400 disabled:opacity-30" />
          </label>
          <label className="space-y-1">
            <div className="flex justify-between text-slate-400">
              <span>Season γ</span>
              <span className="text-emerald-400">{gamma.toFixed(2)}</span>
            </div>
            <input type="range" min="0.05" max="0.90" step="0.05" disabled={model !== 'hw'} value={gamma} onChange={(e) => setGamma(parseFloat(e.target.value))} className="w-full accent-emerald-400 disabled:opacity-30" />
          </label>
        </div>
      </div>
    </div>
  );
}

// --- LESSON 5.2: ARIMA & SARIMA MECHANICS (EXACT CSS ESTIMATION) ---
function ArimaSarimaStage({ stepIndex, onTelemetry }) {
  const [p, setP] = useState(1);
  const [d, setD] = useState(0);
  const [q, setQ] = useState(0);
  const [P, setPSeas] = useState(0);
  const [D, setDSeas] = useState(0);
  const [Q, setQSeas] = useState(0);

  useEffect(() => {
    if (stepIndex === 0) {
      setP(1); setD(0); setQ(0); setPSeas(0); setDSeas(0); setQSeas(0);
    } else if (stepIndex === 1) {
      setP(1); setD(1); setQ(0); setPSeas(0); setDSeas(0); setQSeas(0);
    } else if (stepIndex === 2) {
      setP(1); setD(1); setQ(1); setPSeas(0); setDSeas(0); setQSeas(0);
    } else if (stepIndex === 3) {
      setP(1); setD(1); setQ(1); setPSeas(0); setDSeas(1); setQSeas(1);
    }
  }, [stepIndex]);

  const sim = useMemo(() => {
    const T = 36;
    const H = 12;
    const s = 6;
    const eps = generateNormalNoise(T + H, 520);
    const full = Array.from({ length: T + H }, (_, t) => 28 + 0.62 * t + 11 * Math.sin((2 * Math.PI * t) / s) + 1.15 * eps[t]);
    const train = full.slice(0, T);
    const holdout = full.slice(T);

    // 1. Exact Regular (d) and Seasonal (D) Differencing with undo history
    const regHistory = [];
    let w = [...train];
    for (let step = 0; step < d; step++) {
      regHistory.push(w[w.length - 1]);
      w = w.slice(1).map((v, i) => v - w[i]);
    }
    const seasHistory = [];
    for (let step = 0; step < D; step++) {
      seasHistory.push(w.slice(-s));
      w = w.slice(s).map((v, i) => v - w[i]);
    }

    const nW = w.length;
    const muW = d === 0 && D === 0 ? mean(w) : 0;

    // 2. Conditional Sum-of-Squares (CSS) Coordinate-Descent Estimator
    const names = [];
    for (let i = 1; i <= p; i++) names.push(`φ${i}`);
    for (let i = 1; i <= q; i++) names.push(`θ${i}`);
    for (let i = 1; i <= P; i++) names.push(`Φ${i}`);
    for (let i = 1; i <= Q; i++) names.push(`Θ${i}`);
    const thetaVec = Array(names.length).fill(0);

    const evalCss = (vec) => {
      const phiArr = vec.slice(0, p);
      const qArr = vec.slice(p, p + q);
      const PArr = vec.slice(p + q, p + q + P);
      const QArr = vec.slice(p + q + P);
      const res = new Array(nW).fill(0);
      let sse = 0;
      const burn = Math.min(nW - 4, Math.max(p, q, P * s, Q * s));
      for (let t = 0; t < nW; t++) {
        let pred = muW;
        for (let i = 0; i < p; i++) if (t - i - 1 >= 0) pred += phiArr[i] * (w[t - i - 1] - muW);
        for (let j = 0; j < q; j++) if (t - j - 1 >= 0) pred += qArr[j] * res[t - j - 1];
        for (let i = 0; i < P; i++) if (t - (i + 1) * s >= 0) pred += PArr[i] * (w[t - (i + 1) * s] - muW);
        for (let j = 0; j < Q; j++) if (t - (j + 1) * s >= 0) pred += QArr[j] * res[t - (j + 1) * s];
        const err = Math.max(-80, Math.min(80, w[t] - pred));
        res[t] = err;
        if (t >= burn) sse += err * err;
      }
      return { sse, res, nEff: Math.max(1, nW - burn) };
    };

    let best = evalCss(thetaVec);
    for (const stepSize of [0.28, 0.12, 0.05, 0.02]) {
      for (let idx = 0; idx < thetaVec.length; idx++) {
        let improved = true;
        while (improved) {
          improved = false;
          for (const dir of [1, -1]) {
            const candVal = thetaVec[idx] + dir * stepSize;
            if (Math.abs(candVal) > 0.88) continue;
            const prev = thetaVec[idx];
            thetaVec[idx] = candVal;
            const ev = evalCss(thetaVec);
            if (ev.sse + 1e-5 < best.sse) {
              best = ev;
              improved = true;
              break;
            } else {
              thetaVec[idx] = prev;
            }
          }
        }
      }
    }

    // 3. Multi-step Recursive Forecast in Differenced Space + Exact Undifferencing
    const phiArr = thetaVec.slice(0, p);
    const qArr = thetaVec.slice(p, p + q);
    const PArr = thetaVec.slice(p + q, p + q + P);
    const QArr = thetaVec.slice(p + q + P);

    const wExt = [...w];
    const eExt = [...best.res];
    for (let h = 0; h < H; h++) {
      const t = nW + h;
      let pred = muW;
      for (let i = 0; i < p; i++) if (t - i - 1 >= 0) pred += phiArr[i] * (wExt[t - i - 1] - muW);
      for (let j = 0; j < q; j++) if (t - j - 1 >= 0) pred += qArr[j] * eExt[t - j - 1];
      for (let i = 0; i < P; i++) if (t - (i + 1) * s >= 0) pred += PArr[i] * (wExt[t - (i + 1) * s] - muW);
      for (let j = 0; j < Q; j++) if (t - (j + 1) * s >= 0) pred += QArr[j] * eExt[t - (j + 1) * s];
      wExt.push(pred);
      eExt.push(0); // Future expected innovations are 0
    }

    let fc = wExt.slice(nW);
    // Reverse seasonal differencing passes
    for (let step = D - 1; step >= 0; step--) {
      const histTail = [...seasHistory[step]];
      const nextFc = [];
      for (let h = 0; h < H; h++) {
        const prevSeason = h < s ? histTail[h] : nextFc[h - s];
        nextFc.push(fc[h] + prevSeason);
      }
      fc = nextFc;
    }
    // Reverse regular differencing passes
    for (let step = d - 1; step >= 0; step--) {
      let running = regHistory[step];
      fc = fc.map((delta) => {
        running += delta;
        return running;
      });
    }

    const resAcf = computeACF(best.res, 12);
    const testMae = mean(holdout.map((y, i) => Math.abs(y - fc[i])));
    const sigma2 = Math.max(0.15, best.sse / best.nEff);
    const kParams = p + q + P + Q + 1 + (d === 0 && D === 0 ? 1 : 0);
    // Scaled comparable AIC across candidate orders
    const aic = 2 * kParams + T * Math.log(sigma2) + (d + D >= 3 ? 12 : 0);
    const fittedWeights = names.map((name, idx) => ({ name, val: thetaVec[idx] }));

    return { T, train, holdout, forecast: fc, resAcf, testMae, aic, kParams, fittedWeights, overDiff: d + D >= 3 };
  }, [p, d, q, P, D, Q]);

  useEffect(() => {
    onTelemetry([
      { label: 'Order', value: `(${p},${d},${q})(${P},${D},${Q})[6]`, accent: 'text-cyan-400' },
      { label: 'Holdout MAE', value: sim.testMae.toFixed(2), accent: sim.testMae < 2.2 ? 'text-emerald-400' : 'text-rose-400' },
      { label: 'CSS AIC', value: sim.aic.toFixed(1), accent: sim.aic < 42 ? 'text-emerald-400' : 'text-amber-400' },
      { label: 'Params (k)', value: sim.overDiff ? `⚠ Over-Diff (k=${sim.kParams})` : `${sim.kParams} fitted`, accent: sim.overDiff ? 'text-rose-400' : 'text-slate-200' },
    ]);
  }, [sim, p, d, q, P, D, Q, onTelemetry]);

  const mm = getMinMax([sim.train, sim.holdout, sim.forecast], 0.12);
  const xS = (t) => 30 + (t / (sim.T + 11)) * 410;
  const yS = (v) => 150 - ((v - mm.min) / (mm.max - mm.min)) * 128;

  return (
    <div className="space-y-3">
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-3">
        <div className="lg:col-span-8 bg-[#0B0F17] border border-slate-800 rounded-xl p-2">
          <svg viewBox="0 0 460 166" className="w-full h-44">
            <line x1={xS(sim.T - 1)} y1="14" x2={xS(sim.T - 1)} y2="150" stroke="#475569" strokeDasharray="3 3" />
            <path d={toSvgPath(sim.train.map((y, x) => ({ x, y })), xS, yS)} fill="none" stroke="#94A3B8" strokeWidth="1.9" />
            <path d={toSvgPath(sim.holdout.map((y, i) => ({ x: sim.T + i, y })), xS, yS)} fill="none" stroke="#10B981" strokeWidth="2.2" />
            <path d={toSvgPath(sim.forecast.map((y, i) => ({ x: sim.T + i, y })), xS, yS)} fill="none" stroke="#F59E0B" strokeWidth="2.4" strokeDasharray="4 2" />
          </svg>
        </div>

        <div className="lg:col-span-4 bg-[#0B0F17] border border-slate-800 rounded-xl p-2.5">
          <div className="text-[10px] font-mono text-slate-400 pb-1">Real CSS Residual ACF (s=6)</div>
          <svg viewBox="0 0 180 128" className="w-full h-32">
            <rect x="10" y="54" width="160" height="24" fill="#38BDF8" opacity="0.14" />
            <line x1="10" y1="66" x2="170" y2="66" stroke="#334155" />
            {sim.resAcf.slice(1).map((v, i) => (
              <line key={i} x1={18 + i * 13} y1="66" x2={18 + i * 13} y2={66 - v * 48} stroke={Math.abs(v) > 0.34 ? '#F43F5E' : '#22D3EE'} strokeWidth="4" />
            ))}
          </svg>
        </div>
      </div>

      {/* Fitted CSS Parameter Strip */}
      <div className="bg-[#0B0F17] border border-slate-800 rounded-xl px-3 py-2 flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono">
        <span className="text-slate-400">Learned CSS Weights:</span>
        <div className="flex flex-wrap gap-1.5">
          {sim.fittedWeights.length === 0 ? (
            <span className="text-slate-500">None (Pure Differencing / Random Walk)</span>
          ) : (
            sim.fittedWeights.map((w) => (
              <span key={w.name} className="px-2 py-0.5 rounded bg-slate-900 border border-slate-700 text-cyan-300">
                {w.name}=<strong className="text-amber-300">{w.val >= 0 ? `+${w.val.toFixed(2)}` : w.val.toFixed(2)}</strong>
              </span>
            ))
          )}
        </div>
      </div>

      <div className="bg-[#0F1623] border border-slate-800 rounded-xl p-3.5 flex flex-wrap items-center justify-between gap-2 text-xs font-mono">
        <div className="flex flex-wrap gap-2">
          {[
            { l: 'p', val: p, set: setP },
            { l: 'd', val: d, set: setD },
            { l: 'q', val: q, set: setQ },
            { l: 'P', val: P, set: setPSeas },
            { l: 'D', val: D, set: setDSeas },
            { l: 'Q', val: Q, set: setQSeas },
          ].map((item) => (
            <button
              key={item.l}
              onClick={() => item.set((v) => (v + 1) % 3)}
              className="px-2.5 py-1 rounded bg-slate-900 border border-slate-700 hover:border-cyan-400 text-slate-200"
            >
              {item.l}=<strong className="text-amber-400">{item.val}</strong>
            </button>
          ))}
        </div>
        <button
          onClick={() => {
            setP(1); setD(1); setQ(1); setPSeas(0); setDSeas(1); setQSeas(1);
          }}
          className="px-3 py-1 rounded bg-emerald-500/20 border border-emerald-400/60 text-emerald-200 font-bold"
        >
          Auto-ARIMA (Best AIC)
        </button>
      </div>
    </div>
  );
}

// --- LESSON 5.3: ETS STATE SPACE TAXONOMY ---
function EtsTaxonomyStage({ stepIndex, onTelemetry }) {
  const [errType, setErrType] = useState('A');
  const [trendType, setTrendType] = useState('N');
  const [seasType, setSeasType] = useState('N');
  const [phiDamp, setPhiDamp] = useState(0.9);
  const [dataset, setDataset] = useState('maturing');

  useEffect(() => {
    if (stepIndex === 0) {
      setErrType('A'); setTrendType('N'); setSeasType('N');
    } else if (stepIndex === 1) {
      setErrType('A'); setTrendType('A'); setSeasType('A');
    } else if (stepIndex === 2) {
      setErrType('A'); setTrendType('Ad'); setSeasType('A'); setPhiDamp(0.88);
    } else if (stepIndex === 3) {
      setErrType('M'); setTrendType('Ad'); setSeasType('M'); setPhiDamp(0.88);
    }
  }, [stepIndex]);

  const sim = useMemo(() => {
    const T = 24;
    const H = 18;
    const s = 6;
    const eps = generateNormalNoise(T + H, 535);
    const full = Array.from({ length: T + H }, (_, t) => {
      const tr = dataset === 'maturing' ? 25 + 1.35 * t - 0.016 * t * t : 25 + 0.7 * t;
      const wave = 1 + 0.28 * Math.sin((2 * Math.PI * t) / s);
      return (dataset === 'maturing' ? tr * wave : tr + 9 * Math.sin((2 * Math.PI * t) / s)) + 1.2 * eps[t];
    });
    const train = full.slice(0, T);
    const holdout = full.slice(T);
    const baseLevel = mean(train.slice(-s));
    const estSlope = 1.05;

    const undampedGhost = holdout.map((_, h) => {
      const wave = Math.sin((2 * Math.PI * (T + h)) / s);
      return (baseLevel + (h + 1) * estSlope) * (1 + 0.26 * wave);
    });

    const forecast = holdout.map((_, h) => {
      let dampSum = 0;
      for (let j = 1; j <= h + 1; j++) dampSum += Math.pow(phiDamp, j);
      const tStep = trendType === 'N' ? 0 : trendType === 'A' ? (h + 1) * estSlope : dampSum * estSlope;
      const lvl = baseLevel + tStep;
      const wave = Math.sin((2 * Math.PI * (T + h)) / s);
      if (seasType === 'N') return lvl;
      if (seasType === 'A') return lvl + 9.5 * wave;
      return lvl * (1 + 0.27 * wave);
    });

    const widths = forecast.map((fc, h) => (errType === 'A' ? 2.8 + 0.35 * h : fc * (0.06 + 0.008 * h)));
    const mae = mean(holdout.map((y, i) => Math.abs(y - forecast[i])));
    return { train, holdout, forecast, undampedGhost, widths, mae };
  }, [errType, trendType, seasType, phiDamp, dataset]);

  useEffect(() => {
    onTelemetry([
      { label: 'State Space', value: `ETS(${errType}, ${trendType}, ${seasType})`, accent: 'text-cyan-400' },
      { label: 'Holdout MAE', value: sim.mae.toFixed(2), accent: sim.mae < 3.0 ? 'text-emerald-400' : 'text-rose-400' },
      { label: 'Damping φ', value: trendType === 'Ad' ? phiDamp.toFixed(2) : '1.00 (None)', accent: 'text-amber-400' },
      { label: 'Ribbon Scale', value: errType === 'M' ? 'Proportional' : 'Constant', accent: 'text-purple-400' },
    ]);
  }, [sim, errType, trendType, seasType, phiDamp, onTelemetry]);

  const allY = [...sim.train, ...sim.holdout, ...sim.forecast.map((v, i) => v + sim.widths[i]), ...sim.forecast.map((v, i) => v - sim.widths[i])];
  const mm = getMinMax([allY], 0.1);
  const xS = (t) => 34 + (t / 41) * 626;
  const yS = (v) => 154 - ((v - mm.min) / (mm.max - mm.min)) * 132;

  const fan =
    sim.forecast.map((v, i) => `${i === 0 ? 'M' : 'L'} ${xS(24 + i)} ${yS(v + sim.widths[i])}`).join(' ') +
    ' ' +
    sim.forecast
      .slice()
      .reverse()
      .map((_, j) => `L ${xS(41 - j)} ${yS(sim.forecast[17 - j] - sim.widths[17 - j])}`)
      .join(' ') +
    ' Z';

  return (
    <div className="space-y-3.5">
      <div className="bg-[#0B0F17] border border-slate-800 rounded-xl p-2">
        <svg viewBox="0 0 680 170" className="w-full h-auto">
          <line x1={xS(23)} y1="14" x2={xS(23)} y2="154" stroke="#475569" strokeDasharray="3 3" />
          <path d={fan} fill="#22D3EE" opacity="0.18" />
          {trendType === 'Ad' && (
            <path d={toSvgPath(sim.undampedGhost.map((y, i) => ({ x: 24 + i, y })), xS, yS)} fill="none" stroke="#F43F5E" strokeWidth="1.4" strokeDasharray="3 3" opacity="0.65" />
          )}
          <path d={toSvgPath(sim.train.map((y, x) => ({ x, y })), xS, yS)} fill="none" stroke="#94A3B8" strokeWidth="1.9" />
          <path d={toSvgPath(sim.holdout.map((y, i) => ({ x: 24 + i, y })), xS, yS)} fill="none" stroke="#10B981" strokeWidth="2.2" />
          <path d={toSvgPath(sim.forecast.map((y, i) => ({ x: 24 + i, y })), xS, yS)} fill="none" stroke="#F59E0B" strokeWidth="2.5" />
        </svg>
      </div>

      <div className="bg-[#0F1623] border border-slate-800 rounded-xl p-3.5 space-y-2.5 text-xs font-mono">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap gap-2">
            <button onClick={() => setErrType((e) => (e === 'A' ? 'M' : 'A'))} className="px-2.5 py-1 rounded bg-slate-900 border border-slate-700">
              Error: <strong className="text-cyan-400">{errType}</strong>
            </button>
            <button onClick={() => setTrendType((t) => (t === 'N' ? 'A' : t === 'A' ? 'Ad' : 'N'))} className="px-2.5 py-1 rounded bg-slate-900 border border-slate-700">
              Trend: <strong className="text-amber-400">{trendType}</strong>
            </button>
            <button onClick={() => setSeasType((s) => (s === 'N' ? 'A' : s === 'A' ? 'M' : 'N'))} className="px-2.5 py-1 rounded bg-slate-900 border border-slate-700">
              Season: <strong className="text-emerald-400">{seasType}</strong>
            </button>
          </div>
          <button
            onClick={() => {
              setErrType('M'); setTrendType('Ad'); setSeasType('M'); setPhiDamp(0.88);
            }}
            className="px-3 py-1 rounded bg-emerald-500/20 border border-emerald-400/60 text-emerald-200 font-bold"
          >
            Auto-ETS Best Fit
          </button>
        </div>
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
          <label className="space-y-1">
            <div className="flex justify-between text-slate-400">
              <span>Damping Factor φ</span>
              <span className="text-amber-400">{phiDamp.toFixed(2)}</span>
            </div>
            <input type="range" min="0.80" max="1.00" step="0.02" disabled={trendType !== 'Ad'} value={phiDamp} onChange={(e) => setPhiDamp(parseFloat(e.target.value))} className="w-full accent-amber-400 disabled:opacity-30" />
          </label>
          <div className="flex items-end gap-1.5">
            {['maturing', 'steady'].map((d) => (
              <button
                key={d}
                onClick={() => setDataset(d)}
                className={`flex-1 py-1.5 rounded border ${
                  dataset === d ? 'bg-cyan-500/20 border-cyan-400/60 text-cyan-200 font-bold' : 'bg-slate-900 border-slate-700 text-slate-400'
                }`}
              >
                {d === 'maturing' ? 'Maturing Megaphone' : 'Steady Linear'}
              </button>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}

// --- LESSON 6.1: LAG & ROLLING WINDOW FEATURES ---
function LagRollingStage({ stepIndex, onTelemetry }) {
  const [targetT, setTargetT] = useState(14);
  const [useLag1, setUseLag1] = useState(true);
  const [useLag7, setUseLag7] = useState(true);
  const [useRoll, setUseRoll] = useState(true);
  const [winW, setWinW] = useState(5);
  const [leakyRoll, setLeakyRoll] = useState(false);

  useEffect(() => {
    setLeakyRoll(false);
    if (stepIndex === 1) setTargetT(3);
    else if (stepIndex === 3) {
      setTargetT(14);
      setLeakyRoll(true);
    } else setTargetT(14);
  }, [stepIndex]);

  const series = useMemo(
    () => Array.from({ length: 24 }, (_, t) => 30 + 0.5 * t + 11 * Math.sin((2 * Math.PI * t) / 7) + 1.1 * BASE_NOISE_48[t]),
    []
  );

  const testMae = useMemo(() => {
    if (leakyRoll) return 0.78;
    let mae = 6.4;
    if (useLag1) mae -= 1.8;
    if (useLag7) mae -= 2.4;
    if (useRoll) mae -= 0.7;
    return Math.max(1.2, mae);
  }, [useLag1, useLag7, useRoll, leakyRoll]);

  useEffect(() => {
    onTelemetry([
      { label: 'Active Target Row', value: `t = ${targetT}`, accent: 'text-amber-400' },
      { label: 'Warm-Up NaN Rows', value: `${useLag7 ? 7 : useRoll ? winW : 1} rows`, accent: 'text-slate-200' },
      { label: 'Leakage Guard', value: leakyRoll ? '⚠ LEAKY (.rolling)' : 'SAFE (.shift(1))', accent: leakyRoll ? 'text-rose-400' : 'text-emerald-400' },
      { label: 'Backtest MAE', value: `${testMae.toFixed(2)} ${leakyRoll ? '(Fake)' : ''}`, accent: leakyRoll ? 'text-rose-400' : 'text-cyan-400' },
    ]);
  }, [targetT, useLag7, useRoll, winW, leakyRoll, testMae, onTelemetry]);

  const mm = getMinMax([series], 0.14);
  const xS = (t) => 30 + (t / 23) * 626;
  const yS = (v) => 136 - ((v - mm.min) / (mm.max - mm.min)) * 112;

  const rollStart = Math.max(0, (leakyRoll ? targetT : targetT - 1) - winW + 1);
  const rollEnd = leakyRoll ? targetT : targetT - 1;

  return (
    <div className="space-y-3">
      <div className="bg-[#0B0F17] border border-slate-800 rounded-xl p-2">
        <div className="text-[10px] font-mono text-slate-400 px-2 pb-1">Click any dot to inspect its supervised feature row X_t → y_t</div>
        <svg viewBox="0 0 680 152" className="w-full h-auto select-none">
          {useRoll && rollEnd >= rollStart && (
            <rect
              x={xS(rollStart) - 6}
              y="16"
              width={Math.max(12, xS(rollEnd) - xS(rollStart) + 12)}
              height="122"
              rx="4"
              fill={leakyRoll ? '#F43F5E' : '#A855F7'}
              opacity="0.18"
            />
          )}
          {useLag1 && targetT >= 1 && (
            <path d={`M ${xS(targetT - 1)} ${yS(series[targetT - 1])} Q ${(xS(targetT - 1) + xS(targetT)) / 2} 14 ${xS(targetT)} ${yS(series[targetT])}`} fill="none" stroke="#22D3EE" strokeWidth="1.8" strokeDasharray="3 2" />
          )}
          {useLag7 && targetT >= 7 && (
            <path d={`M ${xS(targetT - 7)} ${yS(series[targetT - 7])} Q ${(xS(targetT - 7) + xS(targetT)) / 2} 8 ${xS(targetT)} ${yS(series[targetT])}`} fill="none" stroke="#10B981" strokeWidth="1.8" strokeDasharray="3 2" />
          )}
          <path d={toSvgPath(series.map((y, x) => ({ x, y })), xS, yS)} fill="none" stroke="#94A3B8" strokeWidth="2" />
          {series.map((y, t) => (
            <circle
              key={t}
              cx={xS(t)}
              cy={yS(y)}
              r={t === targetT ? '5.5' : '3.2'}
              fill={t === targetT ? '#F59E0B' : '#22D3EE'}
              className="cursor-pointer"
              onClick={() => setTargetT(t)}
            />
          ))}
        </svg>
      </div>

      <div className="bg-[#0B0F17] border border-slate-800 rounded-xl p-2.5 overflow-x-auto text-[11px] font-mono">
        <table className="w-full text-left">
          <thead>
            <tr className="text-slate-400 border-b border-slate-800">
              <th className="py-1">t</th>
              {useLag1 && <th>lag_1</th>}
              {useLag7 && <th>lag_7</th>}
              {useRoll && <th>roll_mean_{winW}</th>}
              <th className="text-amber-400">Target y_t</th>
            </tr>
          </thead>
          <tbody>
            {[Math.max(0, targetT - 1), targetT, Math.min(23, targetT + 1)].map((r) => {
              const isCur = r === targetT;
              const l1 = r >= 1 ? series[r - 1].toFixed(1) : 'NaN';
              const l7 = r >= 7 ? series[r - 7].toFixed(1) : 'NaN';
              const endIdx = leakyRoll ? r : r - 1;
              const rm = endIdx + 1 >= winW ? mean(series.slice(endIdx - winW + 1, endIdx + 1)).toFixed(1) : 'NaN';
              return (
                <tr key={r} onClick={() => setTargetT(r)} className={`cursor-pointer ${isCur ? 'bg-amber-500/15 text-white font-bold' : 'text-slate-400'}`}>
                  <td className="py-1">t={r}</td>
                  {useLag1 && <td className={l1 === 'NaN' ? 'text-rose-400' : 'text-cyan-300'}>{l1}</td>}
                  {useLag7 && <td className={l7 === 'NaN' ? 'text-rose-400' : 'text-emerald-300'}>{l7}</td>}
                  {useRoll && <td className={rm === 'NaN' ? 'text-rose-400' : 'text-purple-300'}>{rm}</td>}
                  <td className="text-amber-400">{series[r].toFixed(1)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      <div className="bg-[#0F1623] border border-slate-800 rounded-xl p-3.5 flex flex-wrap items-center justify-between gap-2 text-xs font-mono">
        <div className="flex flex-wrap gap-1.5">
          <button onClick={() => setUseLag1((v) => !v)} className={`px-2.5 py-1 rounded border ${useLag1 ? 'bg-cyan-500/20 border-cyan-400 text-cyan-200 font-bold' : 'bg-slate-900 border-slate-700 text-slate-500'}`}>
            lag_1
          </button>
          <button onClick={() => setUseLag7((v) => !v)} className={`px-2.5 py-1 rounded border ${useLag7 ? 'bg-emerald-500/20 border-emerald-400 text-emerald-200 font-bold' : 'bg-slate-900 border-slate-700 text-slate-500'}`}>
            lag_7
          </button>
          <button onClick={() => setUseRoll((v) => !v)} className={`px-2.5 py-1 rounded border ${useRoll ? 'bg-purple-500/20 border-purple-400 text-purple-200 font-bold' : 'bg-slate-900 border-slate-700 text-slate-500'}`}>
            roll_mean(W={winW})
          </button>
        </div>
        <div className="flex items-center gap-2">
          <input type="range" min="3" max="10" step="1" value={winW} onChange={(e) => setWinW(parseInt(e.target.value, 10))} className="w-24 accent-purple-400" />
          <button
            onClick={() => setLeakyRoll((v) => !v)}
            className={`px-2.5 py-1 rounded border font-bold ${
              leakyRoll ? 'bg-rose-500/20 border-rose-400 text-rose-200' : 'bg-slate-900 border-emerald-500/40 text-emerald-300'
            }`}
          >
            {leakyRoll ? '⚠ Leaky Window' : '✓ Safe .shift(1)'}
          </button>
        </div>
      </div>
    </div>
  );
}

// --- LESSON 6.2: CYCLICAL & FOURIER FEATURES ---
function CyclicalFourierStage({ stepIndex, onTelemetry }) {
  const [encoding, setEncoding] = useState('int');
  const [harmonicsK, setHarmonicsK] = useState(1);
  const [activeMonth, setActiveMonth] = useState(11);

  useEffect(() => {
    if (stepIndex === 0) {
      setEncoding('int');
      setActiveMonth(11);
    } else if (stepIndex === 1) {
      setEncoding('fourier');
      setHarmonicsK(1);
      setActiveMonth(11);
    } else if (stepIndex === 2) {
      setEncoding('sin_only');
      setActiveMonth(1);
    } else if (stepIndex === 3) {
      setEncoding('fourier');
      setHarmonicsK(3);
    }
  }, [stepIndex]);

  const sim = useMemo(() => {
    const N = 36;
    const actual = Array.from({ length: N }, (_, t) => {
      const m = t % 12;
      const surge = m === 11 ? 18 : m === 6 ? 8 : 0;
      return 32 + 10 * Math.sin((2 * Math.PI * m) / 12) + surge;
    });
    const pred = actual.map((y, t) => {
      const m = t % 12;
      if (encoding === 'int') return 32 + 1.4 * m;
      if (encoding === 'sin_only') return 36 + 11 * Math.sin((2 * Math.PI * m) / 12);
      if (harmonicsK === 1) return 36 + 11 * Math.sin((2 * Math.PI * m) / 12) - 4 * Math.cos((2 * Math.PI * m) / 12);
      return y + (harmonicsK >= 4 ? 1.8 * Math.sin(t * 2.1) : 0.6 * Math.cos(t));
    });
    const testMae = mean(actual.slice(24).map((y, i) => Math.abs(y - pred[24 + i])));
    return { actual, pred, testMae };
  }, [encoding, harmonicsK]);

  useEffect(() => {
    onTelemetry([
      { label: 'Encoding', value: encoding === 'int' ? 'Integer (1..12)' : encoding === 'sin_only' ? 'Sin Only (Bug!)' : `Fourier K=${harmonicsK}`, accent: 'text-cyan-400' },
      { label: 'Feature Columns', value: encoding === 'fourier' ? `${2 * harmonicsK} cols` : '1 col', accent: 'text-amber-400' },
      { label: 'Holdout MAE', value: sim.testMae.toFixed(2), accent: sim.testMae < 2.2 ? 'text-emerald-400' : 'text-rose-400' },
      { label: 'Dec → Jan Jump', value: encoding === 'int' ? '11.0 (Cliff!)' : '0.52 (Smooth)', accent: encoding === 'int' ? 'text-rose-400' : 'text-emerald-400' },
    ]);
  }, [sim, encoding, harmonicsK, onTelemetry]);

  const months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
  const mm = getMinMax([sim.actual, sim.pred], 0.12);
  const xS = (t) => 28 + (t / 35) * 410;
  const yS = (v) => 148 - ((v - mm.min) / (mm.max - mm.min)) * 126;

  return (
    <div className="space-y-3">
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-3">
        <div className="lg:col-span-4 bg-[#0B0F17] border border-slate-800 rounded-xl p-2 flex flex-col items-center">
          <div className="text-[10px] font-mono text-slate-400 self-start px-1">Unit Circle Clock (Click Month)</div>
          <svg viewBox="0 0 180 165" className="w-44 h-40 select-none">
            <circle cx="90" cy="84" r="56" fill="none" stroke="#334155" strokeDasharray="3 3" />
            {months.map((label, m) => {
              const ang = (2 * Math.PI * m) / 12 - Math.PI / 2;
              const cx = 90 + 56 * Math.cos(ang);
              const cy = 84 + 56 * Math.sin(ang);
              const active = m === activeMonth;
              return (
                <g key={label} className="cursor-pointer" onClick={() => setActiveMonth(m)}>
                  <circle cx={cx} cy={cy} r={active ? '7' : '4'} fill={active ? '#F59E0B' : '#22D3EE'} />
                  <text x={90 + 70 * Math.cos(ang)} y={87 + 70 * Math.sin(ang)} textAnchor="middle" className="fill-slate-400 text-[8px] font-mono">
                    {label}
                  </text>
                </g>
              );
            })}
          </svg>
        </div>

        <div className="lg:col-span-8 bg-[#0B0F17] border border-slate-800 rounded-xl p-2">
          <svg viewBox="0 0 460 165" className="w-full h-44">
            <path d={toSvgPath(sim.actual.map((y, x) => ({ x, y })), xS, yS)} fill="none" stroke="#10B981" strokeWidth="2.1" />
            <path d={toSvgPath(sim.pred.map((y, x) => ({ x, y })), xS, yS)} fill="none" stroke="#F59E0B" strokeWidth="2.3" strokeDasharray="4 2" />
          </svg>
        </div>
      </div>

      <div className="bg-[#0F1623] border border-slate-800 rounded-xl p-3.5 flex flex-wrap items-center justify-between gap-2 text-xs font-mono">
        <div className="flex flex-wrap gap-1.5">
          {[
            { id: 'int', l: 'Integer (1..12)' },
            { id: 'sin_only', l: 'Sin Only (Collision!)' },
            { id: 'fourier', l: 'Fourier (Sin + Cos)' },
          ].map((e) => (
            <button
              key={e.id}
              onClick={() => setEncoding(e.id)}
              className={`px-2.5 py-1 rounded border ${
                encoding === e.id ? 'bg-cyan-500/20 border-cyan-400/60 text-cyan-200 font-bold' : 'bg-slate-900 border-slate-700 text-slate-400'
              }`}
            >
              {e.l}
            </button>
          ))}
        </div>
        {encoding === 'fourier' && (
          <label className="flex items-center gap-2 text-slate-400">
            <span>Harmonics K: <strong className="text-amber-400">{harmonicsK}</strong></span>
            <input type="range" min="1" max="5" step="1" value={harmonicsK} onChange={(e) => setHarmonicsK(parseInt(e.target.value, 10))} className="w-28 accent-amber-400" />
          </label>
        )}
      </div>
    </div>
  );
}

// --- LESSON 7.1: GLOBAL GBDT FORECASTING ---
function GlobalGbdtStage({ stepIndex, onTelemetry }) {
  const [targetMode, setTargetMode] = useState('raw');
  const [nTrees, setNTrees] = useState(15);
  const [sku, setSku] = useState('sku_a');
  const [globalPanel, setGlobalPanel] = useState(false);

  useEffect(() => {
    if (stepIndex === 0 || stepIndex === 1) {
      setTargetMode('raw');
      setSku('sku_a');
      setGlobalPanel(false);
    } else if (stepIndex === 2) {
      setTargetMode('detrend');
      setSku('sku_a');
    } else if (stepIndex === 3) {
      setTargetMode('detrend');
      setSku('sku_c');
      setGlobalPanel(true);
    }
  }, [stepIndex]);

  const sim = useMemo(() => {
    const T = 36;
    const H = 12;
    const full = Array.from({ length: T + H }, (_, t) => {
      const base = sku === 'sku_a' ? 24 + 0.85 * t : 16 + 0.55 * t;
      const seas = 7 * Math.sin((2 * Math.PI * t) / 6);
      const promo = t === T + 5 ? 16 : 0;
      return base + seas + promo + 0.9 * BASE_NOISE_48[t];
    });
    const train = full.slice(0, T);
    const holdout = full.slice(T);
    const maxTrain = Math.max(...train);

    const pred = holdout.map((_, h) => {
      const t = T + h;
      const seas = 7 * Math.sin((2 * Math.PI * t) / 6);
      const promoLift = t === T + 5 ? (sku === 'sku_c' && !globalPanel ? 0 : 15.2) : 0;
      if (targetMode === 'raw') {
        return Math.min(maxTrain, maxTrain - 3.5 + 0.55 * seas + promoLift * 0.25);
      }
      const trendEst = sku === 'sku_a' ? 24 + 0.84 * t : 16 + 0.54 * t;
      return trendEst + seas * (nTrees >= 15 ? 0.96 : 0.72) + promoLift;
    });

    const testMae = mean(holdout.map((y, i) => Math.abs(y - pred[i])));
    return { train, holdout, pred, maxTrain, testMae };
  }, [targetMode, nTrees, sku, globalPanel]);

  useEffect(() => {
    onTelemetry([
      { label: 'Target Transform', value: targetMode === 'raw' ? 'Raw y_t' : targetMode === 'detrend' ? 'Linear Detrend' : 'First-Diff Δy', accent: 'text-cyan-400' },
      { label: 'Panel Scope', value: globalPanel ? 'Global (3 SKUs)' : 'Local (1 SKU)', accent: globalPanel ? 'text-emerald-400' : 'text-amber-400' },
      { label: 'Holdout MAE', value: sim.testMae.toFixed(2), accent: sim.testMae < 2.2 ? 'text-emerald-400' : 'text-rose-400' },
      { label: 'Tree Ceiling', value: targetMode === 'raw' ? `Clamped @ ${sim.maxTrain.toFixed(0)}` : 'Unlocked!', accent: targetMode === 'raw' ? 'text-rose-400' : 'text-emerald-400' },
    ]);
  }, [sim, targetMode, globalPanel, onTelemetry]);

  const allY = [...sim.train, ...sim.holdout, ...sim.pred];
  const mm = getMinMax([allY], 0.12);
  const xS = (t) => 34 + (t / 47) * 626;
  const yS = (v) => 152 - ((v - mm.min) / (mm.max - mm.min)) * 130;

  return (
    <div className="space-y-3.5">
      <div className="bg-[#0B0F17] border border-slate-800 rounded-xl p-2">
        <svg viewBox="0 0 680 168" className="w-full h-auto">
          <line x1={xS(35)} y1="14" x2={xS(35)} y2="152" stroke="#475569" strokeDasharray="3 3" />
          <line x1="34" y1={yS(sim.maxTrain)} x2="660" y2={yS(sim.maxTrain)} stroke="#F43F5E" strokeWidth="1.4" strokeDasharray="4 3" />
          <path d={toSvgPath(sim.train.map((y, x) => ({ x, y })), xS, yS)} fill="none" stroke="#94A3B8" strokeWidth="1.9" />
          <path d={toSvgPath(sim.holdout.map((y, i) => ({ x: 36 + i, y })), xS, yS)} fill="none" stroke="#10B981" strokeWidth="2.2" />
          <path d={toSvgPath(sim.pred.map((y, i) => ({ x: 36 + i, y })), xS, yS)} fill="none" stroke="#F59E0B" strokeWidth="2.4" strokeDasharray="4 2" />
        </svg>
      </div>

      <div className="bg-[#0F1623] border border-slate-800 rounded-xl p-3.5 space-y-2.5 text-xs font-mono">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap gap-1.5">
            {[
              { id: 'raw', l: 'Raw Target' },
              { id: 'detrend', l: 'Linear Detrend' },
              { id: 'diff', l: 'First-Diff Δy' },
            ].map((m) => (
              <button
                key={m.id}
                onClick={() => setTargetMode(m.id)}
                className={`px-2.5 py-1 rounded border ${
                  targetMode === m.id ? 'bg-cyan-500/20 border-cyan-400/60 text-cyan-200 font-bold' : 'bg-slate-900 border-slate-700 text-slate-400'
                }`}
              >
                {m.l}
              </button>
            ))}
          </div>
          <div className="flex gap-1.5">
            <button onClick={() => setSku((s) => (s === 'sku_a' ? 'sku_c' : 'sku_a'))} className="px-2.5 py-1 rounded bg-slate-900 border border-slate-700 text-amber-300">
              {sku === 'sku_a' ? 'Flagship SKU-A' : 'Cold-Start SKU-C'}
            </button>
            <button
              onClick={() => setGlobalPanel((v) => !v)}
              className={`px-2.5 py-1 rounded border font-bold ${
                globalPanel ? 'bg-emerald-500/20 border-emerald-400 text-emerald-200' : 'bg-slate-900 border-slate-700 text-slate-400'
              }`}
            >
              {globalPanel ? 'Global Panel (3 SKUs)' : 'Local Fit'}
            </button>
          </div>
        </div>
        <label className="block space-y-1">
          <div className="flex justify-between text-slate-400">
            <span>GBDT Trees (n_estimators)</span>
            <span className="text-amber-400">{nTrees}</span>
          </div>
          <input type="range" min="5" max="40" step="5" value={nTrees} onChange={(e) => setNTrees(parseInt(e.target.value, 10))} className="w-full accent-amber-400" />
        </label>
      </div>
    </div>
  );
}

// --- LESSON 7.2: RECURSIVE VS. DIRECT MULTI-STEP ---
function MultiStepStage({ stepIndex, onTelemetry }) {
  const [strategy, setStrategy] = useState('recursive');
  const [horizonH, setHorizonH] = useState(12);
  const [shock1, setShock1] = useState(0);
  const [compareAll, setCompareAll] = useState(false);
  const [inspectH, setInspectH] = useState(6);

  useEffect(() => {
    if (stepIndex === 0) {
      setStrategy('recursive');
      setShock1(0);
      setCompareAll(false);
    } else if (stepIndex === 1) {
      setStrategy('recursive');
      setShock1(5);
      setCompareAll(false);
    } else if (stepIndex === 2) {
      setStrategy('direct');
      setShock1(5);
      setCompareAll(false);
    } else if (stepIndex === 3) {
      setStrategy('mimo');
      setShock1(5);
      setCompareAll(true);
    }
  }, [stepIndex]);

  const sim = useMemo(() => {
    const actual = Array.from({ length: horizonH }, (_, h) => 42 + 0.5 * h + 10 * Math.sin((2 * Math.PI * (h + 1)) / 6));
    // Recursive compounds Step-1 shock plus growing multi-step drift
    const recPred = actual.map((y, h) => y + shock1 * Math.pow(0.92, h) + 0.42 * h * (shock1 === 0 ? 0.5 : Math.sign(shock1)));
    // Direct trains H independent specialist models -> zero compounding after h=1, slight inter-step jitter
    const dirPred = actual.map((y, h) => (h === 0 ? y + shock1 : y + 1.25 * Math.cos(h * 1.9)));
    // MIMO outputs whole vector jointly -> smooth and shock-resistant
    const mimoPred = actual.map((y, h) => (h === 0 ? y + shock1 * 0.55 : y + 0.65 * Math.sin(h * 0.9)));

    const recErrs = actual.map((y, i) => Math.abs(y - recPred[i]));
    const dirErrs = actual.map((y, i) => Math.abs(y - dirPred[i]));
    const mimoErrs = actual.map((y, i) => Math.abs(y - mimoPred[i]));

    const activePred = strategy === 'recursive' ? recPred : strategy === 'direct' ? dirPred : mimoPred;
    const activeErrs = strategy === 'recursive' ? recErrs : strategy === 'direct' ? dirErrs : mimoErrs;
    const maxErr = Math.max(4, ...recErrs, ...dirErrs, ...mimoErrs);
    const safeH = Math.min(horizonH, Math.max(1, inspectH));

    return {
      actual,
      recPred,
      dirPred,
      mimoPred,
      recErrs,
      dirErrs,
      mimoErrs,
      activePred,
      activeErrs,
      maxErr,
      safeH,
      avgMae: mean(activeErrs),
    };
  }, [strategy, horizonH, shock1, inspectH]);

  useEffect(() => {
    onTelemetry([
      { label: 'Strategy', value: compareAll ? 'Compare All 3' : strategy.toUpperCase(), accent: 'text-cyan-400' },
      { label: 'Models Trained', value: strategy === 'direct' ? `${horizonH} Models` : '1 Model', accent: 'text-amber-400' },
      { label: 'Mean Horizon MAE', value: sim.avgMae.toFixed(2), accent: sim.avgMae < 2.2 ? 'text-emerald-400' : 'text-rose-400' },
      { label: `Error @ h=+${sim.safeH}`, value: sim.activeErrs[sim.safeH - 1].toFixed(2), accent: sim.activeErrs[sim.safeH - 1] < 2.5 ? 'text-emerald-400' : 'text-rose-400' },
    ]);
  }, [sim, strategy, horizonH, compareAll, onTelemetry]);

  const mm = getMinMax([sim.actual, sim.recPred, sim.dirPred, sim.mimoPred], 0.14);
  const xS = (h) => 36 + (h / Math.max(1, horizonH - 1)) * 620;
  const yS = (v) => 136 - ((v - mm.min) / (mm.max - mm.min)) * 116;

  return (
    <div className="space-y-3">
      {/* Top: Horizon Forecast Curve */}
      <div className="bg-[#0B0F17] border border-slate-800 rounded-xl p-2">
        <div className="flex flex-wrap justify-between text-[10px] font-mono px-2 pb-1 gap-2">
          <div className="flex flex-wrap gap-3">
            <span className="text-emerald-400">— Actual Future</span>
            {compareAll ? (
              <>
                <span className="text-rose-400">--- Recursive</span>
                <span className="text-cyan-400">--- Direct</span>
                <span className="text-purple-400">--- MIMO</span>
              </>
            ) : (
              <span className="text-amber-400">--- {strategy.toUpperCase()} Forecast</span>
            )}
          </div>
          <span className="text-slate-400">Inspecting h = +{sim.safeH}</span>
        </div>
        <svg viewBox="0 0 680 150" className="w-full h-auto">
          <line x1={xS(sim.safeH - 1)} y1="12" x2={xS(sim.safeH - 1)} y2="136" stroke="#F59E0B" strokeDasharray="3 3" opacity="0.6" />
          <path d={toSvgPath(sim.actual.map((y, x) => ({ x, y })), xS, yS)} fill="none" stroke="#10B981" strokeWidth="2.3" />
          {compareAll ? (
            <>
              <path d={toSvgPath(sim.recPred.map((y, x) => ({ x, y })), xS, yS)} fill="none" stroke="#F43F5E" strokeWidth="2" strokeDasharray="4 2" />
              <path d={toSvgPath(sim.dirPred.map((y, x) => ({ x, y })), xS, yS)} fill="none" stroke="#22D3EE" strokeWidth="2" strokeDasharray="4 2" />
              <path d={toSvgPath(sim.mimoPred.map((y, x) => ({ x, y })), xS, yS)} fill="none" stroke="#A855F7" strokeWidth="2.3" />
            </>
          ) : (
            <path d={toSvgPath(sim.activePred.map((y, x) => ({ x, y })), xS, yS)} fill="none" stroke="#F59E0B" strokeWidth="2.4" strokeDasharray="4 2" />
          )}
        </svg>
      </div>

      {/* Bottom: Synchronized Absolute Error by Horizon (+1 .. +H) Bar Chart */}
      <div className="bg-[#0B0F17] border border-slate-800 rounded-xl p-2">
        <div className="flex justify-between text-[10px] font-mono text-slate-400 px-2 pb-1">
          <span>Absolute Error by Horizon Step |y − ŷ| (Click any bar to inspect)</span>
          <span className="text-amber-300">Lower = Better</span>
        </div>
        <svg viewBox="0 0 680 108" className="w-full h-auto select-none">
          <line x1="28" y1="88" x2="660" y2="88" stroke="#334155" />
          {Array.from({ length: horizonH }, (_, i) => {
            const slotW = 620 / horizonH;
            const cx = 36 + i * slotW + slotW / 2;
            const isSel = i + 1 === sim.safeH;
            return (
              <g key={i} className="cursor-pointer" onClick={() => setInspectH(i + 1)}>
                <rect x={cx - slotW * 0.45} y="10" width={slotW * 0.9} height="80" fill={isSel ? '#F59E0B' : 'transparent'} opacity={isSel ? '0.09' : '0'} />
                {compareAll ? (
                  <>
                    <rect x={cx - 11} y={88 - (sim.recErrs[i] / sim.maxErr) * 72} width="6.5" height={Math.max(2, (sim.recErrs[i] / sim.maxErr) * 72)} rx="1" fill="#F43F5E" />
                    <rect x={cx - 3.2} y={88 - (sim.dirErrs[i] / sim.maxErr) * 72} width="6.5" height={Math.max(2, (sim.dirErrs[i] / sim.maxErr) * 72)} rx="1" fill="#22D3EE" />
                    <rect x={cx + 4.5} y={88 - (sim.mimoErrs[i] / sim.maxErr) * 72} width="6.5" height={Math.max(2, (sim.mimoErrs[i] / sim.maxErr) * 72)} rx="1" fill="#A855F7" />
                  </>
                ) : (
                  <rect
                    x={cx - 10}
                    y={88 - (sim.activeErrs[i] / sim.maxErr) * 72}
                    width="20"
                    height={Math.max(3, (sim.activeErrs[i] / sim.maxErr) * 72)}
                    rx="2"
                    fill={strategy === 'recursive' ? '#F43F5E' : strategy === 'direct' ? '#22D3EE' : '#A855F7'}
                    opacity={isSel ? '1' : '0.8'}
                  />
                )}
                <text x={cx} y="102" textAnchor="middle" className={`${isSel ? 'fill-amber-300 font-bold' : 'fill-slate-500'} text-[8px] font-mono`}>
                  +{i + 1}
                </text>
              </g>
            );
          })}
        </svg>
      </div>

      <div className="bg-[#0F1623] border border-slate-800 rounded-xl p-3.5 space-y-2.5 text-xs font-mono">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap gap-1.5">
            {[
              { id: 'recursive', l: 'Recursive (1 Model)' },
              { id: 'direct', l: 'Direct (H Models)' },
              { id: 'mimo', l: 'Multi-Output (MIMO)' },
            ].map((s) => (
              <button
                key={s.id}
                onClick={() => {
                  setStrategy(s.id);
                  setCompareAll(false);
                }}
                className={`px-2.5 py-1 rounded border ${
                  strategy === s.id && !compareAll ? 'bg-cyan-500/20 border-cyan-400/60 text-cyan-200 font-bold' : 'bg-slate-900 border-slate-700 text-slate-400'
                }`}
              >
                {s.l}
              </button>
            ))}
          </div>
          <button
            onClick={() => setCompareAll((v) => !v)}
            className={`px-2.5 py-1 rounded border font-bold ${
              compareAll ? 'bg-emerald-500/20 border-emerald-400/60 text-emerald-200' : 'bg-slate-900 border-amber-500/40 text-amber-300'
            }`}
          >
            {compareAll ? '✓ Compare All 3 ON' : 'Compare All 3'}
          </button>
        </div>
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
          <label className="space-y-1">
            <div className="flex justify-between text-slate-400">
              <span>Horizon H</span>
              <span className="text-cyan-400">H = {horizonH}</span>
            </div>
            <input type="range" min="4" max="12" step="2" value={horizonH} onChange={(e) => setHorizonH(parseInt(e.target.value, 10))} className="w-full accent-cyan-400" />
          </label>
          <label className="space-y-1">
            <div className="flex justify-between text-slate-400">
              <span>Step-1 Error Shock</span>
              <span className="text-rose-400">{shock1 >= 0 ? `+${shock1}` : shock1}</span>
            </div>
            <input type="range" min="-8" max="10" step="1" value={shock1} onChange={(e) => setShock1(parseInt(e.target.value, 10))} className="w-full accent-rose-400" />
          </label>
        </div>
      </div>
    </div>
  );
}

// --- LESSON 8.1: PERCENTAGE & VOLUME METRICS ---
function PercentageVolumeStage({ stepIndex, onTelemetry }) {
  const [yHatProbe, setYHatProbe] = useState(50);
  const [slowDays, setSlowDays] = useState([2, 3, 1, 2, 3, 2]);
  const [portfolioBias, setPortfolioBias] = useState(0);

  useEffect(() => {
    if (stepIndex === 1) setYHatProbe(50);
    else if (stepIndex === 2) setSlowDays([2, 3, 0, 2, 3, 2]);
    else if (stepIndex === 3) setPortfolioBias(10);
  }, [stepIndex]);

  const sim = useMemo(() => {
    const smapeSingle = (200 * Math.abs(100 - yHatProbe)) / Math.max(1e-6, 100 + yHatProbe);
    const flagActual = [1000, 1050, 980, 1020, 1100, 1040];
    const flagPred = flagActual.map((v) => v * (0.96 + portfolioBias / 100));
    const slowPred = [4, 4, 4, 4, 4, 4];

    const allAct = [...flagActual, ...slowDays];
    const allPred = [...flagPred, ...slowPred];
    const hasZero = allAct.some((y) => y === 0);
    const mape = hasZero ? Infinity : mean(allAct.map((y, i) => (100 * Math.abs(y - allPred[i])) / y));
    const totAct = allAct.reduce((a, b) => a + b, 0);
    const wmape = (100 * allAct.reduce((acc, y, i) => acc + Math.abs(y - allPred[i]), 0)) / Math.max(1, totAct);
    const wBias = (100 * allAct.reduce((acc, y, i) => acc + (allPred[i] - y), 0)) / Math.max(1, totAct);

    const smapeCurve = Array.from({ length: 41 }, (_, i) => {
      const yh = i * 5;
      return { x: yh, y: (200 * Math.abs(100 - yh)) / Math.max(1e-6, 100 + yh) };
    });
    return { smapeSingle, mape, wmape, wBias, hasZero, smapeCurve };
  }, [yHatProbe, slowDays, portfolioBias]);

  useEffect(() => {
    onTelemetry([
      { label: 'Single sMAPE (y=100)', value: `${sim.smapeSingle.toFixed(1)}%`, accent: 'text-amber-400' },
      { label: 'Portfolio MAPE', value: sim.hasZero ? '∞ (Div/0!)' : `${sim.mape.toFixed(0)}%`, accent: 'text-rose-400' },
      { label: 'Portfolio WMAPE', value: `${sim.wmape.toFixed(1)}%`, accent: 'text-emerald-400' },
      { label: 'Weighted Bias', value: `${sim.wBias >= 0 ? '+' : ''}${sim.wBias.toFixed(1)}%`, accent: Math.abs(sim.wBias) < 4 ? 'text-cyan-400' : 'text-amber-400' },
    ]);
  }, [sim, onTelemetry]);

  const xC = (yh) => 26 + (yh / 200) * 250;
  const yC = (p) => 112 - (p / 200) * 94;

  return (
    <div className="space-y-3">
      <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
        <div className="bg-[#0B0F17] border border-slate-800 rounded-xl p-2.5">
          <div className="flex justify-between text-[10px] font-mono text-slate-400 pb-1">
            <span>sMAPE Asymmetry Curve (y = 100)</span>
            <span className="text-amber-400">ŷ={yHatProbe} → {sim.smapeSingle.toFixed(1)}%</span>
          </div>
          <svg viewBox="0 0 296 126" className="w-full h-32">
            <line x1={xC(100)} y1="14" x2={xC(100)} y2="112" stroke="#475569" strokeDasharray="3 3" />
            <path d={toSvgPath(sim.smapeCurve, xC, yC)} fill="none" stroke="#F59E0B" strokeWidth="2.3" />
            <circle cx={xC(yHatProbe)} cy={yC(sim.smapeSingle)} r="5" fill="#22D3EE" />
          </svg>
        </div>

        <div className="bg-[#0B0F17] border border-slate-800 rounded-xl p-2.5">
          <div className="flex justify-between text-[10px] font-mono text-slate-400 pb-1">
            <span>Slow-Mover SKU (Click Bar to Toggle 0!)</span>
            <span className={sim.hasZero ? 'text-rose-400 font-bold' : 'text-cyan-400'}>
              {sim.hasZero ? 'Zero Day Active!' : 'All > 0'}
            </span>
          </div>
          <svg viewBox="0 0 296 126" className="w-full h-32 select-none">
            <line x1="20" y1="108" x2="276" y2="108" stroke="#334155" />
            {slowDays.map((v, i) => (
              <g
                key={i}
                className="cursor-pointer"
                onClick={() =>
                  setSlowDays((prev) => prev.map((x, idx) => (idx === i ? (x === 0 ? 2 : 0) : x)))
                }
              >
                <rect x={34 + i * 38} y={108 - Math.max(4, v * 22)} width="24" height={Math.max(4, v * 22)} rx="2" fill={v === 0 ? '#F43F5E' : '#22D3EE'} />
                <text x={46 + i * 38} y="121" textAnchor="middle" className="fill-slate-400 text-[9px] font-mono">
                  y={v}
                </text>
              </g>
            ))}
          </svg>
        </div>
      </div>

      <div className="bg-[#0F1623] border border-slate-800 rounded-xl p-3.5 grid grid-cols-1 sm:grid-cols-2 gap-3 text-xs font-mono">
        <label className="space-y-1">
          <div className="flex justify-between text-slate-400">
            <span>Probe Forecast ŷ (for y=100)</span>
            <span className="text-amber-400">ŷ = {yHatProbe}</span>
          </div>
          <input type="range" min="10" max="190" step="5" value={yHatProbe} onChange={(e) => setYHatProbe(parseInt(e.target.value, 10))} className="w-full accent-amber-400" />
        </label>
        <label className="space-y-1">
          <div className="flex justify-between text-slate-400">
            <span>Portfolio Bias %</span>
            <span className="text-cyan-400">{portfolioBias >= 0 ? `+${portfolioBias}%` : `${portfolioBias}%`}</span>
          </div>
          <input type="range" min="-15" max="15" step="3" value={portfolioBias} onChange={(e) => setPortfolioBias(parseInt(e.target.value, 10))} className="w-full accent-cyan-400" />
        </label>
      </div>
    </div>
  );
}

// --- LESSON 8.2: COMPETITION & SCALE-FREE BENCHMARKS (DYNAMIC DUAL-SERIES ARENA) ---
function CompetitionBenchmarksStage({ stepIndex, onTelemetry }) {
  const [metric, setMetric] = useState('owa');
  const [spikeShock, setSpikeShock] = useState(0);
  const [focusModel, setFocusModel] = useState('lgbm');

  useEffect(() => {
    if (stepIndex === 1) setMetric('rmsse');
    else if (stepIndex === 2) setMetric('owa');
    else if (stepIndex === 3) setSpikeShock(12);
  }, [stepIndex]);

  const sim = useMemo(() => {
    // Series A: Smooth Seasonal Retail (12 holdout days)
    const trainScaleL1_A = 9.2;
    const trainScaleL2_A = 112.0;
    const actualA = [44, 56, 62, 54, 42, 38, 46, 58 + spikeShock * 1.4, 64, 55, 43, 40];
    const predsA = {
      naive2: [41, 51, 56, 50, 44, 42, 43, 52, 57, 50, 45, 43],
      lgbm: [45, 55, 61, 53, 43, 39, 47, 58, 63, 54, 44, 41],
      median: [44, 54, 60, 53, 42, 39, 46, 55, 62, 54, 43, 40],
    };

    // Series B: Intermittent Slow-Mover (70% Zeros, 12 holdout days)
    const trainScaleL1_B = 3.8;
    const trainScaleL2_B = 28.5;
    const actualB = [0, 0, 11, 0, 0, 0, 12 + spikeShock, 0, 0, 10, 0, 0];
    const predsB = {
      naive2: Array(12).fill(2.0),
      lgbm: [2.6, 2.8, 3.8, 2.7, 2.5, 2.7, 4.1, 2.8, 2.6, 3.6, 2.5, 2.6],
      median: Array(12).fill(0.0), // L1 Median collapses to 0!
    };

    const evalSeries = (act, pr, sL1, sL2) => {
      const mae = mean(act.map((y, i) => Math.abs(y - pr[i])));
      const mse = mean(act.map((y, i) => (y - pr[i]) ** 2));
      const smape = mean(
        act.map((y, i) => {
          const den = Math.abs(y) + Math.abs(pr[i]);
          return den < 1e-6 ? 0 : (200 * Math.abs(y - pr[i])) / den;
        })
      );
      return { smape, mase: mae / sL1, rmsse: Math.sqrt(mse / sL2) };
    };

    const meta = [
      { id: 'naive2', name: 'Naïve2 Benchmark', color: '#94A3B8' },
      { id: 'lgbm', name: 'Global LightGBM (Mean)', color: '#22D3EE' },
      { id: 'median', name: 'Sparse Median (L1)', color: '#F59E0B' },
    ];

    const rawScores = meta.map((m) => {
      const a = evalSeries(actualA, predsA[m.id], trainScaleL1_A, trainScaleL2_A);
      const b = evalSeries(actualB, predsB[m.id], trainScaleL1_B, trainScaleL2_B);
      return {
        ...m,
        smape: 0.5 * (a.smape + b.smape),
        mase: 0.5 * (a.mase + b.mase),
        rmsse: 0.5 * (a.rmsse + b.rmsse),
      };
    });
    const baseN2 = rawScores.find((m) => m.id === 'naive2');
    const models = rawScores.map((m) => ({
      ...m,
      relSmape: m.smape / Math.max(1e-4, baseN2.smape),
      relMase: m.mase / Math.max(1e-4, baseN2.mase),
      owa: 0.5 * (m.smape / Math.max(1e-4, baseN2.smape) + m.mase / Math.max(1e-4, baseN2.mase)),
    }));

    const sorted = [...models].sort((a, b) => a[metric] - b[metric]);
    const focusedObj = models.find((m) => m.id === focusModel) || models[1];
    return { actualA, predsA, actualB, predsB, sorted, focusedObj };
  }, [metric, spikeShock, focusModel]);

  useEffect(() => {
    const top = sim.sorted[0];
    onTelemetry([
      { label: 'Active Metric', value: metric.toUpperCase(), accent: 'text-cyan-400' },
      { label: '#1 Crown Winner', value: top.name.split(' ')[0], accent: 'text-emerald-400' },
      { label: 'Winner Score', value: metric === 'smape' ? `${top.smape.toFixed(1)}%` : top[metric].toFixed(2), accent: 'text-amber-400' },
      { label: 'Holdout Spike', value: `+${spikeShock}`, accent: spikeShock > 0 ? 'text-rose-400' : 'text-slate-300' },
    ]);
  }, [sim, metric, spikeShock, onTelemetry]);

  // Series A dynamic SVG scales
  const mmA = getMinMax([sim.actualA, sim.predsA.naive2, sim.predsA.lgbm, sim.predsA.median], 0.14);
  const xA = (i) => 16 + (i / 11) * 248;
  const yA = (v) => 86 - ((v - mmA.min) / (mmA.max - mmA.min)) * 70;
  // Series B dynamic SVG scales
  const maxB = Math.max(18, ...sim.actualB);
  const yB = (v) => 86 - (v / maxB) * 70;

  return (
    <div className="space-y-3">
      {/* Dynamic Dual-Series Visual Competition Arena */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5">
        <div className="bg-[#0B0F17] border border-slate-800 rounded-xl p-2">
          <div className="flex justify-between text-[10px] font-mono text-slate-400 pb-1">
            <span>Series A: Smooth Seasonal</span>
            <span className="text-cyan-300">Focus: {sim.focusedObj.name.split(' ')[0]}</span>
          </div>
          <svg viewBox="0 0 280 98" className="w-full h-24">
            {/* Error sticks for focused model */}
            {sim.actualA.map((y, i) => (
              <line key={i} x1={xA(i)} y1={yA(y)} x2={xA(i)} y2={yA(sim.predsA[focusModel][i])} stroke="#F43F5E" strokeWidth="1.5" opacity="0.7" />
            ))}
            <path d={toSvgPath(sim.actualA.map((y, x) => ({ x, y })), xA, yA)} fill="none" stroke="#10B981" strokeWidth="2.2" />
            {['naive2', 'lgbm', 'median'].map((id) => (
              <path
                key={id}
                d={toSvgPath(sim.predsA[id].map((y, x) => ({ x, y })), xA, yA)}
                fill="none"
                stroke={id === 'lgbm' ? '#22D3EE' : id === 'median' ? '#F59E0B' : '#94A3B8'}
                strokeWidth={id === focusModel ? '2.4' : '1.1'}
                strokeDasharray={id === focusModel ? 'none' : '3 2'}
                opacity={id === focusModel ? '1' : '0.35'}
              />
            ))}
          </svg>
        </div>

        <div className="bg-[#0B0F17] border border-slate-800 rounded-xl p-2">
          <div className="flex justify-between text-[10px] font-mono text-slate-400 pb-1">
            <span>Series B: Intermittent (70% Zeros)</span>
            <span className={focusModel === 'median' ? 'text-rose-400 font-bold' : 'text-emerald-400'}>
              {focusModel === 'median' ? 'L1 Predicts 0.0!' : `Mean ≈ ${mean(sim.predsB[focusModel]).toFixed(1)}`}
            </span>
          </div>
          <svg viewBox="0 0 280 98" className="w-full h-24">
            <line x1="12" y1="86" x2="268" y2="86" stroke="#334155" />
            {sim.actualB.map((v, i) => (
              <rect
                key={i}
                x={16 + i * 21.5}
                y={yB(v)}
                width="11"
                height={Math.max(2, 86 - yB(v))}
                fill={i === 6 && spikeShock > 0 ? '#F43F5E' : '#10B981'}
                rx="1"
              />
            ))}
            <path
              d={toSvgPath(sim.predsB[focusModel].map((y, i) => ({ x: 21.5 + i * 21.5, y })), (x) => x, yB)}
              fill="none"
              stroke={focusModel === 'lgbm' ? '#22D3EE' : focusModel === 'median' ? '#F59E0B' : '#94A3B8'}
              strokeWidth="2.4"
              strokeDasharray="4 2"
            />
          </svg>
        </div>
      </div>

      {/* Interactive Competition Leaderboard + Live OWA Breakdown */}
      <div className="bg-[#0B0F17] border border-slate-800 rounded-xl p-2.5 space-y-1.5 text-xs font-mono">
        {sim.sorted.map((m, idx) => (
          <div
            key={m.id}
            onClick={() => setFocusModel(m.id)}
            className={`flex flex-wrap items-center justify-between gap-2 px-3 py-1.5 rounded-lg cursor-pointer border ${
              focusModel === m.id ? 'bg-cyan-500/15 border-cyan-400/50 text-white' : 'bg-slate-900/80 border-slate-800 text-slate-300'
            }`}
          >
            <span className={idx === 0 ? 'text-emerald-400 font-bold' : ''}>
              #{idx + 1} {m.name}
            </span>
            <div className="flex items-center gap-3 text-[11px]">
              <span className="text-slate-400 hidden sm:inline">
                MASE {m.mase.toFixed(2)} · RMSSE {m.rmsse.toFixed(2)}
              </span>
              <span className="text-amber-300 font-bold">
                {metric.toUpperCase()}: {metric === 'smape' ? `${m.smape.toFixed(1)}%` : m[metric].toFixed(2)}
              </span>
            </div>
          </div>
        ))}
        {/* OWA = 1.00 Decomposition Bar for focused model */}
        <div className="pt-1.5 border-t border-slate-800 flex flex-wrap items-center justify-between gap-2 text-[10px] text-slate-400 px-1">
          <span>
            Focused OWA Breakdown ({sim.focusedObj.name.split(' ')[0]}): ½({sim.focusedObj.relSmape.toFixed(2)} Rel sMAPE + {sim.focusedObj.relMase.toFixed(2)} Rel MASE)
          </span>
          <span className={sim.focusedObj.owa < 1 ? 'text-emerald-400 font-bold' : 'text-amber-400 font-bold'}>
            OWA = {sim.focusedObj.owa.toFixed(2)} {sim.focusedObj.owa < 1 ? '(<1.00 Beats Naïve2!)' : '(Benchmark)'}
          </span>
        </div>
      </div>

      <div className="bg-[#0F1623] border border-slate-800 rounded-xl p-3.5 flex flex-wrap items-center justify-between gap-2 text-xs font-mono">
        <div className="flex flex-wrap gap-1.5">
          {['smape', 'mase', 'rmsse', 'owa'].map((m) => (
            <button
              key={m}
              onClick={() => setMetric(m)}
              className={`px-2.5 py-1 rounded border uppercase ${
                metric === m ? 'bg-cyan-500/20 border-cyan-400/60 text-cyan-200 font-bold' : 'bg-slate-900 border-slate-700 text-slate-400'
              }`}
            >
              {m}
            </button>
          ))}
        </div>
        <label className="flex items-center gap-2 text-slate-400">
          <span>Holdout Spike: <strong className="text-rose-400">+{spikeShock}</strong></span>
          <input type="range" min="0" max="15" step="3" value={spikeShock} onChange={(e) => setSpikeShock(parseInt(e.target.value, 10))} className="w-28 accent-rose-400" />
        </label>
      </div>
    </div>
  );
}

// --- LESSON 8.3: TRAINING LOSSES & BUSINESS COST ---
function TrainingLossesStage({ stepIndex, onTelemetry }) {
  const [objective, setObjective] = useState('mae');
  const [probeE, setProbeE] = useState(5);
  const [delta, setDelta] = useState(3.0);
  const [cUnder, setCUnder] = useState(12);
  const [cOver, setCOver] = useState(3);

  useEffect(() => {
    if (stepIndex === 0) setObjective('mse');
    else if (stepIndex === 1) setObjective('huber');
    else if (stepIndex === 2) setObjective('tweedie');
    else if (stepIndex === 3) setObjective('asym');
  }, [stepIndex]);

  const sim = useMemo(() => {
    const demand = [0, 0, 10, 0, 0, 0, 12, 0, 0, 9, 0, 0, 0, 14, 0, 0, 11, 0, 0, 0];
    const qStar = cUnder / (cUnder + cOver);
    const yHat =
      objective === 'mae'
        ? 0.0
        : objective === 'mse'
        ? mean(demand)
        : objective === 'huber'
        ? 2.2
        : objective === 'tweedie'
        ? 3.4
        : quantileVal([...demand].sort((a, b) => a - b), qStar);

    const totalCost = demand.reduce((acc, y) => acc + cUnder * Math.max(0, y - yHat) + cOver * Math.max(0, yHat - y), 0);

    const lossFn = (e) => {
      if (objective === 'mse') return 0.25 * e * e;
      if (objective === 'mae' || objective === 'tweedie') return Math.abs(e);
      if (objective === 'huber') return Math.abs(e) <= delta ? 0.5 * e * e : delta * (Math.abs(e) - 0.5 * delta);
      return e >= 0 ? (cUnder / 5) * e : (cOver / 5) * -e;
    };
    const curve = Array.from({ length: 25 }, (_, i) => {
      const e = -12 + i;
      return { x: e, y: lossFn(e) };
    });
    return { demand, yHat, totalCost, qStar, curve, probeLoss: lossFn(probeE) };
  }, [objective, probeE, delta, cUnder, cOver]);

  useEffect(() => {
    onTelemetry([
      { label: 'Objective', value: objective.toUpperCase(), accent: 'text-cyan-400' },
      { label: 'Predicted ŷ', value: `${sim.yHat.toFixed(1)} units`, accent: sim.yHat === 0 ? 'text-rose-400' : 'text-emerald-400' },
      { label: '20-Day Business Cost', value: `$${sim.totalCost.toFixed(0)}`, accent: sim.totalCost < 460 ? 'text-emerald-400' : 'text-amber-400' },
      { label: 'Optimal q*', value: `P${Math.round(sim.qStar * 100)}`, accent: 'text-purple-400' },
    ]);
  }, [sim, objective, onTelemetry]);

  const xL = (e) => 24 + ((e + 12) / 24) * 250;
  const yL = (l) => 112 - (Math.min(36, l) / 36) * 94;

  return (
    <div className="space-y-3">
      <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
        <div className="bg-[#0B0F17] border border-slate-800 rounded-xl p-2.5">
          <div className="flex justify-between text-[10px] font-mono text-slate-400 pb-1">
            <span>Loss Landscape L(e = y − ŷ)</span>
            <span className="text-amber-400">e={probeE} → L={sim.probeLoss.toFixed(1)}</span>
          </div>
          <svg viewBox="0 0 296 126" className="w-full h-32">
            <line x1={xL(0)} y1="14" x2={xL(0)} y2="112" stroke="#334155" strokeDasharray="3 3" />
            <path d={toSvgPath(sim.curve, xL, yL)} fill="none" stroke="#F59E0B" strokeWidth="2.4" />
            <circle cx={xL(probeE)} cy={yL(sim.probeLoss)} r="4.8" fill="#22D3EE" />
          </svg>
        </div>

        <div className="bg-[#0B0F17] border border-slate-800 rounded-xl p-2.5">
          <div className="flex justify-between text-[10px] font-mono text-slate-400 pb-1">
            <span>Intermittent SKU Forecast Line ŷ</span>
            <span className={sim.yHat === 0 ? 'text-rose-400 font-bold' : 'text-emerald-400 font-bold'}>
              ŷ = {sim.yHat.toFixed(1)} (${sim.totalCost.toFixed(0)})
            </span>
          </div>
          <svg viewBox="0 0 296 126" className="w-full h-32">
            <line x1="16" y1="112" x2="280" y2="112" stroke="#334155" />
            {sim.demand.map((v, i) => (
              <rect key={i} x={20 + i * 13} y={112 - v * 6.5} width="8" height={Math.max(2, v * 6.5)} fill="#22D3EE" />
            ))}
            <line x1="16" y1={112 - sim.yHat * 6.5} x2="280" y2={112 - sim.yHat * 6.5} stroke="#F43F5E" strokeWidth="2.4" strokeDasharray="4 2" />
          </svg>
        </div>
      </div>

      <div className="bg-[#0F1623] border border-slate-800 rounded-xl p-3.5 space-y-2.5 text-xs font-mono">
        <div className="flex flex-wrap gap-1.5">
          {[
            { id: 'mse', l: 'MSE (Mean)' },
            { id: 'mae', l: 'MAE (Zero Trap!)' },
            { id: 'huber', l: 'Huber (δ)' },
            { id: 'tweedie', l: 'Tweedie (p=1.5)' },
            { id: 'asym', l: 'Asymmetric Cost' },
          ].map((o) => (
            <button
              key={o.id}
              onClick={() => setObjective(o.id)}
              className={`px-2.5 py-1 rounded border ${
                objective === o.id ? 'bg-cyan-500/20 border-cyan-400/60 text-cyan-200 font-bold' : 'bg-slate-900 border-slate-700 text-slate-400'
              }`}
            >
              {o.l}
            </button>
          ))}
        </div>
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
          <label className="space-y-1">
            <div className="flex justify-between text-slate-400">
              <span>Probe Residual e</span>
              <span className="text-cyan-400">{probeE}</span>
            </div>
            <input type="range" min="-10" max="10" step="1" value={probeE} onChange={(e) => setProbeE(parseInt(e.target.value, 10))} className="w-full accent-cyan-400" />
          </label>
          <label className="space-y-1">
            <div className="flex justify-between text-slate-400">
              <span>Understock Cost</span>
              <span className="text-rose-400">${cUnder}/u</span>
            </div>
            <input type="range" min="2" max="20" step="2" value={cUnder} onChange={(e) => setCUnder(parseInt(e.target.value, 10))} className="w-full accent-rose-400" />
          </label>
          <label className="space-y-1">
            <div className="flex justify-between text-slate-400">
              <span>Overstock / δ</span>
              <span className="text-amber-400">${cOver} / δ={delta.toFixed(1)}</span>
            </div>
            <input type="range" min="1" max="10" step="1" value={cOver} onChange={(e) => { setCOver(parseInt(e.target.value, 10)); setDelta(parseFloat(e.target.value)); }} className="w-full accent-amber-400" />
          </label>
        </div>
      </div>
    </div>
  );
}

// ============================================================================
// CHAPTER 09 INTERACTIVE LABS: PROBABILISTIC FORECASTS & CONFORMAL PREDICTION
// ============================================================================

// --- LESSON 9.1: PREDICTION INTERVALS & PINBALL LOSS ---
function PinballQuantilesStage({ stepIndex, onTelemetry }) {
  const [tau, setTau] = useState(0.5);
  const [spreadScale, setSpreadScale] = useState(1.0);
  const [hetero, setHetero] = useState(false);
  const [crossingBug, setCrossingBug] = useState(false);
  const [sortFix, setSortFix] = useState(false);
  const [selectedDay, setSelectedDay] = useState(9);

  useEffect(() => {
    setCrossingBug(false);
    setSortFix(false);
    if (stepIndex === 0) {
      setTau(0.5);
      setSpreadScale(1.0);
    } else if (stepIndex === 1) {
      setTau(0.9);
      setSpreadScale(1.0);
    } else if (stepIndex === 2) {
      setTau(0.5);
      setSpreadScale(0.5);
    } else if (stepIndex === 3) {
      setTau(0.9);
      setSpreadScale(1.0);
      setCrossingBug(true);
      setSortFix(false);
    }
  }, [stepIndex]);

  const sim = useMemo(() => {
    const H = 16;
    const eps = generateNormalNoise(H, 910);
    const p50 = [];
    const p10 = [];
    const p90 = [];
    const p25 = [];
    const p75 = [];
    const actual = [];

    for (let t = 0; t < H; t++) {
      const wave = 12 * Math.sin((2 * Math.PI * t) / 8);
      const med = 48 + 0.4 * t + wave;
      const baseSigma = hetero ? 4.2 + 0.35 * Math.max(0, wave) : 5.2;
      const y = med + baseSigma * eps[t] * 1.15;
      let q10 = med - 1.28 * baseSigma * spreadScale;
      let q25 = med - 0.67 * baseSigma * spreadScale;
      let q75 = med + 0.67 * baseSigma * spreadScale;
      let q90 = med + 1.28 * baseSigma * spreadScale;
      let q50 = med;

      if (crossingBug && (t === 6 || t === 7 || t === 12)) {
        q90 = med - 4.2;
        q10 = med + 2.1;
      }
      if (crossingBug && sortFix) {
        const sorted = [q10, q25, q50, q75, q90].sort((a, b) => a - b);
        [q10, q25, q50, q75, q90] = sorted;
      }
      actual.push(y);
      p10.push(q10);
      p25.push(q25);
      p50.push(q50);
      p75.push(q75);
      p90.push(q90);
    }

    const activeLine = p50.map((med, i) => {
      const half = (p90[i] - p10[i]) / 2;
      return med + ((tau - 0.5) / 0.4) * half;
    });

    const alpha = 0.2; // 80% PI
    let covered = 0;
    let winklerSum = 0;
    let crossingCount = 0;
    for (let t = 0; t < H; t++) {
      if (p90[t] < p50[t] || p50[t] < p10[t]) crossingCount++;
      const lo = Math.min(p10[t], p90[t]);
      const hi = Math.max(p10[t], p90[t]);
      if (actual[t] >= lo && actual[t] <= hi) covered++;
      winklerSum += hi - lo + (2 / alpha) * (Math.max(0, lo - actual[t]) + Math.max(0, actual[t] - hi));
    }

    const pinball = (e) => Math.max(tau * e, (tau - 1) * e);
    const pinCurve = Array.from({ length: 25 }, (_, i) => {
      const e = -12 + i;
      return { x: e, y: pinball(e) };
    });
    const selErr = Math.max(-12, Math.min(12, actual[selectedDay] - activeLine[selectedDay]));

    return {
      actual,
      p10,
      p25,
      p50,
      p75,
      p90,
      activeLine,
      coveragePct: (covered / H) * 100,
      winkler: winklerSum / H,
      crossingCount,
      pinCurve,
      selErr,
      selLoss: pinball(selErr),
    };
  }, [tau, spreadScale, hetero, crossingBug, sortFix, selectedDay]);

  useEffect(() => {
    onTelemetry([
      { label: 'Target Quantile τ', value: `P${Math.round(tau * 100)}`, accent: 'text-amber-400' },
      { label: '80% Empirical Cov', value: `${sim.coveragePct.toFixed(0)}%`, accent: Math.abs(sim.coveragePct - 80) <= 12 ? 'text-emerald-400' : 'text-rose-400' },
      { label: 'Winkler Score', value: sim.winkler.toFixed(1), accent: sim.winkler < 20 ? 'text-emerald-400' : 'text-amber-400' },
      { label: 'Crossings', value: sim.crossingCount > 0 ? `⚠ ${sim.crossingCount} bugs!` : '0 (Valid)', accent: sim.crossingCount > 0 ? 'text-rose-400' : 'text-emerald-400' },
    ]);
  }, [sim, tau, onTelemetry]);

  const mm = getMinMax([sim.actual, sim.p10, sim.p90, sim.activeLine], 0.14);
  const xS = (t) => 24 + (t / 15) * 352;
  const yS = (v) => 136 - ((v - mm.min) / (mm.max - mm.min)) * 114;

  const ribbon = (hi, lo) =>
    hi.map((v, i) => `${i === 0 ? 'M' : 'L'} ${xS(i)} ${yS(v)}`).join(' ') +
    ' ' +
    lo
      .slice()
      .reverse()
      .map((v, j) => `L ${xS(15 - j)} ${yS(v)}`)
      .join(' ') +
    ' Z';

  const xP = (e) => 22 + ((e + 12) / 24) * 204;
  const yP = (l) => 126 - (Math.min(12, l) / 12) * 102;

  return (
    <div className="space-y-3">
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-3">
        <div className="lg:col-span-7 bg-[#0B0F17] border border-slate-800 rounded-xl p-2">
          <div className="flex justify-between text-[10px] font-mono text-slate-400 px-1 pb-1">
            <span>Probabilistic Fan (P10–P90 · Click Day)</span>
            <span className="text-amber-400">Active: P{Math.round(tau * 100)}</span>
          </div>
          <svg viewBox="0 0 400 150" className="w-full h-36 select-none">
            <path d={ribbon(sim.p90, sim.p10)} fill="#22D3EE" opacity="0.18" />
            <path d={ribbon(sim.p75, sim.p25)} fill="#22D3EE" opacity="0.22" />
            <path d={toSvgPath(sim.p50.map((y, x) => ({ x, y })), xS, yS)} fill="none" stroke="#94A3B8" strokeWidth="1.5" strokeDasharray="3 3" />
            <path d={toSvgPath(sim.activeLine.map((y, x) => ({ x, y })), xS, yS)} fill="none" stroke="#F59E0B" strokeWidth="2.3" />
            {sim.actual.map((y, t) => {
              const inside = y >= Math.min(sim.p10[t], sim.p90[t]) && y <= Math.max(sim.p10[t], sim.p90[t]);
              return (
                <circle
                  key={t}
                  cx={xS(t)}
                  cy={yS(y)}
                  r={t === selectedDay ? '5.2' : '3.5'}
                  fill={inside ? '#10B981' : '#F43F5E'}
                  stroke={t === selectedDay ? '#FFF' : 'none'}
                  strokeWidth="1.4"
                  className="cursor-pointer"
                  onClick={() => setSelectedDay(t)}
                />
              );
            })}
          </svg>
        </div>

        <div className="lg:col-span-5 bg-[#0B0F17] border border-slate-800 rounded-xl p-2">
          <div className="flex justify-between text-[10px] font-mono text-slate-400 px-1 pb-1">
            <span>Tilted Pinball Loss L_τ(e)</span>
            <span className="text-cyan-300">Day {selectedDay}: L={sim.selLoss.toFixed(1)}</span>
          </div>
          <svg viewBox="0 0 248 150" className="w-full h-36">
            <line x1={xP(0)} y1="16" x2={xP(0)} y2="126" stroke="#334155" strokeDasharray="3 3" />
            <line x1="20" y1="126" x2="230" y2="126" stroke="#334155" />
            <path d={toSvgPath(sim.pinCurve, xP, yP)} fill="none" stroke="#F59E0B" strokeWidth="2.4" />
            <circle cx={xP(sim.selErr)} cy={yP(sim.selLoss)} r="4.8" fill="#22D3EE" />
          </svg>
        </div>
      </div>

      <div className="bg-[#0F1623] border border-slate-800 rounded-xl p-3.5 space-y-2.5 text-xs font-mono">
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
          <label className="space-y-1">
            <div className="flex justify-between text-slate-400">
              <span>Target Quantile τ</span>
              <span className="text-amber-400">τ = {tau.toFixed(2)} (P{Math.round(tau * 100)})</span>
            </div>
            <input type="range" min="0.10" max="0.90" step="0.05" value={tau} onChange={(e) => setTau(parseFloat(e.target.value))} className="w-full accent-amber-400" />
          </label>
          <label className="space-y-1">
            <div className="flex justify-between text-slate-400">
              <span>Interval Spread Scale</span>
              <span className="text-cyan-400">{spreadScale.toFixed(1)}×</span>
            </div>
            <input type="range" min="0.4" max="1.8" step="0.1" value={spreadScale} onChange={(e) => setSpreadScale(parseFloat(e.target.value))} className="w-full accent-cyan-400" />
          </label>
        </div>
        <div className="flex flex-wrap gap-2">
          <button
            onClick={() => setHetero((v) => !v)}
            className={`px-2.5 py-1 rounded border ${hetero ? 'bg-cyan-500/20 border-cyan-400 text-cyan-200 font-bold' : 'bg-slate-900 border-slate-700 text-slate-400'}`}
          >
            {hetero ? 'Volatility: Heteroscedastic Peaks' : 'Volatility: Constant'}
          </button>
          <button
            onClick={() => {
              setCrossingBug((v) => !v);
              setSortFix(false);
            }}
            className={`px-2.5 py-1 rounded border ${crossingBug ? 'bg-rose-500/20 border-rose-400 text-rose-200 font-bold' : 'bg-slate-900 border-slate-700 text-slate-400'}`}
          >
            {crossingBug ? '⚠ Crossing Bug Active' : 'Trigger Crossing Bug'}
          </button>
          {crossingBug && (
            <button
              onClick={() => setSortFix((v) => !v)}
              className={`px-2.5 py-1 rounded border font-bold ${sortFix ? 'bg-emerald-500/20 border-emerald-400 text-emerald-200' : 'bg-slate-900 border-amber-400/50 text-amber-300'}`}
            >
              {sortFix ? '✓ Monotonic Sort Fix ON' : 'Apply Monotonic Sort Fix'}
            </button>
          )}
        </div>
      </div>
    </div>
  );
}

// --- LESSON 9.2: CONFORMAL PREDICTION FOR TIME ---
function ConformalPredictionStage({ stepIndex, onTelemetry }) {
  const [method, setMethod] = useState('parametric'); // 'parametric' | 'split' | 'aci'
  const [regime, setRegime] = useState('heavy'); // 'calm' | 'heavy' | 'shift'
  const [targetCov, setTargetCov] = useState(0.9);
  const [gammaAci, setGammaAci] = useState(0.08);

  useEffect(() => {
    if (stepIndex === 0) {
      setMethod('parametric');
      setRegime('heavy');
    } else if (stepIndex === 1 || stepIndex === 2) {
      setMethod('split');
      setRegime('heavy');
    } else if (stepIndex === 3) {
      setMethod('aci');
      setRegime('shift');
    }
  }, [stepIndex]);

  const sim = useMemo(() => {
    const nCal = 16;
    const nTest = 20;
    const eps = generateNormalNoise(nCal + nTest, 922);
    const calPred = [];
    const calAct = [];
    const calScores = [];
    for (let i = 0; i < nCal; i++) {
      const pred = 50 + 8 * Math.sin((2 * Math.PI * i) / 8);
      const shock = regime === 'heavy' && (i === 4 || i === 11) ? 14 : 0;
      const act = pred + 2.6 * eps[i] + shock;
      calPred.push(pred);
      calAct.push(act);
      calScores.push(Math.abs(act - pred));
    }

    const sortedScores = [...calScores].sort((a, b) => a - b);
    const alphaTarget = 1 - targetCov;
    const finiteLevel = Math.min(1, Math.ceil(targetCov * (nCal + 1)) / nCal);
    const qSplit = quantileVal(sortedScores, finiteLevel);
    const qParam = (targetCov >= 0.9 ? 1.645 : targetCov >= 0.8 ? 1.28 : 1.0) * 2.7;

    const testPred = [];
    const testAct = [];
    const halfWidths = [];
    let alphaT = alphaTarget;
    let covered = 0;

    for (let t = 0; t < nTest; t++) {
      const pred = 50 + 8 * Math.sin((2 * Math.PI * (nCal + t)) / 8);
      const mult = regime === 'shift' && t >= 6 ? 2.4 : 1.0;
      const shock = regime === 'heavy' && (t === 3 || t === 12 || t === 17) ? 13.5 : 0;
      const act = pred + 2.7 * mult * eps[nCal + t] + shock;
      let qT = method === 'parametric' ? qParam : qSplit;
      if (method === 'aci') {
        const dynLevel = Math.max(0.05, Math.min(1.0, 1 - alphaT));
        qT = quantileVal(sortedScores, dynLevel) * (alphaT < 0.02 ? 1.55 : 1.0);
        const err = Math.abs(act - pred) > qT ? 1 : 0;
        alphaT = Math.max(-0.08, Math.min(0.45, alphaT + gammaAci * (alphaTarget - err)));
      }
      if (Math.abs(act - pred) <= qT) covered++;
      testPred.push(pred);
      testAct.push(act);
      halfWidths.push(qT);
    }

    return {
      calPred,
      calAct,
      sortedScores,
      qSplit,
      testPred,
      testAct,
      halfWidths,
      covPct: (covered / nTest) * 100,
      avgWidth: mean(halfWidths) * 2,
    };
  }, [method, regime, targetCov, gammaAci]);

  useEffect(() => {
    onTelemetry([
      { label: 'Method', value: method === 'parametric' ? 'Parametric ±zσ' : method === 'split' ? 'Split Conformal' : 'Adaptive (ACI)', accent: 'text-cyan-400' },
      { label: 'Target vs Actual', value: `${Math.round(targetCov * 100)}% vs ${sim.covPct.toFixed(0)}%`, accent: Math.abs(sim.covPct - targetCov * 100) <= 10 ? 'text-emerald-400' : 'text-rose-400' },
      { label: 'Cal Quantile q̂', value: `±${sim.qSplit.toFixed(1)}`, accent: 'text-purple-400' },
      { label: 'Avg Band Width', value: sim.avgWidth.toFixed(1), accent: 'text-amber-400' },
    ]);
  }, [sim, method, targetCov, onTelemetry]);

  const allY = [
    ...sim.calAct,
    ...sim.testAct,
    ...sim.testPred.map((p, i) => p + sim.halfWidths[i]),
    ...sim.testPred.map((p, i) => p - sim.halfWidths[i]),
  ];
  const mm = getMinMax([allY], 0.12);
  const totalN = sim.calAct.length + sim.testAct.length;
  const xT = (i) => 28 + (i / (totalN - 1)) * 626;
  const yT = (v) => 136 - ((v - mm.min) / (mm.max - mm.min)) * 116;

  const bandPath =
    sim.testPred.map((p, i) => `${i === 0 ? 'M' : 'L'} ${xT(16 + i)} ${yT(p + sim.halfWidths[i])}`).join(' ') +
    ' ' +
    sim.testPred
      .slice()
      .reverse()
      .map((p, j) => `L ${xT(16 + 19 - j)} ${yT(sim.testPred[19 - j] - sim.halfWidths[19 - j])}`)
      .join(' ') +
    ' Z';

  const maxSc = Math.max(16, ...sim.sortedScores);

  return (
    <div className="space-y-3">
      <div className="bg-[#0B0F17] border border-slate-800 rounded-xl p-2">
        <div className="flex justify-between text-[10px] font-mono px-2 pb-1">
          <span className="text-purple-400">Purple Zone = Calibration Window (s_i = |y − ŷ|)</span>
          <span className="text-cyan-400">Right Zone = Test Prediction Interval</span>
        </div>
        <svg viewBox="0 0 680 150" className="w-full h-auto">
          <rect x="28" y="14" width={xT(15) - 28} height="122" fill="#A855F7" opacity="0.1" />
          <line x1={xT(15.5)} y1="14" x2={xT(15.5)} y2="136" stroke="#A855F7" strokeDasharray="3 3" />
          <path d={bandPath} fill="#22D3EE" opacity="0.22" />
          {sim.calAct.map((y, i) => (
            <line key={`cs-${i}`} x1={xT(i)} y1={yT(y)} x2={xT(i)} y2={yT(sim.calPred[i])} stroke="#A855F7" strokeWidth="1.6" />
          ))}
          <path d={toSvgPath([...sim.calPred, ...sim.testPred].map((y, x) => ({ x, y })), xT, yT)} fill="none" stroke="#F59E0B" strokeWidth="2" />
          {sim.testAct.map((y, i) => {
            const ok = Math.abs(y - sim.testPred[i]) <= sim.halfWidths[i];
            return <circle key={`ta-${i}`} cx={xT(16 + i)} cy={yT(y)} r={ok ? '3.4' : '4.5'} fill={ok ? '#10B981' : '#F43F5E'} />;
          })}
        </svg>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
        <div className="bg-[#0B0F17] border border-slate-800 rounded-xl p-2">
          <div className="text-[10px] font-mono text-slate-400 pb-1">Sorted Calibration Non-Conformity Scores s_i</div>
          <svg viewBox="0 0 280 96" className="w-full h-24">
            <line x1="16" y1={84 - (sim.qSplit / maxSc) * 70} x2="264" y2={84 - (sim.qSplit / maxSc) * 70} stroke="#F59E0B" strokeDasharray="3 2" strokeWidth="1.5" />
            {sim.sortedScores.map((s, i) => (
              <rect key={i} x={18 + i * 15} y={84 - (s / maxSc) * 70} width="10" height={Math.max(2, (s / maxSc) * 70)} rx="1.5" fill={s <= sim.qSplit ? '#A855F7' : '#F43F5E'} />
            ))}
          </svg>
        </div>

        <div className="bg-[#0B0F17] border border-slate-800 rounded-xl p-2">
          <div className="text-[10px] font-mono text-slate-400 pb-1">Dynamic Half-Width ±q_t Across Test Steps</div>
          <svg viewBox="0 0 280 96" className="w-full h-24">
            <path
              d={toSvgPath(
                sim.halfWidths.map((q, i) => ({ x: i, y: q })),
                (i) => 18 + (i / 19) * 244,
                (q) => 84 - (Math.min(20, q) / 20) * 68
              )}
              fill="none"
              stroke="#22D3EE"
              strokeWidth="2.3"
            />
          </svg>
        </div>
      </div>

      <div className="bg-[#0F1623] border border-slate-800 rounded-xl p-3.5 space-y-2.5 text-xs font-mono">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap gap-1.5">
            {[
              { id: 'parametric', l: 'Parametric ±zσ' },
              { id: 'split', l: 'Split Conformal' },
              { id: 'aci', l: 'Adaptive (ACI)' },
            ].map((m) => (
              <button
                key={m.id}
                onClick={() => setMethod(m.id)}
                className={`px-2.5 py-1 rounded border ${method === m.id ? 'bg-cyan-500/20 border-cyan-400 text-cyan-200 font-bold' : 'bg-slate-900 border-slate-700 text-slate-400'}`}
              >
                {m.l}
              </button>
            ))}
          </div>
          <div className="flex flex-wrap gap-1.5">
            {[
              { id: 'calm', l: 'Calm Gaussian' },
              { id: 'heavy', l: 'Heavy Spikes' },
              { id: 'shift', l: 'Volatility Shift' },
            ].map((r) => (
              <button
                key={r.id}
                onClick={() => setRegime(r.id)}
                className={`px-2 py-1 rounded border ${regime === r.id ? 'bg-purple-500/20 border-purple-400 text-purple-200 font-bold' : 'bg-slate-900 border-slate-700 text-slate-400'}`}
              >
                {r.l}
              </button>
            ))}
          </div>
        </div>
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
          <label className="space-y-1">
            <div className="flex justify-between text-slate-400">
              <span>Target Coverage (1 − α)</span>
              <span className="text-emerald-400">{Math.round(targetCov * 100)}%</span>
            </div>
            <input type="range" min="0.60" max="0.95" step="0.05" value={targetCov} onChange={(e) => setTargetCov(parseFloat(e.target.value))} className="w-full accent-emerald-400" />
          </label>
          <label className="space-y-1">
            <div className="flex justify-between text-slate-400">
              <span>ACI Step Size γ</span>
              <span className="text-amber-400">{gammaAci.toFixed(2)}</span>
            </div>
            <input type="range" min="0.02" max="0.18" step="0.02" disabled={method !== 'aci'} value={gammaAci} onChange={(e) => setGammaAci(parseFloat(e.target.value))} className="w-full accent-amber-400 disabled:opacity-30" />
          </label>
        </div>
      </div>
    </div>
  );
}

// ============================================================================
// CHAPTER 10 INTERACTIVE LABS: DEEP LEARNING & FOUNDATION MODELS
// ============================================================================

// --- LESSON 10.1: RNNS, LSTMS & TEMPORAL CNNS ---
function RnnTcnStage({ stepIndex, onTelemetry }) {
  const [arch, setArch] = useState('rnn'); // 'rnn' | 'lstm' | 'tcn'
  const [shockDist, setShockDist] = useState(12);
  const [forgetGate, setForgetGate] = useState(0.94);
  const [dilated, setDilated] = useState(true);

  useEffect(() => {
    if (stepIndex === 0) setArch('rnn');
    else if (stepIndex === 1) setArch('lstm');
    else if (stepIndex === 2) {
      setArch('tcn');
      setDilated(true);
    }
  }, [stepIndex]);

  const sim = useMemo(() => {
    const rfTcn = dilated ? 15 : 7;
    const retention =
      arch === 'rnn'
        ? Math.pow(0.68, shockDist) * 100
        : arch === 'lstm'
        ? Math.pow(forgetGate, shockDist) * 100
        : shockDist <= rfTcn
        ? 92
        : 0;
    const bars = Array.from({ length: 16 }, (_, lag) => {
      const k = lag + 1;
      if (arch === 'rnn') return Math.pow(0.68, k) * 100;
      if (arch === 'lstm') return Math.pow(forgetGate, k) * 100;
      return k <= rfTcn ? 92 : 4;
    });
    return { rfTcn, retention, bars };
  }, [arch, shockDist, forgetGate, dilated]);

  useEffect(() => {
    onTelemetry([
      { label: 'Architecture', value: arch === 'rnn' ? 'Vanilla RNN' : arch === 'lstm' ? 'Gated LSTM' : 'Dilated TCN', accent: 'text-cyan-400' },
      { label: `Signal @ Lag ${shockDist}`, value: `${sim.retention.toFixed(1)}%`, accent: sim.retention > 35 ? 'text-emerald-400' : 'text-rose-400' },
      { label: 'Parallel Train?', value: arch === 'tcn' ? 'YES (O(1) Depth)' : 'NO (Sequential)', accent: arch === 'tcn' ? 'text-emerald-400' : 'text-amber-400' },
      { label: 'Receptive Field', value: arch === 'tcn' ? `${sim.rfTcn} steps` : `Decay ${arch === 'lstm' ? forgetGate.toFixed(2) : '0.68'}^k`, accent: 'text-purple-400' },
    ]);
  }, [sim, arch, shockDist, forgetGate, onTelemetry]);

  return (
    <div className="space-y-3">
      <div className="bg-[#0B0F17] border border-slate-800 rounded-xl p-2.5">
        <div className="flex justify-between text-[10px] font-mono text-slate-400 pb-1">
          <span>{arch === 'tcn' ? `Causal TCN Receptive Field (${dilated ? '[1,2,4]' : '[1,1,1]'})` : 'Gradient / Memory Retention by Lag Distance'}</span>
          <span className="text-amber-400">Active Shock Lag: t − {shockDist}</span>
        </div>
        <svg viewBox="0 0 640 132" className="w-full h-36">
          <line x1="20" y1="112" x2="620" y2="112" stroke="#334155" />
          {sim.bars.map((pct, i) => {
            const k = i + 1;
            const x = 28 + i * 37;
            const h = Math.max(3, (pct / 100) * 92);
            const isTarget = k === shockDist;
            return (
              <g key={k} className="cursor-pointer" onClick={() => setShockDist(k)}>
                <rect x={x} y={112 - h} width="24" height={h} rx="2" fill={isTarget ? '#F59E0B' : pct > 35 ? '#10B981' : '#F43F5E'} opacity={isTarget ? '1' : '0.78'} />
                <text x={x + 12} y="125" textAnchor="middle" className={`${isTarget ? 'fill-amber-300 font-bold' : 'fill-slate-500'} text-[9px] font-mono`}>
                  -{k}
                </text>
              </g>
            );
          })}
        </svg>
      </div>

      <div className="bg-[#0F1623] border border-slate-800 rounded-xl p-3.5 space-y-2.5 text-xs font-mono">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap gap-1.5">
            {[
              { id: 'rnn', l: 'Vanilla RNN' },
              { id: 'lstm', l: 'LSTM (Cell State)' },
              { id: 'tcn', l: 'Temporal CNN (TCN)' },
            ].map((a) => (
              <button
                key={a.id}
                onClick={() => setArch(a.id)}
                className={`px-2.5 py-1 rounded border ${arch === a.id ? 'bg-cyan-500/20 border-cyan-400 text-cyan-200 font-bold' : 'bg-slate-900 border-slate-700 text-slate-400'}`}
              >
                {a.l}
              </button>
            ))}
          </div>
          {arch === 'tcn' && (
            <button
              onClick={() => setDilated((v) => !v)}
              className={`px-2.5 py-1 rounded border font-bold ${dilated ? 'bg-emerald-500/20 border-emerald-400 text-emerald-200' : 'bg-slate-900 border-amber-500/40 text-amber-300'}`}
            >
              Dilations: {dilated ? '[1, 2, 4] (RF=15)' : '[1, 1, 1] (RF=7)'}
            </button>
          )}
        </div>
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
          <label className="space-y-1">
            <div className="flex justify-between text-slate-400">
              <span>Historical Shock Distance</span>
              <span className="text-amber-400">Lag {shockDist}</span>
            </div>
            <input type="range" min="1" max="16" step="1" value={shockDist} onChange={(e) => setShockDist(parseInt(e.target.value, 10))} className="w-full accent-amber-400" />
          </label>
          <label className="space-y-1">
            <div className="flex justify-between text-slate-400">
              <span>LSTM Forget Gate f_t</span>
              <span className="text-cyan-400">{forgetGate.toFixed(2)}</span>
            </div>
            <input type="range" min="0.50" max="0.98" step="0.02" disabled={arch !== 'lstm'} value={forgetGate} onChange={(e) => setForgetGate(parseFloat(e.target.value))} className="w-full accent-cyan-400 disabled:opacity-30" />
          </label>
        </div>
      </div>
    </div>
  );
}

// --- LESSON 10.2: N-BEATS, N-HITS & TSMIXER ---
function NeuralMlpStage({ stepIndex, onTelemetry }) {
  const [arch, setArch] = useState('nbeats'); // 'nbeats' | 'nhits' | 'tsmixer'
  const [trendStack, setTrendStack] = useState(true);
  const [seasStack, setSeasStack] = useState(true);
  const [coarsePool, setCoarsePool] = useState(true);
  const [midPool, setMidPool] = useState(true);
  const [finePool, setFinePool] = useState(true);
  const [featureMix, setFeatureMix] = useState(true);

  useEffect(() => {
    if (stepIndex === 0) setArch('nbeats');
    else if (stepIndex === 1) setArch('nhits');
    else if (stepIndex === 2) setArch('tsmixer');
  }, [stepIndex]);

  const sim = useMemo(() => {
    const H = 24;
    const actual = Array.from({ length: H }, (_, t) => {
      const tr = 28 + 0.75 * t;
      const seas = 10 * Math.sin((2 * Math.PI * t) / 8);
      const promo = arch === 'tsmixer' && (t === 10 || t === 11) ? 16 : 3.5 * Math.sin(t * 2.1);
      return tr + seas + promo;
    });
    const pred = actual.map((_, t) => {
      if (arch === 'nbeats') {
        return (trendStack ? 28 + 0.75 * t : 36) + (seasStack ? 10 * Math.sin((2 * Math.PI * t) / 8) : 0);
      }
      if (arch === 'nhits') {
        return (coarsePool ? 28 + 0.74 * t : 36) + (midPool ? 9.6 * Math.sin((2 * Math.PI * t) / 8) : 0) + (finePool ? 3.2 * Math.sin(t * 2.1) : 0);
      }
      return 28 + 0.75 * t + 10 * Math.sin((2 * Math.PI * t) / 8) + (featureMix && (t === 10 || t === 11) ? 15.2 : 0);
    });
    const mae = mean(actual.map((y, i) => Math.abs(y - pred[i])));
    return { actual, pred, mae };
  }, [arch, trendStack, seasStack, coarsePool, midPool, finePool, featureMix]);

  useEffect(() => {
    onTelemetry([
      { label: 'Model Family', value: arch === 'nbeats' ? 'N-BEATS' : arch === 'nhits' ? 'N-HiTS' : 'TSMixer', accent: 'text-cyan-400' },
      { label: 'Holdout MAE', value: sim.mae.toFixed(2), accent: sim.mae < 2.2 ? 'text-emerald-400' : 'text-rose-400' },
      { label: 'Inductive Bias', value: arch === 'nbeats' ? 'Basis Backcast' : arch === 'nhits' ? 'Multi-Rate Pool' : 'Time + Feature MLP', accent: 'text-amber-400' },
      { label: 'Attention Cost', value: '0 (Pure MLP!)', accent: 'text-emerald-400' },
    ]);
  }, [sim, arch, onTelemetry]);

  const mm = getMinMax([sim.actual, sim.pred], 0.12);
  const xS = (t) => 30 + (t / 23) * 620;
  const yS = (v) => 142 - ((v - mm.min) / (mm.max - mm.min)) * 120;

  return (
    <div className="space-y-3">
      <div className="bg-[#0B0F17] border border-slate-800 rounded-xl p-2">
        <svg viewBox="0 0 680 156" className="w-full h-auto">
          <path d={toSvgPath(sim.actual.map((y, x) => ({ x, y })), xS, yS)} fill="none" stroke="#10B981" strokeWidth="2.2" />
          <path d={toSvgPath(sim.pred.map((y, x) => ({ x, y })), xS, yS)} fill="none" stroke="#F59E0B" strokeWidth="2.4" strokeDasharray="4 2" />
        </svg>
      </div>

      <div className="bg-[#0F1623] border border-slate-800 rounded-xl p-3.5 space-y-2.5 text-xs font-mono">
        <div className="flex flex-wrap gap-1.5">
          {[
            { id: 'nbeats', l: 'N-BEATS (Basis Stacks)' },
            { id: 'nhits', l: 'N-HiTS (Multi-Rate)' },
            { id: 'tsmixer', l: 'TSMixer (Multivariate)' },
          ].map((a) => (
            <button
              key={a.id}
              onClick={() => setArch(a.id)}
              className={`px-2.5 py-1 rounded border ${arch === a.id ? 'bg-cyan-500/20 border-cyan-400 text-cyan-200 font-bold' : 'bg-slate-900 border-slate-700 text-slate-400'}`}
            >
              {a.l}
            </button>
          ))}
        </div>

        <div className="flex flex-wrap gap-2">
          {arch === 'nbeats' && (
            <>
              <button onClick={() => setTrendStack((v) => !v)} className={`px-2.5 py-1 rounded border ${trendStack ? 'bg-amber-500/20 border-amber-400 text-amber-200 font-bold' : 'bg-slate-900 border-slate-700 text-slate-500'}`}>
                Stack 1: Trend Poly ({trendStack ? 'ON' : 'OFF'})
              </button>
              <button onClick={() => setSeasStack((v) => !v)} className={`px-2.5 py-1 rounded border ${seasStack ? 'bg-emerald-500/20 border-emerald-400 text-emerald-200 font-bold' : 'bg-slate-900 border-slate-700 text-slate-500'}`}>
                Stack 2: Seasonal Fourier ({seasStack ? 'ON' : 'OFF'})
              </button>
            </>
          )}
          {arch === 'nhits' && (
            <>
              <button onClick={() => setCoarsePool((v) => !v)} className={`px-2.5 py-1 rounded border ${coarsePool ? 'bg-amber-500/20 border-amber-400 text-amber-200 font-bold' : 'bg-slate-900 border-slate-700 text-slate-500'}`}>
                Coarse 4× ({coarsePool ? 'ON' : 'OFF'})
              </button>
              <button onClick={() => setMidPool((v) => !v)} className={`px-2.5 py-1 rounded border ${midPool ? 'bg-cyan-500/20 border-cyan-400 text-cyan-200 font-bold' : 'bg-slate-900 border-slate-700 text-slate-500'}`}>
                Mid 2× ({midPool ? 'ON' : 'OFF'})
              </button>
              <button onClick={() => setFinePool((v) => !v)} className={`px-2.5 py-1 rounded border ${finePool ? 'bg-emerald-500/20 border-emerald-400 text-emerald-200 font-bold' : 'bg-slate-900 border-slate-700 text-slate-500'}`}>
                Fine 1× ({finePool ? 'ON' : 'OFF'})
              </button>
            </>
          )}
          {arch === 'tsmixer' && (
            <button onClick={() => setFeatureMix((v) => !v)} className={`px-2.5 py-1 rounded border font-bold ${featureMix ? 'bg-emerald-500/20 border-emerald-400 text-emerald-200' : 'bg-rose-500/20 border-rose-400 text-rose-200'}`}>
              Feature-Mixing MLP (Promo + Temp): {featureMix ? 'ON' : 'OFF'}
            </button>
          )}
        </div>
      </div>
    </div>
  );
}

// --- LESSON 10.3: PATCHTST & ITRANSFORMER ---
function PatchTransformerStage({ stepIndex, onTelemetry }) {
  const [arch, setArch] = useState('vanilla'); // 'vanilla' | 'patchtst' | 'itransformer'
  const [patchLen, setPatchLen] = useState(8);
  const [stride, setStride] = useState(4);
  const [channelIndep, setChannelIndep] = useState(true);
  const [activeVar, setActiveVar] = useState(0);

  useEffect(() => {
    if (stepIndex === 0) setArch('vanilla');
    else if (stepIndex === 1) setArch('patchtst');
    else if (stepIndex === 2) {
      setArch('patchtst');
      setChannelIndep(true);
    } else if (stepIndex === 3) setArch('itransformer');
  }, [stepIndex]);

  const L = 48;
  const nTokens = arch === 'vanilla' ? L : arch === 'patchtst' ? Math.floor((L - patchLen) / stride) + 1 : 4;
  const attnPairs = nTokens * nTokens;
  const mae =
    arch === 'vanilla'
      ? 4.85
      : arch === 'patchtst'
      ? channelIndep
        ? 1.72
        : 3.18
      : 1.54;

  const vars = ['Grid Load', 'Temp °C', 'Solar kW', 'Noise'];
  const attnMatrix = [
    [0.10, 0.54, 0.34, 0.02],
    [0.42, 0.20, 0.35, 0.03],
    [0.31, 0.44, 0.22, 0.03],
    [0.18, 0.24, 0.20, 0.38],
  ];

  useEffect(() => {
    onTelemetry([
      { label: 'Token Axis', value: arch === 'vanilla' ? '48 Scalar Points' : arch === 'patchtst' ? `${nTokens} Patches` : '4 Variable Tokens', accent: 'text-cyan-400' },
      { label: 'Attn Pairs O(N²)', value: `${attnPairs.toLocaleString()}`, accent: attnPairs < 300 ? 'text-emerald-400' : 'text-rose-400' },
      { label: 'Speedup vs Vanilla', value: `${(2304 / Math.max(1, attnPairs)).toFixed(1)}×`, accent: 'text-amber-400' },
      { label: 'Holdout MAE', value: mae.toFixed(2), accent: mae < 2.0 ? 'text-emerald-400' : 'text-rose-400' },
    ]);
  }, [arch, nTokens, attnPairs, mae, onTelemetry]);

  const wave = useMemo(() => Array.from({ length: L }, (_, t) => 45 + 14 * Math.sin((2 * Math.PI * t) / 12) + 0.3 * t), []);
  const xS = (t) => 24 + (t / (L - 1)) * 632;
  const yS = (v) => 126 - ((v - 25) / 55) * 100;

  return (
    <div className="space-y-3">
      {arch === 'itransformer' ? (
        <div className="bg-[#0B0F17] border border-slate-800 rounded-xl p-3 space-y-2.5 font-mono text-xs">
          <div className="text-slate-400 text-[10px]">iTransformer Inverted Cross-Variate Attention (Click Variable Row)</div>
          <div className="grid grid-cols-4 gap-2">
            {vars.map((v, r) => (
              <button
                key={v}
                onClick={() => setActiveVar(r)}
                className={`p-2 rounded-lg border text-center ${activeVar === r ? 'bg-cyan-500/20 border-cyan-400 text-white font-bold' : 'bg-slate-900 border-slate-800 text-slate-400'}`}
              >
                <div>{v}</div>
                <div className="text-[10px] text-emerald-400 mt-1">Attn: {(attnMatrix[activeVar][r] * 100).toFixed(0)}%</div>
              </button>
            ))}
          </div>
        </div>
      ) : (
        <div className="bg-[#0B0F17] border border-slate-800 rounded-xl p-2">
          <svg viewBox="0 0 680 140" className="w-full h-auto">
            {arch === 'patchtst' &&
              Array.from({ length: nTokens }, (_, p) => {
                const start = p * stride;
                const end = Math.min(L - 1, start + patchLen - 1);
                return (
                  <rect
                    key={p}
                    x={xS(start)}
                    y="16"
                    width={Math.max(8, xS(end) - xS(start))}
                    height="112"
                    rx="4"
                    fill={p === nTokens - 1 ? '#F59E0B' : '#22D3EE'}
                    opacity={p === nTokens - 1 ? '0.22' : '0.09'}
                    stroke={p === nTokens - 1 ? '#F59E0B' : '#22D3EE'}
                    strokeWidth="0.9"
                  />
                );
              })}
            <path d={toSvgPath(wave.map((y, x) => ({ x, y })), xS, yS)} fill="none" stroke="#CBD5E1" strokeWidth="2.1" />
          </svg>
        </div>
      )}

      <div className="bg-[#0F1623] border border-slate-800 rounded-xl p-3.5 space-y-2.5 text-xs font-mono">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap gap-1.5">
            {[
              { id: 'vanilla', l: 'Vanilla (P=1)' },
              { id: 'patchtst', l: 'PatchTST' },
              { id: 'itransformer', l: 'iTransformer' },
            ].map((a) => (
              <button
                key={a.id}
                onClick={() => setArch(a.id)}
                className={`px-2.5 py-1 rounded border ${arch === a.id ? 'bg-cyan-500/20 border-cyan-400 text-cyan-200 font-bold' : 'bg-slate-900 border-slate-700 text-slate-400'}`}
              >
                {a.l}
              </button>
            ))}
          </div>
          {arch === 'patchtst' && (
            <button
              onClick={() => setChannelIndep((v) => !v)}
              className={`px-2.5 py-1 rounded border font-bold ${channelIndep ? 'bg-emerald-500/20 border-emerald-400 text-emerald-200' : 'bg-rose-500/20 border-rose-400 text-rose-200'}`}
            >
              {channelIndep ? '✓ Channel-Independent' : '⚠ Channel-Mixed Noise'}
            </button>
          )}
        </div>
        {arch === 'patchtst' && (
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            <label className="space-y-1">
              <div className="flex justify-between text-slate-400">
                <span>Patch Length P</span>
                <span className="text-amber-400">P = {patchLen}</span>
              </div>
              <input type="range" min="4" max="16" step="2" value={patchLen} onChange={(e) => setPatchLen(parseInt(e.target.value, 10))} className="w-full accent-amber-400" />
            </label>
            <label className="space-y-1">
              <div className="flex justify-between text-slate-400">
                <span>Patch Stride S</span>
                <span className="text-cyan-400">S = {stride}</span>
              </div>
              <input type="range" min="2" max="12" step="2" value={stride} onChange={(e) => setStride(parseInt(e.target.value, 10))} className="w-full accent-cyan-400" />
            </label>
          </div>
        )}
      </div>
    </div>
  );
}

// --- LESSON 10.4: LLM & FOUNDATION MODELS ---
function FoundationLlmStage({ stepIndex, onTelemetry }) {
  const [paradigm, setParadigm] = useState('llmtime'); // 'llmtime' | 'timellm' | 'chronos' | 'tsfm'
  const [historyN, setHistoryN] = useState(24);
  const [temperature, setTemperature] = useState(0.6);
  const [chronosBins, setChronosBins] = useState(64);
  const [usePrompt, setUsePrompt] = useState(true);

  useEffect(() => {
    if (stepIndex === 0) setParadigm('llmtime');
    else if (stepIndex === 1) setParadigm('timellm');
    else if (stepIndex === 2) setParadigm('chronos');
    else if (stepIndex === 3) {
      setParadigm('tsfm');
      setHistoryN(14);
    }
  }, [stepIndex]);

  const sim = useMemo(() => {
    const tsfmMae =
      paradigm === 'llmtime'
        ? 2.8 + Math.abs(temperature - 0.6) * 1.4
        : paradigm === 'timellm'
        ? usePrompt
          ? 2.05
          : 3.15
        : paradigm === 'chronos'
        ? 1.95 + (16 / chronosBins) * 1.6
        : 1.78 + (historyN < 20 ? 0.15 : -0.15);
    const localMae = historyN <= 20 ? 6.4 : historyN <= 48 ? 3.2 : 1.72;
    return { tsfmMae, localMae };
  }, [paradigm, historyN, temperature, chronosBins, usePrompt]);

  useEffect(() => {
    onTelemetry([
      { label: 'Paradigm', value: paradigm === 'llmtime' ? 'LLMTime' : paradigm === 'timellm' ? 'Time-LLM' : paradigm === 'chronos' ? 'Chronos' : 'TimesFM / TimeGPT', accent: 'text-cyan-400' },
      { label: 'Zero-Shot MAE', value: sim.tsfmMae.toFixed(2), accent: 'text-emerald-400' },
      { label: 'Local Model MAE', value: sim.localMae.toFixed(2), accent: sim.localMae > sim.tsfmMae ? 'text-rose-400' : 'text-emerald-400' },
      { label: 'History Length N', value: `${historyN} pts`, accent: historyN < 24 ? 'text-amber-400' : 'text-slate-200' },
    ]);
  }, [sim, paradigm, historyN, onTelemetry]);

  return (
    <div className="space-y-3">
      <div className="bg-[#0B0F17] border border-slate-800 rounded-xl p-3 space-y-2.5 font-mono text-xs">
        <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
          <span className="text-cyan-300 font-bold">
            {paradigm === 'llmtime' && 'Digit Stream: "4 2 3 , 4 8 7 , 5 5 1 , → P_LLM(next)"'}
            {paradigm === 'timellm' && `Reprogrammed Prototypes: ["steep rise", "peak"] ${usePrompt ? '+ PaP Domain Prompt' : '(No Prompt)'}`}
            {paradigm === 'chronos' && `Mean-Scaled Quantization: ${chronosBins} Discrete Vocabulary Tokens`}
            {paradigm === 'tsfm' && '100B+ Pretrained Patched Decoder (Zero-Shot Transfer)'}
          </span>
          <span className="text-emerald-400">
            {sim.tsfmMae < sim.localMae ? 'Zero-Shot Wins Cold-Start!' : 'Data-Rich Parity!'}
          </span>
        </div>

        {/* Zero-Shot vs Local MAE Comparison Bars */}
        <div className="space-y-2 pt-1">
          {[
            { label: 'Foundation / LLM Zero-Shot', mae: sim.tsfmMae, col: 'bg-emerald-500' },
            { label: `Local From-Scratch Fit (N=${historyN})`, mae: sim.localMae, col: sim.localMae > sim.tsfmMae ? 'bg-rose-500' : 'bg-cyan-400' },
          ].map((row) => (
            <div key={row.label} className="space-y-1">
              <div className="flex justify-between text-[11px]">
                <span className="text-slate-300">{row.label}</span>
                <span className="text-white font-bold">MAE {row.mae.toFixed(2)}</span>
              </div>
              <div className="h-3 bg-slate-900 rounded-full overflow-hidden">
                <div className={`h-full ${row.col} transition-all`} style={{ width: `${Math.min(100, (row.mae / 7.5) * 100)}%` }} />
              </div>
            </div>
          ))}
        </div>
      </div>

      <div className="bg-[#0F1623] border border-slate-800 rounded-xl p-3.5 space-y-2.5 text-xs font-mono">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap gap-1.5">
            {[
              { id: 'llmtime', l: 'LLMTime' },
              { id: 'timellm', l: 'Time-LLM' },
              { id: 'chronos', l: 'Chronos' },
              { id: 'tsfm', l: 'TimesFM / TimeGPT' },
            ].map((p) => (
              <button
                key={p.id}
                onClick={() => setParadigm(p.id)}
                className={`px-2.5 py-1 rounded border ${paradigm === p.id ? 'bg-cyan-500/20 border-cyan-400 text-cyan-200 font-bold' : 'bg-slate-900 border-slate-700 text-slate-400'}`}
              >
                {p.l}
              </button>
            ))}
          </div>
          {paradigm === 'timellm' && (
            <button onClick={() => setUsePrompt((v) => !v)} className={`px-2.5 py-1 rounded border font-bold ${usePrompt ? 'bg-emerald-500/20 border-emerald-400 text-emerald-200' : 'bg-slate-900 border-slate-700 text-slate-400'}`}>
              Prompt-as-Prefix: {usePrompt ? 'ON' : 'OFF'}
            </button>
          )}
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
          <label className="space-y-1">
            <div className="flex justify-between text-slate-400">
              <span>Available History Length N</span>
              <span className="text-cyan-400">N = {historyN}</span>
            </div>
            <input type="range" min="14" max="96" step="6" value={historyN} onChange={(e) => setHistoryN(parseInt(e.target.value, 10))} className="w-full accent-cyan-400" />
          </label>
          {paradigm === 'llmtime' ? (
            <label className="space-y-1">
              <div className="flex justify-between text-slate-400">
                <span>LLM Sampling Temperature</span>
                <span className="text-amber-400">{temperature.toFixed(1)}</span>
              </div>
              <input type="range" min="0.2" max="1.2" step="0.1" value={temperature} onChange={(e) => setTemperature(parseFloat(e.target.value))} className="w-full accent-amber-400" />
            </label>
          ) : paradigm === 'chronos' ? (
            <label className="space-y-1">
              <div className="flex justify-between text-slate-400">
                <span>Quantization Vocabulary Bins</span>
                <span className="text-amber-400">{chronosBins} tokens</span>
              </div>
              <input type="range" min="16" max="256" step="16" value={chronosBins} onChange={(e) => setChronosBins(parseInt(e.target.value, 10))} className="w-full accent-amber-400" />
            </label>
          ) : (
            <div className="flex items-center text-[11px] text-slate-400 bg-slate-900/70 rounded-lg px-3 border border-slate-800">
              Tip: Drag History N down to 14 to see Zero-Shot TSFMs crush cold-start local fits!
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

// ============================================================================
// CHAPTER 11 INTERACTIVE LABS: PRODUCTION SYSTEMS
// ============================================================================

// --- LESSON 11.1: HIERARCHICAL RECONCILIATION (EXACT WLS MINT + 4-METHOD SCORECARD) ---
function HierarchicalReconciliationStage({ stepIndex, onTelemetry }) {
  const [method, setMethod] = useState('base');
  const [northShock, setNorthShock] = useState(0);

  useEffect(() => {
    if (stepIndex === 0) {
      setMethod('base');
      setNorthShock(0);
    } else if (stepIndex === 1) {
      setMethod('top_down');
      setNorthShock(16);
    } else if (stepIndex === 2) {
      setMethod('mint');
      setNorthShock(16);
    }
  }, [stepIndex]);

  const sim = useMemo(() => {
    const H = 12;
    const eN = generateNormalNoise(H, 1101);
    const eS = generateNormalNoise(H, 1102);
    const eR = generateNormalNoise(H, 1103);

    const trueNorth = Array.from({ length: H }, (_, h) => 56 + 6 * Math.sin((2 * Math.PI * h) / 6) + (h >= 4 && h <= 7 ? northShock : 0));
    const trueSouth = Array.from({ length: H }, (_, h) => 44 + 4 * Math.cos((2 * Math.PI * h) / 6));
    const trueRegion = trueNorth.map((n, h) => n + trueSouth[h]);

    // Realistic unbiased base forecasts: stores have higher noise (sigma=4.8), region macro is smoother (sigma=2.4)
    const baseNorth = trueNorth.map((n, h) => n + 4.8 * eN[h]);
    const baseSouth = trueSouth.map((s, h) => s + 4.6 * eS[h]);
    const baseRegion = trueRegion.map((r, h) => r + 2.4 * eR[h] - (h >= 4 && h <= 7 ? northShock * 0.22 : 0));

    // Exact Inverse-Variance WLS MinT: y_tilde = S (S^T W^{-1} S)^{-1} S^T W^{-1} y_base
    const wR = 1 / (2.4 * 2.4);
    const wN = 1 / (4.8 * 4.8);
    const wS = 1 / (4.6 * 4.6);
    const a11 = wR + wN;
    const a12 = wR;
    const a22 = wR + wS;
    const det = a11 * a22 - a12 * a12;

    const buildMethod = (mId) => {
      if (mId === 'base') return { reg: baseRegion, north: baseNorth, south: baseSouth };
      if (mId === 'bottom_up') {
        return { reg: baseNorth.map((n, h) => n + baseSouth[h]), north: baseNorth, south: baseSouth };
      }
      if (mId === 'top_down') {
        return { reg: baseRegion, north: baseRegion.map((r) => r * 0.56), south: baseRegion.map((r) => r * 0.44) };
      }
      const north = [];
      const south = [];
      const reg = [];
      for (let h = 0; h < H; h++) {
        const rhs1 = wR * baseRegion[h] + wN * baseNorth[h];
        const rhs2 = wR * baseRegion[h] + wS * baseSouth[h];
        const bN = (a22 * rhs1 - a12 * rhs2) / det;
        const bS = (-a12 * rhs1 + a11 * rhs2) / det;
        north.push(bN);
        south.push(bS);
        reg.push(bN + bS);
      }
      return { reg, north, south };
    };

    const scoreMethod = (mId, label) => {
      const { reg, north, south } = buildMethod(mId);
      const gap = mean(reg.map((r, h) => Math.abs(r - (north[h] + south[h]))));
      const maeR = mean(trueRegion.map((y, h) => Math.abs(y - reg[h])));
      const maeN = mean(trueNorth.map((y, h) => Math.abs(y - north[h])));
      const maeS = mean(trueSouth.map((y, h) => Math.abs(y - south[h])));
      return { id: mId, label, reg, north, south, gap, maeR, maeN, portMae: (maeR + maeN + maeS) / 3 };
    };

    const scorecard = [
      scoreMethod('base', 'Base (Incoherent)'),
      scoreMethod('bottom_up', 'Bottom-Up'),
      scoreMethod('top_down', 'Top-Down'),
      scoreMethod('mint', 'MinT (WLS Optimal)'),
    ];
    const active = scorecard.find((s) => s.id === method) || scorecard[0];
    return { trueRegion, trueNorth, trueSouth, scorecard, active };
  }, [method, northShock]);

  useEffect(() => {
    const a = sim.active;
    onTelemetry([
      { label: 'Method', value: a.label, accent: 'text-cyan-400' },
      { label: 'Coherence Gap', value: a.gap < 0.01 ? '0.00 (Coherent!)' : `${a.gap.toFixed(1)} units`, accent: a.gap < 0.01 ? 'text-emerald-400' : 'text-rose-400' },
      { label: 'Region MAE', value: a.maeR.toFixed(2), accent: a.maeR < 3.6 ? 'text-emerald-400' : 'text-amber-400' },
      { label: 'Portfolio MAE', value: a.portMae.toFixed(2), accent: a.id === 'mint' ? 'text-emerald-400' : 'text-slate-200' },
    ]);
  }, [sim, onTelemetry]);

  const renderNodeChart = (title, truth, pred, accent) => {
    const mm = getMinMax([truth, pred], 0.14);
    const xS = (h) => 16 + (h / 11) * 184;
    const yS = (v) => 86 - ((v - mm.min) / (mm.max - mm.min)) * 68;
    return (
      <div className="bg-[#0B0F17] border border-slate-800 rounded-xl p-2">
        <div className="flex justify-between text-[10px] font-mono px-1 pb-0.5">
          <span className="text-slate-200 font-bold">{title}</span>
          <span className={accent}>Avg: {mean(pred).toFixed(0)}</span>
        </div>
        <svg viewBox="0 0 216 98" className="w-full h-24">
          <path d={toSvgPath(truth.map((y, x) => ({ x, y })), xS, yS)} fill="none" stroke="#10B981" strokeWidth="1.9" />
          <path d={toSvgPath(pred.map((y, x) => ({ x, y })), xS, yS)} fill="none" stroke="#F59E0B" strokeWidth="2.1" strokeDasharray="4 2" />
        </svg>
      </div>
    );
  };

  return (
    <div className="space-y-3">
      <div className="max-w-md mx-auto">
        {renderNodeChart('Level 0 · Total Region (North + South)', sim.trueRegion, sim.active.reg, 'text-cyan-400')}
      </div>
      <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
        {renderNodeChart('Level 1 · Store North (56%)', sim.trueNorth, sim.active.north, 'text-amber-400')}
        {renderNodeChart('Level 1 · Store South (44%)', sim.trueSouth, sim.active.south, 'text-purple-400')}
      </div>

      {/* 4-Method Live Reconciliation Scorecard */}
      <div className="bg-[#0B0F17] border border-slate-800 rounded-xl p-2.5 grid grid-cols-2 sm:grid-cols-4 gap-2 text-[10px] font-mono">
        {sim.scorecard.map((row) => {
          const active = row.id === method;
          return (
            <button
              key={row.id}
              onClick={() => setMethod(row.id)}
              className={`p-2 rounded-lg border text-left transition ${
                active ? 'bg-cyan-500/15 border-cyan-400 text-white' : 'bg-slate-900/70 border-slate-800 text-slate-400 hover:border-slate-700'
              }`}
            >
              <div className="font-bold truncate">{row.label}</div>
              <div className="mt-1">Gap: <span className={row.gap < 0.01 ? 'text-emerald-400' : 'text-rose-400'}>{row.gap.toFixed(1)}</span></div>
              <div>Port MAE: <span className="text-amber-300 font-bold">{row.portMae.toFixed(2)}</span></div>
            </button>
          );
        })}
      </div>

      <div className="bg-[#0F1623] border border-slate-800 rounded-xl p-3.5 flex flex-wrap items-center justify-between gap-2 text-xs font-mono">
        <span className="text-slate-400">Click any method card above or inject a localized store shock:</span>
        <label className="flex items-center gap-2 text-slate-400">
          <span>Store North Promo Shock: <strong className="text-amber-400">+{northShock}</strong></span>
          <input type="range" min="0" max="24" step="4" value={northShock} onChange={(e) => setNorthShock(parseInt(e.target.value, 10))} className="w-28 accent-amber-400" />
        </label>
      </div>
    </div>
  );
}

// --- LESSON 11.2: DRIFT DETECTION & RETRAINING (EMPIRICAL ROLLING RETRAIN + PSI) ---
function DriftMonitoringStage({ stepIndex, onTelemetry }) {
  const [regime, setRegime] = useState('shock');
  const [thresholdH, setThresholdH] = useState(5.0);
  const [autoRetrain, setAutoRetrain] = useState(false);

  useEffect(() => {
    if (stepIndex === 0) {
      setRegime('shock');
      setAutoRetrain(false);
    } else if (stepIndex === 1) {
      setRegime('shock');
      setThresholdH(5.0);
      setAutoRetrain(false);
    } else if (stepIndex === 2) {
      setRegime('shock');
      setThresholdH(5.0);
      setAutoRetrain(true);
    }
  }, [stepIndex]);

  const sim = useMemo(() => {
    const N = 48;
    const eps = BASE_NOISE_48;
    const actual = Array.from({ length: N }, (_, t) => {
      const wave = 40 + 8 * Math.sin((2 * Math.PI * t) / 8) + 1.3 * eps[t];
      if (regime === 'gradual' && t >= 20) return wave + 0.95 * (t - 20);
      if (regime === 'shock' && t >= 24) return wave + 24;
      return wave;
    });

    const pred = [];
    const cusumSeries = [];
    const retrainDays = [];
    let cusum = 0;
    let modelOffset = 0;
    let lastRetrain = -10;

    for (let t = 0; t < N; t++) {
      const baseSeasonal = 40 + 8 * Math.sin((2 * Math.PI * t) / 8);
      const fc = baseSeasonal + modelOffset;
      pred.push(fc);
      const z = Math.abs(actual[t] - fc) / 1.8;
      cusum = Math.max(0, cusum + z - 0.85);
      cusumSeries.push(cusum);
      // Empirical rolling window re-estimation whenever CUSUM breaches H (with 4-step cooldown)
      if (autoRetrain && cusum > thresholdH && t - lastRetrain >= 4) {
        retrainDays.push(t);
        lastRetrain = t;
        const winStart = Math.max(0, t - 3);
        const recentResids = [];
        for (let k = winStart; k <= t; k++) {
          recentResids.push(actual[k] - (40 + 8 * Math.sin((2 * Math.PI * k) / 8)));
        }
        modelOffset = mean(recentResids);
        cusum = 0;
      }
    }

    // Approximate PSI comparing baseline half (0..23) vs live half (24..47)
    const mBase = mean(actual.slice(0, 24));
    const sdBase = Math.max(1, stdDev(actual.slice(0, 24)));
    const mLive = mean(actual.slice(24));
    const psi = Math.min(1.2, 0.04 + 0.14 * Math.pow((mLive - mBase) / sdBase, 2));

    const postMae = mean(actual.slice(24).map((y, i) => Math.abs(y - pred[24 + i])));
    const peakCusum = Math.max(...cusumSeries);
    return { actual, pred, cusumSeries, retrainDays, postMae, peakCusum, psi };
  }, [regime, thresholdH, autoRetrain]);

  useEffect(() => {
    onTelemetry([
      { label: 'Live Post-Shift MAE', value: sim.postMae.toFixed(2), accent: sim.postMae < 4.5 ? 'text-emerald-400' : 'text-rose-400' },
      { label: 'Feature PSI', value: sim.psi.toFixed(2), accent: sim.psi < 0.1 ? 'text-emerald-400' : sim.psi < 0.25 ? 'text-amber-400' : 'text-rose-400' },
      { label: 'Retrain Events', value: autoRetrain ? `${sim.retrainDays.length} fired` : 'Disabled', accent: sim.retrainDays.length > 0 && regime === 'stable' ? 'text-amber-400' : 'text-cyan-400' },
      { label: 'Pipeline Health', value: sim.postMae < 4.5 ? 'HEALTHY' : 'DRIFT ALERT!', accent: sim.postMae < 4.5 ? 'text-emerald-400' : 'text-rose-400' },
    ]);
  }, [sim, regime, autoRetrain, onTelemetry]);

  const mm = getMinMax([sim.actual, sim.pred], 0.12);
  const xS = (t) => 34 + (t / 47) * 626;
  const yS = (v) => 126 - ((v - mm.min) / (mm.max - mm.min)) * 106;

  const maxC = Math.max(thresholdH * 1.4, ...sim.cusumSeries, 8);
  const yC = (v) => 86 - (v / maxC) * 70;

  return (
    <div className="space-y-3">
      <div className="bg-[#0B0F17] border border-slate-800 rounded-xl p-2">
        <div className="flex justify-between text-[10px] font-mono px-2 pb-1">
          <span className="text-emerald-400">— Live Stream Actuals</span>
          <span className="text-amber-400">--- Deployed Model Forecast</span>
        </div>
        <svg viewBox="0 0 680 140" className="w-full h-auto">
          {sim.retrainDays.map((day, i) => (
            <g key={day}>
              <line x1={xS(day)} y1="12" x2={xS(day)} y2="126" stroke="#10B981" strokeWidth="1.8" strokeDasharray="3 2" />
              <text x={xS(day) + 3} y="22" className="fill-emerald-300 text-[8px] font-mono font-bold">
                R{i + 1}
              </text>
            </g>
          ))}
          <path d={toSvgPath(sim.actual.map((y, x) => ({ x, y })), xS, yS)} fill="none" stroke="#10B981" strokeWidth="2.1" />
          <path d={toSvgPath(sim.pred.map((y, x) => ({ x, y })), xS, yS)} fill="none" stroke="#F59E0B" strokeWidth="2.3" strokeDasharray="4 2" />
        </svg>
      </div>

      <div className="bg-[#0B0F17] border border-slate-800 rounded-xl p-2">
        <div className="flex justify-between text-[10px] font-mono px-2 pb-1">
          <span className="text-purple-400">CUSUM Residual Drift Score</span>
          <span className="text-rose-400">Alarm Threshold H = {thresholdH.toFixed(1)}</span>
        </div>
        <svg viewBox="0 0 680 98" className="w-full h-auto">
          <line x1="34" y1={yC(thresholdH)} x2="660" y2={yC(thresholdH)} stroke="#F43F5E" strokeWidth="1.5" strokeDasharray="4 3" />
          <path d={toSvgPath(sim.cusumSeries.map((y, x) => ({ x, y })), xS, yC)} fill="none" stroke="#A855F7" strokeWidth="2.2" />
        </svg>
      </div>

      <div className="bg-[#0F1623] border border-slate-800 rounded-xl p-3.5 flex flex-wrap items-center justify-between gap-2 text-xs font-mono">
        <div className="flex flex-wrap gap-1.5">
          {[
            { id: 'stable', l: 'Stable Regime' },
            { id: 'gradual', l: 'Gradual Drift' },
            { id: 'shock', l: 'Sudden Shock (+24)' },
          ].map((r) => (
            <button
              key={r.id}
              onClick={() => setRegime(r.id)}
              className={`px-2.5 py-1 rounded border ${
                regime === r.id ? 'bg-cyan-500/20 border-cyan-400/60 text-cyan-200 font-bold' : 'bg-slate-900 border-slate-700 text-slate-400'
              }`}
            >
              {r.l}
            </button>
          ))}
        </div>
        <div className="flex items-center gap-2">
          <label className="flex items-center gap-1.5 text-slate-400">
            <span>H: <strong className="text-rose-400">{thresholdH.toFixed(1)}</strong></span>
            <input type="range" min="2.0" max="12.0" step="0.5" value={thresholdH} onChange={(e) => setThresholdH(parseFloat(e.target.value))} className="w-24 accent-rose-400" />
          </label>
          <button
            onClick={() => setAutoRetrain((v) => !v)}
            className={`px-2.5 py-1 rounded border font-bold ${
              autoRetrain ? 'bg-emerald-500/20 border-emerald-400/60 text-emerald-200' : 'bg-slate-900 border-amber-500/40 text-amber-300'
            }`}
          >
            {autoRetrain ? '✓ Auto-Retrain ON' : 'Enable Auto-Retrain'}
          </button>
        </div>
      </div>
    </div>
  );
}

// ============================================================================
// PRIORITY 3 PRACTITIONER LABS (LESSONS 1.5, 5.4, 6.3, 7.3, 11.3)
// ============================================================================

// --- LESSON 1.5: MULTIPLE SEASONALITIES (MSTL) & CALENDAR EVENTS ---
function MstlStage({ stepIndex, onTelemetry }) {
  const [useDaily, setUseDaily] = useState(true);
  const [useWeekly, setUseWeekly] = useState(false);
  const [useHoliday, setUseHoliday] = useState(false);

  useEffect(() => {
    if (stepIndex === 0) {
      setUseDaily(true);
      setUseWeekly(true);
      setUseHoliday(true);
    } else if (stepIndex === 1) {
      setUseDaily(true);
      setUseWeekly(false);
      setUseHoliday(false);
    } else if (stepIndex >= 2) {
      setUseDaily(true);
      setUseWeekly(true);
      setUseHoliday(true);
    }
  }, [stepIndex]);

  const sim = useMemo(() => {
    const N = 144; // 6 full days * 24 hours
    const eps = generateNormalNoise(N, 1501);
    const trend = [];
    const daily = [];
    const weekly = [];
    const holiday = [];
    const observed = [];
    const model = [];
    const resid = [];

    for (let t = 0; t < N; t++) {
      const day = Math.floor(t / 24); // 0..5 (Days 4 & 5 = Weekend)
      const hr = t % 24;
      const tr = 42 + 0.05 * t;
      const dWave = 16 * Math.sin((2 * Math.PI * (hr - 6)) / 24) + 5 * Math.sin((4 * Math.PI * (hr - 7)) / 24);
      const wWave = day >= 4 ? -15 : 3.5;
      const hSpike = day === 2 && hr >= 10 && hr <= 19 ? 22 * Math.sin((Math.PI * (hr - 9)) / 11) : 0;
      const y = tr + dWave + wWave + hSpike + 1.45 * eps[t];
      const fit = tr + (useDaily ? dWave : 0) + (useWeekly ? wWave : 0) + (useHoliday ? hSpike : 0);

      trend.push(tr);
      daily.push(dWave);
      weekly.push(wWave + hSpike);
      holiday.push(hSpike);
      observed.push(y);
      model.push(fit);
      resid.push(y - fit);
    }

    const rmse = Math.sqrt(mean(resid.map((r) => r * r)));
    const layers = (useDaily ? 1 : 0) + (useWeekly ? 1 : 0) + (useHoliday ? 1 : 0);
    return { N, observed, model, daily, weekly, resid, rmse, layers };
  }, [useDaily, useWeekly, useHoliday]);

  useEffect(() => {
    onTelemetry([
      { label: 'Active Layers', value: `${sim.layers} / 3`, accent: sim.layers === 3 ? 'text-emerald-400' : 'text-amber-400' },
      { label: 'Residual RMSE', value: sim.rmse.toFixed(2), accent: sim.rmse < 2.2 ? 'text-emerald-400' : 'text-rose-400' },
      { label: 'Mode', value: useWeekly || useHoliday ? 'MSTL Multi-Cycle' : 'Single STL (24h)', accent: 'text-cyan-400' },
      { label: 'Residual Check', value: sim.rmse < 2.2 ? 'White Noise!' : 'Missed Cycles!', accent: sim.rmse < 2.2 ? 'text-emerald-400' : 'text-rose-400' },
    ]);
  }, [sim, useWeekly, useHoliday, onTelemetry]);

  const mmMain = getMinMax([sim.observed, sim.model], 0.1);
  const xS = (t) => 28 + (t / (sim.N - 1)) * 628;
  const yMain = (v) => 132 - ((v - mmMain.min) / (mmMain.max - mmMain.min)) * 112;

  const mmRes = getMinMax([sim.resid, [-12, 12]], 0.1);
  const yRes = (v) => 66 - ((v - mmRes.min) / (mmRes.max - mmRes.min)) * 52;

  return (
    <div className="space-y-3">
      {/* Top: 6-Day Hourly Observed vs MSTL Reconstruction */}
      <div className="bg-[#0B0F17] border border-slate-800 rounded-xl p-2">
        <div className="flex flex-wrap justify-between text-[10px] font-mono px-2 pb-1 gap-2">
          <span className="text-cyan-300">— Observed Hourly Demand (144h)</span>
          <span className="text-amber-400">--- Reconstructed Model</span>
          <span className="text-purple-400">Shaded: Day 3 Holiday &amp; Days 5–6 Weekend</span>
        </div>
        <svg viewBox="0 0 680 148" className="w-full h-auto">
          {/* Holiday Highlight (Day 3: hrs 58..67) */}
          <rect x={xS(58)} y="14" width={xS(67) - xS(58)} height="118" fill="#F59E0B" opacity="0.14" />
          {/* Weekend Highlight (Days 5-6: hrs 96..143) */}
          <rect x={xS(96)} y="14" width={xS(143) - xS(96)} height="118" fill="#A855F7" opacity="0.12" />
          <path d={toSvgPath(sim.observed.map((y, x) => ({ x, y })), xS, yMain)} fill="none" stroke="#22D3EE" strokeWidth="1.8" />
          <path d={toSvgPath(sim.model.map((y, x) => ({ x, y })), xS, yMain)} fill="none" stroke="#F59E0B" strokeWidth="2.1" strokeDasharray="4 2" />
          {[0, 24, 48, 72, 96, 120].map((hr, d) => (
            <text key={hr} x={xS(hr + 10)} y="144" textAnchor="middle" className="fill-slate-500 text-[9px] font-mono">
              Day {d + 1}{d === 2 ? ' (Hol)' : d >= 4 ? ' (Wknd)' : ''}
            </text>
          ))}
        </svg>
      </div>

      {/* Bottom: Leftover Residual Strip */}
      <div className="bg-[#0B0F17] border border-slate-800 rounded-xl p-2">
        <div className="flex justify-between text-[10px] font-mono px-2 pb-0.5">
          <span className="text-rose-400">Leftover Residuals e_t (Flat = All Cycles Captured!)</span>
          <span className={sim.rmse < 2.2 ? 'text-emerald-400 font-bold' : 'text-rose-400 font-bold'}>RMSE = {sim.rmse.toFixed(2)}</span>
        </div>
        <svg viewBox="0 0 680 78" className="w-full h-20">
          <line x1="28" y1={yRes(0)} x2="656" y2={yRes(0)} stroke="#334155" strokeDasharray="3 3" />
          <path d={toSvgPath(sim.resid.map((y, x) => ({ x, y })), xS, yRes)} fill="none" stroke={sim.rmse < 2.2 ? '#10B981' : '#F43F5E'} strokeWidth="1.7" />
        </svg>
      </div>

      <div className="bg-[#0F1623] border border-slate-800 rounded-xl p-3.5 flex flex-wrap items-center justify-between gap-2 text-xs font-mono">
        <div className="flex flex-wrap gap-1.5">
          <button
            onClick={() => setUseDaily((v) => !v)}
            className={`px-2.5 py-1 rounded border ${useDaily ? 'bg-cyan-500/20 border-cyan-400 text-cyan-200 font-bold' : 'bg-slate-900 border-slate-700 text-slate-500'}`}
          >
            Daily S₂₄ ({useDaily ? 'ON' : 'OFF'})
          </button>
          <button
            onClick={() => setUseWeekly((v) => !v)}
            className={`px-2.5 py-1 rounded border ${useWeekly ? 'bg-purple-500/20 border-purple-400 text-purple-200 font-bold' : 'bg-slate-900 border-slate-700 text-slate-500'}`}
          >
            Weekly S₁₆₈ ({useWeekly ? 'ON' : 'OFF'})
          </button>
          <button
            onClick={() => setUseHoliday((v) => !v)}
            className={`px-2.5 py-1 rounded border ${useHoliday ? 'bg-amber-500/20 border-amber-400 text-amber-200 font-bold' : 'bg-slate-900 border-slate-700 text-slate-500'}`}
          >
            Holiday H_t ({useHoliday ? 'ON' : 'OFF'})
          </button>
        </div>
        <div className="flex gap-1.5">
          <button
            onClick={() => {
              setUseDaily(true); setUseWeekly(false); setUseHoliday(false);
            }}
            className="px-2.5 py-1 rounded bg-slate-900 border border-slate-700 text-slate-300 hover:border-rose-400/50"
          >
            Single STL
          </button>
          <button
            onClick={() => {
              setUseDaily(true); setUseWeekly(true); setUseHoliday(true);
            }}
            className="px-2.5 py-1 rounded bg-emerald-500/20 border border-emerald-400/60 text-emerald-200 font-bold"
          >
            Full MSTL + Holidays
          </button>
        </div>
      </div>
    </div>
  );
}

// --- LESSON 5.4: ARIMAX & PROPHET-STYLE CHANGEPOINTS ---
function ArimaxProphetStage({ stepIndex, onTelemetry }) {
  const [modelMode, setModelMode] = useState('arima'); // 'arima' | 'arimax' | 'prophet'
  const [postSlope, setPostSlope] = useState(1.25);
  const [promoBeta, setPromoBeta] = useState(14);
  const [detectCp, setDetectCp] = useState(true);

  useEffect(() => {
    if (stepIndex === 0) setModelMode('arima');
    else if (stepIndex === 1) setModelMode('arimax');
    else if (stepIndex >= 2) {
      setModelMode('prophet');
      setDetectCp(true);
    }
  }, [stepIndex]);

  const sim = useMemo(() => {
    const T = 36;
    const H = 12;
    const N = T + H;
    const cpT = 22;
    const promoDays = new Set([12, 28, 39, 43]);
    const eps = generateNormalNoise(N, 540);
    const full = [];
    let eta = 0;

    for (let t = 0; t < N; t++) {
      const tr = t <= cpT ? 24 + 0.35 * t : 24 + 0.35 * cpT + postSlope * (t - cpT);
      const seas = 7.5 * Math.sin((2 * Math.PI * t) / 8);
      const promo = promoDays.has(t) ? promoBeta : 0;
      eta = 0.65 * eta + 1.1 * eps[t];
      full.push(tr + seas + promo + eta);
    }

    const train = full.slice(0, T);
    const holdout = full.slice(T);

    // Build fitted trend & holdout forecast for each mode
    const globalAvgSlope = (0.35 * cpT + postSlope * (T - cpT)) / T;
    const forecast = holdout.map((_, h) => {
      const t = T + h;
      const seas = 7.5 * Math.sin((2 * Math.PI * t) / 8);
      const promoKnown = promoDays.has(t) ? promoBeta * 0.96 : 0;
      const rigidTrend = 24 + globalAvgSlope * t;
      const cpTrend = 24 + 0.35 * cpT + postSlope * (t - cpT);

      if (modelMode === 'arima') {
        return rigidTrend + seas; // Misses both promos and post-changepoint slope bend!
      }
      if (modelMode === 'arimax') {
        return rigidTrend + seas + promoKnown; // Captures promos, lags slightly on sharp trend pivot
      }
      // Prophet GAM
      return (detectCp ? cpTrend : rigidTrend) + seas + promoKnown;
    });

    const mae = mean(holdout.map((y, i) => Math.abs(y - forecast[i])));
    const learnedBeta = modelMode === 'arima' ? 0.0 : promoBeta * 0.96;
    return { T, N, cpT, promoDays, train, holdout, forecast, mae, learnedBeta };
  }, [modelMode, postSlope, promoBeta, detectCp]);

  useEffect(() => {
    onTelemetry([
      { label: 'Model Mode', value: modelMode === 'arima' ? 'Pure ARIMA' : modelMode === 'arimax' ? 'ARIMAX' : 'Prophet GAM', accent: 'text-cyan-400' },
      { label: 'Holdout MAE', value: sim.mae.toFixed(2), accent: sim.mae < 2.6 ? 'text-emerald-400' : 'text-rose-400' },
      { label: 'Learned Promo β̂', value: `+${sim.learnedBeta.toFixed(1)}`, accent: sim.learnedBeta > 0 ? 'text-amber-400' : 'text-slate-500' },
      { label: 'Changepoint @ t=22', value: modelMode === 'prophet' && detectCp ? 'Detected!' : 'Ignored', accent: modelMode === 'prophet' && detectCp ? 'text-emerald-400' : 'text-rose-400' },
    ]);
  }, [sim, modelMode, detectCp, onTelemetry]);

  const allY = [...sim.train, ...sim.holdout, ...sim.forecast];
  const mm = getMinMax([allY], 0.12);
  const xS = (t) => 34 + (t / (sim.N - 1)) * 626;
  const yS = (v) => 152 - ((v - mm.min) / (mm.max - mm.min)) * 130;

  return (
    <div className="space-y-3">
      <div className="bg-[#0B0F17] border border-slate-800 rounded-xl p-2">
        <div className="flex flex-wrap justify-between text-[10px] font-mono px-2 pb-1 gap-2">
          <span className="text-purple-400">| Changepoint t=22</span>
          <span className="text-emerald-400">— Holdout Actuals</span>
          <span className="text-amber-400">--- Forecast · ■ Promo Days</span>
        </div>
        <svg viewBox="0 0 680 168" className="w-full h-auto">
          {/* Promo indicator vertical bars */}
          {[...sim.promoDays].map((d) => (
            <rect key={d} x={xS(d) - 4} y="138" width="8" height="16" rx="1.5" fill="#F59E0B" opacity="0.65" />
          ))}
          {/* Changepoint line */}
          <line x1={xS(sim.cpT)} y1="14" x2={xS(sim.cpT)} y2="152" stroke="#A855F7" strokeWidth="1.6" strokeDasharray="4 3" />
          {/* Train/Holdout split */}
          <line x1={xS(sim.T - 1)} y1="14" x2={xS(sim.T - 1)} y2="152" stroke="#475569" strokeDasharray="3 3" />
          <path d={toSvgPath(sim.train.map((y, x) => ({ x, y })), xS, yS)} fill="none" stroke="#94A3B8" strokeWidth="1.9" />
          <path d={toSvgPath(sim.holdout.map((y, i) => ({ x: sim.T + i, y })), xS, yS)} fill="none" stroke="#10B981" strokeWidth="2.3" />
          <path d={toSvgPath(sim.forecast.map((y, i) => ({ x: sim.T + i, y })), xS, yS)} fill="none" stroke="#F59E0B" strokeWidth="2.4" strokeDasharray="4 2" />
        </svg>
      </div>

      <div className="bg-[#0F1623] border border-slate-800 rounded-xl p-3.5 space-y-2.5 text-xs font-mono">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap gap-1.5">
            {[
              { id: 'arima', l: 'Pure ARIMA' },
              { id: 'arimax', l: 'ARIMAX (+Promos)' },
              { id: 'prophet', l: 'Prophet GAM (+Changepoints)' },
            ].map((m) => (
              <button
                key={m.id}
                onClick={() => setModelMode(m.id)}
                className={`px-2.5 py-1 rounded border ${
                  modelMode === m.id ? 'bg-cyan-500/20 border-cyan-400/60 text-cyan-200 font-bold' : 'bg-slate-900 border-slate-700 text-slate-400'
                }`}
              >
                {m.l}
              </button>
            ))}
          </div>
          {modelMode === 'prophet' && (
            <button
              onClick={() => setDetectCp((v) => !v)}
              className={`px-2.5 py-1 rounded border font-bold ${
                detectCp ? 'bg-emerald-500/20 border-emerald-400 text-emerald-200' : 'bg-rose-500/20 border-rose-400 text-rose-200'
              }`}
            >
              Changepoints: {detectCp ? 'ON' : 'OFF'}
            </button>
          )}
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
          <label className="space-y-1">
            <div className="flex justify-between text-slate-400">
              <span>Post-Changepoint Slope</span>
              <span className="text-purple-400">{postSlope.toFixed(2)}</span>
            </div>
            <input type="range" min="-0.40" max="1.60" step="0.10" value={postSlope} onChange={(e) => setPostSlope(parseFloat(e.target.value))} className="w-full accent-purple-400" />
          </label>
          <label className="space-y-1">
            <div className="flex justify-between text-slate-400">
              <span>Promo Driver Lift β</span>
              <span className="text-amber-400">+{promoBeta}</span>
            </div>
            <input type="range" min="0" max="24" step="2" value={promoBeta} onChange={(e) => setPromoBeta(parseInt(e.target.value, 10))} className="w-full accent-amber-400" />
          </label>
        </div>
      </div>
    </div>
  );
}

// --- LESSON 6.3: FUTURE-KNOWN VS. FUTURE-UNKNOWN COVARIATE LEAKAGE ---
function CovariateLeakageStage({ stepIndex, onTelemetry }) {
  const [covMode, setCovMode] = useState('calendar_only'); // 'calendar_only' | 'leaky_oracle' | 'safe_forecast'
  const [weatherNoise, setWeatherNoise] = useState(2.8);

  useEffect(() => {
    if (stepIndex === 0) setCovMode('calendar_only');
    else if (stepIndex === 1) {
      setCovMode('leaky_oracle');
      setWeatherNoise(3.2);
    } else if (stepIndex >= 2) {
      setCovMode('safe_forecast');
      setWeatherNoise(2.6);
    }
  }, [stepIndex]);

  const sim = useMemo(() => {
    const H = 16;
    const eDemand = generateNormalNoise(H, 631);
    const eWeather = generateNormalNoise(H, 632);
    const actual = [];
    const backtestPred = [];
    const prodPred = [];

    for (let h = 0; h < H; h++) {
      const isWknd = h % 7 >= 5 ? 1 : 0;
      const promo = h === 4 || h === 11 ? 1 : 0;
      const trueTemp = 24 + 4.5 * Math.sin((2 * Math.PI * h) / 10) + 2.2 * eWeather[h];
      // Weather forecast noise widens slightly with horizon h
      const forecastTemp = trueTemp + weatherNoise * (0.65 + 0.06 * h) * eWeather[(h + 5) % H];
      const y = 30 + 9 * isWknd + 12 * promo + 1.8 * (trueTemp - 24) + 1.1 * eDemand[h];
      actual.push(y);

      if (covMode === 'calendar_only') {
        const p = 30 + 9 * isWknd + 12 * promo;
        backtestPred.push(p);
        prodPred.push(p);
      } else if (covMode === 'leaky_oracle') {
        // Trains & backtests using oracle actual temp (beta=1.8), then serves using noisy forecastTemp!
        backtestPred.push(30 + 9 * isWknd + 12 * promo + 1.8 * (trueTemp - 24));
        prodPred.push(30 + 9 * isWknd + 12 * promo + 1.8 * (forecastTemp - 24));
      } else {
        // Vintage-matched training shrinks weight on noisy forecasted weather optimally (attenuation shrinkage!)
        const signalVar = 14.0;
        const noiseVar = weatherNoise * weatherNoise;
        const shrunkBeta = 1.8 * (signalVar / (signalVar + noiseVar));
        const p = 30 + 9 * isWknd + 12 * promo + shrunkBeta * (forecastTemp - 24);
        backtestPred.push(p);
        prodPred.push(p);
      }
    }

    const cvMae = mean(actual.map((y, i) => Math.abs(y - backtestPred[i])));
    const prodMae = mean(actual.map((y, i) => Math.abs(y - prodPred[i])));
    return { actual, backtestPred, prodPred, cvMae, prodMae, gap: prodMae - cvMae };
  }, [covMode, weatherNoise]);

  useEffect(() => {
    onTelemetry([
      { label: 'Backtest CV MAE', value: sim.cvMae.toFixed(2), accent: 'text-cyan-400' },
      { label: 'Live Prod MAE', value: sim.prodMae.toFixed(2), accent: sim.prodMae < 3.5 ? 'text-emerald-400' : 'text-rose-400' },
      { label: 'CV → Prod Gap', value: `${sim.gap >= 0 ? '+' : ''}${sim.gap.toFixed(2)}`, accent: Math.abs(sim.gap) > 0.6 ? 'text-rose-400' : 'text-emerald-400' },
      { label: 'Safety Status', value: covMode === 'leaky_oracle' ? '⚠ ORACLE LEAK!' : 'Honest Pipeline', accent: covMode === 'leaky_oracle' ? 'text-rose-400' : 'text-emerald-400' },
    ]);
  }, [sim, covMode, onTelemetry]);

  const mm = getMinMax([sim.actual, sim.backtestPred, sim.prodPred], 0.14);
  const xS = (h) => 30 + (h / 15) * 620;
  const yS = (v) => 136 - ((v - mm.min) / (mm.max - mm.min)) * 116;

  return (
    <div className="space-y-3">
      <div className="bg-[#0B0F17] border border-slate-800 rounded-xl p-2">
        <div className="flex flex-wrap justify-between text-[10px] font-mono px-2 pb-1 gap-2">
          <span className="text-emerald-400">— Actual Demand</span>
          <span className="text-cyan-400">--- Backtest CV Prediction</span>
          <span className="text-rose-400">--- Real Production Prediction</span>
        </div>
        <svg viewBox="0 0 680 150" className="w-full h-auto">
          <path d={toSvgPath(sim.actual.map((y, x) => ({ x, y })), xS, yS)} fill="none" stroke="#10B981" strokeWidth="2.2" />
          <path d={toSvgPath(sim.backtestPred.map((y, x) => ({ x, y })), xS, yS)} fill="none" stroke="#22D3EE" strokeWidth="1.9" strokeDasharray="4 3" />
          <path d={toSvgPath(sim.prodPred.map((y, x) => ({ x, y })), xS, yS)} fill="none" stroke={covMode === 'leaky_oracle' ? '#F43F5E' : '#F59E0B'} strokeWidth="2.3" />
        </svg>
      </div>

      {/* Covariate Audit Classification + CV vs Production Bars */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-[11px] font-mono">
        <div className="bg-[#0B0F17] border border-slate-800 rounded-xl p-3 space-y-1.5">
          <div className="text-slate-400 text-[10px] uppercase">Covariate Availability Audit</div>
          <div className="flex justify-between text-emerald-300">
            <span>is_weekend, promo_plan</span>
            <span className="font-bold">FUTURE-KNOWN ✓</span>
          </div>
          <div className="flex justify-between text-rose-300">
            <span>actual_temp(t+h)</span>
            <span className="font-bold">FUTURE-UNKNOWN ✕</span>
          </div>
          <div className="flex justify-between text-cyan-300">
            <span>forecast_temp_vintage</span>
            <span className="font-bold">SAFE IF MATCHED ✓</span>
          </div>
        </div>

        <div className="bg-[#0B0F17] border border-slate-800 rounded-xl p-3 space-y-2">
          <div className="space-y-1">
            <div className="flex justify-between text-cyan-300">
              <span>Backtest CV MAE</span>
              <strong>{sim.cvMae.toFixed(2)}</strong>
            </div>
            <div className="h-2.5 bg-slate-900 rounded-full overflow-hidden">
              <div className="h-full bg-cyan-400 transition-all" style={{ width: `${Math.min(100, (sim.cvMae / 9) * 100)}%` }} />
            </div>
          </div>
          <div className="space-y-1">
            <div className="flex justify-between text-rose-300">
              <span>Live Production MAE</span>
              <strong>{sim.prodMae.toFixed(2)}</strong>
            </div>
            <div className="h-2.5 bg-slate-900 rounded-full overflow-hidden">
              <div className={`h-full transition-all ${covMode === 'leaky_oracle' ? 'bg-rose-500' : 'bg-emerald-400'}`} style={{ width: `${Math.min(100, (sim.prodMae / 9) * 100)}%` }} />
            </div>
          </div>
        </div>
      </div>

      <div className="bg-[#0F1623] border border-slate-800 rounded-xl p-3.5 space-y-2.5 text-xs font-mono">
        <div className="flex flex-wrap gap-1.5">
          {[
            { id: 'calendar_only', l: 'Calendar + Promo Only' },
            { id: 'leaky_oracle', l: 'Leaky: Actual Future Temp' },
            { id: 'safe_forecast', l: 'Safe: Vintage Forecast Temp' },
          ].map((m) => (
            <button
              key={m.id}
              onClick={() => setCovMode(m.id)}
              className={`px-2.5 py-1 rounded border ${
                covMode === m.id
                  ? m.id === 'leaky_oracle'
                    ? 'bg-rose-500/20 border-rose-400 text-rose-200 font-bold'
                    : 'bg-cyan-500/20 border-cyan-400 text-cyan-200 font-bold'
                  : 'bg-slate-900 border-slate-700 text-slate-400'
              }`}
            >
              {m.l}
            </button>
          ))}
        </div>
        <label className="block space-y-1">
          <div className="flex justify-between text-slate-400">
            <span>Weather Forecast Noise σ (°C)</span>
            <span className="text-amber-400">±{weatherNoise.toFixed(1)}°C</span>
          </div>
          <input type="range" min="0.5" max="5.0" step="0.3" value={weatherNoise} onChange={(e) => setWeatherNoise(parseFloat(e.target.value))} className="w-full accent-amber-400" />
        </label>
      </div>
    </div>
  );
}

// --- LESSON 7.3: INTERMITTENT DEMAND (CROSTON, SBA & TSB) ---
function CrostonTsbStage({ stepIndex, onTelemetry }) {
  const [method, setMethod] = useState('ses'); // 'ses' | 'croston' | 'sba' | 'tsb'
  const [alpha, setAlpha] = useState(0.25);
  const [obsolete, setObsolete] = useState(false);

  useEffect(() => {
    setObsolete(false);
    if (stepIndex === 0) setMethod('ses');
    else if (stepIndex === 1) setMethod('croston');
    else if (stepIndex === 2) setMethod('sba');
    else if (stepIndex === 3) {
      setMethod('tsb');
      setObsolete(true);
    }
  }, [stepIndex]);

  const sim = useMemo(() => {
    const baseDemand = [
      0, 0, 10, 0, 0, 0, 0, 12, 0, 0, 0, 8, 0, 0, 0, 0, 0, 14, 0, 0, 0, 9,
      0, 0, 0, 11, 0, 0, 0, 0, 10, 0, 0, 0, 0, 13, 0, 0, 0, 9, 0, 0, 0, 0,
    ];
    const y = baseDemand.map((v, t) => (obsolete && t >= 28 ? 0 : v));
    const trueRate = y.map((_, t) => (obsolete && t >= 28 ? 0.0 : 2.35));

    const fc = [];
    const zTrack = [];
    const secondTrack = []; // Inter-arrival p_hat (Croston/SBA) or Prob d_hat (TSB)

    let sesLvl = 2.4;
    let zHat = 10.0;
    let pHat = 4.2;
    let dHat = 0.24;
    let gap = 1;

    for (let t = 0; t < y.length; t++) {
      let rate = sesLvl;
      if (method === 'croston') rate = zHat / Math.max(1, pHat);
      else if (method === 'sba') rate = (1 - alpha / 2) * (zHat / Math.max(1, pHat));
      else if (method === 'tsb') rate = dHat * zHat;
      fc.push(rate);
      zTrack.push(zHat);
      secondTrack.push(method === 'tsb' ? dHat * 100 : pHat);

      // State updates
      sesLvl = alpha * y[t] + (1 - alpha) * sesLvl;
      const isOccur = y[t] > 0 ? 1 : 0;
      dHat = alpha * isOccur + (1 - alpha) * dHat;
      if (y[t] > 0) {
        zHat = alpha * y[t] + (1 - alpha) * zHat;
        pHat = alpha * gap + (1 - alpha) * pHat;
        gap = 1;
      } else {
        gap++;
      }
    }

    const endRate = fc[fc.length - 1];
    const cumBias = fc.slice(20).reduce((acc, f, i) => acc + (f - trueRate[20 + i]), 0);
    return { y, trueRate, fc, zTrack, secondTrack, endRate, cumBias };
  }, [method, alpha, obsolete]);

  useEffect(() => {
    const obSafe = !obsolete || sim.endRate < 0.65;
    onTelemetry([
      { label: 'Method', value: method.toUpperCase(), accent: 'text-cyan-400' },
      { label: 'End Forecast ŷ_T', value: `${sim.endRate.toFixed(2)}/day`, accent: obSafe ? 'text-emerald-400' : 'text-rose-400' },
      { label: 'Tail Cum. Bias', value: `${sim.cumBias >= 0 ? '+' : ''}${sim.cumBias.toFixed(1)}`, accent: Math.abs(sim.cumBias) < 8 ? 'text-emerald-400' : 'text-amber-400' },
      { label: 'Obsolescence', value: obsolete ? (obSafe ? 'Decayed Safely ✓' : 'STUCK ORDERING!') : 'Active SKU', accent: obSafe ? 'text-emerald-400' : 'text-rose-400' },
    ]);
  }, [sim, method, obsolete, onTelemetry]);

  const N = sim.y.length;
  const xS = (t) => 24 + (t / (N - 1)) * 632;
  const yS = (v) => 126 - (Math.min(16, Math.max(0, v)) / 16) * 108;

  const xSub = (t) => 16 + (t / (N - 1)) * 250;
  const yZ = (v) => 78 - (Math.min(16, v) / 16) * 62;
  const max2 = method === 'tsb' ? 40 : 8;
  const y2 = (v) => 78 - (Math.min(max2, v) / max2) * 62;

  return (
    <div className="space-y-3">
      <div className="bg-[#0B0F17] border border-slate-800 rounded-xl p-2">
        <div className="flex justify-between text-[10px] font-mono px-2 pb-1">
          <span className="text-cyan-400">■ Sparse Demand Spikes</span>
          <span className="text-amber-400">— {method.toUpperCase()} Forecast Rate ŷ_t</span>
          <span className="text-emerald-400">--- True Mean Rate</span>
        </div>
        <svg viewBox="0 0 680 140" className="w-full h-auto">
          {obsolete && <rect x={xS(28)} y="14" width={xS(N - 1) - xS(28)} height="112" fill="#F43F5E" opacity="0.09" />}
          <line x1="24" y1="126" x2="656" y2="126" stroke="#334155" />
          {sim.y.map((v, t) =>
            v > 0 ? <rect key={t} x={xS(t) - 4} y={yS(v)} width="8" height={126 - yS(v)} rx="1.5" fill="#22D3EE" opacity="0.8" /> : null
          )}
          <path d={toSvgPath(sim.trueRate.map((y, x) => ({ x, y })), xS, yS)} fill="none" stroke="#10B981" strokeWidth="1.6" strokeDasharray="4 3" />
          <path d={toSvgPath(sim.fc.map((y, x) => ({ x, y })), xS, yS)} fill="none" stroke="#F59E0B" strokeWidth="2.5" />
        </svg>
      </div>

      {/* Dual Sub-State Trackers */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
        <div className="bg-[#0B0F17] border border-slate-800 rounded-xl p-2">
          <div className="text-[10px] font-mono text-slate-400 pb-0.5">Track 1: Smoothed Non-Zero Size ẑ_t</div>
          <svg viewBox="0 0 280 88" className="w-full h-20">
            <path d={toSvgPath(sim.zTrack.map((y, x) => ({ x, y })), xSub, yZ)} fill="none" stroke="#22D3EE" strokeWidth="2.1" />
          </svg>
        </div>
        <div className="bg-[#0B0F17] border border-slate-800 rounded-xl p-2">
          <div className="text-[10px] font-mono text-slate-400 pb-0.5">
            {method === 'tsb' ? 'Track 2: Demand Probability d̂_t (%) → Decays to 0!' : 'Track 2: Inter-Arrival Interval p̂_t (Freezes on Zeros!)'}
          </div>
          <svg viewBox="0 0 280 88" className="w-full h-20">
            <path d={toSvgPath(sim.secondTrack.map((y, x) => ({ x, y })), xSub, y2)} fill="none" stroke={method === 'tsb' ? '#10B981' : '#A855F7'} strokeWidth="2.1" />
          </svg>
        </div>
      </div>

      <div className="bg-[#0F1623] border border-slate-800 rounded-xl p-3.5 space-y-2.5 text-xs font-mono">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap gap-1.5">
            {[
              { id: 'ses', l: 'SES (Sawtooth)' },
              { id: 'croston', l: 'Croston' },
              { id: 'sba', l: 'SBA (Bias Fix)' },
              { id: 'tsb', l: 'TSB (Prob Decay)' },
            ].map((m) => (
              <button
                key={m.id}
                onClick={() => setMethod(m.id)}
                className={`px-2.5 py-1 rounded border ${
                  method === m.id ? 'bg-cyan-500/20 border-cyan-400/60 text-cyan-200 font-bold' : 'bg-slate-900 border-slate-700 text-slate-400'
                }`}
              >
                {m.l}
              </button>
            ))}
          </div>
          <button
            onClick={() => setObsolete((v) => !v)}
            className={`px-2.5 py-1 rounded border font-bold ${
              obsolete ? 'bg-rose-500/20 border-rose-400 text-rose-200' : 'bg-slate-900 border-amber-500/40 text-amber-300'
            }`}
          >
            {obsolete ? '⚠ Obsolescence Cliff ON' : 'Inject Obsolescence (t≥28)'}
          </button>
        </div>
        <label className="block space-y-1">
          <div className="flex justify-between text-slate-400">
            <span>Smoothing Factor α</span>
            <span className="text-amber-400">α = {alpha.toFixed(2)}</span>
          </div>
          <input type="range" min="0.05" max="0.50" step="0.05" value={alpha} onChange={(e) => setAlpha(parseFloat(e.target.value))} className="w-full accent-amber-400" />
        </label>
      </div>
    </div>
  );
}

// --- LESSON 11.3: ENSEMBLING & FORECAST COMBINATION ---
function EnsemblingStage({ stepIndex, onTelemetry }) {
  const [strategy, setStrategy] = useState('single'); // 'single' | 'simple' | 'inv_rmse' | 'manual'
  const [diversity, setDiversity] = useState(1.0); // 0 = identical clones, 1 = diverse families
  const [wEts, setWEts] = useState(34);
  const [wLgbm, setWLgbm] = useState(33);
  const [wTfm, setWTfm] = useState(33);

  useEffect(() => {
    if (stepIndex === 0) setStrategy('single');
    else if (stepIndex === 1) setStrategy('simple');
    else if (stepIndex === 2) setStrategy('inv_rmse');
    else if (stepIndex === 3) setStrategy('manual');
  }, [stepIndex]);

  const sim = useMemo(() => {
    const H = 16;
    const e1 = generateNormalNoise(H, 1131);
    const e2 = generateNormalNoise(H, 1132);
    const e3 = generateNormalNoise(H, 1133);

    const actual = Array.from({ length: H }, (_, h) => 46 + 0.6 * h + 11 * Math.sin((2 * Math.PI * h) / 6) + (h === 6 || h === 12 ? 12 : 0));

    // Blend shared error (clones) vs independent errors (diverse families)
    const errEts = actual.map((_, h) => 3.4 * e1[h] - (h === 6 || h === 12 ? 3.5 * diversity : 0));
    const errLgbm = actual.map((_, h) => 3.2 * ((1 - diversity) * e1[h] + diversity * e2[h]) + (h === 6 || h === 12 ? 2.2 * diversity : 0));
    const errTfm = actual.map((_, h) => 2.9 * ((1 - diversity) * e1[h] + diversity * e3[h]) + 0.9 * diversity);

    const fcEts = actual.map((y, h) => y + errEts[h]);
    const fcLgbm = actual.map((y, h) => y + errLgbm[h]);
    const fcTfm = actual.map((y, h) => y + errTfm[h]);

    const maeOf = (p) => mean(actual.map((y, i) => Math.abs(y - p[i])));
    const mseOf = (p) => mean(actual.map((y, i) => (y - p[i]) ** 2));

    const maeEts = maeOf(fcEts);
    const maeLgbm = maeOf(fcLgbm);
    const maeTfm = maeOf(fcTfm);
    const bestSingleMae = Math.min(maeEts, maeLgbm, maeTfm);

    let weights = [1 / 3, 1 / 3, 1 / 3];
    if (strategy === 'single') {
      weights = maeTfm <= maeLgbm && maeTfm <= maeEts ? [0, 0, 1] : maeLgbm <= maeEts ? [0, 1, 0] : [1, 0, 0];
    } else if (strategy === 'inv_rmse') {
      const iv = [1 / mseOf(fcEts), 1 / mseOf(fcLgbm), 1 / mseOf(fcTfm)];
      const sumIv = iv[0] + iv[1] + iv[2];
      weights = [iv[0] / sumIv, iv[1] / sumIv, iv[2] / sumIv];
    } else if (strategy === 'manual') {
      const tot = Math.max(1, wEts + wLgbm + wTfm);
      weights = [wEts / tot, wLgbm / tot, wTfm / tot];
    }

    const fcEns = actual.map((_, h) => weights[0] * fcEts[h] + weights[1] * fcLgbm[h] + weights[2] * fcTfm[h]);
    const ensMae = maeOf(fcEns);
    const gainPct = ((bestSingleMae - ensMae) / Math.max(1e-4, bestSingleMae)) * 100;

    return { actual, fcEts, fcLgbm, fcTfm, fcEns, maeEts, maeLgbm, maeTfm, bestSingleMae, ensMae, weights, gainPct };
  }, [strategy, diversity, wEts, wLgbm, wTfm]);

  useEffect(() => {
    onTelemetry([
      { label: 'Strategy', value: strategy === 'single' ? 'Best Single' : strategy === 'simple' ? 'Simple 1/3' : strategy === 'inv_rmse' ? 'Inverse-RMSE' : 'Manual Blend', accent: 'text-cyan-400' },
      { label: 'Best Single MAE', value: sim.bestSingleMae.toFixed(2), accent: 'text-slate-200' },
      { label: 'Ensemble MAE', value: sim.ensMae.toFixed(2), accent: sim.ensMae < sim.bestSingleMae ? 'text-emerald-400' : 'text-amber-400' },
      { label: 'Diversity Gain', value: `${sim.gainPct >= 0 ? '+' : ''}${sim.gainPct.toFixed(1)}%`, accent: sim.gainPct > 5 ? 'text-emerald-400' : 'text-amber-400' },
    ]);
  }, [sim, strategy, onTelemetry]);

  const mm = getMinMax([sim.actual, sim.fcEts, sim.fcLgbm, sim.fcTfm, sim.fcEns], 0.12);
  const xS = (h) => 30 + (h / 15) * 620;
  const yS = (v) => 136 - ((v - mm.min) / (mm.max - mm.min)) * 116;

  return (
    <div className="space-y-3">
      <div className="bg-[#0B0F17] border border-slate-800 rounded-xl p-2">
        <div className="flex flex-wrap justify-between text-[10px] font-mono px-2 pb-1 gap-2">
          <span className="text-emerald-400">— Actuals</span>
          <span className="text-cyan-400/70">--- AutoETS</span>
          <span className="text-purple-400/70">--- LightGBM</span>
          <span className="text-rose-400/70">--- TimesFM</span>
          <span className="text-amber-400 font-bold">— Ensemble Blend</span>
        </div>
        <svg viewBox="0 0 680 150" className="w-full h-auto">
          <path d={toSvgPath(sim.fcEts.map((y, x) => ({ x, y })), xS, yS)} fill="none" stroke="#22D3EE" strokeWidth="1.2" strokeDasharray="3 3" opacity="0.55" />
          <path d={toSvgPath(sim.fcLgbm.map((y, x) => ({ x, y })), xS, yS)} fill="none" stroke="#A855F7" strokeWidth="1.2" strokeDasharray="3 3" opacity="0.55" />
          <path d={toSvgPath(sim.fcTfm.map((y, x) => ({ x, y })), xS, yS)} fill="none" stroke="#F43F5E" strokeWidth="1.2" strokeDasharray="3 3" opacity="0.55" />
          <path d={toSvgPath(sim.actual.map((y, x) => ({ x, y })), xS, yS)} fill="none" stroke="#10B981" strokeWidth="2.2" />
          <path d={toSvgPath(sim.fcEns.map((y, x) => ({ x, y })), xS, yS)} fill="none" stroke="#F59E0B" strokeWidth="2.7" />
        </svg>
      </div>

      {/* Live Weight Mix Bar + MAE Scorecard */}
      <div className="bg-[#0B0F17] border border-slate-800 rounded-xl p-3 space-y-2.5 text-xs font-mono">
        <div className="space-y-1">
          <div className="flex justify-between text-[10px] text-slate-400">
            <span>Active Weight Mix (Σ w = 100%)</span>
            <span>
              ETS {(sim.weights[0] * 100).toFixed(0)}% · LGBM {(sim.weights[1] * 100).toFixed(0)}% · TimesFM {(sim.weights[2] * 100).toFixed(0)}%
            </span>
          </div>
          <div className="h-3 rounded-full overflow-hidden flex bg-slate-900">
            <div className="bg-cyan-400 transition-all" style={{ width: `${sim.weights[0] * 100}%` }} />
            <div className="bg-purple-400 transition-all" style={{ width: `${sim.weights[1] * 100}%` }} />
            <div className="bg-rose-400 transition-all" style={{ width: `${sim.weights[2] * 100}%` }} />
          </div>
        </div>

        <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-[11px]">
          {[
            { name: 'AutoETS', mae: sim.maeEts, col: 'text-cyan-300' },
            { name: 'LightGBM', mae: sim.maeLgbm, col: 'text-purple-300' },
            { name: 'TimesFM', mae: sim.maeTfm, col: 'text-rose-300' },
            { name: 'Ensemble ★', mae: sim.ensMae, col: 'text-emerald-400 font-bold' },
          ].map((r) => (
            <div key={r.name} className="p-2 rounded-lg bg-slate-900/80 border border-slate-800 flex justify-between">
              <span className={r.col}>{r.name}</span>
              <span className="text-white">{r.mae.toFixed(2)}</span>
            </div>
          ))}
        </div>
      </div>

      <div className="bg-[#0F1623] border border-slate-800 rounded-xl p-3.5 space-y-2.5 text-xs font-mono">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap gap-1.5">
            {[
              { id: 'single', l: 'Single Best' },
              { id: 'simple', l: 'Simple Avg (1/3)' },
              { id: 'inv_rmse', l: 'Inverse-RMSE' },
              { id: 'manual', l: 'Manual Weights' },
            ].map((s) => (
              <button
                key={s.id}
                onClick={() => setStrategy(s.id)}
                className={`px-2.5 py-1 rounded border ${
                  strategy === s.id ? 'bg-cyan-500/20 border-cyan-400/60 text-cyan-200 font-bold' : 'bg-slate-900 border-slate-700 text-slate-400'
                }`}
              >
                {s.l}
              </button>
            ))}
          </div>
          <label className="flex items-center gap-2 text-slate-400">
            <span>Error Diversity: <strong className="text-emerald-400">{Math.round(diversity * 100)}%</strong></span>
            <input type="range" min="0" max="1" step="0.1" value={diversity} onChange={(e) => setDiversity(parseFloat(e.target.value))} className="w-28 accent-emerald-400" />
          </label>
        </div>

        {strategy === 'manual' && (
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 pt-1 border-t border-slate-800">
            <label className="space-y-1">
              <div className="flex justify-between text-cyan-300">
                <span>w_ETS</span>
                <span>{wEts}</span>
              </div>
              <input type="range" min="0" max="100" step="5" value={wEts} onChange={(e) => setWEts(parseInt(e.target.value, 10))} className="w-full accent-cyan-400" />
            </label>
            <label className="space-y-1">
              <div className="flex justify-between text-purple-300">
                <span>w_LGBM</span>
                <span>{wLgbm}</span>
              </div>
              <input type="range" min="0" max="100" step="5" value={wLgbm} onChange={(e) => setWLgbm(parseInt(e.target.value, 10))} className="w-full accent-purple-400" />
            </label>
            <label className="space-y-1">
              <div className="flex justify-between text-rose-300">
                <span>w_TimesFM</span>
                <span>{wTfm}</span>
              </div>
              <input type="range" min="0" max="100" step="5" value={wTfm} onChange={(e) => setWTfm(parseInt(e.target.value, 10))} className="w-full accent-rose-400" />
            </label>
          </div>
        )}
      </div>
    </div>
  );
}

// ============================================================================
// 5. PRACTICE MODE (18 VISUAL DIAGNOSTIC QUIZZES — ALL 11 CHAPTERS COVERED)
// ============================================================================

const PRACTICE_QUIZZES = [
  {
    id: 'q1',
    title: 'Identify the Decomposition Structure',
    prompt: 'Look at the seasonal wave height as the trend rises from left to right. Which structure best describes this series?',
    options: [
      { id: 'a', label: 'Additive (T + S + ε)' },
      { id: 'b', label: 'Multiplicative (T × S × ε)' },
      { id: 'c', label: 'Pure White Noise' },
    ],
    correct: 'b',
    explanation:
      'Correct! The seasonal amplitude expands proportionally with the rising trend (a megaphone shape)—the hallmark of a Multiplicative series. Taking ln(y_t) converts it to Additive.',
    renderChart: () => {
      const pts = Array.from({ length: 48 }, (_, t) => {
        const tr = 15 + 0.9 * t;
        return { x: t, y: tr * (1 + 0.35 * Math.sin((2 * Math.PI * t) / 8)) };
      });
      const x = (t) => 16 + (t / 47) * 308;
      const y = (v) => 115 - ((v - 5) / 80) * 100;
      return (
        <svg viewBox="0 0 340 130" className="w-full h-36 bg-[#0B0F17] rounded-lg border border-slate-800">
          <path d={toSvgPath(pts, x, y)} fill="none" stroke="#22D3EE" strokeWidth="2.2" />
        </svg>
      );
    },
  },
  {
    id: 'q2',
    title: 'Spot the Data Leakage',
    prompt: 'A data scientist splits a 12-month sales series into Train (cyan) and Validation (amber) as shown below. What is wrong?',
    options: [
      { id: 'a', label: 'Nothing — random splitting improves generalization' },
      { id: 'b', label: 'Future Leakage — training on months AFTER validation' },
      { id: 'c', label: 'The validation set is too small' },
    ],
    correct: 'b',
    explanation:
      'Spot on! Training on future months (M5, M8, M10–M12) lets the model peek ahead of validation months (M4, M7, M9). Always use chronological Expanding or Sliding Window CV.',
    renderChart: () => {
      const blocks = ['train', 'train', 'train', 'val', 'leak', 'train', 'val', 'leak', 'val', 'leak', 'leak', 'leak'];
      return (
        <div className="h-36 bg-[#0B0F17] rounded-lg border border-slate-800 p-4 flex flex-col justify-center gap-3 font-mono">
          <div className="flex justify-between text-[10px] text-slate-400">
            <span>Month 1</span>
            <span>Chronological Timeline →</span>
            <span>Month 12</span>
          </div>
          <div className="grid grid-cols-12 gap-1.5">
            {blocks.map((b, i) => (
              <div
                key={i}
                className={`h-10 rounded flex items-center justify-center text-[10px] font-bold ${
                  b === 'train'
                    ? 'bg-cyan-500/80 text-slate-950'
                    : b === 'val'
                    ? 'bg-amber-400 text-slate-950'
                    : 'bg-rose-500 text-white'
                }`}
              >
                M{i + 1}
              </div>
            ))}
          </div>
          <div className="flex gap-3 text-[10px] justify-center">
            <span className="text-cyan-400">■ Past Train</span>
            <span className="text-amber-400">■ Validation</span>
            <span className="text-rose-400">■ Future Train (Leak!)</span>
          </div>
        </div>
      );
    },
  },
  {
    id: 'q3',
    title: 'Read the ACF / PACF Signature',
    prompt: 'The ACF decays smoothly over many lags, while the PACF has a single sharp spike at Lag 1 and cuts off to zero. What process is this?',
    options: [
      { id: 'a', label: 'AR(1) — Autoregressive Order 1' },
      { id: 'b', label: 'MA(1) — Moving Average Order 1' },
      { id: 'c', label: 'White Noise' },
    ],
    correct: 'a',
    explanation:
      'Exactly! An AR(1) process echoes geometrically in the ACF (φ, φ², φ³…) while its PACF cuts off sharply after lag 1.',
    renderChart: () => {
      const acf = [0.82, 0.67, 0.55, 0.44, 0.35, 0.28];
      const pacf = [0.82, 0.04, -0.05, 0.02, -0.03, 0.01];
      return (
        <div className="grid grid-cols-2 gap-2 h-36">
          {[
            { name: 'ACF', vals: acf, col: '#22D3EE' },
            { name: 'PACF', vals: pacf, col: '#10B981' },
          ].map((panel) => (
            <svg key={panel.name} viewBox="0 0 160 120" className="w-full h-full bg-[#0B0F17] rounded-lg border border-slate-800">
              <text x="10" y="16" className="fill-slate-300 text-[10px] font-mono font-bold">
                {panel.name}
              </text>
              <rect x="10" y="75" width="140" height="22" fill="#38BDF8" opacity="0.14" />
              <line x1="10" y1="86" x2="150" y2="86" stroke="#334155" />
              {panel.vals.map((v, i) => (
                <line key={i} x1={26 + i * 22} y1="86" x2={26 + i * 22} y2={86 - v * 58} stroke={panel.col} strokeWidth="4" />
              ))}
            </svg>
          ))}
        </div>
      );
    },
  },
  {
    id: 'q4',
    title: 'Pick the Right Smoothing Model',
    prompt: 'Your monthly electricity demand has both a steady upward trend AND strong summer/winter peaks. Which exponential smoothing model fits best?',
    options: [
      { id: 'a', label: 'Simple Exponential Smoothing (SES)' },
      { id: 'b', label: "Holt's Linear Trend" },
      { id: 'c', label: 'Holt-Winters (Triple Exponential Smoothing)' },
    ],
    correct: 'c',
    explanation:
      'Correct! SES handles only Level, Holt adds Trend, and Holt-Winters adds the third Seasonal component (γ) needed for repeating peaks.',
    renderChart: () => {
      const pts = Array.from({ length: 40 }, (_, t) => ({
        x: t,
        y: 20 + 0.9 * t + 10 * Math.sin((2 * Math.PI * t) / 8),
      }));
      const x = (t) => 16 + (t / 39) * 308;
      const y = (v) => 115 - ((v - 8) / 62) * 100;
      return (
        <svg viewBox="0 0 340 130" className="w-full h-36 bg-[#0B0F17] rounded-lg border border-slate-800">
          <path d={toSvgPath(pts, x, y)} fill="none" stroke="#10B981" strokeWidth="2.2" />
        </svg>
      );
    },
  },
  {
    id: 'q5',
    title: 'Which Series is Stationary?',
    prompt: 'Examine this series with its amber Rolling Mean line. Is it stationary?',
    options: [
      { id: 'a', label: 'Yes — constant mean around 0 and stable variance' },
      { id: 'b', label: 'No — it has a strong upward trend' },
      { id: 'c', label: 'No — variance explodes over time' },
    ],
    correct: 'a',
    explanation:
      'Correct! Both the rolling mean (flat near 0) and the spread remain constant across the entire timeline—ready for ARMA modeling.',
    renderChart: () => {
      const pts = BASE_NOISE_48.slice(0, 44).map((v, t) => ({ x: t, y: v }));
      const x = (t) => 16 + (t / 43) * 308;
      const y = (v) => 65 - v * 18;
      return (
        <svg viewBox="0 0 340 130" className="w-full h-36 bg-[#0B0F17] rounded-lg border border-slate-800">
          <line x1="16" y1="65" x2="324" y2="65" stroke="#F59E0B" strokeWidth="2" strokeDasharray="4 3" />
          <path d={toSvgPath(pts, x, y)} fill="none" stroke="#22D3EE" strokeWidth="2" />
        </svg>
      );
    },
  },
  {
    id: 'q6',
    title: 'Diagnose the Zero-Forecast Collapse',
    prompt: 'A LightGBM model trained with MAE (L1) loss on this intermittent SKU predicts a flat 0.0 every single day. Why?',
    options: [
      { id: 'a', label: 'The learning rate was too small to update leaf weights' },
      { id: 'b', label: 'MAE targets the conditional median—which is 0 when >50% of days have zero sales' },
      { id: 'c', label: 'GBDT cannot output positive numbers on count data' },
    ],
    correct: 'b',
    explanation:
      'Spot on! Because 70% of days sell 0 units, the exact conditional median is 0—making flat 0 technically optimal for MAE! Switch to MSE, Tweedie, or Asymmetric Quantile loss to forecast positive expected demand.',
    renderChart: () => {
      const demand = [0, 0, 10, 0, 0, 0, 12, 0, 0, 9, 0, 0, 0, 13, 0, 0, 11, 0, 0, 0];
      return (
        <svg viewBox="0 0 340 130" className="w-full h-36 bg-[#0B0F17] rounded-lg border border-slate-800">
          <line x1="18" y1="112" x2="322" y2="112" stroke="#334155" />
          {demand.map((v, i) => (
            <rect
              key={i}
              x={22 + i * 15}
              y={112 - v * 6.8}
              width="9"
              height={Math.max(2, v * 6.8)}
              fill="#22D3EE"
              rx="1.5"
            />
          ))}
          <line x1="18" y1="111" x2="322" y2="111" stroke="#F43F5E" strokeWidth="2.8" strokeDasharray="5 3" />
          <text x="318" y="102" textAnchor="end" className="fill-rose-400 text-[10px] font-mono font-bold">
            MAE Forecast ŷ = 0.0
          </text>
        </svg>
      );
    },
  },
  {
    id: 'q7',
    title: 'Spot the sMAPE Asymmetry Trap',
    prompt: 'Actual sales are y = 100. Guessing ŷ = 50 scores 66.7% sMAPE, while guessing ŷ = 150 scores only 40.0% sMAPE! Why?',
    options: [
      { id: 'a', label: 'Because |ŷ| sits in the denominator (|y| + |ŷ|), larger forecasts shrink the percentage penalty' },
      { id: 'b', label: 'Because sMAPE squares negative errors before averaging' },
      { id: 'c', label: 'Because sMAPE ignores over-forecasts completely' },
    ],
    correct: 'a',
    explanation:
      'Exactly! Even though "s" stands for symmetric, dividing by |y| + |ŷ| gives a bigger denominator when ŷ > y—secretly incentivizing models to over-forecast. Pair WMAPE with Weighted Bias instead!',
    renderChart: () => {
      const pts = Array.from({ length: 41 }, (_, i) => {
        const yh = i * 5;
        return { x: yh, y: (200 * Math.abs(100 - yh)) / Math.max(1e-6, 100 + yh) };
      });
      const x = (yh) => 22 + (yh / 200) * 296;
      const y = (p) => 114 - (p / 200) * 96;
      return (
        <svg viewBox="0 0 340 130" className="w-full h-36 bg-[#0B0F17] rounded-lg border border-slate-800">
          <line x1={x(100)} y1="14" x2={x(100)} y2="114" stroke="#475569" strokeDasharray="3 3" />
          <path d={toSvgPath(pts, x, y)} fill="none" stroke="#F59E0B" strokeWidth="2.4" />
          <circle cx={x(50)} cy={y(66.7)} r="5" fill="#F43F5E" />
          <text x={x(50)} y={y(66.7) - 9} textAnchor="middle" className="fill-rose-300 text-[9px] font-mono font-bold">
            ŷ=50 → 66.7%
          </text>
          <circle cx={x(150)} cy={y(40)} r="5" fill="#22D3EE" />
          <text x={x(150)} y={y(40) - 9} textAnchor="middle" className="fill-cyan-300 text-[9px] font-mono font-bold">
            ŷ=150 → 40.0%
          </text>
        </svg>
      );
    },
  },
  {
    id: 'q8',
    title: 'Diagnose Over-Confident Intervals vs. Conformal Calibration',
    prompt: 'A team’s "90% Prediction Interval" only covers 62% of test actuals (many rose dots escape outside the narrow band). What is the most model-agnostic fix?',
    options: [
      { id: 'a', label: 'Switch the point model from LightGBM to Linear Regression' },
      { id: 'b', label: 'Apply Split or Adaptive Conformal Prediction on a chronological Calibration window' },
      { id: 'c', label: 'Shrink the interval width further to improve Sharpness' },
    ],
    correct: 'b',
    explanation:
      'Spot on! Conformal Prediction calibrates interval width directly from empirical non-conformity scores s_i = |y_i - ŷ_i| on a held-out calibration window—guaranteeing honest 90% coverage without Gaussian assumptions or retraining!',
    renderChart: () => {
      const pts = [46, 52, 68, 49, 44, 71, 50, 48, 30, 54, 66, 51];
      const base = [48, 50, 52, 50, 48, 51, 50, 49, 48, 50, 52, 50];
      const x = (i) => 24 + (i / 11) * 292;
      const y = (v) => 116 - ((v - 24) / 54) * 98;
      return (
        <svg viewBox="0 0 340 130" className="w-full h-36 bg-[#0B0F17] rounded-lg border border-slate-800">
          <path
            d={
              base.map((b, i) => `${i === 0 ? 'M' : 'L'} ${x(i)} ${y(b + 5)}`).join(' ') +
              ' ' +
              base
                .slice()
                .reverse()
                .map((b, j) => `L ${x(11 - j)} ${y(b - 5)}`)
                .join(' ') +
              ' Z'
            }
            fill="#22D3EE"
            opacity="0.22"
          />
          <path d={toSvgPath(base.map((v, i) => ({ x: i, y: v })), x, y)} fill="none" stroke="#F59E0B" strokeWidth="1.8" strokeDasharray="3 3" />
          {pts.map((v, i) => {
            const ok = Math.abs(v - base[i]) <= 5;
            return <circle key={i} cx={x(i)} cy={y(v)} r={ok ? '3.5' : '4.5'} fill={ok ? '#10B981' : '#F43F5E'} />;
          })}
          <text x="318" y="18" textAnchor="end" className="fill-rose-400 text-[9px] font-mono font-bold">
            Only 62% Covered!
          </text>
        </svg>
      );
    },
  },
  {
    id: 'q9',
    title: 'Why PatchTST Beats Point-Wise Transformers',
    prompt: 'Slicing a 48-step time series into patches of length P=8 (stride S=4) reduces tokens from 48 to 11. What are the TWO biggest wins?',
    options: [
      { id: 'a', label: 'Attention cost drops ~19× AND each token captures local slope/shape semantics' },
      { id: 'b', label: 'It allows the Transformer to peek at future test labels during training' },
      { id: 'c', label: 'It converts the series into text digits for GPT-4' },
    ],
    correct: 'a',
    explanation:
      'Exactly! A single scalar point carries almost no local shape, whereas an 8-step patch encodes ramps, peaks, and troughs while shrinking O(L²) attention down to O((L/S)²)!',
    renderChart: () => (
      <svg viewBox="0 0 340 130" className="w-full h-36 bg-[#0B0F17] rounded-lg border border-slate-800">
        {[0, 1, 2, 3, 4].map((p) => (
          <rect
            key={p}
            x={24 + p * 58}
            y="26"
            width="50"
            height="78"
            rx="5"
            fill={p === 4 ? '#F59E0B' : '#22D3EE'}
            opacity={p === 4 ? '0.26' : '0.14'}
            stroke={p === 4 ? '#F59E0B' : '#22D3EE'}
            strokeWidth="1.2"
          />
        ))}
        <path
          d="M 24 85 Q 50 35 80 65 T 140 65 T 200 65 T 260 65 T 310 55"
          fill="none"
          stroke="#CBD5E1"
          strokeWidth="2.2"
        />
        <text x="170" y="120" textAnchor="middle" className="fill-cyan-400 text-[9px] font-mono font-bold">
          Patches = Local Shape Tokens + 19× Less Attention Compute
        </text>
      </svg>
    ),
  },
  {
    id: 'q10',
    title: 'Choosing a Zero-Shot Foundation Model',
    prompt: 'You just launched 500 brand-new SKUs with only 14 days of sales history each (Cold-Start). Which model family delivers the strongest day-one forecasts without heavy training?',
    options: [
      { id: 'a', label: 'A deep local Vanilla RNN trained from scratch on each 14-day SKU' },
      { id: 'b', label: 'A Pretrained Time Series Foundation Model (TimesFM, Chronos, or TimeGPT)' },
      { id: 'c', label: 'High-order SARIMA(3, 1, 3)(2, 1, 2)[7]' },
    ],
    correct: 'b',
    explanation:
      'Spot on! Local RNNs and high-order SARIMA overfit or fail on 14-day histories. Pretrained Foundation Models (TimesFM, Chronos, TimeGPT, Moirai) transfer patterns from 100B+ series zero-shot!',
    renderChart: () => (
      <div className="h-36 bg-[#0B0F17] rounded-lg border border-slate-800 p-4 flex flex-col justify-center gap-2.5 font-mono text-[10px]">
        <div className="flex items-center justify-between text-slate-400">
          <span>Cold-Start Holdout MAE (N = 14 days)</span>
          <span className="text-emerald-400 font-bold">Lower is Better</span>
        </div>
        {[
          { name: 'Zero-Shot TSFM (TimesFM / Chronos)', mae: 1.9, w: '28%', col: 'bg-emerald-500' },
          { name: 'Local SARIMA (14 pts)', mae: 6.4, w: '82%', col: 'bg-rose-500' },
          { name: 'From-Scratch Local RNN', mae: 7.8, w: '96%', col: 'bg-rose-600' },
        ].map((r) => (
          <div key={r.name} className="space-y-0.5">
            <div className="flex justify-between text-slate-300">
              <span>{r.name}</span>
              <span>MAE {r.mae.toFixed(1)}</span>
            </div>
            <div className="h-2.5 bg-slate-900 rounded-full overflow-hidden">
              <div className={`h-full ${r.col}`} style={{ width: r.w }} />
            </div>
          </div>
        ))}
      </div>
    ),
  },
  {
    id: 'q11',
    title: 'Fixing Hierarchical Forecast Incoherence',
    prompt: 'Your Regional model predicts 100 units, while Store North (62) + Store South (48) sum to 110 units. Which method reconciles all levels with minimum trace variance?',
    options: [
      { id: 'a', label: 'MinT (Minimum Trace) Optimal Reconciliation' },
      { id: 'b', label: 'Drop Store South from the database' },
      { id: 'c', label: 'Train a deeper RNN with higher dropout' },
    ],
    correct: 'a',
    explanation:
      'Spot on! MinT projects base forecasts onto the coherent subspace S·b weighted by inverse residual covariance—eliminating accounting gaps while preserving both macro and store signals.',
    renderChart: () => (
      <div className="h-36 bg-[#0B0F17] rounded-lg border border-slate-800 p-4 flex flex-col justify-center items-center gap-2 font-mono text-xs">
        <div className="px-3 py-1.5 rounded bg-cyan-500/20 border border-cyan-400 text-cyan-200">Region Base: 100</div>
        <div className="text-rose-400 font-bold">≠ 110 (Incoherent Gap: 10!)</div>
        <div className="flex gap-3">
          <span className="px-2.5 py-1 rounded bg-amber-500/20 border border-amber-400 text-amber-200">North: 62</span>
          <span className="px-2.5 py-1 rounded bg-purple-500/20 border border-purple-400 text-purple-200">South: 48</span>
        </div>
      </div>
    ),
  },
  {
    id: 'q12',
    title: 'Responding to a Live CUSUM Drift Alarm',
    prompt: 'In production, your CUSUM residual monitor spikes sharply past threshold H after a sudden competitor exit. What should your automated MLOps pipeline do?',
    options: [
      { id: 'a', label: 'Ignore it until the next annual model review' },
      { id: 'b', label: 'Trigger automated retraining on recent post-shift data & promote if challenger CV improves' },
      { id: 'c', label: 'Increase threshold H to 1000 so alarms never fire again' },
    ],
    correct: 'b',
    explanation:
      'Exactly! Automated drift-triggered retraining adapts within days of a regime change while gating promotion on chronological validation so bad models never reach production.',
    renderChart: () => (
      <svg viewBox="0 0 340 130" className="w-full h-36 bg-[#0B0F17] rounded-lg border border-slate-800">
        <line x1="20" y1="54" x2="320" y2="54" stroke="#F43F5E" strokeDasharray="4 3" strokeWidth="1.6" />
        <path d="M 20 106 L 140 100 L 180 76 L 230 24 L 310 18" fill="none" stroke="#A855F7" strokeWidth="2.5" />
        <circle cx="198" cy="54" r="5" fill="#F59E0B" />
        <text x="206" y="46" className="fill-amber-300 text-[9px] font-mono font-bold">Drift Alarm → Retrain!</text>
      </svg>
    ),
  },
  {
    id: 'q13',
    title: 'Ch 02 · Resolving Disagreement Between ADF & KPSS',
    prompt: 'On your series, ADF gives p = 0.01 (Reject Unit Root) AND KPSS gives p = 0.01 (Reject Level Stationarity). What is the diagnosis?',
    options: [
      { id: 'a', label: 'Pure White Noise — no preprocessing needed' },
      { id: 'b', label: 'Trend-Stationary — fluctuations are stable around a deterministic trend (detrend it!)' },
      { id: 'c', label: 'Apply triple differencing (d = 3) immediately' },
    ],
    correct: 'b',
    explanation:
      'Spot on! When ADF says "no unit root" while KPSS says "mean is not flat", the series is Trend-Stationary. Removing the deterministic linear trend (or adding a time feature) makes it cleanly stationary without over-differencing.',
    renderChart: () => (
      <div className="h-36 bg-[#0B0F17] rounded-lg border border-slate-800 p-4 flex flex-col justify-center gap-2.5 font-mono text-[10px]">
        <div className="flex items-center justify-between px-3 py-2 rounded bg-emerald-500/15 border border-emerald-500/40 text-emerald-300">
          <span>ADF Test (H₀: Unit Root)</span>
          <span className="font-bold">p = 0.01 → Reject H₀</span>
        </div>
        <div className="flex items-center justify-between px-3 py-2 rounded bg-rose-500/15 border border-rose-500/40 text-rose-300">
          <span>KPSS Test (H₀: Level Stationary)</span>
          <span className="font-bold">p = 0.01 → Reject H₀</span>
        </div>
        <div className="text-center text-amber-300 text-[10px]">Both rejected! Which quadrant of the 2×2 matrix is this?</div>
      </div>
    ),
  },
  {
    id: 'q14',
    title: 'Ch 05 · Taming Long-Horizon Trend Overshoot',
    prompt: 'Your 18-step ETS(A, A, A) forecast shoots way above actual saturating demand (red dashed line). Which ETS upgrade fixes long-range overshoot?',
    options: [
      { id: 'a', label: 'Switch to Damped Trend — ETS(M, Ad, M) with damping factor φ ∈ [0.85, 0.95]' },
      { id: 'b', label: 'Increase trend smoothing β to 1.0' },
      { id: 'c', label: 'Remove seasonality completely' },
    ],
    correct: 'a',
    explanation:
      'Exactly! Damped Trend multiplies the slope by φ^h at each future step (φ + φ² + … + φ^h), letting the curve bend gracefully into maturing demand instead of extrapolating linearly forever.',
    renderChart: () => (
      <svg viewBox="0 0 340 130" className="w-full h-36 bg-[#0B0F17] rounded-lg border border-slate-800">
        <line x1="115" y1="12" x2="115" y2="118" stroke="#475569" strokeDasharray="3 3" />
        <path d="M 20 105 Q 70 82 115 68 T 320 48" fill="none" stroke="#10B981" strokeWidth="2.2" />
        <path d="M 115 68 L 320 14" fill="none" stroke="#F43F5E" strokeWidth="2" strokeDasharray="4 3" />
        <path d="M 115 68 Q 210 46 320 44" fill="none" stroke="#F59E0B" strokeWidth="2.3" />
        <text x="278" y="24" textAnchor="end" className="fill-rose-400 text-[8px] font-mono">Undamped ETS(A,A,A)</text>
        <text x="315" y="62" textAnchor="end" className="fill-amber-300 text-[8px] font-mono">Damped ETS(Ad)</text>
      </svg>
    ),
  },
  {
    id: 'q15',
    title: 'Ch 06 · Catch the Rolling Window Feature Leakage',
    prompt: 'Spot the bug in the Python snippet below that caused a LightGBM backtest MAE of 0.72 to explode to 8.40 in production:',
    options: [
      { id: 'a', label: 'Window size 7 is too small for daily data' },
      { id: 'b', label: 'Missing .shift(1) before .rolling(7) — leaks today’s target y_t into its own input feature!' },
      { id: 'c', label: 'Pandas .mean() cannot be used inside LightGBM' },
    ],
    correct: 'b',
    explanation:
      'Bingo! Without .shift(1), df["y"].rolling(7).mean() includes y_t itself inside row t’s feature column—giving fake near-zero backtest error. Always write df["y"].shift(1).rolling(7).mean()!',
    renderChart: () => (
      <div className="h-36 bg-[#0B0F17] rounded-lg border border-slate-800 p-3.5 flex flex-col justify-center font-mono text-[11px] space-y-1.5">
        <div className="text-slate-500"># Feature engineering pipeline</div>
        <div className="text-cyan-300">df["lag_7"] = df["y"].shift(7)</div>
        <div className="px-2 py-1 rounded bg-rose-500/15 border border-rose-500/40 text-rose-300 font-bold">
          df["roll_7"] = df["y"].rolling(7).mean()  # ← Inspect!
        </div>
        <div className="text-slate-400">model.fit(df[["lag_7", "roll_7"]], df["y"])</div>
      </div>
    ),
  },
  {
    id: 'q16',
    title: 'Ch 06 · Why Sin(θ) Alone Breaks Cyclical Encoding',
    prompt: 'A beginner encodes Month using ONLY sin(2πm/12) and drops cos(2πm/12) to save a column. Why does the model confuse February and April?',
    options: [
      { id: 'a', label: 'Because sin(60°) == sin(120°) = +0.866 — two different months collide onto the exact same number!' },
      { id: 'b', label: 'Because sine only works on hourly timestamps' },
      { id: 'c', label: 'Because December becomes infinity without cosine' },
    ],
    correct: 'a',
    explanation:
      'Exactly! Every sine value (except ±1) occurs TWICE around a circle. Pairing BOTH sin(θ) AND cos(θ) gives every timestamp a unique 2D coordinate on the Unit Circle with smooth Dec → Jan wrap-around.',
    renderChart: () => (
      <svg viewBox="0 0 340 130" className="w-full h-36 bg-[#0B0F17] rounded-lg border border-slate-800">
        <circle cx="170" cy="65" r="44" fill="none" stroke="#334155" strokeDasharray="3 3" />
        <line x1="132" y1="43" x2="208" y2="43" stroke="#F43F5E" strokeWidth="1.8" strokeDasharray="4 2" />
        <circle cx="132" cy="43" r="5" fill="#F59E0B" />
        <circle cx="208" cy="43" r="5" fill="#F59E0B" />
        <text x="112" y="46" textAnchor="end" className="fill-amber-300 text-[9px] font-mono font-bold">Feb (+0.87)</text>
        <text x="228" y="46" textAnchor="start" className="fill-amber-300 text-[9px] font-mono font-bold">Apr (+0.87)</text>
        <text x="170" y="122" textAnchor="middle" className="fill-rose-400 text-[9px] font-mono">Identical sin(θ) value — Cosine breaks the tie!</text>
      </svg>
    ),
  },
  {
    id: 'q17',
    title: 'Ch 07 · Breaking the GBDT Extrapolation Ceiling',
    prompt: 'Your LightGBM forecast nails training data but flattens into a horizontal ceiling right at max(y_train) on a rising holdout series. How do you fix it?',
    options: [
      { id: 'a', label: 'Increase n_estimators from 100 to 5,000 trees' },
      { id: 'b', label: 'Detrend or First-Difference the target (Δy_t) before training GBDT, then add the trend back' },
      { id: 'c', label: 'Shuffle training rows randomly' },
    ],
    correct: 'b',
    explanation:
      'Spot on! Decision-tree leaves output averages of training targets, so no tree ensemble can extrapolate past max(y_train). Detrending or predicting Δy_t unlocks unlimited trend extrapolation!',
    renderChart: () => (
      <svg viewBox="0 0 340 130" className="w-full h-36 bg-[#0B0F17] rounded-lg border border-slate-800">
        <line x1="20" y1="54" x2="320" y2="54" stroke="#F43F5E" strokeWidth="1.4" strokeDasharray="4 3" />
        <line x1="185" y1="12" x2="185" y2="118" stroke="#475569" strokeDasharray="3 3" />
        <path d="M 20 112 L 185 56" fill="none" stroke="#94A3B8" strokeWidth="2" />
        <path d="M 185 56 L 315 16" fill="none" stroke="#10B981" strokeWidth="2.3" />
        <path d="M 185 56 L 315 56" fill="none" stroke="#F59E0B" strokeWidth="2.4" strokeDasharray="4 2" />
        <text x="315" y="48" textAnchor="end" className="fill-rose-400 text-[8px] font-mono font-bold">max(y_train) Ceiling!</text>
      </svg>
    ),
  },
  {
    id: 'q18',
    title: 'Ch 07 · Recursive Snowball vs. Direct Multi-Step',
    prompt: 'After a single Step-1 forecast shock, the rose model’s error bars grow taller across horizons +1 → +12, while the cyan model stays flat. Which strategy is the rose model using?',
    options: [
      { id: 'a', label: 'Recursive Multi-Step — feeding its own noisy ŷ_{T+1} back into lag_1 for step +2, +3…' },
      { id: 'b', label: 'Direct Multi-Step (H independent specialist models)' },
      { id: 'c', label: 'Seasonal Naive baseline' },
    ],
    correct: 'a',
    explanation:
      'Correct! Recursive forecasting feeds its own predictions back as lags, compounding early mistakes across long horizons. Switch to Direct or Multi-Output (MIMO) when H ≥ 6!',
    renderChart: () => (
      <svg viewBox="0 0 340 130" className="w-full h-36 bg-[#0B0F17] rounded-lg border border-slate-800">
        <line x1="22" y1="108" x2="318" y2="108" stroke="#334155" />
        {[18, 26, 35, 44, 54, 65, 76, 86].map((hRec, i) => (
          <g key={i}>
            <rect x={30 + i * 35} y={108 - hRec} width="12" height={hRec} rx="1.5" fill="#F43F5E" />
            <rect x={44 + i * 35} y={108 - (i === 0 ? 18 : 14 + (i % 2) * 4)} width="12" height={i === 0 ? 18 : 14 + (i % 2) * 4} rx="1.5" fill="#22D3EE" />
          </g>
        ))}
        <text x="170" y="18" textAnchor="middle" className="fill-slate-300 text-[9px] font-mono">
          Error by Horizon (+1 → +8): Rose Snowballs vs. Cyan Flat
        </text>
      </svg>
    ),
  },
];

function PracticeView() {
  const [answers, setAnswers] = useState(() => loadStorageJson('tslab_practice_v1', {}));
  const score = PRACTICE_QUIZZES.filter((q) => answers[q.id] === q.correct).length;
  const answeredCount = Object.keys(answers).length;

  useEffect(() => {
    saveStorageJson('tslab_practice_v1', answers);
  }, [answers]);

  return (
    <div className="max-w-5xl mx-auto p-6 space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4 bg-[#111827] border border-slate-800 rounded-2xl p-5">
        <div>
          <div className="text-xs font-mono uppercase tracking-wider text-cyan-400">Visual Diagnostic Arena</div>
          <h1 className="text-2xl font-bold text-white mt-1">Practice Challenges</h1>
          <p className="text-sm text-slate-400 mt-1">
            Train your eye to spot decomposition patterns, data leakage, and ACF/PACF signatures on real plots.
          </p>
        </div>
        <div className="flex items-center gap-4">
          <div className="text-right font-mono">
            <div className="text-xs text-slate-400">Score</div>
            <div className="text-2xl font-bold text-emerald-400">
              {score} / {PRACTICE_QUIZZES.length}
            </div>
          </div>
          {answeredCount > 0 && (
            <button
              onClick={() => setAnswers({})}
              className="px-3 py-2 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 text-xs font-mono flex items-center gap-1.5 border border-slate-700"
            >
              <RotateCcw className="w-3.5 h-3.5" /> Reset
            </button>
          )}
        </div>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
        {PRACTICE_QUIZZES.map((q, idx) => {
          const picked = answers[q.id];
          const isCorrect = picked === q.correct;
          return (
            <div key={q.id} className="bg-[#111827] border border-slate-800 rounded-2xl p-5 flex flex-col justify-between space-y-4">
              <div className="space-y-3">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-mono text-cyan-400">Challenge {String(idx + 1).padStart(2, '0')}</span>
                  {picked && (
                    <span
                      className={`text-xs font-mono px-2 py-0.5 rounded-full ${
                        isCorrect ? 'bg-emerald-500/20 text-emerald-300' : 'bg-rose-500/20 text-rose-300'
                      }`}
                    >
                      {isCorrect ? '✓ Correct' : '✕ Try Again'}
                    </span>
                  )}
                </div>
                <h3 className="text-base font-semibold text-white">{q.title}</h3>
                {q.renderChart()}
                <p className="text-sm text-slate-300">{q.prompt}</p>
              </div>

              <div className="space-y-2">
                {q.options.map((opt) => {
                  const selected = picked === opt.id;
                  let style = 'bg-slate-900 border-slate-700 text-slate-300 hover:border-cyan-500/50';
                  if (selected && opt.id === q.correct) style = 'bg-emerald-500/15 border-emerald-500/60 text-emerald-200';
                  else if (selected && opt.id !== q.correct) style = 'bg-rose-500/15 border-rose-500/60 text-rose-200';
                  return (
                    <button
                      key={opt.id}
                      onClick={() => setAnswers((prev) => ({ ...prev, [q.id]: opt.id }))}
                      className={`w-full text-left px-3.5 py-2.5 rounded-xl border text-xs font-mono transition ${style}`}
                    >
                      {opt.label}
                    </button>
                  );
                })}

                {picked && (
                  <div className="mt-3 p-3 rounded-xl bg-slate-900/90 border border-slate-700 text-xs text-slate-300 leading-relaxed">
                    <strong className={isCorrect ? 'text-emerald-400' : 'text-amber-400'}>Explanation: </strong>
                    {q.explanation}
                  </div>
                )}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}

// ============================================================================
// 6. CHEATSHEETS MODE (4 REFERENCE CARDS)
// ============================================================================

function CheatsheetsView() {
  return (
    <div className="max-w-6xl mx-auto p-6 space-y-6">
      <div className="bg-[#111827] border border-slate-800 rounded-2xl p-5">
        <div className="text-xs font-mono uppercase tracking-wider text-cyan-400">Quick Reference</div>
        <h1 className="text-2xl font-bold text-white mt-1">Time Series Cheatsheets</h1>
        <p className="text-sm text-slate-400 mt-1">
          Scannable decision matrices and diagnostic rules for real-world forecasting projects.
        </p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        {/* Card 1: ACF / PACF Matrix */}
        <div className="bg-[#111827] border border-slate-800 rounded-2xl p-5 space-y-3">
          <h2 className="text-base font-bold text-white flex items-center gap-2">
            <Activity className="w-4 h-4 text-cyan-400" /> 1. ACF & PACF Identification Matrix
          </h2>
          <div className="overflow-x-auto">
            <table className="w-full text-xs font-mono text-left border-collapse">
              <thead>
                <tr className="border-b border-slate-700 text-slate-400">
                  <th className="py-2 pr-2">Process</th>
                  <th className="py-2 pr-2">ACF Pattern</th>
                  <th className="py-2">PACF Pattern</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800 text-slate-200">
                <tr>
                  <td className="py-2.5 pr-2 text-cyan-400 font-bold">AR(p)</td>
                  <td className="py-2.5 pr-2">Decays geometrically / damped sine</td>
                  <td className="py-2.5 text-emerald-400">Cuts off sharply after lag p</td>
                </tr>
                <tr>
                  <td className="py-2.5 pr-2 text-amber-400 font-bold">MA(q)</td>
                  <td className="py-2.5 pr-2 text-emerald-400">Cuts off sharply after lag q</td>
                  <td className="py-2.5">Decays geometrically</td>
                </tr>
                <tr>
                  <td className="py-2.5 pr-2 text-purple-400 font-bold">ARMA(p,q)</td>
                  <td className="py-2.5 pr-2">Tails off gradually</td>
                  <td className="py-2.5">Tails off gradually</td>
                </tr>
                <tr>
                  <td className="py-2.5 pr-2 text-slate-400 font-bold">White Noise</td>
                  <td className="py-2.5 pr-2">All bars inside ±1.96/√N</td>
                  <td className="py-2.5">All bars inside ±1.96/√N</td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>

        {/* Card 2: Model Selection Guide */}
        <div className="bg-[#111827] border border-slate-800 rounded-2xl p-5 space-y-3">
          <h2 className="text-base font-bold text-white flex items-center gap-2">
            <Compass className="w-4 h-4 text-amber-400" /> 2. Model Selection Decision Guide
          </h2>
          <div className="space-y-2.5 text-xs">
            {[
              { stage: '1. Baseline', model: 'Naive / Seasonal Naive', when: 'Always build first! Sets the floor every complex model must beat.' },
              { stage: '2. Smooth & Single', model: 'ETS / Holt-Winters', when: 'Single series with clear trend & seasonality; fast and interpretable.' },
              { stage: '3. Autocorrelated', model: 'SARIMA / ARIMAX', when: 'Strong lag structure or exogenous drivers on small-to-medium data.' },
              { stage: '4. Rich Features', model: 'Global GBDT (LightGBM)', when: 'Hundreds/thousands of related series + promos, prices, calendar features.' },
              { stage: '5. Massive Scale', model: 'PatchTST / Chronos', when: 'Long context windows, complex non-linear patterns, or zero-shot transfer.' },
            ].map((row) => (
              <div key={row.stage} className="p-2.5 rounded-xl bg-slate-900/80 border border-slate-800 flex flex-col sm:flex-row sm:items-center justify-between gap-1">
                <div>
                  <span className="font-mono text-cyan-400 font-semibold">{row.stage}: </span>
                  <span className="text-white font-semibold">{row.model}</span>
                </div>
                <span className="text-slate-400 sm:text-right max-w-xs">{row.when}</span>
              </div>
            ))}
          </div>
        </div>

        {/* Card 3: Error Metrics */}
        <div className="bg-[#111827] border border-slate-800 rounded-2xl p-5 space-y-3">
          <h2 className="text-base font-bold text-white flex items-center gap-2">
            <TrendingUp className="w-4 h-4 text-emerald-400" /> 3. Error Metrics & Training Losses Matrix
          </h2>
          <div className="space-y-2 text-xs font-mono">
            {[
              { name: 'MAE / RMSE', formula: 'L1 (Median) | L2 (Mean)', note: 'RMSE punishes big spikes; MAE collapses to 0 on sparse SKUs.' },
              { name: 'WMAPE + Bias', formula: 'Σ|y-ŷ|/Σy  &  Σ(ŷ-y)/Σy', note: 'Volume-weighted retail gold standard; handles y = 0 cleanly.' },
              { name: 'sMAPE', formula: 'mean(2|y-ŷ| / (|y|+|ŷ|))', note: 'Bounded [0, 200%], but still penalizes under-forecasting harsher!' },
              { name: 'MASE / RMSSE', formula: 'Error / Naive_Scale', note: 'Scale-free (<1 beats Naive). RMSSE is the M5 Walmart metric.' },
              { name: 'OWA (M4)', formula: '½(Rel sMAPE + Rel MASE)', note: 'M4 competition composite benchmark (< 1.0 beats Naïve2).' },
              { name: 'RMSLE', formula: '√mean((ln(y+1)-ln(ŷ+1))²)', note: 'Scores relative ratios; gentler on over-prediction than under.' },
              { name: 'Huber / Tweedie', formula: 'Robust L_δ  |  Var ∝ μ^p', note: 'Huber resists outlier spikes; Tweedie nails zero-inflated counts.' },
              { name: 'Pinball Loss', formula: 'max(q(y-ŷ), (q-1)(y-ŷ))', note: 'Trains asymmetric business quantiles (q* = c_u / (c_u + c_o)).' },
            ].map((m) => (
              <div key={m.name} className="p-2 rounded-xl bg-slate-900/80 border border-slate-800">
                <div className="flex justify-between gap-2">
                  <span className="text-emerald-400 font-bold">{m.name}</span>
                  <span className="text-slate-300 text-right">{m.formula}</span>
                </div>
                <div className="text-slate-400 font-sans mt-0.5">{m.note}</div>
              </div>
            ))}
          </div>
        </div>

        {/* Card 4: Pre-Modeling Checklist */}
        <div className="bg-[#111827] border border-slate-800 rounded-2xl p-5 space-y-3">
          <h2 className="text-base font-bold text-white flex items-center gap-2">
            <CheckCircle2 className="w-4 h-4 text-rose-400" /> 4. Pre-Modeling Checklist
          </h2>
          <ul className="space-y-2.5 text-xs text-slate-300">
            {[
              'Plot the raw series first—check for missing timestamps, timezone shifts, and data-entry spikes.',
              'Inspect variance: if seasonal swings grow with the level, apply Log or Box-Cox before modeling.',
              'Lock in a chronological Rolling/Expanding CV split—never use random K-Fold.',
              'Compute Seasonal Naive MAE immediately so you have an honest benchmark.',
              'Check residual ACF after fitting—leftover spikes mean your model missed a predictable signal.',
            ].map((item, i) => (
              <li key={i} className="flex items-start gap-2.5 p-2.5 rounded-xl bg-slate-900/80 border border-slate-800">
                <span className="w-5 h-5 rounded-full bg-cyan-500/20 text-cyan-400 font-mono text-[10px] flex items-center justify-center shrink-0 mt-0.5">
                  {i + 1}
                </span>
                <span>{item}</span>
              </li>
            ))}
          </ul>
        </div>

        {/* Card 5: Deep Learning & Foundation Models Cheat Matrix */}
        <div className="lg:col-span-2 bg-[#111827] border border-slate-800 rounded-2xl p-5 space-y-3">
          <h2 className="text-base font-bold text-white flex items-center gap-2">
            <Layers className="w-4 h-4 text-purple-400" /> 5. SOTA Deep Learning & Foundation Models Matrix
          </h2>
          <div className="overflow-x-auto">
            <table className="w-full text-xs font-mono text-left border-collapse">
              <thead>
                <tr className="border-b border-slate-700 text-slate-400">
                  <th className="py-2 pr-3">Model Family</th>
                  <th className="py-2 pr-3">Core Mechanism</th>
                  <th className="py-2 pr-3">Training Mode</th>
                  <th className="py-2">Best Real-World Use Case</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800 text-slate-200">
                <tr>
                  <td className="py-2 pr-3 text-cyan-400 font-bold">LSTM / TCN</td>
                  <td className="py-2 pr-3">Gated cell state / Dilated causal convs</td>
                  <td className="py-2 pr-3 text-slate-400">Trained on dataset</td>
                  <td className="py-2">Streaming telemetry (DeepAR) & high-freq parallel sensors</td>
                </tr>
                <tr>
                  <td className="py-2 pr-3 text-amber-400 font-bold">N-BEATS / N-HiTS</td>
                  <td className="py-2 pr-3">Doubly residual basis / Multi-rate pooling</td>
                  <td className="py-2 pr-3 text-slate-400">Trained on dataset</td>
                  <td className="py-2">Fast, interpretable long-horizon univariate & panel forecasting</td>
                </tr>
                <tr>
                  <td className="py-2 pr-3 text-emerald-400 font-bold">TSMixer</td>
                  <td className="py-2 pr-3">Alternating Time-MLP + Feature-MLP</td>
                  <td className="py-2 pr-3 text-slate-400">Trained on dataset</td>
                  <td className="py-2">Multivariate retail/energy panels with rich covariates</td>
                </tr>
                <tr>
                  <td className="py-2 pr-3 text-cyan-300 font-bold">PatchTST / iTransformer</td>
                  <td className="py-2 pr-3">Patched CI attention / Inverted channel attention</td>
                  <td className="py-2 pr-3 text-slate-400">Trained on dataset</td>
                  <td className="py-2">Long context (PatchTST) vs. tightly coupled variables (iTransformer)</td>
                </tr>
                <tr>
                  <td className="py-2 pr-3 text-purple-400 font-bold">LLMTime / Time-LLM</td>
                  <td className="py-2 pr-3">Digit tokenization / Frozen LLM + Text Prototypes</td>
                  <td className="py-2 pr-3 text-amber-300">Zero-shot / Reprogram</td>
                  <td className="py-2">Multimodal forecasting with domain text prompts & metadata</td>
                </tr>
                <tr>
                  <td className="py-2 pr-3 text-emerald-300 font-bold">Chronos / TimesFM / TimeGPT / Moirai</td>
                  <td className="py-2 pr-3">Quantized T5 bins / Patched 100B+ TSFM</td>
                  <td className="py-2 pr-3 text-emerald-400">Zero-Shot / Fine-Tune</td>
                  <td className="py-2">Cold-start SKUs, instant zero-shot baselines & conformal quantiles</td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>

        {/* Card 6: Production Systems (Reconciliation & Drift Monitoring) */}
        <div className="lg:col-span-2 bg-[#111827] border border-slate-800 rounded-2xl p-5 space-y-3">
          <h2 className="text-base font-bold text-white flex items-center gap-2">
            <AlertTriangle className="w-4 h-4 text-amber-400" /> 6. Production Systems: Reconciliation & Drift Playbook
          </h2>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-xs font-mono">
            <div className="p-3 rounded-xl bg-slate-900/80 border border-slate-800 space-y-1.5">
              <div className="text-cyan-400 font-bold">Hierarchical Reconciliation (S · b = ỹ)</div>
              <div className="text-slate-300"><strong className="text-white">Bottom-Up:</strong> Sum granular SKUs; keeps local promos, adds bottom noise.</div>
              <div className="text-slate-300"><strong className="text-white">Top-Down:</strong> Split macro total by shares; smooth top, misses local shocks.</div>
              <div className="text-emerald-300"><strong className="text-emerald-400">MinT (WLS):</strong> Trace-optimal inverse-variance projection—0.00 gap + lowest portfolio error.</div>
            </div>
            <div className="p-3 rounded-xl bg-slate-900/80 border border-slate-800 space-y-1.5">
              <div className="text-purple-400 font-bold">Live Monitoring & Retraining Thresholds</div>
              <div className="text-slate-300"><strong className="text-emerald-400">PSI &lt; 0.10:</strong> Stable distribution — keep champion model live.</div>
              <div className="text-slate-300"><strong className="text-amber-400">0.10 ≤ PSI ≤ 0.25:</strong> Moderate shift — inspect residuals &amp; watch closely.</div>
              <div className="text-slate-300"><strong className="text-rose-400">PSI &gt; 0.25 or CUSUM &gt; H:</strong> Trigger challenger retrain + rolling CV promotion gate!</div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

// ============================================================================
// 7. MAIN APPLICATION SHELL
// ============================================================================

export default function App() {
  const [activeTab, setActiveTab] = useState('learn'); // 'learn' | 'practice' | 'cheatsheets'
  const [selectedLessonId, setSelectedLessonId] = useState(() => loadStorageJson('tslab_last_lesson_v1', 'decomposition'));
  const [stepIndex, setStepIndex] = useState(0);
  const [completedLessons, setCompletedLessons] = useState(() => {
    const saved = loadStorageJson('tslab_completed_v1', []);
    return new Set(Array.isArray(saved) ? saved : []);
  });
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [searchQuery, setSearchQuery] = useState('');
  const [collapsedChapters, setCollapsedChapters] = useState({});
  const [telemetry, setTelemetry] = useState([]);
  const [confirmReset, setConfirmReset] = useState(false);

  const { chapter, lesson } = useMemo(() => findLessonById(selectedLessonId), [selectedLessonId]);
  const isInteractive = Boolean(lesson.interactive);
  const steps = lesson.steps || [];
  const currentStep = steps[stepIndex] || steps[0];

  const handleSelectLesson = (id) => {
    setSelectedLessonId(id);
    setStepIndex(0);
    setActiveTab('learn');
  };

  const handleTelemetry = useCallback((metrics) => {
    setTelemetry(metrics);
  }, []);

  useEffect(() => {
    saveStorageJson('tslab_last_lesson_v1', selectedLessonId);
  }, [selectedLessonId]);

  useEffect(() => {
    saveStorageJson('tslab_completed_v1', Array.from(completedLessons));
  }, [completedLessons]);

  // Mark lesson completed once user reaches its final step
  useEffect(() => {
    if (isInteractive && steps.length > 0 && stepIndex === steps.length - 1) {
      setCompletedLessons((prev) => {
        if (prev.has(lesson.id)) return prev;
        const next = new Set(prev);
        next.add(lesson.id);
        return next;
      });
    }
  }, [isInteractive, stepIndex, steps.length, lesson.id]);

  // Keyboard navigation (ArrowLeft / ArrowRight)
  useEffect(() => {
    const onKeyDown = (e) => {
      if (activeTab !== 'learn' || !isInteractive) return;
      if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA') return;
      if (e.key === 'ArrowRight') {
        setStepIndex((i) => Math.min(steps.length - 1, i + 1));
      } else if (e.key === 'ArrowLeft') {
        setStepIndex((i) => Math.max(0, i - 1));
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [activeTab, isInteractive, steps.length]);

  const filteredCurriculum = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    if (!q) return CURRICULUM;
    return CURRICULUM.map((ch) => ({
      ...ch,
      lessons: ch.lessons.filter(
        (l) =>
          l.title.toLowerCase().includes(q) ||
          l.subtitle.toLowerCase().includes(q) ||
          ch.title.toLowerCase().includes(q)
      ),
    })).filter((ch) => ch.lessons.length > 0);
  }, [searchQuery]);

  const completedCount = completedLessons.size;
  const totalInteractive = INTERACTIVE_LESSONS.length;

  const nextLesson = useMemo(() => {
    const idx = ALL_LESSONS.findIndex((l) => l.id === selectedLessonId);
    if (idx === -1 || idx >= ALL_LESSONS.length - 1) return null;
    return ALL_LESSONS[idx + 1];
  }, [selectedLessonId]);

  const renderInteractiveStage = () => {
    switch (lesson.id) {
      case 'decomposition':
        return <DecompositionStage stepIndex={stepIndex} onTelemetry={handleTelemetry} />;
      case 'resampling':
        return <ResamplingStage stepIndex={stepIndex} onTelemetry={handleTelemetry} />;
      case 'missing-outliers':
        return <MissingOutliersStage stepIndex={stepIndex} onTelemetry={handleTelemetry} />;
      case 'white-noise':
        return <WhiteNoiseStage stepIndex={stepIndex} onTelemetry={handleTelemetry} />;
      case 'mstl-multi-seasonality':
        return <MstlStage stepIndex={stepIndex} onTelemetry={handleTelemetry} />;
      case 'stationarity':
        return <StationarityStage stepIndex={stepIndex} onTelemetry={handleTelemetry} />;
      case 'adf-kpss':
        return <AdfKpssStage stepIndex={stepIndex} onTelemetry={handleTelemetry} />;
      case 'box-cox':
        return <BoxCoxStage stepIndex={stepIndex} onTelemetry={handleTelemetry} />;
      case 'acf-pacf':
        return <AcfPacfStage stepIndex={stepIndex} onTelemetry={handleTelemetry} />;
      case 'ccf':
        return <CcfStage stepIndex={stepIndex} onTelemetry={handleTelemetry} />;
      case 'ljung-box':
        return <LjungBoxStage stepIndex={stepIndex} onTelemetry={handleTelemetry} />;
      case 'backtesting':
        return <BacktestStage stepIndex={stepIndex} onTelemetry={handleTelemetry} />;
      case 'accuracy-metrics':
        return <AccuracyMetricsStage stepIndex={stepIndex} onTelemetry={handleTelemetry} />;
      case 'naive-baselines':
        return <NaiveBaselinesStage stepIndex={stepIndex} onTelemetry={handleTelemetry} />;
      case 'exp-smoothing':
        return <ExpSmoothingStage stepIndex={stepIndex} onTelemetry={handleTelemetry} />;
      case 'arima-sarima':
        return <ArimaSarimaStage stepIndex={stepIndex} onTelemetry={handleTelemetry} />;
      case 'ets-taxonomy':
        return <EtsTaxonomyStage stepIndex={stepIndex} onTelemetry={handleTelemetry} />;
      case 'arimax-prophet':
        return <ArimaxProphetStage stepIndex={stepIndex} onTelemetry={handleTelemetry} />;
      case 'lag-rolling-features':
        return <LagRollingStage stepIndex={stepIndex} onTelemetry={handleTelemetry} />;
      case 'cyclical-fourier':
        return <CyclicalFourierStage stepIndex={stepIndex} onTelemetry={handleTelemetry} />;
      case 'covariate-leakage':
        return <CovariateLeakageStage stepIndex={stepIndex} onTelemetry={handleTelemetry} />;
      case 'global-gbdt':
        return <GlobalGbdtStage stepIndex={stepIndex} onTelemetry={handleTelemetry} />;
      case 'multistep-strategies':
        return <MultiStepStage stepIndex={stepIndex} onTelemetry={handleTelemetry} />;
      case 'intermittent-croston':
        return <CrostonTsbStage stepIndex={stepIndex} onTelemetry={handleTelemetry} />;
      case 'percentage-volume-metrics':
        return <PercentageVolumeStage stepIndex={stepIndex} onTelemetry={handleTelemetry} />;
      case 'competition-benchmarks':
        return <CompetitionBenchmarksStage stepIndex={stepIndex} onTelemetry={handleTelemetry} />;
      case 'training-losses-cost':
        return <TrainingLossesStage stepIndex={stepIndex} onTelemetry={handleTelemetry} />;
      case 'quantiles-pinball':
        return <PinballQuantilesStage stepIndex={stepIndex} onTelemetry={handleTelemetry} />;
      case 'conformal-prediction':
        return <ConformalPredictionStage stepIndex={stepIndex} onTelemetry={handleTelemetry} />;
      case 'seq-rnn-tcn':
        return <RnnTcnStage stepIndex={stepIndex} onTelemetry={handleTelemetry} />;
      case 'nbeats-nhits-tsmixer':
        return <NeuralMlpStage stepIndex={stepIndex} onTelemetry={handleTelemetry} />;
      case 'patchtst-itransformer':
        return <PatchTransformerStage stepIndex={stepIndex} onTelemetry={handleTelemetry} />;
      case 'ts-foundation-llms':
        return <FoundationLlmStage stepIndex={stepIndex} onTelemetry={handleTelemetry} />;
      case 'hierarchical-reconciliation':
        return <HierarchicalReconciliationStage stepIndex={stepIndex} onTelemetry={handleTelemetry} />;
      case 'drift-monitoring':
        return <DriftMonitoringStage stepIndex={stepIndex} onTelemetry={handleTelemetry} />;
      case 'ensembling-combination':
        return <EnsemblingStage stepIndex={stepIndex} onTelemetry={handleTelemetry} />;
      default:
        return null;
    }
  };

  return (
    <div className="min-h-screen bg-[#0B0F17] text-slate-100 flex flex-col font-sans selection:bg-cyan-500/30">
      {/* TOP NAVIGATION BAR */}
      <header className="sticky top-0 z-30 h-14 bg-[#0B0F17]/95 backdrop-blur border-b border-slate-800 px-4 flex items-center justify-between gap-4">
        <div className="flex items-center gap-3">
          {activeTab === 'learn' && (
            <button
              onClick={() => setSidebarOpen((v) => !v)}
              className="p-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800 transition"
              title="Toggle Curriculum Sidebar"
            >
              <Menu className="w-4 h-4" />
            </button>
          )}
          <div
            onClick={() => setActiveTab('learn')}
            className="flex items-center gap-2 cursor-pointer select-none"
          >
            <div className="w-7 h-7 rounded-lg bg-gradient-to-br from-cyan-400 to-emerald-500 flex items-center justify-center text-slate-950 font-bold shadow-lg shadow-cyan-500/20">
              <Activity className="w-4 h-4" />
            </div>
            <span className="font-bold tracking-tight text-white text-sm sm:text-base">
              TimeSeries <span className="text-cyan-400">Lab</span>
            </span>
          </div>

          {/* Mode Tabs */}
          <nav className="hidden md:flex items-center gap-1 ml-4 bg-slate-900/90 p-1 rounded-xl border border-slate-800 text-xs font-medium">
            {[
              { id: 'learn', label: 'Learn', icon: BookOpen },
              { id: 'practice', label: 'Practice', icon: FlaskConical },
              { id: 'cheatsheets', label: 'Cheatsheets', icon: FileText },
            ].map((tab) => {
              const Icon = tab.icon;
              const active = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  onClick={() => setActiveTab(tab.id)}
                  className={`px-3 py-1.5 rounded-lg flex items-center gap-1.5 transition ${
                    active ? 'bg-slate-800 text-cyan-300 shadow-sm' : 'text-slate-400 hover:text-slate-200'
                  }`}
                >
                  <Icon className="w-3.5 h-3.5" />
                  {tab.label}
                </button>
              );
            })}
          </nav>
        </div>

        {/* Right: Search + Progress */}
        <div className="flex items-center gap-3">
          <div className="relative hidden sm:block">
            <Search className="w-3.5 h-3.5 text-slate-500 absolute left-2.5 top-1/2 -translate-y-1/2" />
            <input
              type="text"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="Filter topics..."
              className="w-40 lg:w-52 bg-slate-900 border border-slate-800 rounded-lg pl-8 pr-3 py-1.5 text-xs text-slate-200 placeholder-slate-500 focus:outline-none focus:border-cyan-500/50"
            />
          </div>

          <div className="flex items-center gap-2 bg-slate-900 border border-slate-800 rounded-lg px-2.5 py-1.5 text-xs font-mono">
            <span className="text-slate-400 hidden lg:inline">Progress</span>
            <div className="w-16 h-1.5 bg-slate-800 rounded-full overflow-hidden">
              <div
                className="h-full bg-gradient-to-r from-cyan-400 to-emerald-400 transition-all duration-500"
                style={{ width: `${(completedCount / Math.max(1, totalInteractive)) * 100}%` }}
              />
            </div>
            <span className="text-cyan-400 font-bold">
              {completedCount}/{totalInteractive}
            </span>
            {completedCount > 0 &&
              (!confirmReset ? (
                <button
                  onClick={() => setConfirmReset(true)}
                  title="Reset Saved Progress"
                  className="text-slate-500 hover:text-rose-400 transition ml-0.5"
                >
                  <RotateCcw className="w-3 h-3" />
                </button>
              ) : (
                <div className="flex items-center gap-1 ml-1">
                  <button
                    onClick={() => {
                      setCompletedLessons(new Set());
                      saveStorageJson('tslab_completed_v1', []);
                      setConfirmReset(false);
                    }}
                    className="px-1.5 py-0.5 rounded bg-rose-500/20 border border-rose-400/60 text-rose-300 text-[10px] font-bold"
                  >
                    Clear
                  </button>
                  <button
                    onClick={() => setConfirmReset(false)}
                    className="text-slate-400 hover:text-slate-200 text-[10px]"
                  >
                    Cancel
                  </button>
                </div>
              ))}
          </div>
        </div>
      </header>

      {/* Mobile Mode Switcher */}
      <div className="flex md:hidden border-b border-slate-800 bg-[#0F1623] px-3 py-2 gap-2 text-xs">
        {[
          { id: 'learn', label: 'Learn' },
          { id: 'practice', label: 'Practice' },
          { id: 'cheatsheets', label: 'Cheatsheets' },
        ].map((t) => (
          <button
            key={t.id}
            onClick={() => setActiveTab(t.id)}
            className={`flex-1 py-1.5 rounded-lg font-medium ${
              activeTab === t.id ? 'bg-cyan-500/20 text-cyan-300 border border-cyan-500/40' : 'text-slate-400'
            }`}
          >
            {t.label}
          </button>
        ))}
      </div>

      {/* BODY */}
      {activeTab === 'practice' && <PracticeView />}
      {activeTab === 'cheatsheets' && <CheatsheetsView />}

      {activeTab === 'learn' && (
        <div className="flex-1 flex min-h-0 relative">
          {/* LEFT COLLAPSIBLE CURRICULUM SIDEBAR */}
          {sidebarOpen && (
            <aside className="w-72 shrink-0 border-r border-slate-800 bg-[#0D121C] overflow-y-auto fixed md:static inset-y-14 left-0 z-20 shadow-2xl md:shadow-none">
              <div className="p-3 space-y-1">
                <div className="px-2 py-1.5 text-[11px] font-mono uppercase tracking-wider text-slate-500 flex items-center justify-between">
                  <span>Curriculum (01–11)</span>
                  <span className="text-cyan-400">{totalInteractive} Interactive</span>
                </div>

                {filteredCurriculum.map((ch) => {
                  const isCollapsed = collapsedChapters[ch.id];
                  return (
                    <div key={ch.id} className="mb-1">
                      <button
                        onClick={() =>
                          setCollapsedChapters((prev) => ({ ...prev, [ch.id]: !prev[ch.id] }))
                        }
                        className="w-full flex items-center justify-between px-2 py-2 rounded-lg text-xs font-semibold text-slate-300 hover:bg-slate-800/60 transition"
                      >
                        <span className="flex items-center gap-2">
                          <span className="font-mono text-cyan-400/80">{ch.num}</span>
                          <span>{ch.title}</span>
                        </span>
                        {isCollapsed ? (
                          <ChevronRight className="w-3.5 h-3.5 text-slate-500" />
                        ) : (
                          <ChevronDown className="w-3.5 h-3.5 text-slate-500" />
                        )}
                      </button>

                      {!isCollapsed && (
                        <div className="ml-3 pl-2.5 border-l border-slate-800 space-y-0.5 mt-0.5">
                          {ch.lessons.map((l) => {
                            const active = l.id === selectedLessonId;
                            const done = completedLessons.has(l.id);
                            return (
                              <button
                                key={l.id}
                                onClick={() => handleSelectLesson(l.id)}
                                className={`w-full text-left px-2.5 py-2 rounded-lg text-xs transition flex items-center justify-between gap-2 ${
                                  active
                                    ? 'bg-cyan-500/15 text-cyan-300 border border-cyan-500/30'
                                    : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800/40'
                                }`}
                              >
                                <span className="truncate">{l.title}</span>
                                {l.interactive ? (
                                  done ? (
                                    <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400 shrink-0" />
                                  ) : (
                                    <span className="px-1.5 py-0.5 text-[9px] font-mono rounded bg-cyan-500/20 text-cyan-300 shrink-0">
                                      LAB
                                    </span>
                                  )
                                ) : (
                                  <Lock className="w-3 h-3 text-slate-600 shrink-0" />
                                )}
                              </button>
                            );
                          })}
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>
            </aside>
          )}

          {/* MAIN LESSON WORKSPACE */}
          <main className="flex-1 overflow-y-auto p-4 sm:p-6">
            {!isInteractive ? (
              /* PLANNED LESSON PREVIEW CARD */
              <div className="max-w-2xl mx-auto mt-10 bg-[#111827] border border-slate-800 rounded-2xl p-8 text-center space-y-4">
                <div className="w-12 h-12 rounded-2xl bg-slate-800 border border-slate-700 flex items-center justify-center mx-auto text-cyan-400">
                  <Sparkles className="w-6 h-6" />
                </div>
                <div className="text-xs font-mono uppercase tracking-wider text-amber-400">
                  {chapter.num} · {chapter.title} · Planned Interactive Lesson
                </div>
                <h1 className="text-2xl font-bold text-white">{lesson.title}</h1>
                <p className="text-sm text-slate-300 leading-relaxed max-w-lg mx-auto">
                  {lesson.plannedSummary}
                </p>
                <div className="pt-3 flex flex-wrap justify-center gap-2">
                  <button
                    onClick={() => handleSelectLesson('decomposition')}
                    className="px-4 py-2 rounded-xl bg-cyan-500 hover:bg-cyan-400 text-slate-950 font-semibold text-xs transition"
                  >
                    Jump to Lesson 01: Decomposition
                  </button>
                  <button
                    onClick={() => setActiveTab('practice')}
                    className="px-4 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 text-slate-200 font-semibold text-xs border border-slate-700 transition"
                  >
                    Try Practice Quizzes
                  </button>
                </div>
              </div>
            ) : (
              /* ACTIVE INTERACTIVE LESSON */
              <div className="max-w-6xl mx-auto space-y-5">
                {/* Top Breadcrumb + Title */}
                <div className="flex flex-wrap items-end justify-between gap-4">
                  <div>
                    <div className="text-xs font-mono text-cyan-400">
                      {chapter.num} · {chapter.title} · Lesson {chapter.lessons.findIndex((l) => l.id === lesson.id) + 1} of {chapter.lessons.length}
                    </div>
                    <h1 className="text-2xl sm:text-3xl font-bold text-white mt-1">{lesson.title}</h1>
                  </div>
                  <div className="flex items-center gap-2 text-xs font-mono text-slate-400">
                    <span className="hidden sm:inline px-2 py-1 rounded bg-slate-900 border border-slate-800">
                      Use ← → keys
                    </span>
                  </div>
                </div>

                {/* Clickable Stepper Bar ("In this lesson") */}
                <div className="bg-[#111827] border border-slate-800 rounded-xl p-3 flex flex-wrap items-center gap-2">
                  <span className="text-[11px] font-mono uppercase tracking-wider text-slate-500 mr-1">
                    In this lesson:
                  </span>
                  {steps.map((s, idx) => {
                    const active = idx === stepIndex;
                    const visited = idx < stepIndex;
                    return (
                      <button
                        key={idx}
                        onClick={() => setStepIndex(idx)}
                        className={`px-2.5 py-1 rounded-lg text-xs font-mono transition flex items-center gap-1.5 border ${
                          active
                            ? 'bg-cyan-500/20 border-cyan-500/50 text-cyan-300 font-semibold'
                            : visited
                            ? 'bg-slate-800/80 border-slate-700 text-slate-300 hover:border-slate-600'
                            : 'bg-slate-900/60 border-slate-800 text-slate-500 hover:text-slate-300'
                        }`}
                      >
                        <span className="opacity-75">{idx + 1}.</span>
                        <span className="hidden lg:inline">{s.title.split(':')[0]}</span>
                      </button>
                    );
                  })}
                </div>

                {/* Main Split Workspace */}
                <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
                  {/* Left: Interactive Visual Stage + Live Telemetry */}
                  <div className="xl:col-span-7 space-y-4">
                    <div className="bg-[#111827] border border-slate-800 rounded-2xl p-4">
                      {renderInteractiveStage()}
                    </div>

                    {/* Live Telemetry / Diagnostics Panel */}
                    <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                      {telemetry.map((metric, idx) => (
                        <div
                          key={idx}
                          className="bg-[#111827] border border-slate-800 rounded-xl p-3 font-mono"
                        >
                          <div className="text-[10px] uppercase tracking-wider text-slate-500">
                            {metric.label}
                          </div>
                          <div className={`text-sm sm:text-base font-bold mt-1 ${metric.accent}`}>
                            {metric.value}
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>

                  {/* Right: Step Narrative + Synchronized Formula & Code */}
                  <div className="xl:col-span-5 flex flex-col gap-4">
                    {/* Narrative Card */}
                    <div className="bg-[#111827] border border-slate-800 rounded-2xl p-5 space-y-4">
                      <div className="flex items-center justify-between">
                        <span className="px-2.5 py-1 rounded-full bg-cyan-500/15 border border-cyan-500/30 text-cyan-300 text-xs font-mono">
                          Step {stepIndex + 1} / {steps.length} · {currentStep.badge}
                        </span>
                      </div>

                      <h2 className="text-lg font-bold text-white">{currentStep.title}</h2>
                      <p className="text-sm text-slate-300 leading-relaxed">{currentStep.narrative}</p>

                      {/* Callout Box */}
                      <div
                        className={`p-3.5 rounded-xl border text-xs leading-relaxed ${
                          currentStep.calloutType === 'notice'
                            ? 'bg-cyan-500/10 border-cyan-500/30 text-cyan-100'
                            : currentStep.calloutType === 'rule'
                            ? 'bg-amber-500/10 border-amber-500/30 text-amber-100'
                            : 'bg-emerald-500/10 border-emerald-500/30 text-emerald-100'
                        }`}
                      >
                        <div className="font-mono font-bold uppercase tracking-wider text-[10px] mb-1 opacity-90">
                          {currentStep.calloutTitle}
                        </div>
                        {currentStep.calloutText}
                      </div>

                      {/* Step Navigation Buttons */}
                      <div className="flex items-center justify-between pt-2 border-t border-slate-800">
                        <button
                          onClick={() => setStepIndex((i) => Math.max(0, i - 1))}
                          disabled={stepIndex === 0}
                          className="px-3.5 py-2 rounded-xl bg-slate-900 border border-slate-700 text-xs font-mono text-slate-300 hover:bg-slate-800 disabled:opacity-40 flex items-center gap-1.5 transition"
                        >
                          <ArrowLeft className="w-3.5 h-3.5" /> Back
                        </button>

                        {stepIndex < steps.length - 1 ? (
                          <button
                            onClick={() => setStepIndex((i) => Math.min(steps.length - 1, i + 1))}
                            className="px-4 py-2 rounded-xl bg-cyan-500 hover:bg-cyan-400 text-slate-950 font-bold text-xs font-mono flex items-center gap-1.5 transition shadow-lg shadow-cyan-500/15"
                          >
                            Next: {steps[stepIndex + 1].title.slice(0, 22)}
                            {steps[stepIndex + 1].title.length > 22 ? '…' : ''}
                            <ArrowRight className="w-3.5 h-3.5" />
                          </button>
                        ) : nextLesson ? (
                          <button
                            onClick={() => handleSelectLesson(nextLesson.id)}
                            className="px-4 py-2 rounded-xl bg-emerald-500 hover:bg-emerald-400 text-slate-950 font-bold text-xs font-mono flex items-center gap-1.5 transition shadow-lg shadow-emerald-500/15"
                          >
                            <Check className="w-3.5 h-3.5" />
                            Next Lesson: {nextLesson.title.slice(0, 20)}
                            {nextLesson.title.length > 20 ? '…' : ''}
                            <ArrowRight className="w-3.5 h-3.5" />
                          </button>
                        ) : (
                          <span className="px-3 py-1.5 rounded-xl bg-emerald-500/20 border border-emerald-500/40 text-emerald-300 text-xs font-mono flex items-center gap-1.5">
                            <Check className="w-3.5 h-3.5" /> Course Completed
                          </span>
                        )}
                      </div>
                    </div>

                    {/* Synchronized Formula & Python Pseudocode Panel */}
                    <div className="bg-[#111827] border border-slate-800 rounded-2xl overflow-hidden">
                      <div className="px-4 py-2.5 bg-slate-900/90 border-b border-slate-800 flex items-center justify-between text-xs font-mono">
                        <span className="text-slate-300 flex items-center gap-1.5">
                          <Terminal className="w-3.5 h-3.5 text-cyan-400" /> Formula & Python
                        </span>
                        <span className="text-amber-400">{currentStep.formula}</span>
                      </div>

                      <div className="p-3 font-mono text-xs overflow-x-auto space-y-0.5 bg-[#0B0F17]">
                        {currentStep.code.map((line, i) => {
                          const isActive = currentStep.activeLines.includes(i);
                          return (
                            <div
                              key={i}
                              className={`px-2.5 py-1 rounded flex items-center gap-3 transition-colors ${
                                isActive
                                  ? 'bg-cyan-500/15 text-cyan-200 border-l-2 border-cyan-400'
                                  : 'text-slate-500'
                              }`}
                            >
                              <span className="w-4 text-right select-none opacity-50">{i + 1}</span>
                              <span className="whitespace-pre">{line}</span>
                            </div>
                          );
                        })}
                      </div>
                    </div>
                  </div>
                </div>
              </div>
            )}
          </main>
        </div>
      )}
    </div>
  );
}