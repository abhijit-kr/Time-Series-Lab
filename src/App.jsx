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
        subtitle: 'Decomposition',
        interactive: true,
        orderLabel: 'Lesson 1 of 4',
        steps: [
          {
            title: 'Raw Observations Over Time',
            badge: 'Concept',
            narrative:
              'A time series is an ordered sequence of observations recorded over time. Unlike tabular datasets, row order is sacred—every point carries momentum from the past.',
            calloutType: 'notice',
            calloutTitle: 'Notice',
            calloutText:
              'Look at the raw curve y(t). At first glance it looks messy, yet hidden inside are three distinct, predictable building blocks.',
            formula: 'y_t = f(T_t, S_t, ε_t)',
            code: [
              'import numpy as np',
              't = np.arange(0, 60)',
              'y = observe_series(t)  # Raw measurements',
              'trend = extract_trend(y)',
              'seasonal = extract_seasonality(y - trend)',
              'resid = y - trend - seasonal',
            ],
            activeLines: [1, 2],
          },
          {
            title: 'Extract the Trend (Tₜ)',
            badge: 'Component 1',
            narrative:
              'The Trend captures the long-term upward or downward direction of the series. Think of it as the slow, steady tide beneath the waves.',
            calloutType: 'read',
            calloutTitle: 'Read it as',
            calloutText:
              'Tₜ answers: "Ignoring short-term wiggles, is this metric generally growing, shrinking, or staying flat over months and years?"',
            formula: 'T_t = β_0 + β_1 · t',
            code: [
              'import numpy as np',
              't = np.arange(0, 60)',
              'y = observe_series(t)',
              'trend = moving_average(y, window=12)  # T_t',
              'seasonal = extract_seasonality(y - trend)',
              'resid = y - trend - seasonal',
            ],
            activeLines: [3],
          },
          {
            title: 'Uncover Seasonality (Sₜ)',
            badge: 'Component 2',
            narrative:
              'Seasonality is a repeating pattern with a fixed, known calendar period—like daily traffic peaks, weekend retail spikes, or December holiday surges.',
            calloutType: 'rule',
            calloutTitle: 'Rule of thumb',
            calloutText:
              'Seasonality always has a fixed period (e.g., 7 days, 12 months). If the cycle length varies unpredictably (like recessions), it is a Cycle, not Seasonality.',
            formula: 'S_t = A · sin(2πt / P)',
            code: [
              'import numpy as np',
              't = np.arange(0, 60)',
              'y = observe_series(t)',
              'trend = moving_average(y, window=12)',
              'seasonal = average_by_period(y - trend, P=12)  # S_t',
              'resid = y - trend - seasonal',
            ],
            activeLines: [4],
          },
          {
            title: 'Isolate the Noise (εₜ)',
            badge: 'Component 3',
            narrative:
              'After subtracting Trend and Seasonality, whatever remains is the Residual (or Noise). Ideally, it looks like random static with zero pattern left to learn.',
            calloutType: 'notice',
            calloutTitle: 'Notice',
            calloutText:
              'If your residuals still show waves or spikes, your model missed a real signal! Good residuals look like white noise centered around zero.',
            formula: 'ε_t = y_t - (T_t + S_t) ~ N(0, σ²)',
            code: [
              'import numpy as np',
              't = np.arange(0, 60)',
              'y = observe_series(t)',
              'trend = moving_average(y, window=12)',
              'seasonal = average_by_period(y - trend, P=12)',
              'resid = y - trend - seasonal  # ε_t (Noise)',
            ],
            activeLines: [5],
          },
          {
            title: 'Additive vs. Multiplicative',
            badge: 'Model Structure',
            narrative:
              'In an Additive series, seasonal swings stay constant in height regardless of the trend. In a Multiplicative series, seasonal swings grow proportionally as the trend rises.',
            calloutType: 'rule',
            calloutTitle: 'Rule of thumb',
            calloutText:
              'Toggle between Additive and Multiplicative below! Watch the seasonal wave fan outward like a megaphone in Multiplicative mode.',
            formula: 'Add: T_t + S_t + ε_t  |  Mult: T_t × S_t × ε_t',
            code: [
              'if mode == "additive":',
              '    y = trend + seasonal + noise',
              'elif mode == "multiplicative":',
              '    # Seasonal amplitude scales with trend level',
              '    y = trend * (1 + seasonal_pct) + noise',
            ],
            activeLines: [2, 3, 4],
          },
          {
            title: 'Sandbox: Build Your Own Series',
            badge: 'Interactive Lab',
            narrative:
              'Experiment freely with the sliders below! Crank up the noise to watch Trend Strength (F_T) and Seasonal Strength (F_S) drop, or switch modes to see how variance behaves.',
            calloutType: 'read',
            calloutTitle: 'Try this',
            calloutText:
              'Set Noise σ = 0 to see a 100% deterministic series (F_T & F_S near 1.0), then increase Noise until the signal disappears.',
            formula: 'F_T = max(0, 1 - Var(ε) / Var(T + ε))',
            code: [
              '# Strength metrics (Wang et al., 2006)',
              'F_T = max(0, 1 - np.var(resid) / np.var(trend + resid))',
              'F_S = max(0, 1 - np.var(resid) / np.var(seasonal + resid))',
              'print(f"Trend: {F_T:.2f}, Seasonal: {F_S:.2f}")',
            ],
            activeLines: [1, 2],
          },
        ],
      },
      {
        id: 'planned-freq',
        title: 'Resampling & Frequencies',
        subtitle: 'Upsampling, downsampling & aggregation',
        interactive: false,
        plannedSummary:
          'Interactive timeline scrubber showing how aggregating minute-level ticks into hourly or daily bars smooths noise while introducing aliasing tradeoffs.',
      },
      {
        id: 'planned-missing',
        title: 'Missing Values & Outliers',
        subtitle: 'LOCF, linear & seasonal interpolation',
        interactive: false,
        plannedSummary:
          'Click to punch holes in a live curve and compare forward-fill, linear interpolation, and seasonal Kalman imputation side by side.',
      },
      {
        id: 'planned-white-noise',
        title: 'White Noise & Random Walks',
        subtitle: 'Why stock prices fool beginners',
        interactive: false,
        plannedSummary:
          'Generate 20 simultaneous random walks to see why purely random cumulative sums create convincing—but completely fake—trends.',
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
        subtitle: 'Stabilizing mean & variance',
        interactive: true,
        orderLabel: 'Lesson 1 of 3',
        steps: [
          {
            title: 'Why Time Breaks Standard ML',
            badge: 'Concept',
            narrative:
              'A stationary series has statistical properties (mean and variance) that do not change over time. When the mean drifts upward, a model trained on yesterday is blind to tomorrow.',
            calloutType: 'notice',
            calloutTitle: 'Notice',
            calloutText:
              'Watch the amber Rolling Mean line climb steadily from left to right. Because the mean depends on time t, this series is Non-Stationary.',
            formula: 'E[y_t] = μ (constant)  ∀ t',
            code: [
              'rolling_mean = y.rolling(window=10).mean()',
              'rolling_std  = y.rolling(window=10).std()',
              '# If rolling_mean slopes up/down -> Non-stationary!',
              'is_stationary = check_adf_test(y)',
            ],
            activeLines: [0, 2],
          },
          {
            title: 'Growing Variance (Heteroscedasticity)',
            badge: 'Diagnosis',
            narrative:
              'Even if you subtract a trend, notice how the shaded Rolling Std Dev band (±1σ) widens like a cone as the series grows. Bigger values create bigger swings.',
            calloutType: 'read',
            calloutTitle: 'Read it as',
            calloutText:
              'Look at the Variance Ratio telemetry card: the late-period variance is several times larger than the early-period variance.',
            formula: 'Var(y_t) = σ² (constant)  ∀ t',
            code: [
              'early_var = np.var(y[:20])',
              'late_var  = np.var(y[-20:])',
              'var_ratio = late_var / early_var  # >> 1.0!',
              '# Cone-shaped std band needs a power/log transform',
            ],
            activeLines: [0, 1, 2],
          },
          {
            title: 'Stabilize Variance with Log Transform',
            badge: 'Transform 1',
            narrative:
              'Taking the natural logarithm ln(yₜ) compresses large values more than small ones. Multiplicative percentage swings instantly become constant additive swings!',
            calloutType: 'rule',
            calloutTitle: 'Rule of thumb',
            calloutText:
              'Always apply the Log (or Box-Cox) transform BEFORE differencing. Notice how the shaded ±1σ band now has a uniform width from start to finish.',
            formula: 'z_t = ln(y_t)',
            code: [
              '# Step 1: Stabilize growing variance',
              'z = np.log(y)  # Multiplicative -> Additive',
              '# Notice the rolling std band is now uniform!',
              'diff1 = np.diff(z, n=1)',
            ],
            activeLines: [1, 2],
          },
          {
            title: 'Remove Trend with First Differencing',
            badge: 'Transform 2',
            narrative:
              'First differencing replaces each value with its step-to-step change: Δyₜ = yₜ − yₜ₋₁. Instead of predicting the absolute level, we predict how much it moves.',
            calloutType: 'notice',
            calloutTitle: 'Notice',
            calloutText:
              'The upward slope just vanished! The amber Rolling Mean snapped horizontal near zero, though a repeating seasonal wave still remains.',
            formula: 'Δz_t = z_t - z_{t-1}   (d = 1)',
            code: [
              'z = np.log(y)',
              '# Step 2: Remove linear trend (d = 1)',
              'diff1 = z[1:] - z[:-1]',
              '# Rolling mean is now flat, but seasonality remains',
            ],
            activeLines: [1, 2],
          },
          {
            title: 'Remove Seasonality with Seasonal Diff',
            badge: 'Transform 3',
            narrative:
              'Seasonal differencing subtracts the value from one full season ago (e.g., this month minus the same month last year). Both trend and seasonal waves are now completely stripped away.',
            calloutType: 'rule',
            calloutTitle: 'Rule of thumb',
            calloutText:
              'Look at the Stationarity Status badge: it just flipped to STATIONARY! The rolling mean is flat and the ±1σ band is a clean horizontal ribbon.',
            formula: 'Δ_s (Δz_t) = Δz_t - Δz_{t-s}   (D = 1, s = 12)',
            code: [
              'z = np.log(y)',
              'diff1 = z[1:] - z[:-1]               # d = 1',
              '# Step 3: Subtract same season last cycle (D = 1)',
              'stationary = diff1[12:] - diff1[:-12]',
            ],
            activeLines: [2, 3],
          },
          {
            title: 'Sandbox: Make It Stationary',
            badge: 'Interactive Lab',
            narrative:
              'Toggle Log Transform, First Differencing (d), and Seasonal Differencing (D) in any combination below. Watch what happens if you over-difference (d = 2)!',
            calloutType: 'read',
            calloutTitle: 'Try this',
            calloutText:
              'Try d = 2 without seasonal differencing vs. Log + d = 1 + D = 1. Over-differencing injects artificial negative autocorrelation and increases variance.',
            formula: 'y*_t = (1 - B)^d (1 - B^s)^D ln(y_t)',
            code: [
              'series = np.log(y) if use_log else y.copy()',
              'for _ in range(d):',
              '    series = np.diff(series)',
              'if D == 1:',
              '    series = series[s:] - series[:-s]',
            ],
            activeLines: [0, 1, 2, 3, 4],
          },
        ],
      },
      {
        id: 'planned-adf',
        title: 'ADF & KPSS Unit Root Tests',
        subtitle: 'Statistical hypothesis testing',
        interactive: false,
        plannedSummary:
          'Interactive p-value visualizer contrasting Augmented Dickey-Fuller (null: non-stationary) against KPSS (null: stationary) across 4 edge-case series.',
      },
      {
        id: 'planned-boxcox',
        title: 'Box-Cox Power Transforms',
        subtitle: 'Tuning λ from log to square root',
        interactive: false,
        plannedSummary:
          'Drag the λ slider continuously from -1 to 2 and watch a skewed distribution morph into a clean Gaussian bell curve.',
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
        subtitle: 'Reading lag signatures',
        interactive: true,
        orderLabel: 'Lesson 1 of 3',
        steps: [
          {
            title: 'Comparing a Series to Its Past Self',
            badge: 'Concept',
            narrative:
              'Autocorrelation measures how strongly today’s value yₜ resembles a past value yₜ₋ₖ. At Lag k = 1, we simply compare every point to yesterday.',
            calloutType: 'notice',
            calloutTitle: 'Notice',
            calloutText:
              'The dashed amber curve is an exact copy of the cyan series shifted right by k = 1 step. Notice how tightly the two curves hug each other!',
            formula: 'ρ_k = Corr(y_t, y_{t-k})',
            code: [
              'k = 1  # Lag step',
              'y_now  = y[k:]',
              'y_past = y[:-k]  # Shifted ghost curve',
              'acf_k  = np.corrcoef(y_now, y_past)[0, 1]',
            ],
            activeLines: [0, 1, 2],
          },
          {
            title: 'Shifting the Ghost Curve',
            badge: 'Lag Mechanics',
            narrative:
              'As we increase lag k to 3, the ghost curve slides further right. For an AR(1) process, the memory of the past fades, so the two curves overlap less tightly.',
            calloutType: 'read',
            calloutTitle: 'Read it as',
            calloutText:
              'Drag the Lag k slider below! Watch the vertical connector lines stretch as the correlation weakens at larger lags.',
            formula: 'ρ_k = Σ (y_t - ȳ)(y_{t-k} - ȳ) / Σ (y_t - ȳ)²',
            code: [
              'k = 3  # Slide ghost curve 3 steps right',
              'y_now  = y[k:]',
              'y_past = y[:-k]',
              'acf_k  = np.corrcoef(y_now, y_past)[0, 1]',
            ],
            activeLines: [0, 3],
          },
          {
            title: 'From Lag Scatter to Correlation Bar',
            badge: 'Geometry',
            narrative:
              'Plot each pair (yₜ₋ₖ, yₜ) as a dot in the bottom-left scatter plot. The slope of the best-fit line through those dots is literally the height of the ACF bar at lag k!',
            calloutType: 'notice',
            calloutTitle: 'Notice',
            calloutText:
              'Tight diagonal cloud = high positive ACF bar. Circular shotgun cloud = ACF near zero. Downward-sloping cloud = negative ACF bar.',
            formula: 'y_t ≈ α + ρ_k · y_{t-k}',
            code: [
              '# Every ACF bar is just a 2D scatter correlation',
              'for k in range(1, 13):',
              '    acf[k] = pearson_corr(y[k:], y[:-k])',
            ],
            activeLines: [1, 2],
          },
          {
            title: 'The Full ACF & Significance Bands',
            badge: 'Correlogram',
            narrative:
              'Repeating this for lags k = 1…12 builds the ACF stem plot. The shaded blue band (±1.96 / √N) marks the 95% noise threshold—bars inside it are statistically indistinguishable from zero.',
            calloutType: 'rule',
            calloutTitle: 'Rule of thumb',
            calloutText:
              'Only pay attention to spikes that poke outside the ±1.96/√N confidence band. With 20 lags, 1 bar may poke out purely by chance (5% false positive rate).',
            formula: 'CI_{95%} = ± 1.96 / √N',
            code: [
              'N = len(y)',
              'ci_bound = 1.96 / np.sqrt(N)',
              'significant = abs(acf[k]) > ci_bound',
            ],
            activeLines: [1, 2],
          },
          {
            title: 'The Echo Problem in ACF',
            badge: 'Key Insight',
            narrative:
              'In an AR(1) process (yₜ = 0.82·yₜ₋₁ + εₜ), today ONLY depends directly on yesterday. Yet ACF shows huge bars at lags 2, 3, 4, and 5! Why? Because yesterday depended on 2 days ago—creating an echo.',
            calloutType: 'notice',
            calloutTitle: 'Notice',
            calloutText:
              'Compare the ACF (decays smoothly like 0.82, 0.67, 0.55…) with the PACF right next to it: PACF spikes sharply at lag 1 and immediately drops dead to zero!',
            formula: 'AR(1): ρ_k = φ^k   (Geometric decay)',
            code: [
              '# AR(1) process: y_t only depends on y_{t-1}',
              'y[t] = 0.82 * y[t-1] + eps[t]',
              '# Yet ACF echoes: ρ_2 ≈ 0.82² = 0.67, ρ_3 ≈ 0.55',
            ],
            activeLines: [1, 2],
          },
          {
            title: 'PACF Removes the Echoes (Sandbox)',
            badge: 'Interactive Lab',
            narrative:
              'Partial Autocorrelation (PACF) measures the direct link between yₜ and yₜ₋ₖ after stripping out all intermediate lags. Switch between AR(1), MA(1), Seasonal, and White Noise below!',
            calloutType: 'rule',
            calloutTitle: 'Cheat Code',
            calloutText:
              'AR(p): ACF decays, PACF cuts off after lag p.  |  MA(q): ACF cuts off after lag q, PACF decays.  |  White Noise: both stay inside the blue bands.',
            formula: 'PACF(k) = Corr(y_t, y_{t-k} | y_{t-1}, …, y_{t-k+1})',
            code: [
              '# Durbin-Levinson recursion removes intermediate echoes',
              'pacf = compute_pacf(y, nlags=12)',
              '# AR(1) -> PACF cuts off at k=1',
              '# MA(1) -> ACF cuts off at k=1',
            ],
            activeLines: [1, 2, 3],
          },
        ],
      },
      {
        id: 'planned-ccf',
        title: 'Cross-Correlation (CCF)',
        subtitle: 'Finding leading indicators',
        interactive: false,
        plannedSummary:
          'Slide ad-spend against weekly sales to discover the exact lag where marketing campaigns peak in revenue impact.',
      },
      {
        id: 'planned-ljung',
        title: 'Ljung-Box Residual Check',
        subtitle: 'Testing if any signal remains',
        interactive: false,
        plannedSummary:
          'Interactive residual diagnostic board checking whether leftover forecast errors still hide significant autocorrelation.',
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
        id: 'planned-metrics',
        title: 'Forecast Accuracy Metrics',
        subtitle: 'MAE, RMSE, MAPE & MASE',
        interactive: false,
        plannedSummary:
          'Interactive outlier drag-test showing why MAPE explodes near zero and how MASE benchmarks your model against a Naive forecast.',
      },
      {
        id: 'planned-baselines',
        title: 'Naive & Seasonal Naive Baselines',
        subtitle: 'The benchmark every model must beat',
        interactive: false,
        plannedSummary:
          'Pit a simple Seasonal Naive rule against complex models to see why 50% of real-world ML projects fail to beat the baseline.',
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
        id: 'planned-arima',
        title: 'ARIMA & SARIMA Mechanics',
        subtitle: 'Combining AR(p), I(d), MA(q)',
        interactive: false,
        plannedSummary:
          'Interactive (p, d, q) order tuner showing live AIC/BIC scores and residual diagnostics as you build a seasonal ARIMA model.',
      },
      {
        id: 'planned-ets',
        title: 'ETS State Space Taxonomy',
        subtitle: 'Error, Trend, Seasonality combinations',
        interactive: false,
        plannedSummary:
          'Explore the 30 ETS(Error, Trend, Seasonal) combinations and see how damped trends prevent runaway long-term forecasts.',
      },
    ],
  },
  {
    id: 'ch06',
    num: '06',
    title: 'Feature Engineering',
    lessons: [
      {
        id: 'planned-lags',
        title: 'Lag & Rolling Window Features',
        subtitle: 'Turning time series into tabular ML',
        interactive: false,
        plannedSummary:
          'Animated matrix builder showing how a 1D curve transforms into lag_1, lag_7, and rolling_mean_7 columns without leaking the target.',
      },
      {
        id: 'planned-fourier',
        title: 'Cyclical & Fourier Features',
        subtitle: 'Sin/Cos clock encoding',
        interactive: false,
        plannedSummary:
          'Unit-circle visualizer explaining why encoding December=12 and January=1 breaks linear models, and how sin/cos pairs fix it.',
      },
    ],
  },
  {
    id: 'ch07',
    num: '07',
    title: 'ML for Time Series',
    lessons: [
      {
        id: 'planned-gbdt',
        title: 'Global GBDT Forecasting',
        subtitle: 'LightGBM & XGBoost on panels',
        interactive: false,
        plannedSummary:
          'See why tree models cannot extrapolate linear trends out-of-the-box—and how detrending or target differencing unlocks their power.',
      },
      {
        id: 'planned-multistep',
        title: 'Recursive vs. Direct Multi-Step',
        subtitle: 'Forecasting h steps ahead',
        interactive: false,
        plannedSummary:
          'Watch error snowball in recursive forecasting compared to training separate direct models for each horizon step.',
      },
    ],
  },
  {
    id: 'ch08',
    num: '08',
    title: 'Probabilistic Forecasts',
    lessons: [
      {
        id: 'planned-quantiles',
        title: 'Prediction Intervals & Pinball Loss',
        subtitle: 'Quantile regression (P10, P50, P90)',
        interactive: false,
        plannedSummary:
          'Interactive asymmetric loss curve showing how tilting the Pinball Loss slope trains a model to output exact P90 safety-stock bounds.',
      },
      {
        id: 'planned-conformal',
        title: 'Conformal Prediction for Time',
        subtitle: 'Distribution-free coverage guarantees',
        interactive: false,
        plannedSummary:
          'Calibrate non-conformity scores on a holdout window to wrap any black-box forecaster in guaranteed 90% prediction bands.',
      },
    ],
  },
  {
    id: 'ch09',
    num: '09',
    title: 'Deep Learning',
    lessons: [
      {
        id: 'planned-seq2seq',
        title: 'RNNs, LSTMs & Temporal CNNs',
        subtitle: 'Sequence-to-sequence architectures',
        interactive: false,
        plannedSummary:
          'Visualize dilated causal convolutions expanding their receptive field exponentially without peeking into future timesteps.',
      },
      {
        id: 'planned-transformers',
        title: 'PatchTST & Foundation Models',
        subtitle: 'Zero-shot time series transformers',
        interactive: false,
        plannedSummary:
          'See how patching time steps into tokens lets modern attention heads capture long-range seasonality with a fraction of the compute.',
      },
    ],
  },
  {
    id: 'ch10',
    num: '10',
    title: 'Production Systems',
    lessons: [
      {
        id: 'planned-hierarchical',
        title: 'Hierarchical Reconciliation',
        subtitle: 'SKU → Store → Region coherence',
        interactive: false,
        plannedSummary:
          'Interactive tree showing Bottom-Up, Top-Down, and MinT reconciliation so individual store forecasts sum exactly to regional totals.',
      },
      {
        id: 'planned-monitoring',
        title: 'Drift Detection & Retraining',
        subtitle: 'Keeping forecasts healthy live',
        interactive: false,
        plannedSummary:
          'Simulate a sudden demand shock and watch CUSUM / PSI monitors trigger an automated retraining pipeline.',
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

// --- LESSON 2: STATIONARITY & DIFFERENCING ---
function StationarityStage({ stepIndex, onTelemetry }) {
  const [useLog, setUseLog] = useState(false);
  const [dOrder, setDOrder] = useState(0);
  const [seasonalD, setSeasonalD] = useState(0);

  // Auto-apply transforms as learner steps through narrative
  useEffect(() => {
    if (stepIndex === 0 || stepIndex === 1) {
      setUseLog(false);
      setDOrder(0);
      setSeasonalD(0);
    } else if (stepIndex === 2) {
      setUseLog(true);
      setDOrder(0);
      setSeasonalD(0);
    } else if (stepIndex === 3) {
      setUseLog(true);
      setDOrder(1);
      setSeasonalD(0);
    } else if (stepIndex === 4) {
      setUseLog(true);
      setDOrder(1);
      setSeasonalD(1);
    }
  }, [stepIndex]);

  const result = useMemo(() => {
    // Generate classic AirPassengers-like multiplicative exponential series
    const n = 72;
    const period = 12;
    let s = [];
    for (let t = 0; t < n; t++) {
      const base = 18 * Math.exp(0.028 * t);
      const seas = 1 + 0.22 * Math.sin((2 * Math.PI * t) / period);
      const noise = 1 + 0.04 * BASE_NOISE_72[t];
      s.push(base * seas * noise);
    }

    if (useLog) {
      s = s.map((v) => Math.log(Math.max(1e-5, v)));
    }
    for (let k = 0; k < dOrder; k++) {
      const next = [];
      for (let i = 1; i < s.length; i++) next.push(s[i] - s[i - 1]);
      s = next;
    }
    if (seasonalD === 1 && s.length > period) {
      const next = [];
      for (let i = period; i < s.length; i++) next.push(s[i] - s[i - period]);
      s = next;
    }

    const { rMean, rStd } = computeRollingStats(s, 10);
    const half = Math.floor(s.length / 2);
    const earlyMean = mean(s.slice(0, half));
    const lateMean = mean(s.slice(half));
    const overallStd = stdDev(s) || 1;
    const meanDrift = Math.abs(lateMean - earlyMean) / overallStd;

    const earlyVar = variance(s.slice(0, half)) || 1e-6;
    const lateVar = variance(s.slice(half)) || 1e-6;
    const varRatio = lateVar / earlyVar;

    // Strict check: needs seasonal diff too for this seasonal series
    const trulyStationary = meanDrift < 0.45 && varRatio > 0.4 && varRatio < 2.3 && seasonalD === 1 && dOrder >= 1;

    return { s, rMean, rStd, meanDrift, varRatio, trulyStationary };
  }, [useLog, dOrder, seasonalD]);

  useEffect(() => {
    onTelemetry([
      { label: 'Mean Drift (σ)', value: result.meanDrift.toFixed(2), accent: result.meanDrift < 0.45 ? 'text-emerald-400' : 'text-rose-400' },
      { label: 'Var Ratio (Late/Early)', value: `${result.varRatio.toFixed(2)}×`, accent: result.varRatio < 2.2 && result.varRatio > 0.45 ? 'text-emerald-400' : 'text-amber-400' },
      { label: 'Transform', value: `${useLog ? 'ln ' : ''}d=${dOrder} D=${seasonalD}`, accent: 'text-cyan-400' },
      {
        label: 'Status',
        value: result.trulyStationary ? 'STATIONARY' : 'NON-STATIONARY',
        accent: result.trulyStationary ? 'text-emerald-400' : 'text-rose-400',
      },
    ]);
  }, [result, useLog, dOrder, seasonalD, onTelemetry]);

  const W = 680;
  const H = 260;
  const pad = { l: 46, r: 18, t: 18, b: 28 };
  const n = result.s.length;
  const xScale = (i) => pad.l + (i / Math.max(1, n - 1)) * (W - pad.l - pad.r);
  const upperBand = result.rMean.map((m, i) => m + result.rStd[i]);
  const lowerBand = result.rMean.map((m, i) => m - result.rStd[i]);
  const { min, max } = getMinMax([result.s, upperBand, lowerBand]);
  const yScale = (v) => H - pad.b - ((v - min) / (max - min)) * (H - pad.t - pad.b);

  const areaPath =
    upperBand.map((v, i) => `${i === 0 ? 'M' : 'L'} ${xScale(i).toFixed(2)} ${yScale(v).toFixed(2)}`).join(' ') +
    ' ' +
    lowerBand
      .slice()
      .reverse()
      .map((v, idx) => {
        const i = n - 1 - idx;
        return `L ${xScale(i).toFixed(2)} ${yScale(v).toFixed(2)}`;
      })
      .join(' ') +
    ' Z';

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs font-mono">
        <div className="flex flex-wrap items-center gap-4">
          <span className="flex items-center gap-1.5 text-cyan-300">
            <span className="w-3 h-0.5 bg-cyan-400 inline-block" /> Transformed Series
          </span>
          <span className="flex items-center gap-1.5 text-amber-300">
            <span className="w-3 h-0.5 bg-amber-400 inline-block" /> Rolling Mean (w=10)
          </span>
          <span className="flex items-center gap-1.5 text-emerald-300">
            <span className="w-3 h-2.5 bg-amber-500/20 border border-amber-500/40 inline-block rounded-sm" /> Rolling ±1σ Band
          </span>
        </div>
        <span
          className={`px-2.5 py-0.5 rounded-full text-[11px] font-bold border ${
            result.trulyStationary
              ? 'bg-emerald-500/15 text-emerald-300 border-emerald-500/40'
              : 'bg-rose-500/15 text-rose-300 border-rose-500/40'
          }`}
        >
          {result.trulyStationary ? '✓ STATIONARY' : '✕ NON-STATIONARY'}
        </span>
      </div>

      <div className="bg-[#0B0F17] border border-slate-800 rounded-xl p-2">
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto">
          {[0, 0.25, 0.5, 0.75, 1].map((r, i) => {
            const yPos = pad.t + r * (H - pad.t - pad.b);
            const val = max - r * (max - min);
            return (
              <g key={i}>
                <line x1={pad.l} y1={yPos} x2={W - pad.r} y2={yPos} stroke="#1F2937" strokeDasharray="3 3" />
                <text x={pad.l - 6} y={yPos + 3} textAnchor="end" className="fill-slate-500 text-[10px] font-mono">
                  {val.toFixed(Math.abs(max - min) < 3 ? 2 : 0)}
                </text>
              </g>
            );
          })}

          {/* Shaded Rolling ±1σ Band */}
          <path d={areaPath} fill="#F59E0B" opacity="0.14" />

          {/* Series */}
          <path
            d={toSvgPath(
              result.s.map((y, x) => ({ x, y })),
              xScale,
              yScale
            )}
            fill="none"
            stroke="#22D3EE"
            strokeWidth="2"
          />

          {/* Rolling Mean */}
          <path
            d={toSvgPath(
              result.rMean.map((y, x) => ({ x, y })),
              xScale,
              yScale
            )}
            fill="none"
            stroke="#F59E0B"
            strokeWidth="2.4"
            strokeDasharray="5 3"
          />
        </svg>
      </div>

      {/* Controls */}
      <div className="bg-[#0F1623] border border-slate-800 rounded-xl p-3.5 flex flex-wrap items-center justify-between gap-4 text-xs font-mono">
        <button
          onClick={() => setUseLog((v) => !v)}
          className={`px-3 py-1.5 rounded-lg border transition flex items-center gap-2 ${
            useLog
              ? 'bg-cyan-500/20 border-cyan-500/50 text-cyan-300'
              : 'bg-slate-900 border-slate-700 text-slate-400 hover:text-slate-200'
          }`}
        >
          <span className={`w-2 h-2 rounded-full ${useLog ? 'bg-cyan-400' : 'bg-slate-600'}`} />
          Log Transform ln(yₜ)
        </button>

        <div className="flex items-center gap-2">
          <span className="text-slate-400">First Diff (d):</span>
          {[0, 1, 2].map((d) => (
            <button
              key={d}
              onClick={() => setDOrder(d)}
              className={`w-8 h-7 rounded-md border transition ${
                dOrder === d
                  ? 'bg-amber-500/20 border-amber-500/50 text-amber-300'
                  : 'bg-slate-900 border-slate-700 text-slate-400 hover:text-slate-200'
              }`}
            >
              {d}
            </button>
          ))}
        </div>

        <div className="flex items-center gap-2">
          <span className="text-slate-400">Seasonal Diff (D, s=12):</span>
          {[0, 1].map((D) => (
            <button
              key={D}
              onClick={() => setSeasonalD(D)}
              className={`w-8 h-7 rounded-md border transition ${
                seasonalD === D
                  ? 'bg-emerald-500/20 border-emerald-500/50 text-emerald-300'
                  : 'bg-slate-900 border-slate-700 text-slate-400 hover:text-slate-200'
              }`}
            >
              {D}
            </button>
          ))}
        </div>
      </div>
    </div>
  );
}

// --- LESSON 3: ACF & PACF INTUITION ---
function AcfPacfStage({ stepIndex, onTelemetry }) {
  const [lag, setLag] = useState(1);
  const [preset, setPreset] = useState('ar1');

  useEffect(() => {
    if (stepIndex === 0) {
      setPreset('ar1');
      setLag(1);
    } else if (stepIndex === 1) {
      setLag(3);
    } else if (stepIndex === 4) {
      setPreset('ar1');
      setLag(2);
    }
  }, [stepIndex]);

  const computed = useMemo(() => {
    const series = generateProcessSeries(preset);
    const acf = computeACF(series, 12);
    const pacf = computePACF(acf, 12);
    const ci = 1.96 / Math.sqrt(series.length);

    // Lag scatter pairs (y_{t-k}, y_t)
    const pairs = [];
    for (let t = lag; t < series.length; t++) {
      pairs.push({ x: series[t - lag], y: series[t] });
    }
    return { series, acf, pacf, ci, pairs };
  }, [preset, lag]);

  useEffect(() => {
    const acfVal = computed.acf[lag] ?? 0;
    const pacfVal = computed.pacf[lag] ?? 0;
    const sig = Math.abs(acfVal) > computed.ci;
    onTelemetry([
      { label: 'Active Lag (k)', value: `k = ${lag}`, accent: 'text-amber-400' },
      { label: `ACF(${lag})`, value: acfVal.toFixed(2), accent: 'text-cyan-400' },
      { label: `PACF(${lag})`, value: pacfVal.toFixed(2), accent: 'text-emerald-400' },
      { label: 'Significant (95%)?', value: sig ? 'YES' : 'NO', accent: sig ? 'text-emerald-400' : 'text-slate-400' },
    ]);
  }, [computed, lag, onTelemetry]);

  // Top SVG: Original vs Shifted Ghost
  const W = 680;
  const H1 = 145;
  const pad1 = { l: 36, r: 16, t: 14, b: 22 };
  const n = computed.series.length;
  const x1 = (t) => pad1.l + (t / (n - 1)) * (W - pad1.l - pad1.r);
  const { min: minY, max: maxY } = getMinMax([computed.series]);
  const y1 = (v) => H1 - pad1.b - ((v - minY) / (maxY - minY)) * (H1 - pad1.t - pad1.b);

  // Scatter SVG dimensions
  const SW = 220;
  const SH = 160;
  const spad = 24;
  const sx = (v) => spad + ((v - minY) / (maxY - minY)) * (SW - 2 * spad);
  const sy = (v) => SH - spad - ((v - minY) / (maxY - minY)) * (SH - 2 * spad);

  // Stem plot helper
  const renderStemPlot = (values, title, colorHex) => {
    const BW = 220;
    const BH = 160;
    const bpad = { l: 26, r: 10, t: 22, b: 22 };
    const midY = bpad.t + (BH - bpad.t - bpad.b) / 2;
    const yB = (v) => midY - v * ((BH - bpad.t - bpad.b) / 2);
    const barStep = (BW - bpad.l - bpad.r) / 12;

    return (
      <div className="bg-[#0B0F17] border border-slate-800 rounded-xl p-2">
        <svg viewBox={`0 0 ${BW} ${BH}`} className="w-full h-auto">
          <text x={bpad.l} y={13} className="fill-slate-300 text-[10px] font-mono font-bold">
            {title}
          </text>
          {/* 95% Confidence Band */}
          <rect
            x={bpad.l}
            y={yB(computed.ci)}
            width={BW - bpad.l - bpad.r}
            height={yB(-computed.ci) - yB(computed.ci)}
            fill="#38BDF8"
            opacity="0.14"
          />
          <line x1={bpad.l} y1={midY} x2={BW - bpad.r} y2={midY} stroke="#334155" strokeWidth="1" />
          <text x={bpad.l - 4} y={yB(1) + 3} textAnchor="end" className="fill-slate-500 text-[8px] font-mono">
            1
          </text>
          <text x={bpad.l - 4} y={midY + 3} textAnchor="end" className="fill-slate-500 text-[8px] font-mono">
            0
          </text>
          <text x={bpad.l - 4} y={yB(-1) + 3} textAnchor="end" className="fill-slate-500 text-[8px] font-mono">
            -1
          </text>

          {values.slice(1, 13).map((val, idx) => {
            const k = idx + 1;
            const cx = bpad.l + (idx + 0.5) * barStep;
            const isSelected = k === lag;
            return (
              <g key={k} className="cursor-pointer" onClick={() => setLag(k)}>
                <line
                  x1={cx}
                  y1={midY}
                  x2={cx}
                  y2={yB(val)}
                  stroke={isSelected ? '#F59E0B' : colorHex}
                  strokeWidth={isSelected ? '3' : '2'}
                />
                <circle cx={cx} cy={yB(val)} r={isSelected ? 3.5 : 2.2} fill={isSelected ? '#F59E0B' : colorHex} />
                {k % 2 === 1 && (
                  <text x={cx} y={BH - 6} textAnchor="middle" className="fill-slate-500 text-[8px] font-mono">
                    {k}
                  </text>
                )}
              </g>
            );
          })}
        </svg>
      </div>
    );
  };

  return (
    <div className="space-y-3">
      {/* Top: Original + Ghost Shifted Series */}
      <div className="bg-[#0B0F17] border border-slate-800 rounded-xl p-2">
        <div className="flex items-center justify-between px-2 pb-1 text-[11px] font-mono">
          <div className="flex items-center gap-4">
            <span className="text-cyan-300 flex items-center gap-1.5">
              <span className="w-3 h-0.5 bg-cyan-400 inline-block" /> Original y(t)
            </span>
            <span className="text-amber-300 flex items-center gap-1.5">
              <span className="w-3 h-0.5 bg-amber-400 inline-block border-b border-dashed" /> Ghost y(t − {lag})
            </span>
          </div>
          <span className="text-slate-400">Shifted right by {lag} step{lag > 1 ? 's' : ''}</span>
        </div>
        <svg viewBox={`0 0 ${W} ${H1}`} className="w-full h-auto">
          <line x1={pad1.l} y1={y1(0)} x2={W - pad1.r} y2={y1(0)} stroke="#1F2937" strokeDasharray="3 3" />
          {/* Ghost curve y_{t-k} plotted at x = t */}
          <path
            d={toSvgPath(
              computed.series.slice(0, n - lag).map((y, i) => ({ x: i + lag, y })),
              x1,
              y1
            )}
            fill="none"
            stroke="#F59E0B"
            strokeWidth="1.8"
            strokeDasharray="4 3"
            opacity="0.85"
          />
          {/* Original curve */}
          <path
            d={toSvgPath(
              computed.series.map((y, x) => ({ x, y })),
              x1,
              y1
            )}
            fill="none"
            stroke="#22D3EE"
            strokeWidth="2"
          />
        </svg>
      </div>

      {/* Bottom: Scatter + ACF + PACF */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
        {/* Lag Scatter */}
        <div className="bg-[#0B0F17] border border-slate-800 rounded-xl p-2">
          <svg viewBox={`0 0 ${SW} ${SH}`} className="w-full h-auto">
            <text x={spad} y={13} className="fill-slate-300 text-[10px] font-mono font-bold">
              Lag Scatter (y_t−{lag}, y_t)
            </text>
            <line x1={spad} y1={sy(0)} x2={SW - spad} y2={sy(0)} stroke="#1F2937" />
            <line x1={sx(0)} y1={spad} x2={sx(0)} y2={SH - spad} stroke="#1F2937" />
            {computed.pairs.map((p, idx) => (
              <circle key={idx} cx={sx(p.x)} cy={sy(p.y)} r="2.4" fill="#22D3EE" opacity="0.7" />
            ))}
            {/* Regression line using sample ACF slope */}
            <line
              x1={sx(minY * 0.75)}
              y1={sy(computed.acf[lag] * minY * 0.75)}
              x2={sx(maxY * 0.75)}
              y2={sy(computed.acf[lag] * maxY * 0.75)}
              stroke="#F59E0B"
              strokeWidth="2"
            />
          </svg>
        </div>

        {/* ACF Stem */}
        {renderStemPlot(computed.acf, 'ACF (Total Correlation)', '#22D3EE')}

        {/* PACF Stem */}
        {renderStemPlot(computed.pacf, 'PACF (Direct Only)', '#10B981')}
      </div>

      {/* Interactive Controls */}
      <div className="bg-[#0F1623] border border-slate-800 rounded-xl p-3.5 flex flex-wrap items-center justify-between gap-4 text-xs font-mono">
        <div className="flex items-center gap-3 flex-1 min-w-[200px]">
          <span className="text-slate-400 whitespace-nowrap">Lag k = {lag}</span>
          <input
            type="range"
            min="1"
            max="12"
            step="1"
            value={lag}
            onChange={(e) => setLag(parseInt(e.target.value, 10))}
            className="w-full accent-amber-400"
          />
        </div>
        <div className="flex flex-wrap items-center gap-1.5">
          {[
            { id: 'ar1', label: 'AR(1) φ=0.82' },
            { id: 'ma1', label: 'MA(1) θ=0.85' },
            { id: 'seasonal', label: 'Seasonal s=6' },
            { id: 'wn', label: 'White Noise' },
          ].map((p) => (
            <button
              key={p.id}
              onClick={() => setPreset(p.id)}
              className={`px-2.5 py-1 rounded-md border transition ${
                preset === p.id
                  ? 'bg-cyan-500/20 border-cyan-500/50 text-cyan-300'
                  : 'bg-slate-900 border-slate-700 text-slate-400 hover:text-slate-200'
              }`}
            >
              {p.label}
            </button>
          ))}
        </div>
      </div>
    </div>
  );
}

// --- LESSON 4: DATA LEAKAGE & ROLLING BACKTESTS ---
function BacktestStage({ stepIndex, onTelemetry }) {
  const [mode, setMode] = useState('random');
  const [activeFold, setActiveFold] = useState(1);
  const [horizon, setHorizon] = useState(3);
  const [gap, setGap] = useState(0);
  const [windowSize, setWindowSize] = useState(8);

  useEffect(() => {
    if (stepIndex === 0) {
      setMode('random');
      setGap(0);
    } else if (stepIndex === 1) {
      setMode('single');
      setGap(0);
    } else if (stepIndex === 2) {
      setMode('expanding');
      setActiveFold(3);
      setGap(0);
    } else if (stepIndex === 3) {
      setMode('sliding');
      setActiveFold(3);
      setGap(0);
    } else if (stepIndex === 4) {
      setMode('expanding');
      setGap(2);
      setHorizon(3);
    }
  }, [stepIndex]);

  const totalBlocks = 24;
  const folds = [1, 2, 3, 4, 5];

  // Deterministic pseudo-random validation indices for Random K-Fold
  const randomValSet = useMemo(() => new Set([3, 7, 12, 16, 20]), []);

  const getBlockRole = (foldNum, tIdx) => {
    if (mode === 'random') {
      if (randomValSet.has(tIdx)) return 'val';
      // Any train block after the earliest val block (3) is future leakage!
      return tIdx > 3 ? 'leak' : 'train';
    }
    if (mode === 'single') {
      return tIdx < 19 ? 'train' : 'val';
    }
    const trainEnd = 7 + (foldNum - 1) * 3; // 7, 10, 13, 16, 19
    const valStart = trainEnd + gap;
    const valEnd = Math.min(totalBlocks, valStart + horizon);
    const trainStart = mode === 'sliding' ? Math.max(0, trainEnd - windowSize) : 0;

    if (tIdx >= trainStart && tIdx < trainEnd) return 'train';
    if (tIdx >= trainEnd && tIdx < valStart) return 'gap';
    if (tIdx >= valStart && tIdx < valEnd) return 'val';
    return 'unused';
  };

  const trainCount = useMemo(() => {
    let c = 0;
    for (let t = 0; t < totalBlocks; t++) {
      const r = getBlockRole(activeFold, t);
      if (r === 'train' || r === 'leak') c++;
    }
    return c;
  }, [mode, activeFold, horizon, gap, windowSize]);

  const simulatedMae = useMemo(() => {
    if (mode === 'random') return 1.42; // Artificially low due to leakage
    const base = 3.2 + horizon * 0.48 + gap * 0.15;
    const foldJitter = [0.2, -0.15, 0.1, -0.25, 0.05][activeFold - 1] || 0;
    return base + foldJitter;
  }, [mode, horizon, gap, activeFold]);

  useEffect(() => {
    onTelemetry([
      { label: 'Active Fold', value: mode === 'single' ? 'Single Split' : `Fold ${activeFold} / 5`, accent: 'text-cyan-400' },
      {
        label: 'Leakage Check',
        value: mode === 'random' ? 'LEAKAGE DETECTED' : 'CLEAN (NO LEAK)',
        accent: mode === 'random' ? 'text-rose-400' : 'text-emerald-400',
      },
      { label: 'Train Blocks', value: `${trainCount} pts`, accent: 'text-slate-200' },
      {
        label: mode === 'random' ? 'Fake Leaked MAE' : 'Honest CV MAE',
        value: simulatedMae.toFixed(2),
        accent: mode === 'random' ? 'text-rose-400' : 'text-amber-400',
      },
    ]);
  }, [mode, activeFold, trainCount, simulatedMae, onTelemetry]);

  const visibleFolds = mode === 'single' || mode === 'random' ? [1] : folds;

  return (
    <div className="space-y-4">
      {/* Legend */}
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs font-mono">
        <div className="flex flex-wrap items-center gap-3">
          <span className="flex items-center gap-1.5 text-cyan-300">
            <span className="w-3 h-3 rounded bg-cyan-500/80 inline-block" /> Train (Past)
          </span>
          <span className="flex items-center gap-1.5 text-amber-300">
            <span className="w-3 h-3 rounded bg-amber-500/90 inline-block" /> Val / Horizon h
          </span>
          <span className="flex items-center gap-1.5 text-slate-400">
            <span className="w-3 h-3 rounded bg-slate-600 inline-block" /> Embargo Gap
          </span>
          {mode === 'random' && (
            <span className="flex items-center gap-1.5 text-rose-400 font-bold">
              <span className="w-3 h-3 rounded bg-rose-500 inline-block animate-pulse" /> Leaked Future!
            </span>
          )}
        </div>
        <span className="text-slate-400">Timeline: t₁ → t₂₄</span>
      </div>

      {/* Timeline Grid */}
      <div className="bg-[#0B0F17] border border-slate-800 rounded-xl p-4 space-y-2.5 overflow-x-auto">
        {/* Header ticks */}
        <div className="flex items-center gap-2 min-w-[540px]">
          <div className="w-16 text-[10px] font-mono text-slate-500">FOLD</div>
          <div className="flex-1 grid grid-cols-[repeat(24,minmax(0,1fr))] gap-1">
            {Array.from({ length: totalBlocks }).map((_, i) => (
              <div key={i} className="text-[9px] font-mono text-center text-slate-500">
                {i + 1}
              </div>
            ))}
          </div>
        </div>

        {visibleFolds.map((f) => {
          const isCurrent = f === activeFold || visibleFolds.length === 1;
          return (
            <div
              key={f}
              onClick={() => setActiveFold(f)}
              className={`flex items-center gap-2 min-w-[540px] p-1.5 rounded-lg cursor-pointer transition border ${
                isCurrent ? 'bg-slate-800/60 border-cyan-500/40' : 'border-transparent hover:bg-slate-900/60 opacity-70'
              }`}
            >
              <div className="w-16 text-xs font-mono text-slate-300 font-semibold">
                {mode === 'random' ? 'Random' : mode === 'single' ? '80/20' : `Fold ${f}`}
              </div>
              <div className="flex-1 grid grid-cols-[repeat(24,minmax(0,1fr))] gap-1">
                {Array.from({ length: totalBlocks }).map((_, t) => {
                  const role = getBlockRole(f, t);
                  let cls = 'bg-slate-800/70 border-slate-800';
                  if (role === 'train') cls = 'bg-cyan-500/75 border-cyan-400/50';
                  if (role === 'val') cls = 'bg-amber-500/90 border-amber-300/60';
                  if (role === 'gap') cls = 'bg-slate-600/80 border-slate-500/50';
                  if (role === 'leak') cls = 'bg-rose-500/85 border-rose-300/60 animate-pulse';
                  return <div key={t} className={`h-7 rounded border transition-all duration-300 ${cls}`} />;
                })}
              </div>
            </div>
          );
        })}
      </div>

      {/* Controls */}
      <div className="bg-[#0F1623] border border-slate-800 rounded-xl p-3.5 space-y-3 text-xs font-mono">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap gap-1.5">
            {[
              { id: 'random', label: 'Random K-Fold (Bad)' },
              { id: 'single', label: 'Single Split' },
              { id: 'expanding', label: 'Expanding CV' },
              { id: 'sliding', label: 'Sliding CV' },
            ].map((m) => (
              <button
                key={m.id}
                onClick={() => setMode(m.id)}
                className={`px-2.5 py-1.5 rounded-md border transition ${
                  mode === m.id
                    ? m.id === 'random'
                      ? 'bg-rose-500/20 border-rose-500/50 text-rose-300'
                      : 'bg-cyan-500/20 border-cyan-500/50 text-cyan-300'
                    : 'bg-slate-900 border-slate-700 text-slate-400 hover:text-slate-200'
                }`}
              >
                {m.label}
              </button>
            ))}
          </div>

          {(mode === 'expanding' || mode === 'sliding') && (
            <div className="flex items-center gap-1">
              <span className="text-slate-400 mr-1">Fold:</span>
              {folds.map((f) => (
                <button
                  key={f}
                  onClick={() => setActiveFold(f)}
                  className={`w-7 h-7 rounded border ${
                    activeFold === f
                      ? 'bg-amber-500/20 border-amber-500/50 text-amber-300'
                      : 'bg-slate-900 border-slate-700 text-slate-400'
                  }`}
                >
                  {f}
                </button>
              ))}
            </div>
          )}
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 pt-1">
          <label className="space-y-1">
            <div className="flex justify-between text-slate-400">
              <span>Horizon h</span>
              <span className="text-amber-400">{horizon} steps</span>
            </div>
            <input
              type="range"
              min="1"
              max="4"
              step="1"
              value={horizon}
              onChange={(e) => setHorizon(parseInt(e.target.value, 10))}
              className="w-full accent-amber-400"
            />
          </label>
          <label className="space-y-1">
            <div className="flex justify-between text-slate-400">
              <span>Embargo Gap</span>
              <span className="text-slate-300">{gap} steps</span>
            </div>
            <input
              type="range"
              min="0"
              max="3"
              step="1"
              value={gap}
              onChange={(e) => setGap(parseInt(e.target.value, 10))}
              className="w-full accent-slate-400"
            />
          </label>
          <label className="space-y-1">
            <div className="flex justify-between text-slate-400">
              <span>Sliding Window W</span>
              <span className="text-cyan-400">{windowSize} pts</span>
            </div>
            <input
              type="range"
              min="4"
              max="12"
              step="1"
              disabled={mode !== 'sliding'}
              value={windowSize}
              onChange={(e) => setWindowSize(parseInt(e.target.value, 10))}
              className="w-full accent-cyan-400 disabled:opacity-40"
            />
          </label>
        </div>
      </div>
    </div>
  );
}

// --- LESSON 5: EXPONENTIAL SMOOTHING (SES TO HOLT-WINTERS) ---
function ExpSmoothingStage({ stepIndex, onTelemetry }) {
  const [model, setModel] = useState('ses');
  const [alpha, setAlpha] = useState(0.4);
  const [beta, setBeta] = useState(0.25);
  const [gamma, setGamma] = useState(0.35);
  const [horizon, setHorizon] = useState(8);

  useEffect(() => {
    if (stepIndex <= 3) {
      setModel('ses');
    } else if (stepIndex === 4) {
      setModel('holt');
    } else if (stepIndex === 5) {
      setModel('hw');
    }
  }, [stepIndex]);

  // Trending + seasonal dataset (period = 6)
  const history = useMemo(() => {
    const n = 36;
    const arr = [];
    for (let t = 0; t < n; t++) {
      const trend = 25 + 1.15 * t;
      const seas = 8.5 * Math.sin((2 * Math.PI * t) / 6);
      const noise = 1.6 * BASE_NOISE_48[t];
      arr.push(trend + seas + noise);
    }
    return arr;
  }, []);

  const es = useMemo(
    () => runExponentialSmoothing(history, model, alpha, beta, gamma, horizon, 6),
    [history, model, alpha, beta, gamma, horizon]
  );

  // Smoothing weights w_j = alpha * (1 - alpha)^j
  const weights = useMemo(() => {
    return Array.from({ length: 8 }, (_, j) => alpha * (1 - alpha) ** j);
  }, [alpha]);

  useEffect(() => {
    const effMem = (2 - alpha) / Math.max(0.05, alpha);
    onTelemetry([
      { label: 'In-Sample RMSE', value: es.rmse.toFixed(2), accent: es.rmse < 4.5 ? 'text-emerald-400' : 'text-rose-400' },
      { label: 'In-Sample MAE', value: es.mae.toFixed(2), accent: 'text-cyan-400' },
      { label: 'Weight on y_{t-1}', value: `${(alpha * 100).toFixed(0)}%`, accent: 'text-amber-400' },
      { label: 'Effective Memory', value: `${effMem.toFixed(1)} steps`, accent: 'text-slate-200' },
    ]);
  }, [es, alpha, onTelemetry]);

  const W = 490;
  const H = 240;
  const pad = { l: 38, r: 16, t: 16, b: 26 };
  const totalLen = history.length + horizon;
  const xScale = (t) => pad.l + (t / (totalLen - 1)) * (W - pad.l - pad.r);
  const { min, max } = getMinMax([history, es.fitted, es.forecast], 0.16);
  const yScale = (v) => H - pad.b - ((v - min) / (max - min)) * (H - pad.t - pad.b);

  // Forecast confidence fan
  const fcUpper = es.forecast.map((v, i) => v + es.rmse * 0.9 * Math.sqrt(i + 1));
  const fcLower = es.forecast.map((v, i) => v - es.rmse * 0.9 * Math.sqrt(i + 1));
  const lastIdx = history.length - 1;
  const fanPath =
    `M ${xScale(lastIdx).toFixed(2)} ${yScale(es.fitted[lastIdx]).toFixed(2)} ` +
    fcUpper.map((v, i) => `L ${xScale(lastIdx + 1 + i).toFixed(2)} ${yScale(v).toFixed(2)}`).join(' ') +
    ' ' +
    fcLower
      .slice()
      .reverse()
      .map((v, idx) => {
        const i = horizon - 1 - idx;
        return `L ${xScale(lastIdx + 1 + i).toFixed(2)} ${yScale(v).toFixed(2)}`;
      })
      .join(' ') +
    ' Z';

  return (
    <div className="space-y-4">
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-3">
        {/* Main Forecast Chart */}
        <div className="lg:col-span-8 bg-[#0B0F17] border border-slate-800 rounded-xl p-2">
          <div className="flex items-center justify-between px-2 pb-1 text-[11px] font-mono">
            <div className="flex items-center gap-3">
              <span className="text-slate-300 flex items-center gap-1">
                <span className="w-2.5 h-0.5 bg-slate-400 inline-block" /> Actual
              </span>
              <span className="text-cyan-300 flex items-center gap-1">
                <span className="w-2.5 h-0.5 bg-cyan-400 inline-block" /> Fitted
              </span>
              <span className="text-amber-300 flex items-center gap-1">
                <span className="w-2.5 h-0.5 bg-amber-400 inline-block" /> Forecast
              </span>
            </div>
            <span className="text-cyan-400 uppercase">{model === 'hw' ? 'Holt-Winters' : model === 'holt' ? 'Holt Linear' : 'SES'}</span>
          </div>
          <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto">
            {/* Train/Forecast Divider */}
            <line
              x1={xScale(lastIdx)}
              y1={pad.t}
              x2={xScale(lastIdx)}
              y2={H - pad.b}
              stroke="#334155"
              strokeDasharray="4 4"
            />
            {/* Confidence Fan */}
            <path d={fanPath} fill="#F59E0B" opacity="0.16" />
            {/* Historical Actuals */}
            <path
              d={toSvgPath(
                history.map((y, x) => ({ x, y })),
                xScale,
                yScale
              )}
              fill="none"
              stroke="#94A3B8"
              strokeWidth="1.8"
            />
            {/* Fitted Line */}
            <path
              d={toSvgPath(
                es.fitted.map((y, x) => ({ x, y })),
                xScale,
                yScale
              )}
              fill="none"
              stroke="#22D3EE"
              strokeWidth="2.2"
            />
            {/* Forecast Line */}
            <path
              d={toSvgPath(
                [{ x: lastIdx, y: es.fitted[lastIdx] }, ...es.forecast.map((y, i) => ({ x: lastIdx + 1 + i, y }))],
                xScale,
                yScale
              )}
              fill="none"
              stroke="#F59E0B"
              strokeWidth="2.6"
            />
          </svg>
        </div>

        {/* Mini Weight Decay Bar Chart */}
        <div className="lg:col-span-4 bg-[#0B0F17] border border-slate-800 rounded-xl p-3 flex flex-col justify-between">
          <div>
            <div className="text-xs font-mono text-slate-300 font-semibold">Decay Weights wⱼ = α(1−α)ʲ</div>
            <div className="text-[11px] text-slate-500 font-mono">How much past lags influence today</div>
          </div>
          <svg viewBox="0 0 210 150" className="w-full h-auto mt-2">
            {weights.map((w, j) => {
              const barH = Math.min(110, w * 125);
              const x = 14 + j * 24;
              return (
                <g key={j}>
                  <rect x={x} y={125 - barH} width="15" height={barH} rx="3" fill="#22D3EE" opacity={1 - j * 0.08} />
                  <text x={x + 7.5} y={140} textAnchor="middle" className="fill-slate-500 text-[9px] font-mono">
                    t-{j + 1}
                  </text>
                </g>
              );
            })}
          </svg>
        </div>
      </div>

      {/* Interactive Controls */}
      <div className="bg-[#0F1623] border border-slate-800 rounded-xl p-3.5 space-y-3 text-xs font-mono">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex gap-1.5">
            {[
              { id: 'ses', label: 'SES (Level)' },
              { id: 'holt', label: 'Holt (Level + Trend)' },
              { id: 'hw', label: 'Holt-Winters (L+T+S)' },
            ].map((m) => (
              <button
                key={m.id}
                onClick={() => setModel(m.id)}
                className={`px-2.5 py-1.5 rounded-md border transition ${
                  model === m.id
                    ? 'bg-cyan-500/20 border-cyan-500/50 text-cyan-300'
                    : 'bg-slate-900 border-slate-700 text-slate-400 hover:text-slate-200'
                }`}
              >
                {m.label}
              </button>
            ))}
          </div>
          <span className="text-slate-400">Horizon h = {horizon}</span>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
          <label className="space-y-1">
            <div className="flex justify-between text-slate-400">
              <span>α (Level)</span>
              <span className="text-cyan-400">{alpha.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min="0.05"
              max="0.95"
              step="0.05"
              value={alpha}
              onChange={(e) => setAlpha(parseFloat(e.target.value))}
              className="w-full accent-cyan-400"
            />
          </label>
          <label className="space-y-1">
            <div className="flex justify-between text-slate-400">
              <span>β (Trend)</span>
              <span className="text-amber-400">{beta.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min="0.05"
              max="0.95"
              step="0.05"
              disabled={model === 'ses'}
              value={beta}
              onChange={(e) => setBeta(parseFloat(e.target.value))}
              className="w-full accent-amber-400 disabled:opacity-35"
            />
          </label>
          <label className="space-y-1">
            <div className="flex justify-between text-slate-400">
              <span>γ (Seasonal)</span>
              <span className="text-emerald-400">{gamma.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min="0.05"
              max="0.95"
              step="0.05"
              disabled={model !== 'hw'}
              value={gamma}
              onChange={(e) => setGamma(parseFloat(e.target.value))}
              className="w-full accent-emerald-400 disabled:opacity-35"
            />
          </label>
          <label className="space-y-1">
            <div className="flex justify-between text-slate-400">
              <span>Horizon h</span>
              <span className="text-slate-200">{horizon}</span>
            </div>
            <input
              type="range"
              min="3"
              max="12"
              step="1"
              value={horizon}
              onChange={(e) => setHorizon(parseInt(e.target.value, 10))}
              className="w-full accent-slate-300"
            />
          </label>
        </div>
      </div>
    </div>
  );
}

// ============================================================================
// 5. PRACTICE MODE (5 VISUAL DIAGNOSTIC QUIZZES)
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
      { id: 'a', label: 'Nothing — random shuffling reduces overfitting' },
      { id: 'b', label: 'Future Leakage — training blocks occur after validation blocks' },
      { id: 'c', label: 'The validation set is too large' },
    ],
    correct: 'b',
    explanation:
      'Spot on! Training on months 9–12 to predict month 4 leaks future trend and seasonal information, producing an artificially optimistic CV score.',
    renderChart: () => {
      const roles = ['t', 't', 'v', 't', 't', 'v', 't', 'v', 't', 't', 't', 't'];
      return (
        <div className="bg-[#0B0F17] rounded-lg border border-slate-800 p-4 h-36 flex flex-col justify-center gap-2">
          <div className="text-[11px] font-mono text-slate-400">Months 1 → 12</div>
          <div className="grid grid-cols-12 gap-1.5">
            {roles.map((r, i) => (
              <div
                key={i}
                className={`h-10 rounded flex items-center justify-center text-[10px] font-mono font-bold ${
                  r === 'v' ? 'bg-amber-500/90 text-slate-950' : i > 2 ? 'bg-rose-500/75 text-white' : 'bg-cyan-500/75 text-slate-950'
                }`}
              >
                M{i + 1}
              </div>
            ))}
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
];

function PracticeView() {
  const [answers, setAnswers] = useState({});
  const score = PRACTICE_QUIZZES.filter((q) => answers[q.id] === q.correct).length;
  const answeredCount = Object.keys(answers).length;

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
                  <span className="text-xs font-mono text-cyan-400">Challenge 0{idx + 1}</span>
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
            <TrendingUp className="w-4 h-4 text-emerald-400" /> 3. Error Metrics Cheat Sheet
          </h2>
          <div className="space-y-2.5 text-xs font-mono">
            {[
              { name: 'MAE', formula: 'mean(|y - ŷ|)', note: 'Robust to outliers; optimizes the median.' },
              { name: 'RMSE', formula: '√mean((y - ŷ)²)', note: 'Penalizes large spikes heavily; optimizes the mean.' },
              { name: 'MAPE', formula: 'mean(|y - ŷ| / |y|)', note: 'Easy for execs, but EXPLODES when y = 0!' },
              { name: 'MASE', formula: 'MAE / MAE_naive', note: 'Scale-free! < 1.0 means you beat the Naive baseline.' },
              { name: 'Pinball Loss', formula: 'max(q(y-ŷ), (q-1)(y-ŷ))', note: 'Evaluates probabilistic quantiles (P10, P50, P90).' },
            ].map((m) => (
              <div key={m.name} className="p-2.5 rounded-xl bg-slate-900/80 border border-slate-800">
                <div className="flex justify-between">
                  <span className="text-emerald-400 font-bold">{m.name}</span>
                  <span className="text-slate-300">{m.formula}</span>
                </div>
                <div className="text-slate-400 font-sans mt-1">{m.note}</div>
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
      </div>
    </div>
  );
}

// ============================================================================
// 7. MAIN APPLICATION SHELL
// ============================================================================

export default function App() {
  const [activeTab, setActiveTab] = useState('learn'); // 'learn' | 'practice' | 'cheatsheets'
  const [selectedLessonId, setSelectedLessonId] = useState('decomposition');
  const [stepIndex, setStepIndex] = useState(0);
  const [completedLessons, setCompletedLessons] = useState(() => new Set());
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [searchQuery, setSearchQuery] = useState('');
  const [collapsedChapters, setCollapsedChapters] = useState({});
  const [telemetry, setTelemetry] = useState([]);

  const { chapter, lesson } = useMemo(() => findLessonById(selectedLessonId), [selectedLessonId]);
  const isInteractive = Boolean(lesson.interactive);
  const steps = lesson.steps || [];
  const currentStep = steps[stepIndex] || steps[0];

  const handleSelectLesson = (id) => {
    setSelectedLessonId(id);
    setStepIndex(0);
    setActiveTab('learn');
  };

  const handleTelemetry = useCallback((items) => {
    setTelemetry(items);
  }, []);

  // Mark lesson completed when reaching final step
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

  const renderInteractiveStage = () => {
    switch (lesson.id) {
      case 'decomposition':
        return <DecompositionStage stepIndex={stepIndex} onTelemetry={handleTelemetry} />;
      case 'stationarity':
        return <StationarityStage stepIndex={stepIndex} onTelemetry={handleTelemetry} />;
      case 'acf-pacf':
        return <AcfPacfStage stepIndex={stepIndex} onTelemetry={handleTelemetry} />;
      case 'backtesting':
        return <BacktestStage stepIndex={stepIndex} onTelemetry={handleTelemetry} />;
      case 'exp-smoothing':
        return <ExpSmoothingStage stepIndex={stepIndex} onTelemetry={handleTelemetry} />;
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
                style={{ width: `${(completedCount / 5) * 100}%` }}
              />
            </div>
            <span className="text-cyan-400 font-bold">{completedCount}/5</span>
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
        <div className="flex-1 flex min-h-0">
          {/* LEFT COLLAPSIBLE CURRICULUM SIDEBAR */}
          {sidebarOpen && (
            <aside className="w-72 shrink-0 border-r border-slate-800 bg-[#0D121C] overflow-y-auto hidden md:block">
              <div className="p-3 space-y-1">
                <div className="px-2 py-1.5 text-[11px] font-mono uppercase tracking-wider text-slate-500 flex items-center justify-between">
                  <span>Curriculum (01–10)</span>
                  <span className="text-cyan-400">5 Interactive</span>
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
                      {chapter.num} · {chapter.title} · {lesson.orderLabel}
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
                        ) : (
                          <span className="px-3 py-1.5 rounded-xl bg-emerald-500/20 border border-emerald-500/40 text-emerald-300 text-xs font-mono flex items-center gap-1.5">
                            <Check className="w-3.5 h-3.5" /> Lesson Completed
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