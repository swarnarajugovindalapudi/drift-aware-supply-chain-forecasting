# Technical Report: Drift-Aware Online Learning for Supply-Chain Demand Forecasting

*Prototype version: `v0.2.0` (tagged at `bef130a0a9a055fd8b9e552d3309d1467f14bb6a`; post-tag metric/reproducibility cleanup in working tree) · IIT Roorkee Research Internship (Supervisor: Prof. Ramesh Anbanandam) · All quantitative results in this report are on **SYNTHETIC** data only.*

## 1. Problem Statement and Research Hypothesis

When a forecasting model is deployed in a supply chain, demand patterns can shift over time (level jumps, gradual trends, noise spikes, or changing product correlations). Retraining a neural network from scratch is expensive, while updating it every day risks wasting updates during stable periods.

**Research hypothesis (tested, not assumed):**
> Can a residual-triggered online adapter recover next-step demand forecasting accuracy after drift while performing fewer parameter updates than always-on adaptation?

## 2. Method (What Is Actually Implemented)

Be precise: this is **not** a reproduction of SG-Net, and online adaptation does **not** fine-tune the neural network.

- **Data (`src/drift_supply/data.py`):** Synthetic generator producing 720 days × 24 products with weekly seasonality, linear trend, Gaussian noise, and a fixed undirected ring-plus-cluster adjacency matrix (`24 × 24`, row-normalized). At day `560`, one controlled shift occurs:
  - `abrupt`: `+7.0` added immediately to products `0–7` (8 of 24 nodes).
  - `gradual`: `+7.0` ramped linearly over 50 days (`560–609`) to products `0–7`.
  - `noise`: observation noise std increased from `1.0` to `3.0`.
  - `correlation`: neighbor coupling increased from `0.18` to `0.62`.
  - `none` (control added in Task 3): no shift applied.
- **Forecaster (`src/drift_supply/models.py`):** Shared per-node `GRU(input_size=2 or 1, hidden_size=32)` followed by `Linear(32→16) → ReLU → Linear(16→1)` with dropout `0.05`. The graph model receives `[own_demand, one_hop_neighbor_avg]` (`4,001` parameters); the temporal-only baseline receives `[own_demand]`. Both models are **frozen** after training.
- **Drift detectors (`src/drift_supply/drift.py`):**
  - Default **CUSUM** (`CUSUMDriftDetector`): one-sided cumulative sum over the frozen graph model's mean absolute standardized error, calibrated on the most recent `max(20, len(val_errors)//2)` = 60 late validation steps, `k = 1.0 * sigma`, `h = 4.0 * sigma`. Latches on after the first alarm; never sees `shock_at`.
  - Alternative **Page-Hinkley** (`PageHinkleyDriftDetector`): warm-started with late validation mean and sample count, tracking `U_t - min(U)` against `threshold_sigma * sigma` with allowance `allowance_fraction * sigma`.
- **Online adapter (`src/drift_supply/online.py`):** Per-node affine head `adapted = scale * base + bias` (`2 × 24 = 48` parameters, initialized to `scale=1, bias=0`). After each target is revealed, takes one clipped squared-error gradient step (`lr=0.015`, `scale ∈ [0.5, 1.5]`, `bias ∈ [-2.5, 2.5]`).

## 3. Leakage Audit (with Code Locations)

| Check | Status | Code location |
|---|---|---|
| Chronological splits (no shuffling across train/val/test) | Verified | `src/drift_supply/experiment.py`: train targets `[14, 400)`, val `[400, 520)`, test `[520, 720)` |
| Standardizer fit on training days only | Verified | `src/drift_supply/experiment.py`: `Standardizer.fit(demand[:config.train_end])` |
| Input window strictly precedes target `t` | Verified | `src/drift_supply/experiment.py`: `demand_z[t-config.lookback:t]` predicts `t` |
| Predict → reveal actual → detect → update order | Verified | `src/drift_supply/experiment.py` test loop records `always_pred` / `triggered_pred` before calling `detector.update(...)` and `adapter.update(...)` |
| Shift index hidden from model and detector | Verified | `shift_index` is only passed to `is_post_shift`, `_recovery_time_steps`, and plot vertical lines |
| Detector hyperparameters tuned on disjoint dev seeds | Verified | `scripts/compare_detectors.py`: dev seeds `[101, 102, 103]` vs. final seeds `[42, 43, 44, 45, 46]` |

## 4. Experimental Protocol

- **Final synthetic benchmark:** `outputs/seed_sweep_final` (`seeds = 42, 43, 44, 45, 46`, `epochs = 20`, CPU).
- **Baselines:** `last_value`, `temporal_gru_frozen`, `graph_gru_frozen`, `graph_gru_always_adapter` (200 updates), `graph_gru_drift_triggered_adapter`.
- **Detector comparison:** `outputs/detector_comparison` (CUSUM and Page-Hinkley both frozen at `threshold_sigma=4.0, allowance_fraction=1.0` after dev tuning; evaluated on identical frozen-model residual streams across 9 scenarios including `none` control and shift severities `+1.5, +3.0, +5.0, +7.0`).
- **Metrics:** MAE, RMSE, WAPE (guarded against zero denominators), pre/post-shift MAE, nonnegative post-shift detection delay (`detection_delay_steps = post_alarm - shock_at` only for valid post-shift detections; `NaN` for missed detections, premature latched alarms, and no-shift control runs), premature alarms, missed detections, no-shift false alarms, and diagnostic signed first-alarm offset (`first_alarm_offset_signed = first_alarm - shock_at`, reported separately and never conflated with detection delay), triggered update count/fraction, and recovery time (first endpoint where 7-day rolling MAE stays `≤ 1.25 ×` pre-shift MAE for 3 consecutive windows).

## 5. Earlier Exploratory 5-Seed Benchmark (Seeds `42–46`) — SYNTHETIC Data Only

*Note: This earlier 5-seed, 20-epoch run (`outputs/seed_sweep_final`) is preserved as an **exploratory study**. The **primary benchmark** is the disjoint 10-seed, 9-baseline evaluation (`seeds 301–310`) in Section 9 (`results/research-quality-cleanup/`).*

### 5.1 Test MAE (mean ± std across 5 seeds, lower is better)

Source: `outputs/seed_sweep_final/benchmark_aggregate.csv` and `summarize_sweep.py`.

| Method | Abrupt | Gradual | Noise | Correlation |
|---|---:|---:|---:|---:|
| Graph-GRU + always adapter (200 updates) | 1.64 ± 0.07 | 1.50 ± 0.06 | 2.21 ± 0.02 | 0.91 ± 0.01 |
| Graph-GRU + drift-triggered adapter | 1.65 ± 0.07 | 1.52 ± 0.06 | 2.22 ± 0.03 | 0.92 ± 0.01 |
| Frozen graph-GRU | 3.06 ± 0.06 | 2.70 ± 0.04 | 2.21 ± 0.02 | 1.01 ± 0.03 |
| Frozen temporal GRU | 3.21 ± 0.08 | 2.82 ± 0.07 | 2.21 ± 0.02 | 1.02 ± 0.03 |
| Last value | 1.93 ± 0.08 | 1.92 ± 0.08 | 3.36 ± 0.05 | 1.93 ± 0.07 |

### 5.2 Paired seed-by-seed comparisons

Source: `paired_comparison.py outputs/seed_sweep_final`.

| Comparison | Shift | Mean diff | Std | Wins | t-stat |
|---|---|---:|---:|---:|---:|
| `temporal_gru_frozen − graph_gru_frozen` (>0: graph better) | Abrupt | +0.143 | 0.096 | 4/5 | 3.3 |
| | Gradual | +0.119 | 0.085 | 4/5 | 3.1 |
| | Correlation | +0.013 | 0.009 | 4/5 | 3.1 |
| | Noise | +0.002 | 0.005 | 3/5 | 0.9 |
| `triggered − always` (>0: always better) | Abrupt | +0.006 | 0.003 | 5/5 | 4.5 |
| | Gradual | +0.017 | 0.004 | 5/5 | 9.0 |
| | Correlation | +0.010 | 0.004 | 5/5 | 6.0 |
| | Noise | +0.004 | 0.001 | 5/5 | 7.2 |

### 5.3 Detector comparison: CUSUM vs. Page-Hinkley (held-out seeds `42–46`)

Source: `outputs/detector_comparison/final_comparison_summary.csv`. Both frozen at `(4.0, 1.0)`.

- Identical results on 6/9 scenarios (`abrupt_3.0`, `abrupt_5.0`, `abrupt_7.0`, `gradual_3.0`, `noise_3x`, `none`).
- On the other 3 scenarios, CUSUM was slightly faster: `abrupt_1.5` (delay `2.8` vs `3.0`), `gradual_7.0` (`9.6` vs `9.8`), `correlation_0.62` (`13.4` vs `14.2`).
- **No-shift control (`none`):** both detectors had **1/5 (20%) false alarms** (0.8 mean updates), despite having 0/3 false alarms on development seeds `101–103`.

## 6. Failure Cases and Negative Results

1. **Noise shift (`3×` std):** Both detectors alarm immediately at day 560 (`5/5` seeds), and adaptation does **not** reduce error (`2.21` frozen vs. `2.21` always / `2.22` triggered).
2. **Non-recovery under abrupt `+7` shift:** Neither adapter reached the strict `1.25×` pre-shift rolling-MAE criterion within the 160-day post-shift horizon (`0/5` recovered). Last-value recovered `5/5` (median 6 days) because its pre-shift error was already high (`1.93`).
3. **False alarms on no-shift control:** Both CUSUM and Page-Hinkley alarmed on `1/5` held-out no-shift runs.
4. **Page-Hinkley did not beat CUSUM:** Marginally slower on 3/9 scenarios and identical on 6/9.
5. **Triggered vs. always-on:** Triggered saved 20–24% of updates (`151–160` vs. `200`), but always-on was slightly better in `5/5` seeds on every shift type (`0.004–0.017` MAE).

## 7. Real-Data Status (`SupplyGraph`)

SupplyGraph (`https://github.com/CIOL-SUST/SupplyGraph`, licence **GNU LGPL v2.1**) was **inspected but not evaluated** in `v0.2.0` (see `docs/REAL_DATA_ASSESSMENT.md`). Key observations: 221 daily rows (`2023-01-01` to `2023-08-09`), `0` NaNs, `46.1%` zeros in Sales Order, duplicate `POP001L12P` (`41` columns vs. `40` edge indices), and undocumented physical units. Real-data validation is left as **future work**.

## 8. Limitations and Next Steps

- **Synthetic-only evidence:** Results validate pipeline mechanics only, not real supply chains.
- **Simple model & adapter:** 4,001-parameter GRU + 48-parameter affine head; not compared against stronger online methods (e.g., FSNet, OneNet) or dynamic graph models (e.g., CGLM).
- **Detector policy (`latch` vs. `cooldown`):** `DetectorPolicy` (`src/drift_supply/drift.py`) supports both `latch` and `cooldown` policy modes (with configurable rolling confirmation vote, cooldown suppression, and detector reset on confirmation). The primary held-out benchmark (Section 9) uses the `latch` configuration (`confirm_window=3, confirm_required=2, cooldown_steps=0`) selected during development tuning because `cooldown` mode degraded `abrupt_7.0` MAE (`2.88–2.95`); in `latch` mode, update savings occur only before the first confirmed alarm.
## 9. Primary Benchmark: 9-Baseline Held-Out Synthetic Evaluation (Seeds `301–310`)

Following `docs/EXPERIMENT_PROTOCOL.md`, a strictly disjoint policy-tuning split was executed:
* **Dev tuning:** seeds `201–205` (`epochs=15`, `398.6s`) → froze `DetectorPolicy(detector_type="cusum", policy_mode="latch", confirm_window=3, confirm_required=2, cooldown_steps=0)`. Cooldown mode (`cooldown_steps=5` or `10`) cut updates to `12–19/200` but severely degraded `abrupt_7.0` MAE (`2.88–2.95`), so it was rejected.
* **Final held-out evaluation:** seeds `301–310` (`n=10`, `epochs=15`, CPU `torch 2.16.0+cpu`, `463.8s`). Re-scored with `score_alarm_outcome(...)` to eliminate negative detection-delay reporting; tracked artifacts live in `results/research-quality-cleanup/` (`final_runs.csv`, `aggregate_summary.csv`, `paired_comparisons.csv`, `dev_policy_summary.csv`, `benchmark_metadata.json`, `environment.txt`). Full tables are in `docs/BENCHMARK_SUMMARY.md`.

### Corrected detection-delay semantics
Earlier tables computed `first_alarm - shock_at`, which produced misleading negative delays (e.g., `-3.8 ± 12.0`) when a latching detector fired prematurely before day `560`. With `score_alarm_outcome(...)`:
* Premature alarms on latching detectors are counted under **Premature / FA** and **Missed** (not as valid post-shift detections), with `detection_delay_steps = NaN`.
* Signed offset is preserved separately as `first_alarm_offset_signed` for diagnosis only.
* Nonnegative post-shift delays over valid detections (`n/10`):
  * `abrupt_3.0`: plain CUSUM `0.6 ± 0.5 (n=9, 1 missed)` vs. 2-of-3 Policy `1.5 ± 0.5 (n=10, 0 missed)`.
  * `abrupt_7.0`: plain CUSUM `0.0 ± 0.0 (n=9, 1 missed)` vs. 2-of-3 Policy `1.0 ± 0.0 (n=10, 0 missed)`.
  * `gradual_7.0`: plain CUSUM `9.1 ± 2.8 (n=9, 1 missed)` vs. 2-of-3 Policy `10.0 ± 3.0 (n=10, 0 missed)`.
  * `correlation_0.62`: plain CUSUM `9.3 ± 6.9 (n=9, 1 missed)` vs. 2-of-3 Policy `9.7 ± 6.8 (n=10, 0 missed)`.
  * `none` control: post-shift delay is `NaN`; false alarms `3/10` (`35.2` updates) for plain CUSUM vs. `2/10` (`15.2` updates, **−57%**) for 2-of-3 Policy.

### Key findings (SYNTHETIC data only)

1. **2-of-3 confirmation policy reduced false alarms & unnecessary updates vs. plain CUSUM / Page-Hinkley:**
   * On `none` control: **2/10 (20%)** false alarms and **15.2 (7.6%)** updates vs. **3/10 (30%)** and **35.2 (17.6%)** for plain CUSUM (`35.1` for Page-Hinkley).
   * On all 5 shifted scenarios: **0/10 (0%)** premature alarms vs. **1/10 (10%)** for plain CUSUM and Page-Hinkley, with only `1.0–1.5` step delay on abrupt shifts (`+0.002` to `+0.009` MAE vs. plain CUSUM).
2. **Simple baselines are surprisingly strong on this synthetic generator:**
   * `seasonal_naive_7` (`1.219 ± 0.020` MAE on `abrupt_7.0`) outperformed all frozen and adaptive GRUs (`1.585–1.599`) because a 7-day lag automatically tracks weekly-seasonal level jumps.
   * `ridge_ar` matched frozen GRUs on `none` (`0.901`) and outperformed `graph_gru_frozen` on `abrupt_3.0` (`1.541` vs. `1.643`), `abrupt_7.0` (`2.707` vs. `2.984`), `gradual_7.0` (`2.403` vs. `2.631`), and `correlation_0.62` (`0.995` vs. `1.021`). Only on `noise_3x` did `graph_gru_frozen` beat `ridge_ar` (`2.213` vs. `2.245`).
3. **Graph context helped the GRU over temporal-only GRU** in **10/10 seeds** on `abrupt_3.0` (`+0.047`, 95% CI `[0.025, 0.070]`), `abrupt_7.0` (`+0.120`, CI `[0.049, 0.190]`), `gradual_7.0` (`+0.101`, CI `[0.043, 0.158]`), and `correlation_0.62` (`+0.017`, CI `[0.010, 0.024]`).
4. **Negative results preserved:**
   * `noise_3x`: all detectors alarmed (`10/10`) with no MAE improvement (`2.213` frozen vs. `2.209` always / `2.214` policy; `0/10` recovered).
   * `abrupt_7.0`: `0/10` adaptive runs attained the strict `1.25×` pre-shift rolling-MAE recovery criterion.
   * Always-on slightly beat triggered policies on every scenario (`0.004–0.020` MAE on shifted runs), confirming an **accuracy vs. update-cost trade-off** rather than a strict win for triggered adaptation.

### Generated plots (`docs/images/`)
* `benchmark_mae_bars.png`, `benchmark_tradeoff_updates_mae.png`, `benchmark_forecast_abrupt.png`, `benchmark_detector_signal.png`, `benchmark_no_shift_forecast.png`, `benchmark_no_shift_control.png`.

## 10. Research Extension: Variance-Aware Drift Gate (10th Method, `results/final-benchmark-v0.3/`)

*Freshly generated across all 10 baselines, 6 scenarios, and 10 held-out seeds (`301–310`, `epochs=15`, `524.3s` CPU). Historical 9-baseline artifacts remain preserved in `results/research-quality-cleanup/`.*

- **Mechanism (`VarianceAwareDriftGate`, `src/drift_supply/drift.py`):** Computes per-node trailing-window signed location-to-scale ratio `|mean_w(r)| / max(std_w(r), sigma_floor)`, aggregates across nodes with the upper quartile (`q = 0.75`), calibrates on late validation residuals, and monitors via CUSUM (`confirm_window=2, confirm_required=2`).
- **Dev tuning (`seeds 201–205`, `282.6s`):** Froze `window_size=7, threshold_sigma=10.0, allowance_fraction=2.0` (`noise_detect=0/5`, `noise_updates=0.0`, `ab7_detect=5/5`, `none_fa=3/5`).
- **Held-out results (`seeds 301–310`):**
  - **`noise_3x` (targeted failure mode):** Alarms dropped from **`10/10` → `2/10` (`0` premature)**, updates dropped from **`159.0` → `16.3` (−90%)**, MAE unchanged (`2.213` vs. `2.214`).
  - **All 4 structural shifts:** **`10/10` post-shift detection, `0/10` premature, `0/10` missed** (`abrupt_3.0` delay `5.7 ± 0.7`, `abrupt_7.0` `5.2 ± 0.6`, `gradual_7.0` `12.4 ± 2.5`, `correlation_0.62` `29.7 ± 31.6`).
  - **Honest trade-off / negative result:** On **`none` control**, false alarms rose to **`5/10` (`50%`, `18.3` updates)** vs. **`2/10` (`20%`, `15.2` updates)** for `Policy (2-of-3)` because a 7-day sample std occasionally dips low under stationary noise. Consequently, `CUSUM + Policy (2-of-3)` remains the default, while `VarianceAwareDriftGate` is reported as a complementary noise-resistant option and motivated next step (robustified/shrunk denominator).
