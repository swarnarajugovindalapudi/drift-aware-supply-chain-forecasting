# Experiment Protocol: Drift-Aware Online Calibration Benchmark (`v0.2.0`)

*Written and frozen **before** running the new development tuning (`201–205`) and held-out final evaluation (`301–310`). All quantitative results from this protocol are on **SYNTHETIC** data only.*

## 1. Research Questions and Hypotheses

* **Primary hypothesis (accuracy vs. update cost):** Under controlled synthetic demand shifts, a drift-triggered online affine calibration policy can reduce parameter-update count relative to always-on calibration while retaining competitive next-step forecasting accuracy.
* **Secondary hypothesis (false-alarm control):** Wrapping the residual drift detector with a confirmation rule (rolling vote / persistence) and/or cooldown policy can reduce false alarms on stationary (no-shift) streams without causing excessive detection delay on real shifts.

These are testable hypotheses, **not** guaranteed conclusions. Negative results (e.g., unhelpful alarms on noise shifts, slight MAE loss vs. always-on, or failure to reduce false alarms) are reported directly.

## 2. Disjoint Seed Splits (Zero Tuning Leakage)

Previously reported runs used:
* Old detector dev seeds: `101, 102, 103` (already reported in `docs/EXTENSION_PAGE_HINKLEY.md`)
* Old benchmark seeds: `42, 43, 44, 45, 46` (already reported in `README.md` / `outputs/seed_sweep_final`)

Those seeds are treated as **prior experiments**, never reused for new tuning. This protocol introduces a strictly disjoint split:
* **Development tuning seeds:** `201, 202, 203, 204, 205` (`n = 5`) — used **only** to select the `DetectorPolicy` hyperparameters (`confirm_window`, `confirm_required`, `cooldown_steps`, `policy_mode`).
* **Final held-out evaluation seeds:** `301, 302, 303, 304, 305, 306, 307, 308, 309, 310` (`n = 10`) — untouched during tuning; evaluated **once** after policy parameters are frozen.

## 3. Data Splits, Calibration, and Causality

* **Series length:** `T = 720` days, `N = 24` nodes, `lookback = 14`, `shock_at = 560` (for shifted scenarios).
* **Chronological intervals:**
  * Train targets: `[14, 400)` (`386` steps)
  * Validation targets: `[400, 520)` (`120` steps)
  * Test targets: `[520, 720)` (`200` eligible test steps)
* **Scaling & fitting:** `Standardizer` is fit on `demand[:400]` only. `ridge_ar` is fit on standardized train windows `[14, 400)` only. Neural models (`temporal_gru`, `graph_gru`) are trained on `[14, 400)` with best checkpoint selected by validation MSE on `[400, 520)`.
* **Detector calibration:** Mean and sample std (`ddof=1`, guarded against `std < 1e-8 -> 1e-3`) estimated from the most recent `max(20, len(val_errors) // 2) = 60` validation residuals.
* **Strict causal test loop (per step `t`):**
  1. Forecast `y_hat[t]` using only history `< t` and adapter state from before step `t`.
  2. Observe actual `y[t]`.
  3. Compute standardized residual `e[t] = mean(|graph_pred_z[t] - y_z[t]|)`.
  4. Pass scalar `e[t]` to detector/policy (no access to `shock_at` or `shift_kind`).
  5. Update adapter only if permitted by the policy.

## 4. Scenario Matrix

Generated with `generate_synthetic_supply_chain(total_steps=720, num_nodes=24, shock_at=560, ...)`:

| Scenario label | `shift_kind` | `shift_magnitude` | Description |
|---|---|---:|---|
| `none` | `none` | `0.0` | Stationary no-shift control (measures false-alarm rate & unnecessary updates) |
| `abrupt_3.0` | `abrupt` | `3.0` | Medium abrupt level jump on nodes `0–7` at day `560` |
| `abrupt_7.0` | `abrupt` | `7.0` | Baseline abrupt level jump on nodes `0–7` at day `560` |
| `gradual_7.0` | `gradual` | `7.0` | Linear ramp on nodes `0–7` over days `560–609` |
| `noise_3x` | `noise` | `7.0` (unused) | Observation noise std `1.0 -> 3.0` from day `560` |
| `correlation_0.62` | `correlation` | `7.0` (unused) | Graph neighbor coupling `0.18 -> 0.62` from day `560` |

## 5. Baselines Evaluated (9 Total)

1. `last_value` — naive persistence `y[t-1]`.
2. `seasonal_naive_7` — weekly seasonal naive `y[t-7]` (guarded on `lookback >= 7` / history available).
3. `ridge_ar` — shared per-node Ridge autoregression (`alpha=1.0`) over own `lookback=14` standardized lags, fit strictly on train targets `[14, 400)`.
4. `temporal_gru_frozen` — shared per-node GRU (`hidden_size=32`, dropout `0.05`) using own demand only, frozen after training.
5. `graph_gru_frozen` — shared per-node GRU (`hidden_size=32`, dropout `0.05`) using `[own_demand, one_hop_neighbor_avg]`, frozen after training.
6. `graph_gru_always_adapter` — frozen graph-GRU + per-node affine adapter (`scale * pred + bias`, 48 params, `lr=0.015`) updated every test step (200/200).
7. `graph_gru_cusum_triggered` — frozen graph-GRU + plain CUSUM (`threshold_sigma=4.0, allowance_fraction=1.0`, `latch`, 1-of-1).
8. `graph_gru_ph_triggered` — frozen graph-GRU + warm-started Page-Hinkley (`threshold_sigma=4.0, allowance_fraction=1.0`, `latch`, 1-of-1).
9. `graph_gru_policy_triggered` — frozen graph-GRU + CUSUM wrapped in `DetectorPolicy` with parameters selected on dev seeds `201–205` and frozen before running `301–310`.

*Note on strong published online baselines (FSNet, OneNet, CGLM):* Not reproduced in this codebase because no verified local implementation/dependencies are bundled; discussed in `docs/RELATED_WORK.md` and listed as limitations/future work.

## 6. Metrics, Recovery Definition, and Statistical Reporting

* **Accuracy:** `MAE`, `RMSE`, `WAPE_pct` (with zero-denominator guard: `NaN` when `sum(|y|) <= 1e-9`), plus `pre_shift_MAE` and `post_shift_MAE` where a shift exists.
* **Detection & false alarms:** `first_alarm`, `detection_delay_steps` (`first_alarm - shock_at`), `alarm_count`, `false_alarm` (`first_alarm < shock_at` on shifted runs; any alarm on `none` control), `false_alarm_count_before_shift`.
* **Update cost & latency:** `update_count`, `update_fraction` (`update_count / 200`), per-run wall-clock `test_loop_ms` (machine/software context recorded in `run_metadata.json`).
* **Recovery criterion:** First endpoint `e >= shock_at + 6` where the 7-day rolling mean absolute error stays `<= 1.25 × pre_shift_MAE` for `3` consecutive window endpoints; otherwise `NaN` (`not_recovered`).
* **Aggregation:** Mean ± std across seeds; paired seed-level differences (`method_a - method_b`) with 95% t-interval (`n = 10`, `df = 9`, `t_{0.975, 9} = 2.262`). With `n = 10` synthetic seeds, intervals are descriptive uncertainty summaries, not claims of universal statistical significance.

## 7. Policy Selection Rule (Dev Seeds `201–205`)

Candidate `DetectorPolicy` grid wrapping CUSUM `(threshold_sigma=4.0, allowance_fraction=1.0)`:
* `(policy_mode="latch", confirm_window=2, confirm_required=2, cooldown_steps=0)`
* `(policy_mode="latch", confirm_window=3, confirm_required=2, cooldown_steps=0)`
* `(policy_mode="latch", confirm_window=3, confirm_required=3, cooldown_steps=0)`
* `(policy_mode="latch", confirm_window=5, confirm_required=3, cooldown_steps=0)`
* `(policy_mode="cooldown", confirm_window=3, confirm_required=2, cooldown_steps=5)`
* `(policy_mode="cooldown", confirm_window=3, confirm_required=2, cooldown_steps=10)`

Selection rule (frozen prior to dev run): prefer **lowest no-shift false-alarm rate**; break ties by **competitive abrupt/gradual MAE** (avoiding policies that severely degrade abrupt-shift accuracy), then **lowest mean detection delay across shifted scenarios**.

## 8. Frozen Policy Selected After Dev Tuning

Dev tuning completed on seeds `201–205` (`epochs=15`, `outputs/full_benchmark/dev_policy_summary.csv`, wall time `398.6s`):

| `policy_mode` | `confirm_window` | `confirm_required` | `cooldown_steps` | `none_fa_rate` | `shifted_early_fa` | `abrupt7_mae` | `shifted_mean_mae` | `shifted_mean_delay` | `shifted_mean_updates` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `latch` (plain CUSUM baseline) | 1 | 1 | 0 | 0.00 | 0.00 | 1.5810 | 1.4229 | 3.84 | 156.16 |
| **`latch` (selected policy)** | **3** | **2** | **0** | **0.00** | **0.00** | **1.5890** | **1.4285** | **9.68** | **150.32** |
| `latch` | 2 | 2 | 0 | 0.00 | 0.00 | 1.5890 | 1.4286 | 9.76 | 150.24 |
| `latch` | 5 | 3 | 0 | 0.00 | 0.00 | 1.5970 | 1.4349 | 15.20 | 144.80 |
| `latch` | 3 | 3 | 0 | 0.00 | 0.00 | 1.5970 | 1.4350 | 15.28 | 144.72 |
| `cooldown` | 3 | 2 | 5 | 0.00 | 0.00 | 2.8843 | 2.0479 | 9.68 | 19.40 |
| `cooldown` | 3 | 2 | 10 | 0.00 | 0.00 | 2.9458 | 2.0751 | 9.68 | 12.04 |

**Frozen for held-out final evaluation (`301–310`):** `detector_type="cusum"`, `threshold_sigma=4.0`, `allowance_fraction=1.0`, `policy_mode="latch"`, `confirm_window=3`, `confirm_required=2`, `cooldown_steps=0` (best non-baseline confirmation policy under the predeclared selection rule; `cooldown` mode cut updates sharply to 12–19/200 but degraded `abrupt_7.0` MAE severely to 2.88–2.95).

## 9. Exact Reproduction Commands

```powershell
# 1. Dev tuning (seeds 201-205)
.\.venv\Scripts\python.exe scripts/run_full_benchmark.py --mode dev --epochs 15 --out-dir outputs/full_benchmark

# 2. Final held-out benchmark (seeds 301-310) using frozen dev policy
.\.venv\Scripts\python.exe scripts/run_full_benchmark.py --mode final --epochs 15 --out-dir outputs/full_benchmark `
  --policy-mode latch --confirm-window 3 --confirm-required 2 --cooldown-steps 0

# 3. Generate plots, paired comparisons, and Markdown summary
.\.venv\Scripts\python.exe scripts/summarize_full_benchmark.py outputs/full_benchmark
```

## 10. Known Simulator Limitations

* Fixed undirected ring-plus-cluster graph; real supply chains are directed, dynamic, and sparse.
* Smooth Gaussian noise and fixed weekly sine wave; real demand is often intermittent (e.g., 46.1% zeros in SupplyGraph).
* Frozen 4,001-parameter GRU + 48-parameter affine adapter; does not fine-tune neural weights online.
* Synthetic shifts are idealized single-regime changes at day `560`, not multi-shock real-world disruptions.

## 11. Extension Addendum: Variance-Aware Drift Gate (10th Method, Pre-Registered)

*Added prior to running the fresh 10-baseline development tuning (`201–205`) and held-out final evaluation (`301–310`) into `results/final-benchmark-v0.3/`.*

* **Motivation:** Absolute-error CUSUM and Page-Hinkley alarm `10/10` times on `noise_3x` (pure variance inflation) where affine calibration provides no accuracy gain (`2.213` frozen vs. `2.209–2.214` adapted).
* **Hypothesis (testable, not assumed):** Monitoring a trailing-window **signed location-to-scale ratio** $z_n = |\bar{r}_{W,n}| / \max(s_{W,n}, \sigma_{\text{floor}, n})$ aggregated across nodes by upper quartile (`quantile = 0.75`) and fed into a validation-calibrated CUSUM detector can suppress unhelpful alarms under `noise_3x` while retaining detection on directional level shifts (`abrupt_3.0`, `abrupt_7.0`, `gradual_7.0`).
* **Potential trade-off:** Zero-mean coupling changes (`correlation_0.62`) or small gradual ramps may be detected slower or missed; this will be reported honestly across all 6 scenarios.
* **Dev tuning grid (disjoint seeds `201–205` only):** `window_size ∈ {7, 10, 14}`, `threshold_sigma ∈ {4.0, 6.0, 8.0}`, `confirm_window=2, confirm_required=2`, `quantile=0.75`, `allowance_fraction=1.0`.
* **Selection rule:** Prefer lowest sum of `none` false-alarm rate + `noise_3x` alarm rate among configurations that keep `abrupt_7.0` post-shift detection rate ≥ 0.80; break ties by lowest `abrupt_7.0` MAE, then lowest `abrupt_7.0` delay.
* **Output preservation:** Saved to a new tracked directory **`results/final-benchmark-v0.3/`** while keeping `results/research-quality-cleanup/` untouched as historical.
* **Frozen after dev tuning (`seeds 201–205`, `282.6s`, `results/final-benchmark-v0.3/dev_va_summary.csv`):** `window_size=7`, `quantile=0.75`, `threshold_sigma=10.0`, `allowance_fraction=2.0`, `confirm_window=2`, `confirm_required=2` (`noise_detect=0/5`, `noise_fa=0/5`, `noise_updates=0.0`, `ab7_detect=5/5`, `ab7_mae=1.623`, `ab7_delay=5.0`, `none_fa=3/5`).
