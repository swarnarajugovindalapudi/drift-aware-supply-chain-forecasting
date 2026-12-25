# Held-Out Synthetic Benchmark Summary (`v0.2.0`)

*All results below are on **SYNTHETIC** data only (not real supply-chain validation).*

- **Held-out seeds:** `[301, 302, 303, 304, 305, 306, 307, 308, 309, 310]` (`n = 10`)
- **Epochs:** `15` (CPU, `torch 2.16.0+cpu`, `python 3.12.10`)
- **Frozen policy:** `{'detector_type': 'cusum', 'threshold_sigma': 4.0, 'allowance_fraction': 1.0, 'policy_mode': 'latch', 'confirm_window': 3, 'confirm_required': 2, 'cooldown_steps': 0}`
- **Wall-clock time:** `524.3s`

## Test MAE (mean ± std across seeds)

| Method | none | abrupt_3.0 | abrupt_7.0 | gradual_7.0 | noise_3x | correlation_0.62 |
|---|---:|---:|---:|---:|---:|---:|
| `last_value` | 1.951 ± 0.066 | 1.953 ± 0.065 | 1.959 ± 0.065 | 1.952 ± 0.066 | 3.392 ± 0.047 | 1.959 ± 0.078 |
| `seasonal_naive_7` | 1.135 ± 0.017 | 1.164 ± 0.019 | 1.219 ± 0.020 | 1.165 ± 0.017 | 2.927 ± 0.046 | 1.202 ± 0.020 |
| `ridge_ar` | 0.901 ± 0.015 | 1.541 ± 0.090 | 2.707 ± 0.142 | 2.403 ± 0.124 | 2.245 ± 0.036 | 0.995 ± 0.033 |
| `temporal_gru_frozen` | 0.901 ± 0.015 | 1.690 ± 0.086 | 3.104 ± 0.113 | 2.732 ± 0.102 | 2.215 ± 0.040 | 1.038 ± 0.033 |
| `graph_gru_frozen` | 0.900 ± 0.014 | 1.643 ± 0.081 | 2.984 ± 0.128 | 2.631 ± 0.111 | 2.213 ± 0.039 | 1.021 ± 0.031 |
| `graph_gru_always_adapter` | 0.854 ± 0.012 | 0.973 ± 0.019 | 1.585 ± 0.076 | 1.455 ± 0.063 | 2.209 ± 0.035 | 0.908 ± 0.015 |
| `graph_gru_cusum_triggered` | 0.890 ± 0.027 | 0.981 ± 0.022 | 1.590 ± 0.076 | 1.470 ± 0.061 | 2.213 ± 0.036 | 0.920 ± 0.018 |
| `graph_gru_ph_triggered` | 0.890 ± 0.027 | 0.981 ± 0.022 | 1.590 ± 0.076 | 1.472 ± 0.061 | 2.213 ± 0.036 | 0.923 ± 0.020 |
| `graph_gru_policy_triggered` | 0.895 ± 0.018 | 0.986 ± 0.021 | 1.599 ± 0.077 | 1.475 ± 0.062 | 2.214 ± 0.035 | 0.922 ± 0.015 |
| `graph_gru_var_aware_triggered` | 0.896 ± 0.017 | 1.005 ± 0.023 | 1.635 ± 0.076 | 1.480 ± 0.063 | 2.213 ± 0.039 | 0.935 ± 0.027 |

## Adaptive Policies: False Alarms, Post-Shift Delay, and Update Cost

*`Delay` reports **nonnegative post-shift detection delay** only over valid post-shift detections (`delay_n / n_seeds`). Premature pre-shift alarms from latching detectors are excluded from `Delay` and counted separately under `Premature / FA` and `Missed`.*

| Scenario | Policy | Post-shift detect | Premature / FA rate | Missed | Post-shift delay (mean ± std, n) | Updates (/200) | Recovered |
|---|---|---:|---:|---:|---:|---:|---:|
| `none` | `Always` | 0.00 | 0.00 | — | — | 200.0 (100.0%) | — |
| `none` | `CUSUM` | 0.00 | 0.30 | — | — | 35.2 (17.6%) | — |
| `none` | `Page-Hinkley` | 0.00 | 0.30 | — | — | 35.1 (17.5%) | — |
| `none` | `Policy (2/3)` | 0.00 | 0.20 | — | — | 15.2 (7.6%) | — |
| `none` | `Var-Aware` | 0.00 | 0.50 | — | — | 18.3 (9.2%) | — |
| `abrupt_3.0` | `Always` | 0.00 | 0.00 | — | — | 200.0 (100.0%) | 10/10 |
| `abrupt_3.0` | `CUSUM` | 0.90 | 0.10 | 1/10 | 0.6 ± 0.5 (n=9) | 163.3 (81.7%) | 10/10 |
| `abrupt_3.0` | `Page-Hinkley` | 0.90 | 0.10 | 1/10 | 0.6 ± 0.5 (n=9) | 163.3 (81.7%) | 10/10 |
| `abrupt_3.0` | `Policy (2/3)` | 1.00 | 0.00 | 0/10 | 1.5 ± 0.5 (n=10) | 158.5 (79.3%) | 10/10 |
| `abrupt_3.0` | `Var-Aware` | 1.00 | 0.00 | 0/10 | 5.7 ± 0.7 (n=10) | 154.3 (77.1%) | 10/10 |
| `abrupt_7.0` | `Always` | 0.00 | 0.00 | — | — | 200.0 (100.0%) | 0/10 |
| `abrupt_7.0` | `CUSUM` | 0.90 | 0.10 | 1/10 | 0.0 ± 0.0 (n=9) | 163.8 (81.9%) | 0/10 |
| `abrupt_7.0` | `Page-Hinkley` | 0.90 | 0.10 | 1/10 | 0.0 ± 0.0 (n=9) | 163.8 (81.9%) | 0/10 |
| `abrupt_7.0` | `Policy (2/3)` | 1.00 | 0.00 | 0/10 | 1.0 ± 0.0 (n=10) | 159.0 (79.5%) | 0/10 |
| `abrupt_7.0` | `Var-Aware` | 1.00 | 0.00 | 0/10 | 5.2 ± 0.6 (n=10) | 154.8 (77.4%) | 0/10 |
| `gradual_7.0` | `Always` | 0.00 | 0.00 | — | — | 200.0 (100.0%) | 10/10 |
| `gradual_7.0` | `CUSUM` | 0.90 | 0.10 | 1/10 | 9.1 ± 2.8 (n=9) | 155.6 (77.8%) | 9/10 |
| `gradual_7.0` | `Page-Hinkley` | 0.90 | 0.10 | 1/10 | 9.9 ± 3.1 (n=9) | 154.9 (77.5%) | 9/10 |
| `gradual_7.0` | `Policy (2/3)` | 1.00 | 0.00 | 0/10 | 10.0 ± 3.0 (n=10) | 150.0 (75.0%) | 8/10 |
| `gradual_7.0` | `Var-Aware` | 1.00 | 0.00 | 0/10 | 12.4 ± 2.5 (n=10) | 147.6 (73.8%) | 8/10 |
| `noise_3x` | `Always` | 0.00 | 0.00 | — | — | 200.0 (100.0%) | 0/10 |
| `noise_3x` | `CUSUM` | 0.90 | 0.10 | 1/10 | 0.0 ± 0.0 (n=9) | 163.8 (81.9%) | 0/10 |
| `noise_3x` | `Page-Hinkley` | 0.90 | 0.10 | 1/10 | 0.0 ± 0.0 (n=9) | 163.8 (81.9%) | 0/10 |
| `noise_3x` | `Policy (2/3)` | 1.00 | 0.00 | 0/10 | 1.0 ± 0.0 (n=10) | 159.0 (79.5%) | 0/10 |
| `noise_3x` | `Var-Aware` | 0.20 | 0.00 | 8/10 | 78.5 ± 94.0 (n=2) | 16.3 (8.1%) | 0/10 |
| `correlation_0.62` | `Always` | 0.00 | 0.00 | — | — | 200.0 (100.0%) | 10/10 |
| `correlation_0.62` | `CUSUM` | 0.90 | 0.10 | 1/10 | 9.3 ± 6.9 (n=9) | 155.4 (77.7%) | 10/10 |
| `correlation_0.62` | `Page-Hinkley` | 0.90 | 0.10 | 1/10 | 14.3 ± 17.1 (n=9) | 150.9 (75.4%) | 10/10 |
| `correlation_0.62` | `Policy (2/3)` | 1.00 | 0.00 | 0/10 | 9.7 ± 6.8 (n=10) | 150.3 (75.1%) | 10/10 |
| `correlation_0.62` | `Var-Aware` | 1.00 | 0.00 | 0/10 | 29.7 ± 31.6 (n=10) | 130.3 (65.1%) | 10/10 |
