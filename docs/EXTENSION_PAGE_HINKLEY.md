# Extension Plan: Page-Hinkley vs. CUSUM Drift Detector

*Written before implementing or running the extension, per Rule 2 & Rule 3.*

## 1. Motivation

The baseline uses a one-sided CUSUM detector calibrated on the late validation errors with a fixed `baseline_mean` and `baseline_std`. A natural alternative from sequential change-point detection is the **Page-Hinkley (PH) test**, which tracks the cumulative deviation of the residual stream from its **running mean** rather than a frozen validation mean:

$$m_t = \frac{1}{t} \sum_{i=1}^{t} e_i, \qquad U_t = \sum_{i=1}^{t} (e_i - m_i - \delta), \qquad M_t = \min_{1 \le i \le t} U_i$$

An alarm is raised when $U_t - M_t > \lambda$.

In our implementation, both detectors consume the exact same standardized mean absolute residual stream $e_t$ from the frozen `graph_gru_frozen` model. For fair scale-free calibration across runs, we parameterize $\delta = \text{allowance\_fraction} \times \sigma_{\text{val}}$ and $\lambda = \text{threshold\_sigma} \times \sigma_{\text{val}}$, where $\sigma_{\text{val}}$ is estimated from the late validation errors (same window as CUSUM).

## 2. Hypothesis (to test, not assume)

- **Primary hypothesis:** On synthetic demand series with a small abrupt or gradual shift, Page-Hinkley may detect changes with a different delay / false-alarm trade-off than CUSUM because it adapts its running mean to slow baseline error levels during stable periods.
- **Secondary hypothesis:** Under a **no-shift control** scenario, a well-calibrated detector should have a low false-alarm rate (ideally 0/5 on final seeds). Both detectors will be evaluated on the exact same frozen-model residual streams so differences come purely from the detection rule.

## 3. Evaluation metrics (predeclared)

For each detector (`cusum`, `page_hinkley`), scenario, and seed:

1. **Detection delay (`first_alarm - shock_at`)**: mean, std, min, max, and detection rate (`detected / 5`).
2. **False-alarm rate on no-shift control runs**: fraction of `none` (no-shift) runs where an alarm fires at any point during the test period `[520, 720)`.
3. **False alarm before known shift**: fraction of shifted runs where `first_alarm < shock_at`.
4. **Behaviour across shift severities**: abrupt shift magnitudes `+1.5`, `+3.0`, `+5.0`, `+7.0`, and gradual shift magnitudes `+3.0`, `+7.0`, plus `noise` (`3.0x`) and `correlation` (`0.62`), and `none` (no shift control).
5. **Downstream test MAE and triggered update count** (on the standard `abrupt`, `gradual`, `noise`, `correlation`, `none` scenarios at frozen settings).

## 4. Strict development / final seed split (no leakage)

- **Development seeds (for tuning Page-Hinkley hyperparameters only):** `101, 102, 103` (disjoint from the final evaluation seeds).
- **Final evaluation seeds (held out, untouched during tuning):** `42, 43, 44, 45, 46` (same 5 seeds used in Task 1).
- CUSUM stays frozen at its existing starter parameters (`threshold_sigma=4.0`, `allowance_fraction=1.0`).
- Page-Hinkley parameters (`delta_sigma`, `lambda_sigma`) will be selected on development seeds `101, 102, 103` using a simple criterion: prefer **0 false alarms** on no-shift control runs, then lowest mean detection delay across small/medium/large abrupt shifts (`+1.5, +3.0, +7.0`). Once chosen, they will be frozen and recorded in this file before running the final seeds `42..46`.

## 5. Frozen settings after development tuning (seeds 101, 102, 103)

Dev tuning (`outputs/detector_comparison/dev_tuning_summary.csv`) produced:

| threshold_sigma | allowance_fraction | abrupt detect rate | abrupt mean delay | abrupt early FA | gradual mean delay | no-shift FA rate |
|---:|---:|---:|---:|---:|---:|---:|
| **4.0** | **1.0** | 1.00 | **0.89** | 0.00 | 9.67 | **0.00** |
| 6.0 | 0.5 | 1.00 | 1.11 | 0.00 | 9.00 | 0.00 |
| 5.0 | 1.0 | 1.00 | 1.22 | 0.00 | 9.67 | 0.00 |
| 6.0 | 1.0 | 1.00 | 1.56 | 0.00 | 10.33 | 0.00 |
| 8.0 | 1.0 | 1.00 | 2.00 | 0.00 | 11.00 | 0.00 |
| 4.0 | 0.5 | 1.00 | 0.78 | 0.00 | 5.00 | 0.67 |
| 5.0 | 0.5 | 1.00 | 1.00 | 0.00 | 6.33 | 0.67 |
| 3.0 | 0.5 | 1.00 | -4.67 | 0.33 | -1.00 | 1.00 |

**Selected and frozen before final evaluation:** `threshold_sigma = 4.0`, `allowance_fraction = 1.0` (0% false alarms on the no-shift control and lowest mean delay among zero-false-alarm settings; also matches CUSUM's existing parameters).

## 6. Final held-out comparison (seeds 42, 43, 44, 45, 46)

Both detectors ran on identical `graph_gru_frozen` residual streams with frozen settings `threshold_sigma = 4.0`, `allowance_fraction = 1.0`. Full results: `outputs/detector_comparison/final_comparison_summary.csv`.

| Scenario | Detector | Detect rate | False-alarm rate | Delay mean ± std (steps) | Mean updates | Test MAE mean ± std |
|---|---|---:|---:|---:|---:|---:|
| `none` (control) | `cusum` | 0.20 (1/5) | **0.20** | — | 0.8 | 0.892 ± 0.009 |
| `none` (control) | `page_hinkley` | 0.20 (1/5) | **0.20** | — | 0.8 | 0.892 ± 0.009 |
| `abrupt_1.5` | `cusum` | 1.00 | 0.00 | 2.8 ± 1.6 | 157.2 | 0.895 ± 0.003 |
| `abrupt_1.5` | `page_hinkley` | 1.00 | 0.00 | 3.0 ± 1.9 | 157.0 | 0.896 ± 0.003 |
| `abrupt_3.0` | `cusum` | 1.00 | 0.00 | 0.4 ± 0.9 | 159.6 | 0.974 ± 0.010 |
| `abrupt_3.0` | `page_hinkley` | 1.00 | 0.00 | 0.4 ± 0.9 | 159.6 | 0.974 ± 0.010 |
| `abrupt_5.0` | `cusum` | 1.00 | 0.00 | 0.0 ± 0.0 | 160.0 | 1.203 ± 0.029 |
| `abrupt_5.0` | `page_hinkley` | 1.00 | 0.00 | 0.0 ± 0.0 | 160.0 | 1.203 ± 0.029 |
| `abrupt_7.0` | `cusum` | 1.00 | 0.00 | 0.0 ± 0.0 | 160.0 | 1.627 ± 0.049 |
| `abrupt_7.0` | `page_hinkley` | 1.00 | 0.00 | 0.0 ± 0.0 | 160.0 | 1.627 ± 0.049 |
| `gradual_3.0` | `cusum` | 1.00 | 0.00 | 16.4 ± 5.1 | 143.6 | 0.964 ± 0.010 |
| `gradual_3.0` | `page_hinkley` | 1.00 | 0.00 | 16.4 ± 5.1 | 143.6 | 0.964 ± 0.010 |
| `gradual_7.0` | `cusum` | 1.00 | 0.00 | 9.6 ± 1.9 | 150.4 | 1.501 ± 0.038 |
| `gradual_7.0` | `page_hinkley` | 1.00 | 0.00 | 9.8 ± 2.3 | 150.2 | 1.502 ± 0.038 |
| `noise_3x` | `cusum` | 1.00 | 0.00 | 0.0 ± 0.0 | 160.0 | 2.212 ± 0.025 |
| `noise_3x` | `page_hinkley` | 1.00 | 0.00 | 0.0 ± 0.0 | 160.0 | 2.212 ± 0.025 |
| `correlation_0.62` | `cusum` | 1.00 | 0.00 | 13.4 ± 21.2 | 146.6 | 0.918 ± 0.008 |
| `correlation_0.62` | `page_hinkley` | 1.00 | 0.00 | 14.2 ± 23.0 | 145.8 | 0.918 ± 0.009 |

## 7. Interpretation (honest result)

- **Page-Hinkley did not beat CUSUM.** On 6 of 9 scenarios both detectors behaved identically; on the remaining 3 (`abrupt_1.5`, `gradual_7.0`, `correlation_0.62`), CUSUM was marginally faster by 0.2–0.8 steps because Page-Hinkley's running mean adjusts slightly upward during pre-alarm residual growth.
- **No-shift control reveals false alarms:** Although `(4.0, 1.0)` had 0/3 false alarms on development seeds `101–103`, both detectors alarmed on **1/5 (20%)** of the held-out no-shift control runs. This confirms the value of disjoint evaluation seeds and a no-shift control.
- **Noise shift still fools both detectors:** Both alarm at step 560 (delay 0) in 5/5 noise runs.
- **Decision:** Keep `cusum` as the default detector, and keep `page_hinkley` available via `detector_type="page_hinkley"` as an audited comparison baseline.
