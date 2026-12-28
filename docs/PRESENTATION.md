# Supervisor Presentation: Drift-Aware Online Supply-Chain Demand Forecasting

*8-slide deck + timed 5-minute speaking script · IIT Roorkee Research Internship (Supervisor: Prof. Ramesh Anbanandam) · All quantitative results are from **SYNTHETIC** data (`results/final-benchmark-v0.3/`, seeds `301–310`). Real-data validation on SupplyGraph remains blocked/pending.*

---

## Slide 1 — Title & Research Question *(0:00–0:30)*

**Drift-Aware Online Learning for Supply-Chain Demand Forecasting with Graph Neural Networks**

- **Research question:** Under controlled shifts in supply-chain demand, can a residual-triggered online calibration policy maintain next-step forecasting accuracy while using fewer updates than always-on adaptation, without excessive false alarms when no drift occurs?
- **Scope:** Controlled synthetic benchmark (`T=720`, `N=24`, 10 baselines, 6 shift scenarios, 10 held-out seeds). **Not** an industrial production claim.

> **Speaker notes (30s):** Introduce the motivation — retraining neural networks daily is costly, while frozen models fail when demand shifts. State the exact research question and note upfront that all quantitative results today are synthetic, with SupplyGraph remaining inspection-only.

---

## Slide 2 — Architecture: Graph-GRU + Frozen Backbone + Affine Adapter *(0:30–1:10)*

```mermaid
flowchart LR
    X["Past demand (t-14..t-1)"] --> G["One-hop graph avg (A·X)"]
    X --> M["Shared per-node GRU (4,001 params, FROZEN)"]
    G --> M
    M --> B["Base forecast y_hat_base[t]"]
    B --> AD["Per-node affine head (48 params: scale*y + bias)"]
    AD --> P["Forecast y_hat[t] (recorded BEFORE target)"]
    P --> R["Reveal y[t] -> residual e[t]"]
    R --> D["Drift detector / policy (CUSUM, PH, 2/3, Var-Aware)"]
    D -->|"Only if permitted"| AD
```

- **Not** a reproduction of SG-Net / FSNet / OneNet / CGLM.
- Base neural weights stay **frozen**; online adaptation updates only 2 clipped scalars per node (`scale ∈ [0.5, 1.5]`, `bias ∈ [-2.5, 2.5]`).

> **Speaker notes (40s):** Walk left to right. Emphasize that predictions are recorded *before* target `y[t]` is revealed, and that online adaptation only touches the 48-parameter affine head — not the 4,001-parameter GRU.

---

## Slide 3 — Chronological Protocol & Leakage Prevention *(1:10–1:45)*

```mermaid
flowchart LR
    TR["Train [14, 400): fit scaler, Ridge AR, GRUs"] --> VA["Val [400, 520): model selection & last-60 detector calibration"]
    VA --> TE["Test [520, 720): causal predict -> reveal -> detect -> update"]
```

- **Disjoint seeds:** Old experiments (`101–103`, `42–46`) never reused. New dev tuning: **`201–205`**. Held-out final: **`301–310`**.
- **Shift index (`t = 560`):** Never passed to models or detectors (evaluation/plotting only).
- **Corrected delay semantics (`score_alarm_outcome`):** Premature latched alarms are reported as `Premature` + `Missed` (`delay = NaN`), never as negative delays.

> **Speaker notes (35s):** Highlight strict chronological ordering, train-only standardization, and disjoint dev/held-out seeds. Mention the detection-delay fix that separates premature alarms from valid nonnegative post-shift delays.

---

## Slide 4 — Primary 10-Baseline Benchmark (SYNTHETIC, Seeds `301–310`) *(1:45–2:40)*

Source: `results/final-benchmark-v0.3/aggregate_summary.csv` (`epochs=15`, `524.3s` CPU).

| Method | `none` | `abrupt_3.0` | `abrupt_7.0` | `gradual_7.0` | `noise_3x` | `corr_0.62` |
|---|---:|---:|---:|---:|---:|---:|
| `last_value` | 1.951 | 1.953 | 1.959 | 1.952 | 3.392 | 1.959 |
| `seasonal_naive_7` | 1.135 | 1.164 | **1.219** | **1.165** | 2.927 | 1.202 |
| `ridge_ar` (train-only) | 0.901 | 1.541 | 2.707 | 2.403 | 2.245 | 0.995 |
| `temporal_gru_frozen` | 0.901 | 1.690 | 3.104 | 2.732 | 2.215 | 1.038 |
| `graph_gru_frozen` | 0.900 | 1.643 | 2.984 | 2.631 | 2.213 | 1.021 |
| `graph_gru_always_adapter` | **0.854** | **0.973** | 1.585 | 1.455 | **2.209** | **0.908** |
| `CUSUM (1/1)` | 0.890 | 0.981 | 1.590 | 1.470 | 2.213 | 0.920 |
| `Page-Hinkley (1/1)` | 0.890 | 0.981 | 1.590 | 1.472 | 2.213 | 0.923 |
| `Policy (2-of-3)` | 0.895 | 0.986 | 1.599 | 1.475 | 2.214 | 0.922 |
| `Var-Aware gate` | 0.896 | 1.005 | 1.635 | 1.480 | 2.213 | 0.935 |

- Embed: `docs/images/benchmark_mae_bars.png`

> **Speaker notes (55s):** Point out three key numbers: (1) Online adaptation cuts `abrupt_7.0` MAE nearly in half (`2.984 → 1.585–1.635`). (2) `graph_gru_frozen` beats `temporal_gru_frozen` in `10/10` seeds on all 4 structural shifts. (3) Honest surprise: `seasonal_naive_7` (`1.219`) beats all GRUs on `abrupt_7.0`, and `ridge_ar` beats `graph_gru_frozen` on 4/5 shifted scenarios.

---

## Slide 5 — Forecast & Residual Monitoring Example *(2:40–3:15)*

- Embed: `docs/images/benchmark_forecast_abrupt.png` and `docs/images/benchmark_detector_signal.png`
- On `abrupt_7.0` (seed `301`): shift occurs at day `560`; 2-of-3 Policy confirms at day `561` (`delay = 1.0`, `159/200` updates).
- On `none` control: 2-of-3 Policy reduces false alarms from `3/10` (`35.2` updates) to `2/10` (`15.2` updates, **−57%**) and eliminates premature alarms on all 5 shifted scenarios (`0/10` vs. `1/10`).

> **Speaker notes (35s):** Show the live Streamlit **Forecasting demo** and **Drift detection** tabs. Point out the gap between true shift (`560`) and confirmed alarm (`561`), and explain why **alarm ≠ update ≠ improvement**.

---

## Slide 6 — Research Extension: Variance-Aware Drift Gate *(3:15–3:55)*

- **Motivation:** Standard absolute-error detectors fire `10/10` on `noise_3x` (zero-mean variance inflation) with no MAE benefit.
- **Mechanism (`VarianceAwareDriftGate`):** Trailing 7-day signed location-to-scale ratio `|mean_w(r)| / max(std_w(r), sigma_floor)` across nodes (`q75`), calibrated on validation residuals (`th=10.0, al=2.0`, 2-of-2 vote).
- **Held-out result (`301–310`):**
  - **`noise_3x`:** Alarms dropped from **`10/10` → `2/10`**, updates dropped from **`159.0` → `16.3` (−90%!)**, MAE unchanged (`2.213` vs. `2.214`).
  - **All 4 structural shifts:** **`10/10` detected, `0/10` premature, `0/10` missed** (delay `+4.2` steps on `abrupt_7.0`, `+2.4` on `gradual_7.0`).
  - **Trade-off / negative result:** **`none` false alarms rose to `5/10`** (vs. `2/10` for 2-of-3 Policy) due to noisy 7-day denominator dips.

> **Speaker notes (40s):** Present this as a textbook ablation: the variance-aware gate *dramatically* solved the noise-shift problem (`−90%` updates), kept `100%` detection on all real shifts, **but** increased stationary false alarms (`5/10`). That's why we keep `CUSUM + 2-of-3` as default rather than overclaiming a universal win.

---

## Slide 7 — Negative Results & Real-Data Limitations *(3:55–4:30)*

- **Synthetic-only evidence:** Fixed undirected ring-plus-cluster graph; smooth Gaussian demand.
- **SupplyGraph (`LGPL-2.1`) remains inspection-only:**
  - `Nodes.csv`: `41` rows, only `40` unique IDs (`POP001L12P` duplicated).
  - `Sales Order.csv`: two **non-identical** series (`POP001L12P` vs. `POP001L12P.1`).
  - `EdgesIndex`: spans only `0..39` (`40` nodes). Upstream `code.ipynb` provides no disambiguation.
  - Physical units for `Unit/` vs. `Weight/` are undocumented; `46.1%` daily values are zero.
- **Other honest negatives:** Always-on slightly beats triggered (`0.004–0.020` MAE on shifted runs); `0/10` recovered under `abrupt_7.0` (`1.25×` rolling-MAE criterion); strong simple baselines remain competitive.

> **Speaker notes (35s):** Be transparent — the synthetic pipeline is complete and reproducible, while real-data validation is blocked by an unresolved upstream schema mismatch that we refused to guess around.

---

## Slide 8 — Next Steps & Live Links *(4:30–5:00)*

1. **Robustify variance-aware denominator** (e.g., MAD or validation-shrunk scale) to cut `none` false alarms from `5/10` to `≤ 1/10` while keeping `noise_3x` suppression.
2. **Real-data validation:** Resolve SupplyGraph `POP001L12P` / units upstream, or adopt a longer, clearly documented public graph time-series dataset.
3. **Stronger online baselines & horizons:** Compare against verified implementations of FSNet, OneNet, CGLM, and multi-step forecasting.

- **GitHub:** https://github.com/swarnarajugovindalapudi/Drift-Triggered-Adaptive-Demand-Forecasting-for-Supply-Chains-Using-Graph-Neural-Networks
- **Live Streamlit showcase:** https://drift-aware-supply-chain-forecasting-ydygky35qfcsqwkkmrf8z8.streamlit.app/
- **Tracked artifacts:** `results/final-benchmark-v0.3/`, `docs/REPORT.md`, `docs/BENCHMARK_SUMMARY.md`, `docs/EXPERIMENT_PROTOCOL.md`

> **Speaker notes (30s):** Summarize what is finished (reproducible synthetic pipeline, 10-baseline benchmark, variance-aware ablation, CI, Streamlit showcase) vs. pending (real-data validation), and invite supervisor feedback on the next step.
