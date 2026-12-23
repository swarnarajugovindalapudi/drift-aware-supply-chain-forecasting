# Research Plan: Drift-Aware Online Supply-Chain Forecasting

## 1. Working title

**Drift-Aware Online Learning for Supply-Chain Demand Forecasting with Graph Neural Networks**

## 2. Research question

Under controlled post-deployment demand shifts, can a lightweight residual-triggered adapter reduce forecasting error after drift while performing fewer parameter updates than always-on adaptation and preserving pre-shift accuracy?

## 3. Motivation and literature alignment

- **SG-Net (2026):** evaluates relation-aware spatiotemporal modelling for one-day-ahead supply-chain tasks, while stating that long-horizon warnings, empirical scalability, interpretability validation, and cross-domain generalisation are not established.
- **CGLM (2025):** studies multistream concept drift and adaptive graph updates; its future work includes more complex drift, changing numbers of streams, weak shared attributes, and noise.
- **Test-Time Adaptation for Graph Learning survey (IJCAI 2026):** describes challenges around distribution shifts, noisy adaptation signals, theoretical/robustness concerns, explainability, and scalability.
- **Dynamic-graph benchmark survey (2024):** motivates strict, reproducible comparisons and thoughtful baseline selection.

The candidate contribution is not a claim to invent concept drift detection or graph test-time adaptation. It is a problem-specific investigation of safe online adaptation for continuous-valued supply-chain demand forecasting, including leakage-safe evaluation and accuracy/computation trade-offs.

## 4. Hypotheses to test

- H1: A graph-temporal model will outperform a temporal-only baseline on at least some graph-correlated synthetic scenarios.
- H2: Under abrupt or gradual drift, an online correction adapter can reduce post-shift error relative to a frozen graph-temporal model.
- H3: Drift-triggered adaptation can approach the post-shift accuracy of always-on correction while using fewer updates.
- H4: Threshold, allowance, window length, and shift severity affect the delay/false-alarm/accuracy trade-off.

These are hypotheses, not assumed outcomes.

## 5. Experimental matrix

| Dimension | Values | Notes |
|---|---|---|
| Model | Last value, temporal GRU, graph-temporal GRU | Same target horizons and chronological split |
| Adaptation | Frozen, always-update affine adapter, drift-triggered adapter | Main comparison |
| Drift | Abrupt level, gradual level, increased noise, changed neighbor coupling | Synthetic stress tests; disclose clearly |
| Seeds | At least 5 for the internship report | More seeds if compute permits |
| Metrics | MAE, RMSE, WAPE, detection delay, false alarms, update count, runtime | Report means and standard deviations |
| Ablations | Graph off, detector off, threshold, allowance, adapter LR, lookback | Tune on validation/development scenarios |

## 6. Data split and leakage rules

For a series with T time steps and lookback L:

- Training target times: `[L, train_end)`.
- Validation target times: `[train_end, val_end)`.
- Test target times: `[val_end, T)`.
- Standardization statistics are fit only on the training interval.
- Forecast at t consumes rows before t; target y[t] is used for detector/update only after the forecast is recorded.
- The synthetic shift index is not an input to the model or detector. It is used only for plot annotations and synthetic evaluation metrics.
- Thresholds and hyperparameters are not selected by repeatedly reviewing final-test outcomes.

## 7. Primary baseline implementation

The starter uses a shared GRU for per-node sequences. The graph version concatenates each node's own standardized demand history with its one-hop row-normalized adjacency-weighted signal. The base network stays frozen online. A node-wise affine adapter maps `p_i` to `s_i p_i + b_i`; after an actual target arrives, its two scalars are updated by one clipped squared-error gradient step. The drift detector is a CUSUM-style monitor over the frozen graph model's standardized per-time-step MAE, calibrated on a recent tail of validation residuals.

This is an intentionally simple mechanism for experimentation. It does not reproduce the full SG-Net architecture or claim causal understanding of operational disruptions.

## 8. Success criteria

A successful internship result is not defined solely as beating all baselines. It should include:

1. Reproducible code and saved outputs.
2. A justified chronology-safe split and no future-target leakage.
3. Multiple seeds and shift severities.
4. Quantification of performance, detector delay/false alarms, and compute/update cost.
5. Clear cases where adaptation helps and cases where it does not.
6. A verified real-data experiment where possible, or an explicit statement that the results are synthetic-only.
7. A transparent demo and research report.

## 9. Staged extensions

Only after Stage 1 is stable should you add one extension at a time:

1. Compare CUSUM with Page-Hinkley or ADWIN-style detectors.
2. Adapt the final neural layer rather than only affine calibration.
3. Add per-node or per-group detectors, with multiple-testing/false alarm considerations.
4. Allow graph edges to evolve over time or preserve supplier-to-buyer direction.
5. Evaluate longer forecast horizons and multi-target forecasting.
6. Study explanations or identify which nodes/relations contribute to forecast degradation.
7. Add uncertainty estimates and evaluate calibration under drift.

## 10. Supervisor discussion prompts

- Is sales-order prediction the preferred target given the lab's research focus?
- Can the supervisor help confirm SupplyGraph target/edge semantics and allowable preprocessing?
- Should the central research novelty be detection delay/false alarms, parameter-efficient adaptation, or the accuracy-computation trade-off?
- How much time is available, and what must be demonstrated at the internship midpoint?
- Is there access to GPU, institutional compute, or domain data?

## 11. Core references

- Salamai, A. A., & Zogaan, W. A. (2026). *SG-Net: A Spatiotemporal Graph Neural Network for Next-Step Supply-Chain Risk Monitoring via Demand Forecasting, Anomaly Detection, and Product-Relation Classification*. Electronics, 15, 4572.
- Zhou, M., & Lu, J. (2025). *Continuous Graph Learning-Based Self-Adaptation for Multi-Stream Concept Drift*. IEEE Transactions on Cybernetics.
- Gravina, A., & Bacciu, D. (2024). *Deep Learning for Dynamic Graphs: Models and Benchmarks*. IEEE Transactions on Neural Networks and Learning Systems.
- Chen, J., Zheng, X., Li, B., Wang, Z., Guo, Y., & Xia, F. (2026). *Test-Time Adaptation for Graph Learning: A Systematic Survey*. IJCAI 2026 Survey Track.
- Wasi, A. T., Islam, M. S., & Akib, A. R. (2024). *SupplyGraph: A Benchmark Dataset for Supply Chain Planning using Graph Neural Networks*. arXiv:2401.15299.
