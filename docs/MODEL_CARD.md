# Model Card: Drift-Aware Graph-Temporal Demand Forecaster (`v0.2.0`)

## Model Overview
- **Architecture:** Shared per-node `GRU(input_size=2 or 1, hidden_size=32)` → `Linear(32→16) → ReLU → Linear(16→1)` with dropout `0.05` (`4,001` trainable parameters for the graph model).
- **Graph context:** One-hop row-normalized undirected adjacency aggregation (`[own_demand, neighbor_avg]`).
- **Online adaptation:** Per-node affine calibration head `adapted = scale * base + bias` (`48` parameters, `lr=0.015`, `scale ∈ [0.5, 1.5]`, `bias ∈ [-2.5, 2.5]`). Base neural weights remain **frozen** after training.
- **Drift detectors & policy:** Validation-calibrated one-sided CUSUM (default) or warm-started Page-Hinkley, wrapped by `DetectorPolicy` (rolling confirmation vote, cooldown suppression, `latch` or `cooldown` resume mode). Default tuned policy from dev seeds `201–205`: `CUSUM (4.0, 1.0)` + `latch (confirm_window=3, confirm_required=2)`.

## Intended Use
- **Research & education:** Transparent, reproducible benchmark for studying accuracy vs. update-cost trade-offs and false-alarm behavior under controlled synthetic distribution shifts.
- **Not intended for:** Production supply-chain planning, inventory/procurement automation, or operational disruption warning without retraining, validation, and calibration on verified real-world data.

## Performance Summary (SYNTHETIC Data Only, Seeds `301–310`)
- On `abrupt_3.0`, `abrupt_7.0`, `gradual_7.0`, and `correlation_0.62`, the frozen graph-GRU outperformed the frozen temporal-only GRU in `10/10` seeds.
- Online affine calibration reduced `abrupt_7.0` MAE from `2.984 ± 0.128` (frozen) to `1.585 ± 0.076` (always-on) and `1.599 ± 0.077` (2-of-3 policy).
- On `none` (no-shift control), the 2-of-3 policy cut false alarms from `3/10` (`35.2` updates) for plain CUSUM to `2/10` (`15.2` updates, **−57%**), and eliminated premature alarms across all 5 shifted scenarios (`0/10` vs. `1/10`).
- **Strong simple baselines:** `seasonal_naive_7` (`1.219` MAE) beat all GRUs on `abrupt_7.0`, and train-only `ridge_ar` beat `graph_gru_frozen` on 4 of 5 shifted scenarios.

## Known Risks & Limitations
- **Noise shifts:** Detectors alarm (`10/10`) on pure variance increases (`3×` std) where affine adaptation provides no accuracy benefit.
- **Non-recovery on severe jumps:** `0/10` adaptive runs met the strict `1.25×` pre-shift rolling-MAE recovery threshold under `abrupt_7.0`.
- **Single-step horizon:** Does not establish multi-day early-warning performance or calibrated uncertainty bounds.
- **Not a reproduction of SG-Net / FSNet / OneNet / CGLM.**
