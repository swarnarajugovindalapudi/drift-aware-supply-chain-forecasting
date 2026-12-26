# Changelog

## 0.3.0 - 2026-12-26

- Add `VarianceAwareDriftGate` and a 10-method benchmark (`results/final-benchmark-v0.3/`).
- Recheck the gate with unchanged settings on new seeds `401–410` (`results/confirmation-seeds-401-410/`).
- Fix the drift monitor plot so the residual and baseline are both in standardized units.
- Document the exact v0.3 reproduction command and the detector default; update stale dashboard text.

## 0.2.0 - 2026-12-24

- Run 5-seed (`42, 43, 44, 45, 46`), 20-epoch synthetic benchmark across all four shift types (`outputs/seed_sweep_final`).
- Add `PageHinkleyDriftDetector`, `DetectorPolicy` (rolling confirmation vote, cooldown suppression, `latch` / `cooldown` resume modes), parameter validation, zero-variance guard, and `build_detector_policy` (`src/drift_supply/drift.py`).
- Wire detector policy controls and enhanced metrics (`alarm_count`, `false_alarm_count_before_shift`, `eligible_test_steps`, update fractions, `raw_drift_alarm`, `in_cooldown`) into `src/drift_supply/experiment.py`, `configs/default.yaml`, and CLI scripts (`run_synthetic_demo.py`, `run_seed_sweep.py`, `run_csv_experiment.py`).
- Add `shift_kind="none"` no-shift control, `shift_magnitude`, and duplicate-header / edge validation (`src/drift_supply/data.py`), plus duplicate-ID audit diagnostics (`scripts/inspect_supplygraph.py`).
- Expand unit tests (`tests/test_core.py`) from 4 to **12** passing tests covering detectors, policy persistence/cooldown, causality, determinism, no shift-metadata leakage, config validation, and CSV/edge validation.
- Add `scripts/run_full_benchmark.py` and `scripts/summarize_full_benchmark.py` implementing a prespecified **9-baseline** held-out synthetic benchmark (`docs/EXPERIMENT_PROTOCOL.md`, dev seeds `201–205`, held-out seeds `301–310`, `outputs/full_benchmark`), paired 95% t-intervals, 6 generated figures (`docs/images/benchmark_*.png`), and `docs/BENCHMARK_SUMMARY.md`.
- Update `app.py` with explicit synthetic/external notice, policy/update metadata, and cooldown overlay.
- Add `docs/IMPLEMENTATION_AUDIT.md`, `docs/MODEL_CARD.md`, `docs/DATA_CARD.md`, `docs/RELATED_WORK.md`, `docs/REAL_DATA_ASSESSMENT.md` (SupplyGraph inspected only, not evaluated), `docs/REPORT.md`, `docs/DEMO_SCRIPT.md`, `docs/RESUME_BULLETS.md`, `docs/LEARNING_GUIDE.md`, `docs/PROJECT_LOG.md`, and `paired_comparison.py`.
- Update `README.md` with 5-seed and 9-baseline held-out synthetic results, limitations, and updated SupplyGraph URL (`CIOL-SUST/SupplyGraph`).

## 0.1.0 - 2026-12-22

- Add synthetic graph-correlated demand generation with four controlled shift types.
- Add temporal-only GRU and graph-temporal GRU forecasting baselines.
- Add a validation-calibrated CUSUM-style residual detector.
- Add always-on and drift-triggered node-wise affine correction adapters.
- Add chronological evaluation, metrics, plots, run metadata, dataset inspection and CSV adaptation scripts.
- Add Streamlit results dashboard, unit tests, research protocol and implementation guide.
