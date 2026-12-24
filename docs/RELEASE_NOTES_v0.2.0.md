# Release Notes — `v0.2.0` (`bef130a0a9a055fd8b9e552d3309d1467f14bb6a`)

*All quantitative benchmarks in `v0.2.0` are on **SYNTHETIC** data only. Real-data validation on SupplyGraph is **not** complete (inspection-only).*

## Highlights
- Added `PageHinkleyDriftDetector` and `DetectorPolicy` (`confirm_window`, `confirm_required`, `cooldown_steps`, `policy_mode` in `{latch, cooldown}`) with strict parameter validation and zero-variance guard.
- Added `shift_kind="none"` no-shift control, configurable `shift_magnitude`, and duplicate-header/edge validation (`src/drift_supply/data.py`).
- Added prespecified 9-baseline held-out synthetic benchmark (`scripts/run_full_benchmark.py`, `scripts/summarize_full_benchmark.py`, `docs/EXPERIMENT_PROTOCOL.md`) with disjoint dev (`201–205`) and held-out final (`301–310`) seeds.
- Added research documentation suite (`REPORT.md`, `MODEL_CARD.md`, `DATA_CARD.md`, `REAL_DATA_ASSESSMENT.md`, `RELATED_WORK.md`, `LEARNING_GUIDE.md`, `DEMO_SCRIPT.md`, `RESUME_BULLETS.md`, `IMPLEMENTATION_AUDIT.md`, `PROJECT_LOG.md`).
- Updated Streamlit dashboard (`app.py`) with explicit synthetic/external notice and detector-policy metadata.

## Known Limitations (Disclosed)
- Synthetic-only evidence (fixed undirected ring-plus-cluster graph; frozen 4,001-parameter GRU + 48-parameter affine adapter).
- Simple baselines (`seasonal_naive_7`, `ridge_ar`) outperform frozen GRUs in several scenarios (`seasonal_naive_7` outperforms all GRUs on `abrupt_7.0`).
- Detectors alarm (`10/10`) on pure noise shifts (`noise_3x`) with no MAE improvement.
- `SupplyGraph` remains inspection-only due to unresolved duplicate `POP001L12P` series vs. `0..39` edge indices and undocumented physical units.
- *Post-tag note:* A follow-up cleanup branch (`audit/research-quality-cleanup`) fixes negative detection-delay reporting for premature latched alarms (`score_alarm_outcome`), tracks corrected benchmark CSVs in `results/research-quality-cleanup/`, updates CI with ruff/compileall/wheel/smoke checks, and migrates `pyproject.toml` to SPDX `license = "MIT"`.
