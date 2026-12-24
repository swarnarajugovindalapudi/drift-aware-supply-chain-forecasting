# Implementation Audit

*Initial audit created on 2026-12-24 (Sections 1–6 below are **historical** from the pre-`v0.2.0` commit session). See **Section 7** for the currently verified state.*

## 1. Repository Ground Truth

- **Repository root:** `<repo-root>/DriftAwareSupplyChainML`
- **Branch / HEAD:** `main` at `a0c8a10` (`tag: v0.1.0`, up to date with `origin/main`)
- **Remote:** `origin -> https://github.com/swarnarajugovindalapudi/drift-aware-supply-chain-forecasting.git`
- **Staged (uncommitted) changes at audit start:** 20 files (`968` insertions, `47` deletions) representing `v0.2.0` work (Page-Hinkley extension, 5-seed benchmark updates, `paired_comparison.py`, `scripts/compare_detectors.py`, docs suite).
- **Unstaged / untracked files at audit start:** None.
- **Note on Python version:** The intended CI/target version is Python 3.11 (`.github/workflows/tests.yml`), while the local `.venv` runs **Python 3.12.10** with `torch 2.16.0`, `numpy 2.5.5`, `pandas 3.1.2`, `pytest 8.4.2`, `ruff 0.17.8`, and `streamlit 1.69.0`. CPU execution works cleanly; no packages were upgraded.

## 2. Current Architecture

| Module | Role |
|---|---|
| `src/drift_supply/config.py` | YAML configuration loader (`configs/default.yaml`). |
| `src/drift_supply/data.py` | `Standardizer` (train-only), demand/adjacency validation, `ring_cluster_adjacency`, `generate_synthetic_supply_chain` (`abrupt`, `gradual`, `noise`, `correlation`, `none`), CSV loaders (`load_demand_matrix`, `load_adjacency_from_edges`), `pivot_long_format`. |
| `src/drift_supply/models.py` | `GraphTemporalForecaster`: shared per-node GRU (`hidden_size=32`, optional 1-hop neighbor average) + MLP head. Frozen after training. |
| `src/drift_supply/drift.py` | `CUSUMDriftDetector` (default), `PageHinkleyDriftDetector`, `build_drift_detector`. |
| `src/drift_supply/online.py` | `NodeAffineAdapter`: per-node affine calibrator (`scale * base + bias`, 48 params) with bounded clipping. |
| `src/drift_supply/experiment.py` | `ExperimentConfig`, chronological splits (`[lookback, train_end)`, `[train_end, val_end)`, `[val_end, T)`), train-only scaling, causal predict → reveal → detect → update loop, metrics, plots, JSON metadata. |
| `app.py` | Streamlit dashboard inspecting `outputs/synthetic_demo`. |
| `scripts/` | `run_synthetic_demo.py`, `run_seed_sweep.py`, `run_csv_experiment.py`, `prepare_long_format.py`, `inspect_supplygraph.py`, `compare_detectors.py`. |

## 3. Baseline Commands and Outcomes (Pre-Change)

1. `.\.venv\Scripts\python.exe -m pytest -q`
   - Exit code `0`: **6 passed** (`...... [100%]`).
2. `.\.venv\Scripts\python.exe scripts/run_synthetic_demo.py --epochs 2 --out-dir outputs/audit_smoke_baseline`
   - Exit code `0`, CPU, `4,001` graph-model parameters, detector alarm at `[560]`.
   - Test MAE: `graph_gru_always_adapter=1.937140`, `last_value=1.955936`, `graph_gru_drift_triggered_adapter=1.978422`, `temporal_gru_frozen=3.308550`, `graph_gru_frozen=3.527439`.
3. SupplyGraph local checkout check (`data/raw/SupplyGraph`):
   - `Nodes.csv`: shape `(41, 1)` with only `40` unique `Node` values.
   - `Temporal Data/Unit/Sales Order.csv`: shape `(221, 42)` including `['POP001L12P', 'POP001L12P.1']`.
   - Ambiguity confirmed; remains **inspection-only** (not evaluated).

## 4. Identified Risks & Gaps

1. **Latching-only detector policy:** Both CUSUM and Page-Hinkley latch permanently after a single threshold crossing, which causes `1/5` false alarms on held-out `none` controls to trigger adaptation for the entire remaining test horizon, and provides no confirmation vote or cooldown mechanism.
2. **Missing validation guards:** `ExperimentConfig`, `CUSUMDriftDetector.fit`, and `PageHinkleyDriftDetector.fit` lack explicit bounds checks on thresholds, allowance, learning rates, and policy parameters.
3. **Missing update-fraction and alarm-count metrics:** `run_metadata.json` records `triggered_adapter_update_count` and `alarm_times`, but does not explicitly report `eligible_test_steps`, update fractions, `alarm_count`, or `false_alarm_count_before_shift`.
4. **CLI coverage:** `scripts/run_synthetic_demo.py` and `scripts/run_seed_sweep.py` do not expose `--detector-type`, policy flags, or `none` shift kind.
5. **CSV duplicate header guard:** `load_demand_matrix` does not reject duplicate raw column headers (such as pandas-renamed `.1` duplicate node IDs).
6. **Test coverage gaps:** Unit tests did not yet cover no-shift false-alarm accounting, persistence/cooldown policies, config validation, determinism, causal predict→reveal→update ordering, leakage in `Standardizer`/splits, metric finiteness/consistency, or CSV/edge-list validation.

## 5. Implementation Checklist

- [x] Phase A: Audit git state, environment, source files, baseline tests, and smoke demo.
- [x] Phase B: Add `DetectorPolicy` (confirmation window/votes, cooldown, latch/cooldown resume modes) to `src/drift_supply/drift.py` with strict validation and no shift metadata access.
- [x] Phase B: Wire policy into `ExperimentConfig`, `run_experiment`, `configs/default.yaml`, and CLI scripts; track update fractions, false-alarm counts, cooldown/raw alarms, and per-step residuals.
- [x] Phase C: Expand unit tests in `tests/test_core.py` covering detectors, policies, validation, determinism, causality, leakage, metrics, and CSV/edge loading.
- [x] Phase D: Harden duplicate-ID checks in `load_demand_matrix` and schema diagnostics in `scripts/inspect_supplygraph.py`; keep SupplyGraph inspection-only.
- [x] Final verification: Run `pytest -q`, quick synthetic demo, cooldown-policy smoke demo, and `app.py` / source / script compile check.

## 6. Post-Change Verification Evidence

- **`.\.venv\Scripts\python.exe -m pytest -q`** → exit code `0`, **12 passed** (`............ [100%]`).
- **`.\.venv\Scripts\python.exe -m py_compile app.py src/drift_supply/drift.py src/drift_supply/experiment.py src/drift_supply/data.py scripts/run_synthetic_demo.py scripts/run_seed_sweep.py scripts/run_csv_experiment.py scripts/inspect_supplygraph.py`** → exit code `0`, no errors.
- **Latch smoke demo (`scripts/run_synthetic_demo.py --epochs 2 --out-dir outputs/audit_smoke_latch`)** → exit code `0`, identical to baseline: `alarm_times=[560]`, `graph_gru_always_adapter=1.937140`, `last_value=1.955936`, `graph_gru_drift_triggered_adapter=1.978422`, `temporal_gru_frozen=3.308550`, `graph_gru_frozen=3.527439`.
- **Cooldown smoke demo (`scripts/run_synthetic_demo.py --epochs 2 --drift-policy-mode cooldown --drift-confirm-window 3 --drift-confirm-required 2 --drift-cooldown-steps 5 --out-dir outputs/audit_smoke_cooldown`)** → exit code `0`, `alarm_count=23`, `first_alarm=561`, `detection_delay_steps=1`, `false_alarm_count_before_shift=0`, `triggered_adapter_update_count=23/200` (`0.115`), `triggered_MAE=3.404103` (vs. `always=1.937140`, `frozen=3.527439`).
- **SupplyGraph inspection (`scripts/inspect_supplygraph.py data/raw/SupplyGraph --max-files 2`)** → exit code `0`, prints `Nodes.csv rows=41, unique Node IDs=40` and warns about duplicate `['POP001L12P']`.
- **Historical note:** At the time of that initial audit, nothing was yet committed, tagged, or pushed. `v0.2.0` was subsequently committed and tagged at `bef130a0a9a055fd8b9e552d3309d1467f14bb6a`.

## 7. Currently Verified State (`audit/research-quality-cleanup`, 2026-12-24)

- **Observed Git baseline:** `main` and `origin/main` point to `bef130a0a9a055fd8b9e552d3309d1467f14bb6a` (`tag: v0.2.0`; `v0.1.0` tag points to `a0c8a10`). Sandbox permissions block creating `.git/refs/heads/audit/research-quality-cleanup`, so changes sit cleanly in the working tree for user branch creation and commit.
- **Detection-delay bug fixed:** Added `AlarmOutcome` and `score_alarm_outcome(...)` in `src/drift_supply/drift.py` and wired into `src/drift_supply/experiment.py`, `scripts/run_full_benchmark.py`, and `scripts/summarize_full_benchmark.py`. Premature pre-shift alarms are now strictly separated from nonnegative post-shift detection delay (`NaN` for missed, premature latched, and no-shift control runs; signed offset preserved separately as `first_alarm_offset_signed`).
- **Tracked reproducible artifacts added:** `results/research-quality-cleanup/` preserves `final_runs.csv` (`540` rows, `min delay = 0.0`, `max delay = 56.0`), `aggregate_summary.csv`, `aggregate_summary.json`, `paired_comparisons.csv`, `dev_policy_summary.csv`, `benchmark_metadata.json`, `environment.txt`, and `traces/*.csv`.
- **CI, metadata & hygiene updated:** `.github/workflows/tests.yml` now runs install, `ruff check`, `compileall`, `pytest -q`, wheel build (`pip wheel`), and a lightweight 1-epoch synthetic smoke test on Python `3.11`. `pyproject.toml` migrated to SPDX `license = "MIT"` with `[project.urls]`. Duplicate `.venv-1/` / `.venv-check/` entries removed from `.gitignore`.
- **SupplyGraph real-data status:** Confirmed upstream (`EdgesIndex` covers `0..39` only; `Sales Order.csv` has two non-identical `POP001L12P` / `POP001L12P.1` series; `code.ipynb` offers no disambiguation). Remains **inspection-only**; no real-data model evaluation is claimed.
