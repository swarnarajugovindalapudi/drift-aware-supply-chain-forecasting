# Drift-Aware Online Learning for Supply-Chain Demand Forecasting with Graph Neural Networks

> Research starter for an IIT Roorkee internship project. This repository contains a runnable synthetic experiment, graph-temporal and temporal-only baselines, residual-based drift monitoring, a lightweight online adapter, evaluation outputs, tests, and a dashboard. It is a research prototype, not a production supply-chain decision system.

## Research question

When the distribution of demand changes after deployment, can a lightweight residual-triggered update recover forecasting accuracy while requiring fewer updates than an always-updating strategy?

## Current results (SYNTHETIC data only)

Test MAE (mean ± std) over 5 seeds (`42, 43, 44, 45, 46`), 20 training epochs, 720 days × 24 products (lower is better). These results validate the pipeline on controlled synthetic shifts only; they are **not** real supply-chain or SupplyGraph results.

| Method | Abrupt | Gradual | Noise | Correlation |
|---|---:|---:|---:|---:|
| Graph-GRU + always adapter (200 updates) | 1.64 ± 0.07 | 1.50 ± 0.06 | 2.21 ± 0.02 | 0.91 ± 0.01 |
| Graph-GRU + drift-triggered adapter | 1.65 ± 0.07 | 1.52 ± 0.06 | 2.22 ± 0.03 | 0.92 ± 0.01 |
| Frozen graph-GRU | 3.06 ± 0.06 | 2.70 ± 0.04 | 2.21 ± 0.02 | 1.01 ± 0.03 |
| Frozen temporal GRU | 3.21 ± 0.08 | 2.82 ± 0.07 | 2.21 ± 0.02 | 1.02 ± 0.03 |
| Last value | 1.93 ± 0.08 | 1.92 ± 0.08 | 3.36 ± 0.05 | 1.93 ± 0.07 |

**Triggered adapter updates (out of 200 test days) and detection delay:**

| Shift type | Mean triggered updates (min–max) | Updates saved vs always-on | First alarm delay (steps) | False alarms before day 560 |
|---|---:|---:|---|---:|
| Abrupt | 160.0 (160–160) | 20.0% | 0 (all 5 seeds) | 0/5 |
| Gradual | 151.2 (149–153) | 24.4% | 7–11 | 0/5 |
| Noise | 160.0 (160–160) | 20.0% | 0 (all 5 seeds) | 0/5 |
| Correlation | 153.2 (141–159) | 23.4% | 1–19 | 0/5 |

**Key findings from the 5-seed synthetic sweep (`outputs/seed_sweep_final`):**

- **Adaptation helps on level and correlation shifts:** Online affine adaptation (48 parameters) sharply reduces test MAE under abrupt (3.06 → 1.64/1.65) and gradual (2.70 → 1.50/1.52) shifts, and modestly under correlation shift (1.01 → 0.91/0.92). Under the abrupt shift, however, neither adapter returned below the strict 1.25× pre-shift rolling-MAE recovery threshold within the test horizon (`0/5` recovered).
- **Triggered vs always-on trade-off:** The triggered adapter cuts updates by 20–24%, while always-on adaptation had lower MAE in **5/5 seeds on every shift type** by a small margin (paired mean difference: +0.006 abrupt, +0.017 gradual, +0.010 correlation, +0.004 noise). Because the detector latches after the first alarm, savings only come from skipping pre-alarm steps.
- **Noise-shift failure:** Under increased observation noise, the detector still alarms immediately at day 560 (5/5 seeds), and adaptation does **not** improve accuracy (2.21 frozen vs 2.21 always / 2.22 triggered).
- **Graph vs temporal-only evidence:** Across 5 seeds at 20 epochs, `graph_gru_frozen` outperformed `temporal_gru_frozen` in 4/5 seeds on abrupt (+0.143 MAE, t = 3.3), gradual (+0.119 MAE, t = 3.1), and correlation (+0.013 MAE, t = 3.1), and 3/5 on noise (+0.002 MAE, t = 0.9). This is modest, consistent evidence in this synthetic setup—still only on a small hand-crafted graph, not a general claim about real supply-chain graphs.

## What is implemented?

- A synthetic graph-correlated demand generator with abrupt, gradual, noise, and correlation shift options.
- A small Graph-GRU forecaster using one-hop adjacency-weighted context, plus a temporal-only GRU baseline.
- A last-value baseline.
- A validation-calibrated CUSUM-style detector over standardized forecasting residuals.
- Two post-prediction update strategies: an always-updating node-wise affine adapter and a detector-triggered node-wise affine adapter.
- Time-ordered splits, train-only scaling, metrics (MAE, RMSE, WAPE), detection delay, and synthetic-shift recovery metrics.
- CSV/JSON outputs and PNG plots.
- CSV adapters for a user-mapped real dataset, a dataset-inspection helper, tests, and a Streamlit results dashboard.

**Important method distinction:** the base Graph-GRU stays frozen in this starter implementation. The online learning module updates only a small node-wise affine calibration head (two scalars per node). This is deliberate: it makes the first end-to-end experiment easy to audit. Fine-tuning the final neural layer is an extension, not something this repository claims to have implemented.

## Quickstart (Windows PowerShell)

Install Python 3.11 (or another supported version in `pyproject.toml`), Git, and VS Code. Open PowerShell in the cloned repository.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev,demo]"
pytest
python scripts/run_synthetic_demo.py --out-dir outputs/synthetic_demo
```

If PowerShell prevents virtual-environment activation, use `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in that terminal, then activate again. Alternatively, use the interpreter at `.venv\Scripts\python.exe` directly.

Open the Streamlit dashboard after the experiment finishes:

```powershell
streamlit run app.py
```

The dashboard reads `outputs/synthetic_demo/metrics.csv`, `predictions.csv`, and `run_metadata.json`. It does not train a new model when opened.

### macOS/Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev,demo]"
pytest
python scripts/run_synthetic_demo.py --out-dir outputs/synthetic_demo
streamlit run app.py
```

### CPU vs GPU

The starter experiment is small and runs on CPU. Start with `--device cpu`. If you have a compatible CUDA GPU, install the appropriate PyTorch build using the official PyTorch installation selector, then use `--device cuda`. `--device auto` selects CUDA when PyTorch reports it is available.

## Run the controlled shift scenarios

The default settings are in `configs/default.yaml`. The scripts load this file automatically; use `--config path/to/your.yaml` to select another YAML file. CLI flags override the loaded values, which is useful for small smoke tests and hyperparameter sweeps.

```powershell
python scripts/run_synthetic_demo.py --shift-kind abrupt --seed 42 --out-dir outputs/abrupt
python scripts/run_synthetic_demo.py --shift-kind gradual --seed 42 --out-dir outputs/gradual
python scripts/run_synthetic_demo.py --shift-kind noise --seed 42 --out-dir outputs/noise
python scripts/run_synthetic_demo.py --shift-kind correlation --seed 42 --out-dir outputs/correlation
```

For a small multi-seed sweep:

```powershell
python scripts/run_seed_sweep.py --seeds 42 43 44 --epochs 20 --out-dir outputs/seed_sweep
```

The sweep writes run-level results to `benchmark_summary.csv` and group averages to `benchmark_aggregate.csv`. For a formal study, report mean and standard deviation across multiple seeds, make sure the same splits are used across methods, and do not select the best model after inspecting the test set.

## Sample plots (illustrative single synthetic run)

The bundled screenshots in `docs/images/` were created from one synthetic abrupt-shift run (seed 42, 24 nodes, 720 steps, 20 epochs). They illustrate the plot layout and pipeline outputs only; use the 5-seed table above for quantitative comparisons. Do not cite these screenshots as real supply-chain findings.

### Sample forecast plot

![Forecast comparison on synthetic demand](docs/images/synthetic_forecast_demo.png)

### Sample drift monitoring plot

![Residual monitoring on synthetic demand](docs/images/synthetic_drift_monitor.png)

### Sample error comparison

![Test MAE comparison on synthetic data](docs/images/synthetic_mae_comparison.png)

## Use a real dataset (after inspecting its schema)

The project deliberately does **not** assume every version of SupplyGraph has identical CSV names or schemas. The SupplyGraph project is publicly documented and the repository has `Code` and `Raw Dataset/Homogenoeus` folders, but inspect the version you download and its licence/terms before use.

1. Read the SupplyGraph paper and dataset README; check the current repository and usage/licence terms.
2. Clone the original dataset into a local raw-data folder. Do not upload third-party raw data into this repository.
3. Inspect files first:

   ```powershell
   python scripts/inspect_supplygraph.py "data/raw/SupplyGraph" --max-files 50
   ```

4. Identify the actual time column, product/node ID, target field (e.g., sales orders), and graph edge information. Do not assume columns called `date`, `product`, or `sales_order` exist until verified.
5. If the source observations are in long format with one `(time,node,target)` row, convert them:

   ```powershell
   python scripts/prepare_long_format.py --input "data/raw/observations.csv" --output "data/processed/demand_matrix.csv" --date-col YOUR_TIME_COLUMN --node-col YOUR_NODE_COLUMN --target-col YOUR_TARGET_COLUMN --missing-policy error
   ```

   `--missing-policy error` is intentional. Use `zero` only if a missing cell truly means zero demand, or `time_interpolate` only if interpolation is defensible for the data. Document every choice.
6. Create `data/processed/edges.csv` with exactly two columns, `src,dst`, using node IDs that match the demand matrix column labels. The baseline symmetrizes edges and row-normalizes adjacency, so document if the actual supply-chain relations are directional and whether this simplification is acceptable.
7. Determine chronological cutoffs from the number of rows. For example, with 720 time steps, use `--train-end 400 --val-end 520`; **do not blindly reuse these numbers if your dataset has a different length or chronology**.
8. Run:

   ```powershell
   python scripts/run_csv_experiment.py --demand data/processed/demand_matrix.csv --edges data/processed/edges.csv --train-end 400 --val-end 520 --out-dir outputs/supplygraph
   ```

The real-data CLI evaluates whatever is supplied. The scripts cannot verify that a chosen target is meaningful, that nodes are correctly aligned, or that an edge file expresses the right domain relation. Validate these assumptions manually before interpreting results. For real data, the injected-shift index is unknown, so synthetic-only pre/post-shift and recovery metrics are not computed.

## Canonical data contracts

### `demand_matrix.csv`

- One row per time step, chronologically sorted.
- Optional first column `timestamp`; otherwise row index is used.
- One numeric column per node/product; column labels uniquely identify nodes.
- No missing, infinite, or non-numeric values. Handle missingness explicitly before fitting.

### `edges.csv`

```csv
src,dst
product_001,product_002
product_003,product_007
```

Every endpoint must appear among demand column names. Any unmatched endpoints are ignored with a warning; check that warning and node alignment. This baseline turns the graph into an undirected adjacency matrix and adds self-loops during normalization. If your scientific question depends on supplier-to-buyer direction or multiple edge types, extend the representation rather than quietly treating all links as equivalent.

## Method and causal timing

For target time `t`, the forecaster sees demand from `t-lookback` through `t-1`. It issues a prediction for `t`. Only after the target for `t` is revealed does the detector receive the frozen model's residual and the online adapter receive its supervised update. No future target is used to create that same timestep's prediction.

- `last_value`: predicts the previous time step's demand.
- `temporal_gru_frozen`: a GRU without graph-neighbour input.
- `graph_gru_frozen`: the same shared GRU architecture with a one-hop adjacency-weighted signal.
- `graph_gru_always_adapter`: applies and updates a node-specific affine correction each step.
- `graph_gru_drift_triggered_adapter`: begins updating its affine correction after the CUSUM detector signals.

The detector is calibrated using the most recent portion of the pre-test validation residuals. `drift_threshold_sigma` and `drift_allowance_fraction` are hyperparameters. Tune them on validation/controlled development experiments, not by repeatedly checking final test results.

## Outputs

Every run writes:

- `metrics.csv`: overall MAE/RMSE/WAPE; synthetic runs also report pre/post-shift metrics and recovery time where defined.
- `predictions.csv`: predictions and actual targets for each test time and node, plus drift state.
- `run_metadata.json`: split policy, model parameter count, time measurements, detector baseline/threshold, alarms, and configuration.
- `training_curves.json`: train/validation loss history.
- `forecast_demo.png`: actual versus forecasts for a representative node.
- `drift_monitor.png`: residual trajectory and alarm marker.
- `mae_comparison.png`: test MAE across the methods.

## Research protocol (do not skip)

1. Reproduce and save the synthetic demo before changing model code.
2. Freeze a final train/validation/test split and document all cutoffs.
3. Baselines: last value; temporal-only GRU; graph-temporal GRU; always-update adapter; drift-triggered adapter.
4. Shift types: abrupt level shift; gradual level drift; increased observation noise; changed neighbour coupling. Use the same seeds and base data across methods for each comparison.
5. Seeds: at least 5 for a solid internship report; use more if compute is available. Report mean and standard deviation. The bundled sweep defaults to 3 only for a smoke research pass.
6. Metrics: MAE, RMSE, WAPE; detector delay; false alarms; updates taken; adapter parameter count; wall-clock training/inference time. A recovery time is defined only for shifts whose location is known in synthetic evaluation. If no recovery is found, report `NaN` rather than pretending recovery occurred.
7. Ablations: no graph; detector disabled/always update; detector threshold; adapter learning rate; lookback window; noise and shift severity.
8. Error analysis: which nodes fail, whether graph context helps over temporal-only, whether adaptation helps after drift, and whether the detector fires too early or too late.
9. Leakage audit: all scaling stats are fit on training only; validation is used for calibration/tuning; the test period does not tune thresholds or hyperparameters; each target is revealed after its forecast.
10. Report negative results honestly. A method that is not consistently better may still reveal when adaptation is useful or unnecessary.

## Held-out 9-baseline benchmark (seeds `301–310`, SYNTHETIC only)

Following [`docs/EXPERIMENT_PROTOCOL.md`](docs/EXPERIMENT_PROTOCOL.md), a disjoint policy-tuning split (**dev seeds `201–205`**, **held-out final seeds `301–310`**, `epochs=15`, CPU) evaluated 9 baselines across 6 scenarios (`none`, `abrupt_3.0`, `abrupt_7.0`, `gradual_7.0`, `noise_3x`, `correlation_0.62`). Tracked per-run, aggregate, paired 95% t-interval, metadata, and environment files live in [`results/research-quality-cleanup/`](results/research-quality-cleanup/); full tables are in [`docs/BENCHMARK_SUMMARY.md`](docs/BENCHMARK_SUMMARY.md).

* **Frozen policy (selected on dev `201–205`):** `CUSUM (4.0, 1.0)` + `DetectorPolicy(policy_mode="latch", confirm_window=3, confirm_required=2, cooldown_steps=0)`. Cooldown mode (`cooldown_steps=5, 10`) reduced updates to `12–19/200` on dev seeds but degraded `abrupt_7.0` MAE severely (`2.88–2.95`).
* **False alarms, premature alarms & post-shift delay:** 2-of-3 confirmation reduced `none`-control false alarms from **3/10 (30%)** (`35.2` updates) for plain CUSUM / Page-Hinkley to **2/10 (20%)** (`15.2` updates, **−57%**). On all 5 shifted scenarios, premature alarms dropped from **1/10 (10%, counted as missed for latched detectors)** to **0/10 (0%)**. Nonnegative post-shift delay (over valid detections only) moved from `0.0 ± 0.0 (n=9)` to `1.0 ± 0.0 (n=10)` on `abrupt_7.0` and `9.1 ± 2.8 (n=9)` to `10.0 ± 3.0 (n=10)` on `gradual_7.0`.
* **Alarm ≠ update ≠ improvement:** A drift alarm only flags elevated residual error; an online update adjusts the 48-parameter affine head while keeping base neural weights frozen; actual forecasting improvement must be verified by held-out MAE/RMSE (e.g., `noise_3x` alarms `10/10` with no MAE gain).
* **Strong simple baselines:** `seasonal_naive_7` (`1.219 ± 0.020` MAE on `abrupt_7.0`) beat all frozen and adaptive GRUs (`1.585–1.599`). `ridge_ar` beat `graph_gru_frozen` on 4 of 5 shifted scenarios (`abrupt_3.0`, `abrupt_7.0`, `gradual_7.0`, `correlation_0.62`); only on `noise_3x` did `graph_gru_frozen` beat `ridge_ar` (`2.213` vs. `2.245`).
* **Negative results:** Under `noise_3x`, all detectors alarmed (`10/10`) with no MAE gain (`2.213` frozen vs. `2.209` always / `2.214` policy). On `abrupt_7.0`, `0/10` adaptive runs met the `1.25×` pre-shift recovery criterion. Always-on slightly beat triggered policies on every scenario (`0.004–0.020` MAE on shifted runs), confirming an **accuracy vs. update-cost trade-off**.

```powershell
# Re-run dev tuning (seeds 201-205) and final held-out benchmark (seeds 301-310)
python scripts/run_full_benchmark.py --mode dev --epochs 15 --out-dir outputs/full_benchmark
python scripts/run_full_benchmark.py --mode final --epochs 15 --out-dir outputs/full_benchmark --policy-mode latch --confirm-window 3 --confirm-required 2 --cooldown-steps 0
python scripts/summarize_full_benchmark.py outputs/full_benchmark

# Exact local CI checks (mirrors .github/workflows/tests.yml)
ruff check src tests scripts/run_full_benchmark.py scripts/summarize_full_benchmark.py scripts/inspect_supplygraph.py app.py
python -m compileall -q src tests scripts app.py
python -m pytest -q
python -m pip wheel --no-deps --no-build-isolation -w dist .
python scripts/run_synthetic_demo.py --epochs 1 --steps 140 --train-end 70 --val-end 90 --shock-at 110 --nodes 6 --hidden-size 8 --out-dir outputs/ci_smoke
```

Generated figures: `docs/images/benchmark_mae_bars.png`, `docs/images/benchmark_tradeoff_updates_mae.png`, `docs/images/benchmark_forecast_abrupt.png`, `docs/images/benchmark_detector_signal.png`, `docs/images/benchmark_no_shift_forecast.png`, `docs/images/benchmark_no_shift_control.png`.

## Variance-aware extension & fresh 10-baseline benchmark (`results/final-benchmark-v0.3/`)

A 10th method — `VarianceAwareDriftGate` (`src/drift_supply/drift.py`, trailing 7-day signed location-to-scale ratio `|mean_w(r)| / max(std_w(r), sigma_floor)`, `q=0.75`, tuned on dev `201–205` to `th=10.0, al=2.0`) — was evaluated freshly alongside all 9 existing baselines on held-out seeds `301–310` (`524.3s`, CPU). Historical 9-baseline results remain preserved in [`results/research-quality-cleanup/`](results/research-quality-cleanup/).

* **`noise_3x` suppression:** Alarms dropped from **`10/10` → `2/10`**, updates dropped from **`159.0` → `16.3` (−90%)**, with unchanged MAE (`2.213` vs. `2.214`).
* **All 4 structural shifts:** **`10/10` detected, `0/10` premature, `0/10` missed** (modest delay trade-off: `abrupt_7.0` `5.2 ± 0.6` vs. `1.0 ± 0.0`).
* **Honest trade-off (`none` control):** False alarms rose to **`5/10`** (vs. **`2/10`** for `Policy (2-of-3)`), so `CUSUM + 2-of-3` remains the benchmark's selected policy. Note that `configs/default.yaml` and the demo script use 1-of-1; pass `--drift-confirm-window 3 --drift-confirm-required 2` to use 2-of-3. See [`docs/PRESENTATION.md`](docs/PRESENTATION.md) for the 8-slide supervisor deck and 5-minute speaking script.

To reproduce the v0.3 results (the script's default variance-aware settings differ, so pass these explicitly):

```powershell
python scripts/run_full_benchmark.py --mode final --epochs 15 --va-window 7 --va-threshold-sigma 10.0 --va-allowance-fraction 2.0 --out-dir outputs/final_benchmark_v03
```

Numbers may differ slightly between machines and library versions.

### Confirmation on new seeds (`401–410`, SYNTHETIC)

The gate was designed after the noise-shift failure had been seen on seeds `301–310`, so it was rerun with unchanged settings on new seeds (Linux, CPU). Run-level results: [`results/confirmation-seeds-401-410/final_runs.csv`](results/confirmation-seeds-401-410/final_runs.csv).

| Measure | 2-of-3 policy | Variance-aware gate |
|---|---:|---:|
| Noise shift: seeds with an alarm | 9/10 | 1/10 |
| Noise shift: mean updates (of 200) | 159.2 | 2.4 |
| Four structural shifts: detected, per shift | 9/10 | 10/10 |
| No-shift control: false alarms | 3/10 | 4/10 |
| Abrupt +7: MAE | 1.516 | 1.556 |
| Abrupt +7: mean delay (steps) | 1.0 | 5.3 |

## Streamlit Community Cloud deployment

The repository is configured to deploy as a lightweight, read-only research showcase website using tracked precomputed files (`demo_data/` and `results/research-quality-cleanup/`) with **no model training on page load** and minimal cloud dependencies (`requirements.txt`: `streamlit`, `pandas`, `numpy`).

1. Open [Streamlit Community Cloud](https://share.streamlit.io/) and click **New app**.
2. Select repository `swarnarajugovindalapudi/Drift-Triggered-Adaptive-Demand-Forecasting-for-Supply-Chains-Using-Graph-Neural-Networks`, the branch containing the showcase (e.g. `main` once merged, or `feature/streamlit-research-showcase`), and main file path **`app.py`**.
3. Leave secrets empty (no API keys or private datasets are required) and click **Deploy**.
4. To regenerate `demo_data/` locally:
   ```powershell
   python scripts/run_synthetic_demo.py --shift-kind abrupt --seed 301 --epochs 15 --drift-confirm-window 3 --drift-confirm-required 2 --drift-policy-mode latch --device cpu --out-dir demo_data
   ```

## Limitations to disclose

- All benchmark results in this repository so far are on **synthetic data** generated by a small hand-crafted ring-cluster process; they are not an industrial digital twin or real disruption data.
- The model is a small shared-GRU forecaster with a one-hop undirected, row-normalized adjacency channel (4,001 parameters). It does **not** reproduce the full SG-Net paper's architecture or performance.
- The online adapter updates only a 48-parameter per-node affine calibration head (`scale * base + bias`); it does **not** fine-tune the neural network weights.
- The detector latches on after its first alarm, so update savings only come from skipping pre-alarm steps, and it alarms on pure variance increases (noise shift) where affine adaptation does not help.
- Under the abrupt +7 demand shift, neither adapter reached the strict recovery criterion (rolling MAE ≤ 1.25× pre-shift MAE for 3 consecutive windows) within the 160-day post-shift horizon.
- The graph model's advantage over the temporal-only baseline is modest on synthetic data (4/5 seeds on abrupt, gradual, and correlation; 3/5 on noise) and cannot be generalized to real supply-chain graphs.
- A one-step forecast study does not establish multi-day early-warning ability, and no privacy, causal, or calibrated uncertainty guarantee is claimed.

## Roadmap for your own research contribution

**Phase 1: baseline and integrity.** Run tests, save outputs, verify split indices and establish baseline tables.

**Phase 2: experiment design.** Run all four controlled shift modes, first at one seed, then with multiple seeds. Plot accuracy versus detector delay/updates.

**Phase 3: improve the method.** Potential extensions: robust residual normalization; node-/group-specific drift detection; a cooldown/reset policy; fine-tuning only the final neural layer after detection; dynamic graph updates; multi-step forecasting; explanation of the nodes/edges driving a forecast.

**Phase 4: real-data mapping.** Inspect SupplyGraph, map verified targets/edges to the canonical format, and repeat time-ordered experiments. If the raw graph cannot be mapped without questionable assumptions, use a transparent public time-series benchmark for algorithm development and clearly separate that from the supply-chain claim.

**Phase 5: present.** Provide a 5-minute demo, result table, model diagram, ablation, limitations, and next-step plan. Do not show a dashboard without explaining exactly which results are synthetic versus real.

## GitHub publication checklist

Before making the repo public:

- Replace the placeholders in `CITATION.cff`.
- Confirm the chosen licence is appropriate for your original code and does not conflict with third-party code/data licences. The MIT file here applies to your authored starter files only; it does not relicense SupplyGraph.
- Never commit `.venv/`, `.env`, raw datasets, confidential data, model checkpoints, or private credentials.
- Review `git status` and `git diff` before every commit.
- Include the original dataset citation and links; do not re-upload third-party data without permission.
- Add a short project diagram and selected plots to the README; retain exact commands to reproduce them.
- Add a `CHANGELOG.md` and create a versioned release after your implementation is stable.
- Run `pytest` and the synthetic demo from a clean environment before tagging a release.

## Suggested GitHub metadata

- Repository name: `Drift-Triggered-Adaptive-Demand-Forecasting-for-Supply-Chains-Using-Graph-Neural-Networks`
- Description: `Research prototype for drift-aware online graph-temporal demand forecasting with reproducible synthetic shifts and a SupplyGraph data adapter.`
- Topics: `graph-neural-networks`, `time-series-forecasting`, `concept-drift`, `online-learning`, `supply-chain`, `pytorch`, `machine-learning`

See [`PROJECT_GUIDE.md`](PROJECT_GUIDE.md) for the full start-to-finish implementation guide and [`RESEARCH_PLAN.md`](RESEARCH_PLAN.md) for the research protocol and supervisor milestones.

## References and official resources

- SupplyGraph paper: https://arxiv.org/abs/2401.15299
- SupplyGraph repository: https://github.com/CIOL-SUST/SupplyGraph
- PyTorch: https://pytorch.org/get-started/locally/
- PyTorch Geometric Temporal (optional future extension): https://pytorch-geometric-temporal.readthedocs.io/
- GitHub repository quickstart: https://docs.github.com/en/repositories/creating-and-managing-repositories/quickstart-for-repositories

## Suggested paper citations from the user's reading set

*Note: metadata confirmed via search results; full papers were **not** opened in full during this audit (see `docs/RELATED_WORK.md`).*

- Salamai, A. A., & Zogaan, W. A. (2026). *SG-Net: A Spatiotemporal Graph Neural Network for Next-Step Supply-Chain Risk Monitoring via Demand Forecasting, Anomaly Detection, and Product-Relation Classification*. Electronics, 15, 4572. *(unverified full text — metadata seen)*
- Zhou, M., & Lu, J. (2025). *Continuous Graph Learning-Based Self-Adaptation for Multi-Stream Concept Drift*. IEEE Transactions on Cybernetics. *(unverified full text — metadata seen)*
- Chen, J., et al. (2026). *Test-Time Adaptation for Graph Learning: A Systematic Survey*. IJCAI 2026 Survey Track. *(unverified full text — metadata seen)*
- Gravina, A., & Bacciu, D. (2024). *Deep Learning for Dynamic Graphs: Models and Benchmarks*. IEEE Transactions on Neural Networks and Learning Systems. *(unverified full text — metadata seen)*
