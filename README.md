# Drift-Aware Online Learning for Supply-Chain Demand Forecasting with Graph Neural Networks

> Research starter for an IIT Roorkee internship project. This repository contains a runnable synthetic experiment, graph-temporal and temporal-only baselines, residual-based drift monitoring, a lightweight online adapter, evaluation outputs, tests, and a dashboard. It is a research prototype, not a production supply-chain decision system.

## Research question

When the distribution of demand changes after deployment, can a lightweight residual-triggered update recover forecasting accuracy while requiring fewer updates than an always-updating strategy?

## Current results (SYNTHETIC data only)

Average test MAE over seeds 42, 43 and 44, 10 training epochs (lower is better).

| Method | Abrupt | Gradual | Noise | Correlation |
|---|---|---|---|---|
| Graph-GRU + always adapter | 1.67 | 1.53 | 2.23 | 0.93 |
| Graph-GRU + drift-triggered adapter | 1.68 | 1.55 | 2.23 | 0.93 |
| Frozen graph-GRU | 3.11 | 2.75 | 2.23 | 1.04 |
| Frozen temporal GRU | 3.19 | 2.81 | 2.24 | 1.04 |
| Last value | 1.94 | 1.93 | 3.37 | 1.95 |

- Adaptation clearly helps under abrupt and gradual shifts, slightly under correlation shift, and not under added noise.
- The triggered adapter is close to always-on accuracy with about 20% fewer updates.
- The graph model's edge over the temporal-only model is small, and three seeds are not enough to confirm it.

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

## A quick synthetic sanity run (illustrative only)

The bundled screenshots were created from one synthetic abrupt-shift run using seed 42, 24 nodes, 720 steps, and 20 training epochs. They are only evidence that the pipeline executes end-to-end; they are not evidence of generalisation to real supply chains and should not be cited as research findings.

| Method | Test MAE | Test RMSE | Test WAPE |
|---|---:|---:|---:|
| Graph-GRU + always adapter | 1.563 | 2.319 | 5.47% |
| Graph-GRU + drift-triggered adapter | 1.568 | 2.321 | 5.48% |
| Last-value baseline | 1.956 | 2.402 | 6.84% |
| Frozen graph-GRU | 3.016 | 4.724 | 10.55% |
| Frozen temporal GRU | 3.242 | 5.186 | 11.34% |

In this single synthetic run, the detector signalled at the injected shift index. Your results may change with software versions, random seeds, the number of epochs, and parameter settings. Run the full sweep before drawing conclusions.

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

## Limitations to disclose

- The synthetic generator is not an industrial digital twin or real disruption data.
- The graph is fixed in the starter and represented as undirected, one-hop adjacency.
- The online adapter adjusts per-node scale/bias but does not fine-tune neural network weights.
- The current detector is a simple CUSUM-style baseline; error autocorrelation, seasonality, and changing variance can affect alarm rates.
- A one-step forecast study does not establish multi-day early-warning ability.
- No privacy-preserving, causal or calibrated uncertainty guarantee is claimed.
- The starter does not reproduce the full SG-Net paper's architecture or performance.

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

- Repository name: `drift-aware-supply-chain-forecasting`
- Description: `Research prototype for drift-aware online graph-temporal demand forecasting with reproducible synthetic shifts and a SupplyGraph data adapter.`
- Topics: `graph-neural-networks`, `time-series-forecasting`, `concept-drift`, `online-learning`, `supply-chain`, `pytorch`, `machine-learning`

See [`PROJECT_GUIDE.md`](PROJECT_GUIDE.md) for the full start-to-finish implementation guide and [`RESEARCH_PLAN.md`](RESEARCH_PLAN.md) for the research protocol and supervisor milestones.

## References and official resources

- SupplyGraph paper: https://arxiv.org/abs/2401.15299
- SupplyGraph repository: https://github.com/ciol-researchlab/SupplyGraph
- PyTorch: https://pytorch.org/get-started/locally/
- PyTorch Geometric Temporal (optional future extension): https://pytorch-geometric-temporal.readthedocs.io/
- GitHub repository quickstart: https://docs.github.com/en/repositories/creating-and-managing-repositories/quickstart-for-repositories

## Suggested paper citations from the user's reading set

- Salamai, A. A., & Zogaan, W. A. (2026). *SG-Net: A Spatiotemporal Graph Neural Network for Next-Step Supply-Chain Risk Monitoring via Demand Forecasting, Anomaly Detection, and Product-Relation Classification*. Electronics, 15, 4572.
- Zhou, M., & Lu, J. (2025). *Continuous Graph Learning-Based Self-Adaptation for Multi-Stream Concept Drift*. IEEE Transactions on Cybernetics.
- Chen, J., et al. (2026). *Test-Time Adaptation for Graph Learning: A Systematic Survey*. IJCAI 2026 Survey Track.
- Gravina, A., & Bacciu, D. (2024). *Deep Learning for Dynamic Graphs: Models and Benchmarks*. IEEE Transactions on Neural Networks and Learning Systems.
