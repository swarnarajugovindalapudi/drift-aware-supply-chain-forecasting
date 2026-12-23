# Complete Project Guide
## Drift-Aware Online Learning for Supply-Chain Demand Forecasting with Graph Neural Networks

**Intended reader:** an undergraduate or graduate intern who wants to start independently, implement a defensible AI/ML research prototype, publish clean code on GitHub, and present experimental evidence to a faculty supervisor.

**Version:** 0.1.0 (starter kit)

---

## 0. Read this first: what this package does and does not do

This repository gives you a runnable first implementation, not a finished scientific paper. The fastest safe sequence is:

1. Create the local Python environment.
2. Run the unit tests.
3. Run the synthetic experiment without editing code.
4. Inspect every saved output.
5. Understand and document the leakage-safe timing.
6. Repeat all synthetic shift conditions and seeds.
7. Only then map a real SupplyGraph target and graph to the canonical CSV inputs.
8. Improve one research component at a time and re-run the fixed evaluation protocol.

The initial model is a small, interpretable baseline built with PyTorch. The graph-temporal model uses one-hop adjacency context and a GRU; it is not a reproduction of the full SG-Net architecture. Online adaptation in version 0.1.0 updates a lightweight per-node affine correction head, not the base neural GNN. Be precise about these facts in your report and on your resume.

The synthetic data generator is intended for debugging and controlled stress tests. It is not genuine industrial demand data, a digital twin, or proof that the method will work in a real supply chain. A scientific claim about practical supply-chain forecasting requires evaluation on an appropriately prepared real dataset or other clearly identified public benchmark.

## 1. Project objective

### 1.1 Problem statement

Let a supply chain contain N product/facility/other entities and let y[t, i] denote the observed demand or sales-order target for entity i at time t. The entities are connected by a graph G=(V,E). A model is trained using the past observations and graph structure to predict the next target value:

`y_hat[t] = f_theta(y[t-L:t-1], G)`

where L is a lookback window. After deployment, the demand distribution or cross-entity relationships can change. A model trained on earlier behaviour may then become inaccurate.

This project studies a small online system that:

1. predicts the next time step;
2. waits for that time step's actual target;
3. monitors the resulting forecast residual;
4. detects sustained worsening of the residual signal;
5. enables a small adapter to update after an alarm; and
6. measures forecasting quality, detection delay, false alarms, and update cost.

### 1.2 Main research question

**Can a lightweight residual-triggered online adapter recover next-step supply-chain demand forecasting accuracy under post-deployment drift while using fewer updates than always-on adaptation?**

### 1.3 Supporting questions

- Does graph context improve forecasting relative to a temporal-only GRU?
- Does adaptation help compared with leaving a fitted model frozen?
- How does drift type (abrupt, gradual, noise, or correlation shift) affect performance?
- How does the drift detector trade off earlier detection against false alarms?
- How much accuracy is gained per adapter update or unit of online computation?
- Which types of change remain difficult for the proposed mechanism?

### 1.4 Hypotheses (test, do not assume)

- H1: graph-temporal forecasting can outperform temporal-only forecasting when neighbouring entities provide predictive information.
- H2: online correction can reduce post-shift error compared with a frozen graph-temporal model.
- H3: drift-triggered correction can achieve a useful accuracy/update-cost trade-off compared with always-on correction.
- H4: a method that works for an abrupt level shift may behave differently under gradual drift, increased noise, or changed graph correlations.

A negative result is acceptable when the experiment is rigorous and reveals the conditions under which a technique does or does not help.

## 2. Literature alignment and gap framing

Use the eight-paper review as context; this section focuses on the papers most directly connected to the implementation.

### 2.1 SG-Net (Paper 1)

SG-Net combines relation-aware graph representation, temporal modelling, and attention-based fusion for multiple supply-chain tasks. Its reported forecasting results focus on next-day prediction in the evaluated SupplyGraph setting. It does not establish longer-horizon warning performance, empirical scaling beyond that setting, validated explanations, or cross-industry generalisation. Its conclusion suggests testing multiple horizons, measuring runtime, inspecting explanation cases, and evaluating additional settings.

**How this project connects:** target one concrete limitation: how a next-step graph-based demand model behaves after its data distribution changes. This does not reproduce all of SG-Net; it tests adaptation with a simpler graph-temporal baseline.

### 2.2 CGLM (Paper 3)

CGLM studies self-adaptation across multiple streams and graph relationships under concept drift. Its future directions include more complex drift, changing numbers of stream nodes, fewer shared attributes, and noisy data.

**How this project connects:** isolate one downstream task (continuous-valued demand forecasting) and compare a lightweight adaptation rule against frozen and always-updating baselines.

### 2.3 Dynamic graph benchmark survey (Paper 5)

The survey highlights the need for fair, reproducible comparisons and discusses challenges including temporal heterophily, heterogeneous node/edge semantics, adversarial robustness, oversmoothing, oversquashing, and graph-level tasks.

**How this project connects:** follow the lesson on experimental discipline: same splits, transparent baselines, repeated seeds, clear target definitions, and a documented leakage audit.

### 2.4 Explainable STGNNs (Paper 6)

STExplainer studies explanations for spatiotemporal prediction and notes open issues around global information propagation and graph-edge selection.

**Potential later extension:** after the online baseline works, explain which nodes/relations contribute to errors under drift. Do not add explainability to version 0.1 before the core online evaluation is trustworthy.

### 2.5 Test-time adaptation survey (Paper 7)

The survey discusses distribution shifts, limited/noisy supervision signals, robustness, explainability, and computational scalability.

**How this project connects:** design an online protocol in which the actual target is only used after each prediction; measure whether adaptation is reliable rather than showing a single aggregate score.

### 2.6 Cautious novelty statement

A defensible early statement is:

> “This project investigates residual-triggered, parameter-light online correction for graph-temporal demand forecasting under controlled distribution shifts, with evaluation of forecast accuracy, detection behaviour, and update cost.”

Do not say this is the first method for graph drift adaptation or test-time adaptation. Those are active areas. Before submitting a paper, search for closely related online time-series adaptation, graph test-time adaptation, dynamic graph forecasting, and concept-drift studies. Your final novelty claim must identify what is specifically new in your method or evaluation after that search.

## 3. Recommended technology stack

| Technology | Role | Why use it now |
|---|---|---|
| Python 3.11 (or compatible 3.10-3.12) | Programming language | Broad ML ecosystem and clear environment support |
| PyTorch | Neural model and training loop | Flexible, widely used, easy to inspect and extend |
| NumPy | Numerical arrays, graph adjacency, synthetic signals | Simple and efficient dense operations for the small starter graph |
| Pandas | CSV input, results tables, data checks | Good for transparent data inspection and export |
| Matplotlib | Forecast/residual/metric plots | Reproducible static outputs for reports |
| pytest | Automated checks | Detect shape, detector, or data regressions |
| Streamlit | Demo dashboard | Quickly turns saved CSV outputs into a presentable interactive result viewer |
| Git + GitHub | Version control and portfolio | Reproducibility, code history, automated tests, and public presentation |
| VS Code | Editor/debugger | Practical local development environment |
| PyTorch Geometric (optional later) | More advanced GNN layers | Add after the simpler adjacency-based baseline is understood |
| PyTorch Geometric Temporal (optional later) | Temporal graph utilities | Useful if moving to benchmarked temporal graph architectures |

### Why not install every graph library at the start?

The current graph model uses a dense adjacency matrix and PyTorch operations. That is enough for the small 24-node synthetic example and makes the message-passing logic visible. Installing PyTorch Geometric or temporal extensions too early adds platform-specific setup risk without being necessary for the first experiment. Once the baseline is stable and the chosen real data justify more complex graph operations, introduce a graph library deliberately.

### Hardware

A normal laptop CPU should run the synthetic example. A compatible NVIDIA GPU can accelerate larger experiments, but is not required for the initial 24-node dataset. The command-line scripts support `--device auto`, `--device cpu`, and `--device cuda`. Use the official PyTorch installation selector for the machine's operating system and CUDA configuration; do not copy a random CUDA install command from an old tutorial.

## 4. Repository map

```text
DriftAwareSupplyChainML/
├── README.md                         # GitHub front page and quickstart
├── PROJECT_GUIDE.md                  # This full implementation guide
├── RESEARCH_PLAN.md                  # Supervisor-ready research protocol
├── CHANGELOG.md                      # Implementation history
├── CITATION.cff                      # Citation metadata; replace author placeholders
├── LICENSE                           # MIT for original starter code only
├── requirements.txt                  # Convenient pip dependency list
├── pyproject.toml                    # Package metadata, dev extras, pytest configuration
├── .gitignore                        # Ignores raw data, outputs, environments, checkpoints
├── app.py                            # Streamlit dashboard for a completed run
├── configs/default.yaml              # Example default settings
├── src/drift_supply/
│   ├── __init__.py
│   ├── data.py                       # Synthetic data, validation, graph and CSV helpers
│   ├── models.py                     # Temporal and graph-temporal GRU model
│   ├── drift.py                      # CUSUM-style detector
│   ├── online.py                     # Node-wise affine correction adapter
│   └── experiment.py                 # Training, evaluation, plotting, result writing
├── scripts/
│   ├── run_synthetic_demo.py          # One complete synthetic experiment
│   ├── run_seed_sweep.py              # Repeated shift/seed experiment driver
│   ├── inspect_supplygraph.py         # Inspect local dataset files safely
│   ├── prepare_long_format.py         # Long CSV -> canonical wide demand matrix
│   └── run_csv_experiment.py          # Run the experiment on prepared CSV data
├── tests/test_core.py                # Unit tests for core mechanics
├── data/processed/.gitkeep           # Keeps an empty folder in Git
├── docs/images/                      # Illustrative synthetic plot screenshots
└── .github/workflows/tests.yml        # Basic CI check on pushes and pull requests
```

`outputs/` is intentionally ignored by Git. Raw, interim and processed real datasets are also ignored by default to avoid accidentally uploading data. The dashboard reads the output directory generated on your own computer.

## 5. Install tools on Windows

### 5.1 Install prerequisites

1. Install Python 3.11 from the official Python website. During installation, enable the option to add Python to PATH if offered.
2. Open PowerShell and run `py --version` and `py -3.11 --version`.
3. Install Git for Windows. Confirm `git --version` works in a new terminal.
4. Install VS Code. Install its Python extension, then open the project folder in VS Code.
5. Optional: install GitHub Desktop if you prefer a graphical interface for commits and pushes. The commands below use Git in PowerShell because they are easy to reproduce.

### 5.2 Create the environment

From the root of the downloaded/cloned project:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev,demo]"
```

The `-e` flag installs the local package in editable mode, so changes to code under `src/` are immediately reflected. The `[dev,demo]` extras install pytest/Ruff and Streamlit. If you only want the core experiment, use `python -m pip install -e .` instead.

If activation is blocked by PowerShell execution policy, run the following only in the current terminal:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Alternatively, use `.venv\Scripts\python.exe` explicitly without activating the environment.

### 5.3 Confirm the environment

```powershell
python --version
python -c "import torch, numpy, pandas; print('torch', torch.__version__); print('numpy', numpy.__version__); print('pandas', pandas.__version__); print('cuda available', torch.cuda.is_available())"
```

The CUDA availability value can be `False` and the project can still run on CPU. A CUDA GPU is not a requirement.

### 5.4 Run tests before the model

```powershell
pytest
```

Expected: four tests pass. If a test fails, fix the environment or code before interpreting experiment numbers.


### 5.5 Configuration file

`configs/default.yaml` is actively loaded by the experiment scripts. To use a copy with different defaults, create a valid YAML mapping and run, for example:

```powershell
python scripts/run_synthetic_demo.py --config configs/default.yaml --out-dir outputs/my_run
python scripts/run_synthetic_demo.py --config configs/default.yaml --epochs 5 --shift-kind gradual --out-dir outputs/gradual_smoke
```

CLI flags override values loaded from YAML. The synthetic generator settings live under the `synthetic:` key; training, detector, adapter, seed, and device settings are at the root. If an option is absent from a custom YAML file, the code falls back to the documented defaults. Keep the YAML in Git so a run can be reproduced.

## 6. First end-to-end run

### 6.1 Launch the synthetic experiment

```powershell
python scripts/run_synthetic_demo.py --out-dir outputs/synthetic_demo
```

The default synthetic configuration has 720 time steps, 24 nodes, a lookback of 14, training target indices before 400, validation targets 400-519, and test targets 520-719. An abrupt synthetic shift is injected at index 560. The exact numbers are command-line-configurable and are appropriate for demonstrating the pipeline, not a universal best split.

For a fast smoke test while debugging, use:

```powershell
python scripts/run_synthetic_demo.py --epochs 3 --steps 180 --nodes 8 --lookback 7 --train-end 90 --val-end 120 --shock-at 140 --out-dir outputs/smoke
```

A smoke test verifies execution, not model quality. Do not use the short-run metric values in a report as final research results.

### 6.2 Understand the outputs

| File | Contents | What to inspect |
|---|---|---|
| `metrics.csv` | Overall MAE/RMSE/WAPE and synthetic pre-/post-shift metrics | Did error rise after the shift? Did any method reduce it? |
| `predictions.csv` | Actual and predicted demand for each test timestep and node | Do plotted predictions precede the corresponding actual values? |
| `run_metadata.json` | Config, split, device, model size, timing, detector settings and alarm metadata | Was the expected shift detected? Did the detector alarm early? |
| `training_curves.json` | Epoch-level train/validation losses | Is training improving? Is validation diverging? |
| `forecast_demo.png` | Actual and predicted time-series for one representative node | How do forecast trajectories diverge after the shift? |
| `drift_monitor.png` | Frozen model residual signal and detector alarm | Is the alarm temporally plausible? |
| `mae_comparison.png` | MAE by method | Which baseline is strongest for this run? |

The experiment prints the main overall metrics table in the terminal. For research interpretation, inspect pre- and post-shift metrics too. A method may have good overall MAE because it performed well before the shift while still failing to recover afterwards.

Example images from a single synthetic sanity run are included below. They demonstrate the report layout and interpretation workflow only; do not treat the plotted values as validated real-data performance.

![Synthetic forecast comparison](docs/images/synthetic_forecast_demo.png)

![Synthetic drift monitor](docs/images/synthetic_drift_monitor.png)

![Synthetic MAE comparison](docs/images/synthetic_mae_comparison.png)

### 6.3 Open the dashboard

```powershell
streamlit run app.py
```

The command prints a local URL (normally localhost). Open it in your browser. The left sidebar chooses the output directory and node. The main page shows metrics, a node-level forecast comparison, residual monitoring, and run metadata.

The dashboard is a viewer for a completed run; it does not train models. If it says outputs are missing, run the synthetic script first or enter the correct output path in the sidebar.

## 7. Understand the mathematical pieces

### 7.1 Demand matrix and graph

Demand is a matrix `Y ∈ R^(T×N)`, with T time steps and N nodes. The graph adjacency matrix `A ∈ R^(N×N)` stores whether entities are connected. In the starter, an edge is treated as undirected, and each row is normalized after adding self-loops:

`A_norm[i,j] = A_plus_self[i,j] / sum_k A_plus_self[i,k]`

This makes `A_norm @ y_t` a weighted neighbourhood average for the current signal. If actual supply-chain relations are directed (supplier → manufacturer) or have multiple semantic types, this undirected matrix is only a baseline simplification. Do not erase edge direction or relation semantics in the final research design if they matter to the research question.

### 7.2 Train-only standardization

Each node's mean and standard deviation are fitted using the training interval only:

`z[t,i] = (y[t,i] - mean_train[i]) / scale_train[i]`

The same statistics transform validation and test values. Using the complete dataset to calculate normalisation statistics would leak information from the future. Nodes with near-zero training variation receive scale 1 to avoid division by zero.

### 7.3 Forecast model

For every target timestep t, the model consumes the previous L steps. For each node and each lookback step, it forms a two-channel sequence:

- the node's own standardized demand; and
- a one-hop adjacency-weighted demand signal.

A GRU with shared weights processes the sequence for each node, and a small MLP head emits the forecast. The temporal-only baseline drops the neighbour channel but keeps the general temporal architecture. Sharing the GRU across nodes reduces the parameter count and permits one common temporal model to process all nodes.

This is a deliberately modest architecture; it is intended to be easy to inspect and serve as a baseline. A future extension can add multiple relation channels, graph attention, a learnable adjacency, or a library-provided graph convolution.

### 7.4 Residual signal

After forecasting the next target, compute a per-time-step absolute residual score in standardized space:

`e_t = mean_i(abs(z_hat[t,i] - z[t,i]))`

The standardized residual signal gives the detector a comparable scale across nodes. Validation errors are used to estimate a baseline mean `mu` and standard deviation `sigma` from a recent tail of the validation period.

### 7.5 CUSUM-style detector

The detector updates a one-sided cumulative score:

`S_t = max(0, S_(t-1) + e_t - mu - k)`

where `k = allowance_fraction * sigma`. An alarm occurs if `S_t > h`, where `h = threshold_sigma * sigma` (with a small numerical floor). The detector in the starter is a practical heuristic. The formula does not guarantee a particular false-alarm rate under autocorrelated or nonstationary residuals. Those properties need empirical evaluation and possibly more robust calibration.

The detector monitors the **frozen graph model's** residual; it is not allowed to inspect the injected shift index. The known shift index is only used to assess detector delay and make an illustrative vertical line in synthetic plots.

### 7.6 Lightweight online adapter

For each node i, the adapter computes:

`y_hat_adapted[t,i] = s_i * y_hat_base[t,i] + b_i`

Initial values are `s_i=1`, `b_i=0`, so the adapter starts as the identity function. After the target for the current time step is revealed, it calculates error `r_i = y_hat_adapted_i - y_i` and performs one clipped gradient step:

`s_i <- clip(s_i - eta * 2 * r_i * y_hat_base_i, 0.5, 1.5)`

`b_i <- clip(b_i - eta * 2 * r_i, -2.5, 2.5)`

The code updates the always-on adapter at every test step. The drift-triggered adapter starts updating only after the detector's first alarm. Both are per-node calibrators with 2N scalar parameters; they do not alter the GRU weights.

A research extension can replace this adapter with a small neural output head and fine-tune that head after an alarm. That change should be a separate ablation. It increases complexity and can overfit if each node has few post-shift observations.

## 8. Temporal ordering and leakage prevention

This is one of the most important parts of the project. A misleading evaluation can make a model look better than it is.

For a prediction target at time t:

1. Build input from actual observations at times strictly less than t.
2. Run the model and record each method's prediction for t.
3. Only then reveal actual `y[t]`.
4. Compute residuals and let the detector update its internal score.
5. If the detector has activated the adaptation method, update the adapter using the observed pair `(base_prediction[t], y[t])`.
6. The updated adapter can affect predictions for future times only.

Do not train or tune a model using future targets before its test forecast. Do not calculate scaling statistics using validation/test periods. Do not tune thresholds against the final test series. Do not feed the synthetic `shock_at` value to the detector as an alarm. Do not shuffle time when splitting train/validation/test. Shuffling windows inside the training interval is acceptable for the neural optimizer because every training window still precedes the validation/test intervals.

For real-world online learning, one-step-ahead evaluation assumes target values eventually become available after a known delay. If actual business targets are delayed by multiple days, the online-update timing must model that delay explicitly.

## 9. Synthetic shift designs

Run all four modes rather than relying on one abrupt-change example.

### 9.1 `abrupt`

A subset of nodes experiences an immediate demand-level increase after `shock_at`. This tests recovery when a mean/level shift occurs sharply.

### 9.2 `gradual`

The same subset experiences a ramped increase over a period of approximately 50 time steps. This tests whether the detector responds to a slow distribution change or treats it as ordinary noise/trend.

### 9.3 `noise`

Observation noise increases after `shock_at`. This tests robustness when residual variance changes but the underlying mean pattern changes less.

### 9.4 `correlation`

The strength of neighbour coupling changes after `shock_at`. This is useful because a model can lose accuracy when its learned use of relationships becomes less appropriate.

Run commands:

```powershell
python scripts/run_synthetic_demo.py --shift-kind abrupt --out-dir outputs/abrupt
python scripts/run_synthetic_demo.py --shift-kind gradual --out-dir outputs/gradual
python scripts/run_synthetic_demo.py --shift-kind noise --out-dir outputs/noise
python scripts/run_synthetic_demo.py --shift-kind correlation --out-dir outputs/correlation
```

The exact synthetic generator is in `src/drift_supply/data.py`. Read it and understand its parameters before changing them. When modifying the generator, update the documentation and avoid changing the shift generator after looking at the final experimental results without recording the change.

## 10. Run a multi-seed experiment

A single seed can be misleading. The repository includes a sweep script:

```powershell
python scripts/run_seed_sweep.py --seeds 42 43 44 --epochs 20 --out-dir outputs/seed_sweep
```

This runs every requested shift type for every listed seed and stores:

- one output folder per shift/seed;
- `benchmark_summary.csv` with per-seed/per-method metrics; and
- `benchmark_aggregate.csv` with mean and standard deviation-related aggregate summaries.

For a final internship report, use at least five seeds where feasible, and do not choose only seeds that make your model look good. Save the seed list in your report. The sweep can take longer than one run because it trains two models for every scenario/seed combination. Start with `--epochs 5 --seeds 42` to validate the sweep's directory and aggregation behaviour.

### Report uncertainty, not only means

For each method and scenario, report means and standard deviations. If you make claims about small differences, consider confidence intervals or paired comparisons across the same seeds. Do not treat thousands of node-time predictions as independent replicates if the independent unit is actually a seed or a time series.

## 11. Required baselines and what each tells you

1. **Last value:** predict the previous time step. It is a simple non-neural baseline and can be surprisingly competitive for smooth or highly autocorrelated data.
2. **Temporal GRU, frozen:** tests whether graph context adds information.
3. **Graph-GRU, frozen:** measures model performance before online adaptation.
4. **Graph-GRU + always adapter:** shows the performance of updating a small correction on every newly labelled target.
5. **Graph-GRU + drift-triggered adapter:** measures the trade-off created by waiting for a residual alarm.

The comparison between always-update and triggered-update is especially important. If always-update wins by a large margin but uses many more updates, there may still be an accuracy/efficiency trade-off worth quantifying. If the triggered adapter fails to catch up, that is a real finding that motivates better detection or adaptation strategies.

Do not compare a large graph model trained for many epochs with a weak baseline and then call the difference a contribution. Keep training budgets and data splits clear, and use at least one simple persistence/last-value predictor.

## 12. Metrics and how to interpret them

### 12.1 Forecast accuracy

- **MAE:** average absolute prediction error; robust and easy to interpret in target units.
- **RMSE:** gives larger errors more weight.
- **WAPE:** total absolute error divided by total absolute actual demand, multiplied by 100. WAPE can be unstable if the total actual demand is zero/near zero; explain the denominator in sparse/zero-heavy datasets.

### 12.2 Pre- and post-shift performance

Only computed when a synthetic shift index is known. Compare the same methods before/after the shift. An adapter may have lower average test error but poorer performance before drift. A useful deployment method should not unnecessarily damage stable-period accuracy.

### 12.3 Detection delay

`first_alarm_index - true_synthetic_shift_index`. Positive means the detector alarmed after the injected shift; zero means on the same index; negative means it alarmed before the injected shift. Negative delay is a false or early alarm relative to the injected shift. In complex synthetic scenarios there may also be drift caused by other generator properties; inspect the residual plot before deciding whether an alarm is unreasonable.

### 12.4 False alarms

For the current single-shift synthetic design, report whether the first alarm occurred before the known shift. For multiple shifts or real events, implement event matching with a predeclared tolerance window; do not mark every post-alarm time step as a new false alarm because the detector is latched active after its first alarm in this starter.

### 12.5 Recovery time

The code defines synthetic recovery as the first endpoint of a rolling MAE window that remains below 1.25 times the pre-shift MAE for several consecutive windows. It returns `NaN` if that condition is not reached within the test interval. This is one operational definition, not a universal standard; state the definition explicitly. If the model never returns to the threshold, report “not recovered within test horizon,” not zero.

### 12.6 Update cost

Report the number of adapter updates and its two-scalar-per-node parameter count alongside training/inference wall time. If you later fine-tune neural layers, also record trainable parameters, update steps, optimizer time, and peak memory if measurable.

## 13. Hyperparameters: tune carefully

| Parameter | Starter value | Meaning | Recommended practice |
|---|---:|---|---|
| `lookback` | 14 | Past time steps used to forecast next step | Try 7, 14, 28 if the data frequency supports it |
| `train_end` | 400 | Exclusive training target bound | Choose chronologically based on series length |
| `val_end` | 520 | Exclusive validation bound | Validation must finish before test begins |
| `epochs` | 35 | Maximum training epochs | Use validation loss for checkpoint choice |
| `hidden_size` | 32 | GRU hidden width | Start small; raise only if underfitting is supported by evidence |
| `learning_rate` | 0.003 | Neural training learning rate | Tune on validation only |
| `dropout` | 0.05 | GRU-head regularisation | Small value for the starter; test zero vs nonzero |
| `adapter_learning_rate` | 0.015 | Online adapter update size | Compare cautious values and track stability/clipping |
| `drift_threshold_sigma` | 4.0 | CUSUM threshold multiplier | Tune false alarms/delay on development simulations |
| `drift_allowance_fraction` | 1.0 | CUSUM allowance multiplier | Higher allowance ignores small residual increases; lower values react more easily |
| `seed` | 42 | Random initialisation/generator seed | Repeat across a fixed list |

The exact values are initial convenience settings. They are not claimed to be globally optimal. For research, select hyperparameters with a development/validation protocol, freeze them, and report performance on untouched test intervals. Do not change thresholds after reading a final test result and then report the same test result as if it were independent.

## 14. Real SupplyGraph data: exact workflow

SupplyGraph is a publicly described benchmark from an FMCG supply-chain setting. The source repository contains code and raw dataset folders. You must inspect the version currently available, review its license and dataset terms, and respect restrictions. This starter's MIT licence covers only original starter code; it does not change the terms of SupplyGraph or any third-party artefact.

### 14.1 Clone the source to an ignored raw-data directory

From the project root:

```powershell
New-Item -ItemType Directory -Force data\raw | Out-Null
git clone --depth 1 https://github.com/ciol-researchlab/SupplyGraph.git data/raw/SupplyGraph
```

The `.gitignore` excludes `data/raw/` from your project repository. This prevents nested third-party files from being committed accidentally.

### 14.2 Inspect before writing a mapping

```powershell
python scripts/inspect_supplygraph.py "data/raw/SupplyGraph" --max-files 50
```

The tool lists supported CSV, TSV, and Parquet files with columns and sample rows. It does not read arbitrary pickle files, execute code from the dataset, or automatically understand every graph format. If the dataset is stored in a different format, read the original documentation and inspect it in a controlled way.

### 14.3 Identify the correct information

You need all of the following:

- a chronologically ordered demand/sales-order series for a stable set of nodes/products;
- an explicit definition of the forecast target and its units;
- a meaningful time column or time-step ordering;
- a node ID that remains consistent across observations;
- a graph or relationship file that explains which nodes are connected;
- a decision about whether missing observations mean zero, unknown, not applicable, or a data collection failure;
- an understanding of whether edge direction and relation type matter.

Do not use a classification label or engineered feature as the demand target just because it is numeric. Verify target semantics from the dataset paper and code.

### 14.4 Convert long format to canonical wide format

The converter expects a source CSV with one row per time-node observation, and user-specified column names. For example, if you verify that the source has columns called `day`, `product_id`, and `sales_orders`:

```powershell
python scripts/prepare_long_format.py --input data/raw/observations.csv --output data/processed/demand_matrix.csv --date-col day --node-col product_id --target-col sales_orders --missing-policy error
```

Use the actual names you observed. Do not copy these illustrative names as though they necessarily exist in SupplyGraph. The script refuses duplicate `(time,node)` rows because silently summing duplicates would be a modelling choice, not harmless cleaning.

Policies:

- `error` (default): safest; stop and examine missing cells.
- `zero`: only if domain semantics confirm an absent record represents zero demand.
- `time_interpolate`: only if time interpolation is defensible for the variable and frequency; document that it can suppress abrupt changes.

The output format is one row per timestamp and one column per node ID, with first column `timestamp`. Node columns become the canonical node order.

### 14.5 Build the edge file

Create `data/processed/edges.csv` with `src,dst` columns. The endpoints must use exact same string IDs as demand-matrix column labels. If the source graph is represented by multiple relation types, decide whether to combine them for the baseline and document that simplification. The current loader symmetrizes edges and adds self-loops. It is not a multi-relational directed model.

### 14.6 Pick split cutoffs

Count the rows and understand the data frequency. Choose `train_end` and `val_end` so that:

- training has enough history for at least `lookback` windows;
- validation is long enough to estimate forecast error and calibrate the detector;
- the test interval remains untouched during tuning;
- all splits occur in time order;
- any known event dates are recorded for evaluation only, not passed into the model unless they are legitimate input features available at prediction time.

If there are only a small number of time points, a GRU may be too high-capacity. Use simpler statistical/ML baselines or rolling-origin validation rather than overfitting a deep model.

### 14.7 Run the canonical data experiment

```powershell
python scripts/run_csv_experiment.py --demand data/processed/demand_matrix.csv --edges data/processed/edges.csv --train-end 400 --val-end 520 --out-dir outputs/supplygraph
```

The example split values assume sufficient rows; adjust them after inspecting the length. The script rejects invalid splits. With a real dataset, `shift_index` is not provided, so synthetic-only delay, pre/post shift, and recovery calculations are not emitted. If external event timestamps are available, create a separate event-evaluation protocol and keep the event data out of the detector input.

### 14.8 Validate real-data outputs

Before believing the model results:

1. Plot demand for several low-, medium-, and high-volume nodes.
2. Check missing values, duplicate timestamps and node alignment.
3. Check whether the graph is extremely sparse/dense or contains isolated nodes.
4. Verify that time order is correct and there are no duplicate daily snapshots.
5. Compare with a last-value/seasonal-naive baseline where appropriate.
6. Inspect predictions for a node across the full test interval.
7. Check whether target units are physical demand or standardized values; output metrics should be calculated in original units.
8. Verify that all row counts and node counts are recorded in metadata.
9. If the dataset does not map cleanly to continuous next-day demand, do not force it into the task. Adjust the research question or use a better-fitting public dataset while stating that change clearly.

## 15. How to improve the research method after reproducing the baseline

Implement only one extension at a time. For each extension, define a hypothesis, edit code, add tests, rerun fixed experiments, and update the README/CHANGELOG.

### Extension A: robust residual detector

Compare CUSUM with one detector (e.g., Page-Hinkley) and predeclare evaluation metrics. Calibrate false alarms using validation trajectories and test multiple shift severities. Avoid selecting a threshold solely because it looks good on one plotted shift.

### Extension B: trainable online output head

Replace the affine adapter with a small differentiable layer. After target disclosure, fine-tune only that head with a small replay buffer of recent labelled windows. Compare:

- affine correction;
- trainable output head;
- optional last-layer fine-tuning.

Measure extra compute and overfitting. Replay must only contain labels that would have been available before the prediction being evaluated.

### Extension C: per-group drift monitoring

A global average residual can hide a shift affecting a small subset of nodes. Experiment with group/node-level residual signals, but address multiple testing and false alarm rates. A large number of independent detectors may create spurious alerts; report the trade-off.

### Extension D: graph changes

The starter graph remains fixed. A stronger dynamic graph study might update adjacency when relationships change. Use real graph updates or synthetic edge rewiring with clear control. A graph update should be a separate factor from demand-level drift, or the causes of performance change become confounded.

### Extension E: multi-step forecasting

Extend the head to predict horizons `1, 3, 7` or a similar domain-appropriate set. Evaluate each horizon separately. A method performing well at one-step forecasting may not provide useful early warning several steps ahead.

### Extension F: explainability and uncertainty

Once adaptation is stable, study explanations of how graph neighbourhoods influence predictions, and evaluate whether explanations change under drift. For uncertainty, consider calibrated prediction intervals and coverage under shift. Do not call attention weights faithful explanations without a validity test.

## 16. Common problems and fixes

### `python` or `py` is not recognized

Reinstall Python or fix PATH, then open a new terminal. On Windows, try `py -3.11 --version`.

### `Activate.ps1 cannot be loaded`

Run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in the current PowerShell session or call `.venv\Scripts\python.exe` directly.

### `ModuleNotFoundError: drift_supply`

Run `python -m pip install -e .` from the project root. Confirm the active terminal uses `.venv` Python.

### `pytest` is not recognized

Use `python -m pytest` or install the dev extra with `python -m pip install -e ".[dev]"`.

### `CUDA requested but torch.cuda.is_available() is False`

Use `--device cpu`, or install PyTorch using the official selector for the exact GPU/driver environment. Do not assume that a machine with an NVIDIA GPU automatically has a compatible PyTorch CUDA build.

### Real-data CSV has missing/non-numeric values

Read the error, count the affected cells, and decide whether those values represent zero, missing-at-random, unavailable observations, or a schema problem. Do not fill missing values blindly. Document any imputation and consider a missingness indicator in a later model.

### `No matching edges found`

Inspect the exact strings in the edge endpoints and demand node names. Check whitespace, numeric IDs converted to strings, leading zero loss, case differences and node identifiers. Fix alignment upstream instead of suppressing the error.

### Detector fires too early

Inspect the validation and test residual distributions, baseline trend, variance shifts and residual autocorrelation. Increase threshold/allowance only using a declared validation procedure. Check whether the synthetic series already drifts before the injected event. Report false alarms and not just detection delay.

### Detector never fires

Check that the frozen model's residual changes after the shift, whether the shift is weak relative to noise, the CUSUM threshold, and whether calibration includes an anomalous period. Evaluate more than one shift severity. Do not feed the synthetic shift index into the detector to force a detection.

### Adaptation becomes worse

Reduce adapter learning rate, inspect clipped scale/bias, check whether adaptation starts during a false alarm, or compare an update cooldown. Always report cases where adaptation hurts. A simple affine adapter cannot solve every distribution change.


## 17. GitHub: publish your project cleanly

### 17.1 Decide what should be public

Safe to publish (after review):

- Original code you wrote and are permitted to share.
- Documentation, research plan, synthetic generator, plots generated from synthetic data, tests and a clear requirements file.
- Citations and links to the original public dataset repository.

Do not publish:

- Raw SupplyGraph files unless their terms explicitly permit redistribution.
- Confidential IIT Roorkee lab data or company data.
- `.env`, API keys, passwords, access tokens, database credentials.
- `.venv/`, temporary caches, big checkpoints or output dumps without a reason.
- Code copied from an external repository without reviewing its licence and attribution requirements.

### 17.2 Create a GitHub repository

1. Log in to GitHub.
2. Choose **New repository**.
3. Use `drift-aware-supply-chain-forecasting` as the repository name.
4. Choose a description such as: `Research prototype for drift-aware online graph-temporal demand forecasting with reproducible synthetic shifts and a SupplyGraph data adapter.`
5. Choose Public if you are allowed to share the work, otherwise Private until your supervisor approves.
6. Because you already have a complete local project, create the remote **without** pre-generating another README, .gitignore or licence. That avoids an unnecessary initial merge conflict.
7. Create the repository and copy its HTTPS URL.

### 17.3 Initialise Git locally

Run in the project root:

```powershell
git init -b main
git status --short
git add .
git status --short
git diff --cached --stat
git commit -m "Add initial drift-aware supply-chain forecasting prototype"
```

Inspect the status before adding. If any data or secrets appear, stop and fix `.gitignore` or remove them from the staging area. `git add .` is convenient only after you have reviewed the status and exclusions.

If Git asks who you are, configure the author identity you want associated with your commits:

```powershell
git config --global user.name "Your Name"
git config --global user.email "your-public-or-noreply-email@example.com"
```

Use an email you are comfortable associating with public commits. Do not put a personal secret in the repository.

### 17.4 Add the remote and push

Replace the placeholder URL with the HTTPS URL from your newly created repository:

```powershell
git remote add origin https://github.com/YOUR_USERNAME/drift-aware-supply-chain-forecasting.git
git remote -v
git push -u origin main
```

GitHub authentication may open a browser or use your credential manager. Do not put a personal access token into a script, README, or commit.

If the remote was accidentally created with its own README, do not use `--force` by default. Fetch and reconcile the remote history, or recreate an empty remote before pushing the local commit history.

### 17.5 Recommended commit sequence while working

Use small, meaningful commits rather than a single end-of-internship upload:

```text
chore: add reproducible Python project scaffold
feat: add synthetic supply-chain demand generator
feat: add temporal and graph-temporal forecasting baselines
feat: add residual-based CUSUM drift detector
feat: add always-on and triggered online adapters
feat: add multi-seed evaluation and plots
feat: add dataset inspection and CSV adapter
docs: add full methodology and leakage audit
feat: add Streamlit result dashboard
```

Only use a commit message that describes code actually present. The example sequence is a guide, not a list of claims to copy blindly.

### 17.6 Make the GitHub front page strong

The provided README already includes:

- Project title and question.
- Quickstart instructions.
- Results table from a clearly labelled synthetic sanity run.
- Sample plots.
- Data schema contract and real-data mapping steps.
- Limitations, research roadmap and references.

Before making the repository public, replace the author placeholders in `CITATION.cff`, confirm the chosen licence, add your own actual results, and remove any screenshots or claims that have become inaccurate. Never state that the demo results came from SupplyGraph when they came from synthetic data.

### 17.7 Add a release

After a clean run on a fresh environment:

```powershell
git tag -a v0.1.0 -m "Initial reproducible research baseline"
git push origin v0.1.0
```

Use the GitHub Releases page to create notes describing what works, how it was tested, and limitations. Do not tag a release until tests and the synthetic demo complete successfully.

## 18. Five-minute demo for your professor

Prepare these windows before the meeting: the README, the `metrics.csv`, `forecast_demo.png`, `drift_monitor.png`, and the Streamlit dashboard.

Suggested sequence:

1. **0:00-0:40 — Question.** Explain that you are testing whether residual-triggered updates help a graph-based demand model recover after drift.
2. **0:40-1:20 — Architecture.** Show data matrix, adjacency, GRU forecast, residual monitor, and adapter. Be clear that the baseline model is frozen and the adapter is the part updated online.
3. **1:20-2:10 — Controlled shift.** Show the vertical shift marker and explain that it is only known to the evaluator, not passed into the detector.
4. **2:10-3:10 — Results.** Compare frozen graph model, temporal-only model, last-value baseline, always-update adapter, and triggered adapter. Point to pre/post shift metrics and update counts, not only overall MAE.
5. **3:10-4:00 — Failure/limitations.** Discuss false alarms, detection delay, adaptation instability, or recovery not reached. An honest negative result is stronger than hiding weak experiments.
6. **4:00-5:00 — Next experiment.** Propose the next targeted change (threshold study, more seeds, or real SupplyGraph mapping) and ask the professor to validate the priority.

## 19. Six-week implementation schedule (adjust to the actual internship duration)

### Week 1: environment and reproduction

- Set up Git, Python and VS Code.
- Run all tests, the synthetic demo and dashboard.
- Read `data.py`, `models.py`, `drift.py`, and `experiment.py` until you can explain them without relying on a script output.
- Commit the untouched baseline and save run configuration/output.

**Deliverable:** reproducible baseline and a short architecture diagram.

### Week 2: data understanding and baseline validity

- Review SupplyGraph paper/repository and licence.
- Inspect the actual data files and schema.
- Map the target and graph to canonical CSV only if semantically valid.
- Verify splits, missingness, node alignment, edge direction and baseline metrics.

**Deliverable:** data card, split table, leakage checklist and baseline results.

### Week 3: controlled drift experiments

- Run abrupt, gradual, noise and correlation shifts.
- Use at least three seeds during development.
- Inspect false alarms and detection delay.
- Keep the final test split untouched while tuning thresholds.

**Deliverable:** first comparative result table and drift-monitor plots.

### Week 4: one method improvement

- Choose one extension such as improved residual calibration or a trainable output head.
- State the hypothesis before coding.
- Implement with unit tests and compare on identical seeds/splits.

**Deliverable:** one ablation table with the baseline and modified method.

### Week 5: robust evaluation and presentation layer

- Expand to at least five seeds if compute permits.
- Report uncertainty, update count, runtime and failed cases.
- Improve dashboard labels and documentation.

**Deliverable:** reproducible benchmark report and demo.

### Week 6: report and GitHub finalisation

- Clean up code, run tests from a fresh environment, check `git status` and licence.
- Finish report with methods, results, limitations, and next steps.
- Publish a versioned GitHub release if approved.

**Deliverable:** code repository, experiment artifacts, concise report and final presentation.

This schedule is a planning template, not a promise that a specific dataset will map successfully or a method will improve all metrics.

## 20. What to tell your professor about the implementation's maturity

At the beginning say: “I have an executable research baseline and will validate the data mapping and protocol before claiming the method improves real supply-chain forecasting.”

After a synthetic benchmark, say: “The pipeline works on controlled synthetic shifts; those results validate implementation mechanics only. I am now evaluating robustness across seeds and mapping the method to an appropriate real dataset.”

After real data, give exact dataset version, target definition, split dates/indices, missing-value policy, edge policy, baselines, and measured results. Clearly separate synthetic and real results in every table and plot.

## 21. Final checklist before calling the project complete

### Technical

- [ ] `pytest` passes from a clean environment.
- [ ] Synthetic demo runs from the README command.
- [ ] At least 5 seeds evaluated where feasible.
- [ ] All four shift types evaluated.
- [ ] Last-value and temporal-only baselines reported.
- [ ] Split indices and train-only scaling recorded.
- [ ] Current target is never seen before its forecast is made.
- [ ] Detector thresholds are not tuned using final test performance.
- [ ] Runtime/update count and adapter parameter count included.
- [ ] Negative results and non-recovery cases are reported honestly.

### Data

- [ ] Dataset version and licence checked.
- [ ] Data source cited.
- [ ] Raw data are not included in public GitHub without explicit permission.
- [ ] Node IDs and edges align.
- [ ] Missing-value semantics are justified.
- [ ] Directed/multi-relational simplification is disclosed.

### Research

- [ ] One central hypothesis defined.
- [ ] Related work search performed before claiming novelty.
- [ ] Baselines have a fair protocol.
- [ ] Multiple seeds and uncertainty reported.
- [ ] Synthetic claims clearly labelled.
- [ ] Method limitations and future work discussed.

### Portfolio

- [ ] GitHub README has commands and plots.
- [ ] `CITATION.cff` author placeholder replaced.
- [ ] `git status` contains no data/secrets.
- [ ] Release and changelog match the code.
- [ ] Demo can be run in front of a professor without manual code edits.

## 22. Sources and tooling references

- SupplyGraph paper: https://arxiv.org/abs/2401.15299
- SupplyGraph repository: https://github.com/ciol-researchlab/SupplyGraph
- SupplyGraph project page: https://ciol-researchlab.github.io/works/SupplyGraph/
- PyTorch installation selector: https://pytorch.org/get-started/locally/
- PyTorch Geometric Temporal documentation (optional later): https://pytorch-geometric-temporal.readthedocs.io/
- GitHub create repository documentation: https://docs.github.com/en/repositories/creating-and-managing-repositories/creating-a-new-repository
- GitHub repository quickstart: https://docs.github.com/en/repositories/creating-and-managing-repositories/quickstart-for-repositories

### Papers from the reviewed set

1. Salamai, A. A., & Zogaan, W. A. (2026). *SG-Net: A Spatiotemporal Graph Neural Network for Next-Step Supply-Chain Risk Monitoring via Demand Forecasting, Anomaly Detection, and Product-Relation Classification*. Electronics, 15, 4572.
2. Kosasih, E. E., Margaroli, F., Gelli, S., Aziz, A., Wildgoose, N., & Brintrup, A. (2024). *Towards Knowledge Graph Reasoning for Supply Chain Risk Management Using Graph Neural Networks*. International Journal of Production Research, 62(15), 5596-5612.
3. Zhou, M., & Lu, J. (2025). *Continuous Graph Learning-Based Self-Adaptation for Multi-Stream Concept Drift*. IEEE Transactions on Cybernetics.
4. Zhang, P., Yan, Y., Li, C., Wang, S., Xie, X., Song, G., & Kim, S. (2023). *Continual Learning on Dynamic Graphs via Parameter Isolation*. SIGIR.
5. Gravina, A., & Bacciu, D. (2024). *Deep Learning for Dynamic Graphs: Models and Benchmarks*. IEEE Transactions on Neural Networks and Learning Systems.
6. Tang, J., Xia, L., & Huang, C. (2023). *Explainable Spatio-Temporal Graph Neural Networks*. CIKM.
7. Chen, J., Zheng, X., Li, B., Wang, Z., Guo, Y., & Xia, F. (2026). *Test-Time Adaptation for Graph Learning: A Systematic Survey*. IJCAI 2026 Survey Track.
8. Zheng, G., & Brintrup, A. (2025). *A Machine Learning Approach for Enhancing Supply Chain Visibility with Graph-Based Learning*. Supply Chain Analytics, 11, 100135.
9. Wasi, A. T., Islam, M. S., & Akib, A. R. (2024). *SupplyGraph: A Benchmark Dataset for Supply Chain Planning using Graph Neural Networks*. arXiv:2401.15299.

---

**Keep this principle throughout the project:** simple, reproducible, correctly evaluated ML is a stronger research result than a complicated architecture with unclear data, baselines, or leakage.
