# Project Log

A plain-language record of what was done in each task, why it matters, and how to read the results.

## Task 0 — Orientation (2026-12-24)

- **What I did:** Read `README.md`, `PROJECT_GUIDE.md`, `RESEARCH_PLAN.md`, `CHANGELOG.md`, `configs/default.yaml`, all files in `src/drift_supply/`, `app.py`, `scripts/run_seed_sweep.py`, `scripts/inspect_supplygraph.py`, `tests/test_core.py`, `summarize_sweep.py`, and `paired_comparison.py`. Checked the Git repository root, status, and commit history, and ran the existing unit tests.
- **Why:** Before running long experiments or editing code, confirm the actual files match the project brief and make sure Git commands are running inside the project folder (not the stray home-directory repo).
- **Key concept:** Reproducible baselines start with a clean audit: verify data splits (train `[14, 400)`, validation `[400, 520)`, test `[520, 720)`), train-only scaling, causal prediction-before-update ordering, and passing unit tests.
- **Exact commands:**
  - `git rev-parse --show-toplevel`
  - `git status --short`
  - `git log --oneline`
  - `.\.venv\Scripts\python.exe -m pytest`
- **What the results mean:** Everything in the repo matches the brief. Four unit tests pass. `app.py` already reads `temporal_frozen_node_{node_idx}`. `paired_comparison.py` already exists in the project root as an untracked file. Commit history shows `v0.1.0` work (`a0c8a10`, `b2ace05`, `24ca9fc`, `7a96b21`).

## Task 1 — Final 5-Seed Synthetic Benchmark (2026-12-24)

- **What I did:** Ran the full 5-seed (42, 43, 44, 45, 46), 20-epoch synthetic sweep across all four shift types (`abrupt`, `gradual`, `noise`, `correlation`) on CPU, saving outputs to `outputs/seed_sweep_final`. Then ran `summarize_sweep.py` and `paired_comparison.py` on that folder.
- **Why:** Three seeds and 10 epochs are too small to tell whether small differences between methods are real or random luck. Five seeds at 20 epochs give a more reliable estimate of mean, spread (standard deviation), and paired seed-by-seed wins.
- **Key concept:** Paired comparison subtracts two methods' MAE *on the same seed* before averaging. Because both methods see the exact same random data and noise, the paired standard deviation is much smaller and easier to interpret than comparing two overlapping unpaired averages.
- **Exact commands:**
  - `.\.venv\Scripts\python.exe scripts/run_seed_sweep.py --seeds 42 43 44 45 46 --epochs 20 --out-dir outputs/seed_sweep_final`
  - `.\.venv\Scripts\python.exe summarize_sweep.py outputs/seed_sweep_final`
  - `.\.venv\Scripts\python.exe paired_comparison.py outputs/seed_sweep_final`
- **What the results mean:**
  - Adaptation clearly reduces error for abrupt (3.06 -> 1.64/1.65 MAE) and gradual (2.70 -> 1.50/1.52 MAE) shifts, and moderately for correlation shift (1.01 -> 0.91/0.92 MAE).
  - Under the noise shift, the detector still alarms at step 560 (delay 0) in 5/5 seeds, and adaptation does *not* help (2.21 frozen vs 2.21 always / 2.22 triggered).
  - Always-on beat triggered in 5/5 seeds on every shift type by a tiny margin (0.004–0.017 MAE, <1.1%), while triggered used ~20–24% fewer updates (160/200 for abrupt and noise, ~151/200 for gradual, ~153/200 for correlation).
  - Graph vs temporal-only frozen improved: with 5 seeds and 20 epochs, `graph_gru_frozen` beat `temporal_gru_frozen` in 4/5 seeds on abrupt (+0.143 MAE, t=3.3), gradual (+0.119 MAE, t=3.1), and correlation (+0.013 MAE, t=3.1), but only 3/5 on noise (+0.002 MAE, t=0.9). Still modest evidence on synthetic data, not a general claim.
  - Zero alarms occurred before day 560 in all 20 runs (`delay >= 0`).
  - Under the abrupt shift, neither adapter reached the strict recovery criterion (rolling MAE <= 1.25x pre-shift MAE for 3 consecutive 7-day windows) within the test horizon (`0/5` recovered).

## Task 2 — Update README and CHANGELOG (2026-12-24)

- **What I did:** Replaced the old 3-seed, 10-epoch table and the single-run sanity table in `README.md` with the 5-seed, 20-epoch synthetic results (mean ± std), update counts, detection delays, false-alarm counts, paired-comparison summary, noise-shift failure, non-recovery under abrupt shift, and honest limitations. Updated `CHANGELOG.md` under `## Unreleased`.
- **Why:** The front page of the repo should reflect the strongest available experimental evidence and state clearly what is synthetic vs real and what did or did not work.
- **Key concept:** Honest scientific reporting puts uncertainty (mean ± std), negative results (noise shift, non-recovery), and modest evidence (graph vs temporal) right next to the positive findings.
- **Exact commands:** Edited `README.md` and `CHANGELOG.md`; no new experiment was run.
- **What the results mean:** Readers can immediately see both what the prototype demonstrates (adaptation helps abrupt/gradual/correlation shifts with 20–24% fewer updates than always-on) and where it falls short (always-on beats triggered in 5/5 seeds by a small margin, noise shift causes an unhelpful alarm, abrupt shift does not meet the 1.25× recovery bar).

## Task 3 — Page-Hinkley Detector Extension (2026-12-24)

- **What I did:** Wrote the predeclared hypothesis, metrics, and disjoint seed split in `docs/EXTENSION_PAGE_HINKLEY.md` before coding. Added `shift_kind="none"` (no-shift control) and `shift_magnitude` to `src/drift_supply/data.py`, implemented warm-started `PageHinkleyDriftDetector` and `build_drift_detector` in `src/drift_supply/drift.py`, added `detector_type` to `ExperimentConfig` in `src/drift_supply/experiment.py`, added 2 unit tests in `tests/test_core.py`, and built `scripts/compare_detectors.py` to test both detectors on identical frozen-model residual streams.
- **Why:** Test whether updating the reference mean online (Page-Hinkley) gives a better delay vs. false-alarm trade-off than CUSUM's fixed validation baseline mean, without leaking tuning onto the final evaluation seeds.
- **Key concept:** Always tune hyperparameters on separate development seeds (`101, 102, 103`), freeze them, and then evaluate once on held-out final seeds (`42–46`)—including a no-shift control to catch false alarms.
- **Exact commands:**
  - `.\.venv\Scripts\python.exe -m pytest` (6 passed in 4.54s)
  - `.\.venv\Scripts\python.exe scripts/compare_detectors.py --mode dev --epochs 20 --out-dir outputs/detector_comparison`
  - `.\.venv\Scripts\python.exe scripts/compare_detectors.py --mode final --epochs 20 --ph-threshold-sigma 4.0 --ph-allowance-fraction 1.0 --out-dir outputs/detector_comparison`
- **What the results mean:** Page-Hinkley did not beat CUSUM. Both had identical behaviour on 6/9 scenarios, and CUSUM was 0.2–0.8 steps faster on the other 3 (`abrupt_1.5`, `gradual_7.0`, `correlation_0.62`). Crucially, even though `(4.0, 1.0)` had 0/3 false alarms on dev seeds, **both** detectors triggered 1/5 (20%) false alarms on the held-out `none` control runs.

## Task 4 — Related Work and Citation Verification (2026-12-24)

- **What I did:** Verified all four `README.md` citations plus SupplyGraph (`arXiv:2401.15299`), and searched for closely related work in online time-series adaptation (FSNet, OneNet), graph TTA, concept-drift surveys (Gama et al. 2014), and sequential change-point detection (Page 1954, Hinkley 1971). Wrote `docs/RELATED_WORK.md` with links, verification status, and a cautious novelty statement.
- **Why:** Never claim novelty or cite papers blindly. Verify titles, authors, venues, and URLs, and note what was only verified via metadata/summary vs. full PDF.
- **Key concept:** Strong baselines like FSNet (ICLR 2023), OneNet (NeurIPS 2023), and CGLM (IEEE TCyb 2025) already tackle online drift adaptation; a modest prototype should frame its contribution around controlled, leakage-audited evaluation of accuracy vs. update cost.
- **Exact commands:** Web searches only; no code run.
- **What the results mean:** All 4 README citations and SupplyGraph exist and match their described topics. One URL note: search results list SupplyGraph at `github.com/CIOL-SUST/SupplyGraph` while README lists `github.com/ciol-researchlab/SupplyGraph`.

## Task 5 — Real Data Inspection Only: SupplyGraph (2026-12-24)

- **What I did:** Verified `git rev-parse --show-toplevel` and `git check-ignore -v data/raw/SupplyGraph` (ignored by `.gitignore:18:/data/raw/`), cloned `https://github.com/CIOL-SUST/SupplyGraph.git` into `data/raw/SupplyGraph`, read its `LICENSE`, `README.md`, and `Nodes/README.md`, and ran `scripts/inspect_supplygraph.py` plus read-only Python checks on shapes, dates, zeros, duplicates, and edge files. Did **not** map, convert, run experiments on, or commit any raw data.
- **Why:** Always audit licence terms, schema quirks, missing/zero values, duplicates, and series length before deciding whether a real dataset fits the task.
- **Key concept:** Real supply-chain datasets rarely drop straight into a research pipeline. Finding duplicate IDs (`POP001L12P`), 46.1% zeros, missing unit documentation, and only 221 daily time steps early prevents silent bugs and overfitting.
- **Exact commands:**
  - `git rev-parse --show-toplevel`
  - `git check-ignore -v data/raw/SupplyGraph`
  - `git clone --depth 1 https://github.com/CIOL-SUST/SupplyGraph.git data/raw/SupplyGraph`
  - `.\.venv\Scripts\python.exe scripts/inspect_supplygraph.py data/raw/SupplyGraph --max-files 100`
  - Read-only Python inspection of counts, dates, zeros, node IDs, and edges.
- **What the results mean:** SupplyGraph is licensed under **GNU LGPL v2.1** (copyleft/share-alike for derivative library works; no non-commercial restriction). It has 221 contiguous daily rows (2023-01-01 to 2023-08-09), zero NaNs, 46.1% zeros in Sales Order, 41 columns vs. 40 unique node indices (`POP001L12P` is duplicated), and 4 co-membership edge files. A 4,001-parameter GRU is likely **too large** for a ~120–140 day training split without strong regularization or simpler baselines.

## Step 0 / Step 1 — Re-orientation & Real-Data Assessment Document (2026-12-24)

- **What I did:** Re-checked `docs/`, `outputs/`, `git status --short`, `git log --oneline`, and `python -m pytest` (6 passed in 4.78s). Confirmed both `outputs/seed_sweep_final/{benchmark_summary,benchmark_aggregate}.csv` and `outputs/detector_comparison/{dev_tuning_raw,dev_tuning_summary,final_comparison_raw,final_comparison_summary}.csv` already exist on disk. Wrote `docs/REAL_DATA_ASSESSMENT.md` summarizing the SupplyGraph inspection, licence (`LGPL-2.1`), duplicate `POP001L12P` issue, 46.1% zero sparsity, short 221-day horizon, proposed chronological split, and model-size warning.
- **Why:** Keep a single, auditable real-data decision document before deciding whether to run any experiment on real data.
- **Key concept:** Skipping a real dataset when it has unresolved schema bugs (41 columns vs. 40 node indices), high sparsity, and a short time span is a disciplined research decision—not a failure.
- **Exact commands:**
  - `Get-ChildItem docs`, `Get-ChildItem outputs`, `Get-ChildItem outputs\seed_sweep_final -Filter "*.csv"`, `Get-ChildItem outputs\detector_comparison -Filter "*.csv"`
  - `git rev-parse --show-toplevel`, `git status --short`, `git log --oneline`
  - `.\.venv\Scripts\python.exe -m pytest`
- **What the results mean:** Earlier tasks 1–5 are complete. Recommendation in `docs/REAL_DATA_ASSESSMENT.md` is **SKIP** for v0.2.0 (documenting real-data validation as future work), unless you explicitly choose to proceed with documented duplicate handling.

## Decision on Real Data — SKIP for v0.2.0 (2026-12-24)

- **Decision:** **SKIP** evaluating SupplyGraph in this version (`v0.2.0`). SupplyGraph was **inspected but not evaluated**; it is **not** unusable, and real-data validation is left as future work.
- **Reasons:**
  1. `Nodes.csv` has 41 rows / 40 unique node IDs (`POP001L12P` is duplicated into two distinct time series, `POP001L12P` and `POP001L12P.1`), while `EdgesIndex/*.csv` maps only indices `0..39`. Resolving that mismatch properly requires checking upstream author intent before running experiments.
  2. The series is 221 contiguous daily rows (56 test days under a 130/35/56 split) with 46.1% zeros in Sales Order—short for a 4,001-parameter GRU and sensitive to intermittent-demand metrics.
  3. Exact physical units for `Unit/` vs. `Weight/` are not documented inside the CSV headers or upstream `README.md`.
- **Next step for real data:** Revisit SupplyGraph in a future iteration after clarifying `POP001L12P` and units (and comparing against simpler seasonal-naive/linear baselines), or evaluate on another longer, clearly documented multi-product demand dataset.

## Step 2 — Documentation Suite (2026-12-24)

- **What I did:** Created `docs/REPORT.md`, `docs/DEMO_SCRIPT.md`, `docs/RESUME_BULLETS.md`, and `docs/LEARNING_GUIDE.md`. Fixed the SupplyGraph URL in `README.md` (`CIOL-SUST/SupplyGraph`) and updated `CHANGELOG.md`.
- **Why:** Turn the code and experimental logs into a supervisor-ready technical report, a repeatable 5-minute demo, honest resume bullets, and a plain-language study guide.
- **Key concept:** Clear, honest documentation matches every claim to a saved command output and separates proven results from hints and future work.
- **Exact commands:** File writes/edits only.
- **What the results mean:** All project documentation is ready for review and supervisor presentation.

## Step 3 — Final Verification & Handover (2026-12-24)

- **What I did:** Diagnosed `.git/index.lock` (does not exist, 0 git processes running; sandbox blocks writing `.git/`). Verified `CITATION.cff`, ran `pytest` and the README demo command, and completed the Section 21 checklist from `PROJECT_GUIDE.md`.
- **Why:** Confirm the repository is reproducible and clean before the user commits, pushes, or creates `v0.2.0`.
- **Key concept:** A clean release handover verifies tests and demo commands, leaves git pushes/tags to the human owner, and lists remaining governance steps (supervisor approval, licence check, `CITATION.cff`, clean-environment run).

## Step 4 — Detector Policy Extension & 9-Baseline Held-Out Benchmark (2026-12-24)

- **What I did:**
  - Added `DetectorPolicy` (`confirm_window`, `confirm_required`, `cooldown_steps`, `policy_mode` in `{latch, cooldown}`) and strict validation in `src/drift_supply/drift.py` and `src/drift_supply/experiment.py`.
  - Hardened duplicate-header rejection in `load_demand_matrix` and added a `Nodes.csv` duplicate-ID audit warning in `scripts/inspect_supplygraph.py` (keeping SupplyGraph inspection-only).
  - Expanded unit tests in `tests/test_core.py` from `6` to `12` passing tests covering policy behavior, causality, determinism, no shift-metadata leakage, config validation, and CSV/edge validation.
  - Wrote prespecified protocol `docs/EXPERIMENT_PROTOCOL.md` with disjoint dev (`201–205`) and held-out final (`301–310`) seeds.
  - Implemented `scripts/run_full_benchmark.py` (9 baselines including `seasonal_naive_7` and train-only `ridge_ar`) and `scripts/summarize_full_benchmark.py` (aggregate tables, paired 95% t-CIs, 6 plots, `docs/BENCHMARK_SUMMARY.md`).
  - Ran dev tuning (`398.6s`), froze `latch (3, 2, 0)`, and ran final held-out benchmark (`463.8s`) into `outputs/full_benchmark`.
  - Updated `app.py` with explicit synthetic/external notice and policy/cooldown metadata.
- **Key results (SYNTHETIC, seeds `301–310`):**
  - 2-of-3 confirmation reduced `none` false alarms (`3/10 → 2/10`) and unnecessary updates (`35.2 → 15.2`, **−57%**), and eliminated premature alarms across all 5 shifted scenarios (`1/10 → 0/10`) with only `1.0–1.5` steps added delay on abrupt shifts.
  - Cooldown mode (`cooldown_steps=5, 10`) cut updates to `12–19/200` on dev seeds but degraded `abrupt_7.0` MAE severely (`2.88–2.95`), so it was not selected.
  - Strong simple baselines exposed real insights: `seasonal_naive_7` beat all GRUs on `abrupt_7.0` (`1.219` vs. `1.585–1.599`), and `ridge_ar` beat `graph_gru_frozen` on 4 of 5 shifted scenarios.
  - Negative results preserved: noise shift still alarms `10/10` with no accuracy gain; `abrupt_7.0` recovered `0/10`; always-on edged out triggered policies by `0.004–0.020` MAE on shifted scenarios.
