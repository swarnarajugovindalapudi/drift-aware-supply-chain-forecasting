# Real-Data Assessment: SupplyGraph (Inspection Only)

*Status: Inspection completed on `data/raw/SupplyGraph` (ignored by `.gitignore:18:/data/raw/`). No data have been mapped, converted, trained on, evaluated on, or committed.*

## 1. Source and Licence

- **Repository cloned:** `https://github.com/CIOL-SUST/SupplyGraph.git` (shallow clone `--depth 1` into `data/raw/SupplyGraph`).
  - Note: `README.md` currently lists the older URL `https://github.com/ciol-researchlab/SupplyGraph`.
- **Licence file:** `data/raw/SupplyGraph/LICENSE`
- **Exact licence name:** **GNU Lesser General Public License, Version 2.1, February 1999** (`LGPL-2.1`).
- **Key terms:** Copyleft / **share-alike** for derivative library works (modified library versions must stay under LGPL-2.1 with source code). No non-commercial restriction; permits copying, verbatim redistribution, and linking.
- **Implication for this repo:** Our starter code is MIT-licensed. Keep all raw SupplyGraph files **out** of Git (already enforced by `.gitignore:18:/data/raw/`) and cite the original paper (`arXiv:2401.15299`) and repository.
- **Paper licence vs. data licence:** Checked `LICENSE` in the GitHub repo (LGPL-2.1). arXiv preprint licence was **not** opened or verified here.

## 2. File Formats and Inventory

- Total tabular files found by `scripts/inspect_supplygraph.py`: **21 CSV files** (plus `.ipynb`, `.md`, `.png`).
- Trailing-space quirk in filenames: `Unit\Sales Order.csv` has **no** trailing space, whereas `Weight\Sales Order .csv` and both `Production .csv` files **have** a trailing space before `.csv`.
- All 8 temporal CSVs under `Raw Dataset\Homogenoeus\Temporal Data\` (note spelling `Homogenoeus` in the upstream folder name) have shape **`(221, 42)`**: 1 `Date` column + 41 product columns.

| File (under `Temporal Data\`) | Shape | Date range | Sorted | Duplicate dates | NaN cells | Zero cells (%) |
|---|---|---|---|---:|---:|---:|
| `Unit\Delivery To distributor.csv` | (221, 42) | 2023-01-01 to 2023-08-09 | Yes | 0 | 0 | 35.8% |
| `Unit\Factory Issue.csv` | (221, 42) | 2023-01-01 to 2023-08-09 | Yes | 0 | 0 | 43.9% |
| `Unit\Production .csv` | (221, 42) | 2023-01-01 to 2023-08-09 | Yes | 0 | 0 | 62.0% |
| `Unit\Sales Order.csv` | (221, 42) | 2023-01-01 to 2023-08-09 | Yes | 0 | 0 | 46.1% |
| `Weight\Delivery to Distributor.csv` | (221, 42) | 2023-01-01 to 2023-08-09 | Yes | 0 | 0 | 35.8% |
| `Weight\Factory Issue.csv` | (221, 42) | 2023-01-01 to 2023-08-09 | Yes | 0 | 0 | 46.2% |
| `Weight\Production .csv` | (221, 42) | 2023-01-01 to 2023-08-09 | Yes | 0 | 0 | 62.0% |
| `Weight\Sales Order .csv` | (221, 42) | 2023-01-01 to 2023-08-09 | Yes | 0 | 0 | 46.1% |

## 3. Candidate Target and Units

- **Best candidate for demand:** `Unit\Sales Order.csv` (range `0.0` to `29,251.0`, mean `855.67`) or `Weight\Sales Order .csv` (range `0.0` to `538.22`, mean `13.12`).
- **Units:** Exact physical unit labels (e.g., pieces/cases for `Unit`, kg vs. metric tons for `Weight`) are **not documented** inside the CSV headers or the upstream `README.md` (**unverified**).
- **Sparsity:** **46.1%** of daily product-level observations in both Sales Order files are `0.0`. This is intermittent demand, not smooth continuous demand like the synthetic sine-wave generator.

## 4. Time Ordering, Nodes, and ID Consistency

- **Time ordering:** 221 contiguous daily rows (`2023-01-01` to `2023-08-09`), strictly ascending, all consecutive day differences equal `1` (`{1: 220}`).
- **Duplicate node ID bug in upstream data:**
  - `Nodes\Nodes.csv` has **41 rows, 40 unique** — **`POP001L12P`** appears twice.
  - `Sales Order.csv` has **41 product columns**; pandas auto-renames the second column to `POP001L12P.1`.
  - The two columns are **distinct time series** (`POP001L12P` has 164 nonzero days; `POP001L12P.1` has 171 nonzero days).
  - `Edges\EdgesIndex\*.csv` maps indices `0..39` (**40 nodes only**), creating a **41-column vs. 40-index mismatch**.
- **Missing values:** 0 `NaN` cells across all 8 temporal CSVs.

## 5. Edge Files and Direction

All 4 edge files under `Raw Dataset\Homogenoeus\Edges\` encode **undirected co-membership** (not supplier-to-buyer flows):

| File | Rows | Columns | Unique `(node1, node2)` pairs | Reverse pair present | Self-loops |
|---|---:|---|---:|---:|---:|
| `Edges (Plant).csv` | 1,647 | `['Plant', 'node1', 'node2']` | 504 | 57.1% | 0 |
| `Edges (Product Group).csv` | 188 | `['node1', 'node2', 'GroupCode']` | 182 | 3.3% | 0 |
| `Edges (Product Sub-Group).csv` | 52 | `['node1', 'node2', 'SubGroupCode']` | 51 | 11.8% | 0 |
| `Edges (Storage Location).csv` | 3,046 | `['Storage Location', 'node1', 'node2']` | 936 | 57.9% | 0 |

Repeated `(node1, node2)` rows occur because two products can share multiple plants or storage locations. Our baseline loader (`load_adjacency_from_edges`) symmetrizes edges and adds self-loops, which matches co-membership semantics reasonably well, **but** discards multi-relation edge types unless handled separately.

## 6. Verified vs. Unverified

- **Verified (read directly from cloned files):** Licence (`LGPL-2.1`), file inventory, shapes, date range, sorting, zero-fraction, NaN counts, duplicate `POP001L12P`, `0..39` edge indices (`EdgesIndex (Product Group).csv` min/max `0..39`), edge row counts/columns/symmetry/self-loops, **non-identity** of the two Sales Order columns (`POP001L12P`: 164 nonzero, mean `740.15`, max `12,016.0`; `POP001L12P.1`: 171 nonzero, mean `530.06`, max `1,930.0`), and absence of any disambiguation in `Code/Developing heterogeneous graph/code.ipynb`.
- **Unverified (not checked in paper PDF or upstream notebook):** Exact physical units of `Unit/` and `Weight/`, root cause of the duplicate `POP001L12P` column, whether `0.0` always means zero demand vs. unreported order, and arXiv preprint licence.

## 7. Proposed Chronological Split & Model-Size Check

With `T = 221` daily rows and `lookback = 14`:
- **Training targets:** `[14, 130)` → 116 days (× 40 nodes ≈ 4,640 node-day targets).
- **Validation targets:** `[130, 165)` → 35 days (provides ~20 late validation steps for detector calibration).
- **Test targets:** `[165, 221)` → 56 days.
- **Model-size warning:** A **4,001-parameter GRU (`hidden_size=32`) is relatively large** for only 116 training days, and with 46.1% zeros there is substantial risk of overfitting or flat/zero predictions. If evaluated, include strong simple baselines (last value, 7-day seasonal naive) and consider a smaller `hidden_size` (e.g., 8–16) — keeping any tuning strictly on validation.

## 8. Recommendation: **SKIP for the v0.2.0 prototype** (with optional conditional PROCEED)

**Recommended: SKIP for now (document real-data validation as future work).**
Reasons:
1. The duplicate node ID (`POP001L12P` / `POP001L12P.1`) vs. 40 edge indices (`0..39`) cannot be resolved reliably without checking upstream author intent/code — guessing risks silent misalignment.
2. Only **221 daily time points** (56 test days) with **46.1% zeros** makes it a weak testbed for residual-triggered drift detection compared to a longer, denser multi-product demand series.
3. Exact physical units (`Unit` vs. `Weight`) are undocumented in the repo files.

**If you still choose PROCEED**, I will resolve `POP001L12P` cleanly (or document dropping the ambiguous duplicate pair), map `Unit\Sales Order.csv` + one documented edge file (e.g., `Edges (Product Group).csv`), run 5 seeds (`42–46`) with train-only scaling and frozen validation-calibrated detector settings into `outputs/real_supplygraph`, and report MAE/RMSE/WAPE, alarms, and update counts with zero shift-delay/recovery claims.
