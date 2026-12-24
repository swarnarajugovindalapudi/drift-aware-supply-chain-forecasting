# Data Card: Synthetic Generator & SupplyGraph Inspection Status (`v0.2.0`)

## 1. Primary Benchmark Dataset — SYNTHETIC Simulator
- **Source:** Generated deterministically by `src/drift_supply/data.py:generate_synthetic_supply_chain`.
- **Dimensions:** `T = 720` daily steps × `N = 24` series (products).
- **Structure:** Weekly sine-wave seasonality, small linear trend, Gaussian noise, and a fixed undirected ring-plus-cluster adjacency matrix (row-normalized).
- **Controlled shift scenarios (at day `560`):**
  - `none`: stationary control (no shift).
  - `abrupt`: step jump (`+3.0` or `+7.0`) on nodes `0–7`.
  - `gradual`: linear ramp (`+7.0` over days `560–609`) on nodes `0–7`.
  - `noise`: observation noise std `1.0 → 3.0`.
  - `correlation`: neighbor coupling `0.18 → 0.62`.
- **Licensing:** Authored synthetic generator code under the repository's **MIT License**.
- **Limitations:** Smooth Gaussian demand with zero missingness and a fixed undirected graph; **must never be described as real industrial data**.

## 2. External Real Dataset — SupplyGraph (Inspection Only, NOT Evaluated)
- **Source:** `https://github.com/CIOL-SUST/SupplyGraph` (`arXiv:2401.15299`).
- **Licence:** **GNU Lesser General Public License v2.1 (`LGPL-2.1`)** — copyleft/share-alike for derivative library works. Raw SupplyGraph files are **excluded from Git** via `.gitignore` (`/data/raw/`) and are **not** relicensed under MIT.
- **Inspection status (see `docs/REAL_DATA_ASSESSMENT.md`):**
  - 221 contiguous daily rows (`2023-01-01` to `2023-08-09`), `0` NaNs, `46.1%` zeros in Sales Order.
  - **Unresolved blockers:** `Nodes.csv` has `41` rows but only `40` unique node IDs (`POP001L12P` is duplicated as two distinct series in `Sales Order.csv`: `POP001L12P` and `POP001L12P.1`), while edge indices cover `0..39`. Physical units for `Unit/` vs. `Weight/` are undocumented.
- **Usage in `v0.2.0`:** **Inspection-only.** No real-data training, evaluation, or validation claim is made.
