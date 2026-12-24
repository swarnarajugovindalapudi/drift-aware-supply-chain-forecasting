# 5-Minute Supervisor Demo Script

*Honest framing first: state clearly that all results shown are on **SYNTHETIC** data, that the model is a 4,001-parameter graph-temporal GRU (not SG-Net), and that the online adapter updates only a 48-parameter per-node scale-and-bias head.*

## Minute 0:00–0:45 — Research Question & Method
- **Say:** "I tested whether a residual-triggered online adapter can recover next-step demand forecasting accuracy after drift using fewer updates than always-on adaptation."
- **Open:** `README.md` (top results table) and briefly point to `src/drift_supply/models.py` (shared GRU + one-hop neighbor average) and `src/drift_supply/online.py` (48-param affine head).

## Minute 0:45–1:45 — Controlled Shift & Leakage-Safe Loop
- **Say:** "Each day uses strictly past observations (`[t-14, t-1]`) to predict `t`. Only *after* `y[t]` is revealed do the detector and adapter update. The detector never sees the shift date (`560`)."
- **Open:** `outputs/seed_sweep_final/abrupt/seed_42/forecast_demo.png` and `drift_monitor.png` (or run the dashboard):
  ```powershell
  .\.venv\Scripts\Activate.ps1
  streamlit run app.py
  ```
  In the sidebar, enter `outputs/seed_sweep_final/abrupt/seed_42` (or `outputs/synthetic_demo`).

## Minute 1:45–3:00 — 5-Seed Results & Paired Comparison
- **Run live (takes <2 seconds):**
  ```powershell
  python summarize_sweep.py outputs/seed_sweep_final
  python paired_comparison.py outputs/seed_sweep_final
  ```
- **Highlight:**
  - Adaptation drops MAE sharply on abrupt (`3.06 → 1.64/1.65`) and gradual (`2.70 → 1.50/1.52`) shifts, modestly on correlation (`1.01 → 0.91/0.92`).
  - Triggered saves **20–24%** of updates (`151–160` vs. `200`), while always-on wins `5/5` seeds by a tiny margin (`0.004–0.017` MAE).
  - Graph beats temporal-only in `4/5` seeds on abrupt, gradual, and correlation (`t = 3.1–3.3`), and `3/5` on noise.

## Minute 3:00–4:00 — Failure Cases & Page-Hinkley Extension
- **Open:** `docs/EXTENSION_PAGE_HINKLEY.md` (Section 6).
- **Highlight honest negative results:**
  - On the **noise shift** (`3×` std), both detectors alarm at day 560, and adaptation does **not** help (`2.21` frozen vs. `2.21/2.22`).
  - Under the **abrupt `+7` shift**, neither adapter met the strict `1.25×` pre-shift rolling-MAE recovery criterion (`0/5`).
  - **Page-Hinkley did not beat CUSUM** (identical on 6/9 scenarios, marginally slower on 3/9), and **both** had `1/5` (20%) false alarms on the held-out no-shift control despite `0/3` on dev seeds.

## Minute 4:00–5:00 — Real-Data Inspection & Next Experiment
- **Open:** `docs/REAL_DATA_ASSESSMENT.md`.
- **Say:** "I cloned and inspected SupplyGraph (`LGPL-2.1`) without evaluating it yet. It has 221 daily rows, `46.1%` zeros, undocumented physical units, and a duplicate `POP001L12P` node ID (`41` columns vs. `40` edge indices). My next step is to resolve those data issues (or select a longer benchmark), add a variance-aware/reset detector policy, and compare against stronger online baselines such as FSNet or OneNet."
