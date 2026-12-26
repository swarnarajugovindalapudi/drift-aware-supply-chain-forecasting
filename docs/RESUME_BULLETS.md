# Resume Bullets and Interview Talking Points

*Accurate, evidence-backed phrasing only — no inflated claims, no confusion between synthetic and real data.*

## 3 Resume Bullets

1. **Built a leakage-audited online forecasting prototype in PyTorch** (`drift_supply`): trained a 4,001-parameter shared Graph-GRU (one-hop neighbor context) and paired it with a 48-parameter per-node affine online adapter gated by CUSUM / Page-Hinkley residual drift detectors across 4 synthetic shift regimes.
2. **Designed a reproducible multi-seed evaluation protocol** (5 seeds, 20 epochs, chronological splits, train-only scaling, paired seed-by-seed t-tests, 14 unit tests): reduced synthetic abrupt-shift MAE from `3.06 ± 0.06` (frozen) to `1.65 ± 0.07` (triggered) with 20–24% fewer updates than always-on adaptation (`1.64 ± 0.07`), while documenting noise-shift and non-recovery failure modes.
3. **Conducted real-data readiness and literature audits**: tuned Page-Hinkley vs. CUSUM on disjoint dev seeds (`101–103`) before testing on held-out seeds (`42–46`) with a no-shift control (exposing a 20% false-alarm rate), and audited SupplyGraph (`LGPL-2.1`, 221 days, 46.1% zeros, duplicate `POP001L12P` ID mismatch) prior to modelling.

## 3 Interview Talking Points

1. **"How did you prevent data leakage?"**
   Every test day uses strictly past observations `[t-14, t-1]` to predict `t`, the `Standardizer` is fit only on training days `[0, 400)`, the detector is calibrated on late validation errors `[460, 520)`, and `shock_at` is never passed to the model or detector. Hyperparameters for Page-Hinkley were tuned on disjoint development seeds (`101–103`) before running held-out final seeds (`42–46`).
2. **"What surprised you / what didn't work?"**
   Three honest negative results: (a) under a `3×` noise shift, both detectors fired immediately even though affine adaptation couldn't reduce error (`2.21` frozen vs. `2.21/2.22`); (b) Page-Hinkley didn't beat CUSUM, and both triggered `1/5` false alarms on the held-out no-shift control despite `0/3` on dev seeds; (c) always-on adaptation beat drift-triggered in `5/5` seeds by a tiny margin (`0.004–0.017` MAE), showing the real trade-off is update savings (`20–24%`), not accuracy.
3. **"Does this prove GNNs work on real supply chains?"**
   No — and I say that upfront. All quantitative results are on controlled synthetic data with a small hand-crafted graph. SupplyGraph was inspected and deferred (`docs/REAL_DATA_ASSESSMENT.md`) because of its duplicate `POP001L12P` ID (`41` columns vs. `40` edge indices), 221-day length, 46.1% zeros, and undocumented units.
