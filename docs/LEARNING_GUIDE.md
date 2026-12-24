# Learning Guide: Concepts and Interview Prep

Plain-language explanations of every core concept in this repository, with concrete examples from this project.

## 1. Core Concepts

1. **Chronological split (time-ordered train/val/test):** Splitting data by *time*, never randomly. *Project example:* train targets `[14, 400)`, validation `[400, 520)`, test `[520, 720)` in `experiment.py`.
2. **Data leakage:** Letting future information sneak into training or tuning. *Example:* computing the mean/std across all 720 days instead of `demand[:400]`, or tuning CUSUM threshold on test days.
3. **Train-only standardization:** Subtracting the training mean and dividing by the training std (`Standardizer.fit(demand[:train_end])`). Makes nodes with different demand scales comparable without peeking at test.
4. **Lookback window (`L = 14`):** How many past days the model reads to predict tomorrow (`t`).
5. **One-hop neighbor average (graph context):** For each product, average the demand of its graph neighbors using the normalized adjacency matrix `A @ x`. In `models.py`, this gives a second input channel alongside the product's own demand.
6. **Shared GRU (`hidden_size=32`):** One small recurrent network (`4,001` parameters total) reused for all 24 products, reducing parameter count and preventing per-node overfitting.
7. **Concept drift:** When the relationship between past inputs and future demand changes over time. *Project types:* `abrupt` (+7 jump), `gradual` (50-day ramp), `noise` (3× variance), `correlation` (stronger neighbor coupling).
8. **Residual:** Prediction error (`predicted - actual`). In standardized space, a sudden jump in mean absolute residual signals that the frozen model no longer fits the data.
9. **CUSUM (Cumulative Sum detector):** Adds up `(error - baseline_mean - allowance)` over time (floored at 0) and alarms when the sum passes `threshold`. Good at catching small, sustained shifts.
10. **Page-Hinkley detector:** Similar cumulative test, but compares incoming errors against a *running* mean instead of a fixed validation mean. In our test it did not beat CUSUM because the running mean drifted up slightly during pre-alarm growth.
11. **Online affine adapter:** Two numbers per product (`scale`, `bias`; 48 parameters total): `adapted = scale * base + bias`. Cheap and interpretable, updated by one clipped gradient step after each actual target is revealed.
12. **Latching alarm:** Once the detector fires, it stays active for the rest of the test period. That means triggered adaptation only saves updates *before* the alarm (`160` vs. `200` on abrupt/noise = `20%` saved).
13. **Paired comparison:** Comparing two methods by subtracting their MAE *on the same seed* before averaging. Removes seed-to-seed noise, which is why `paired_comparison.py` gave `t = 4.5–9.0` for tiny `0.004–0.017` always-vs-triggered differences.
14. **No-shift control:** A test run with zero drift (`shift_kind="none"`) to measure how often the detector cries wolf (false alarms). Our control caught a `1/5` (20%) false-alarm rate that dev seeds (`0/3`) missed.
15. **Development vs. final seeds:** Using one set of random seeds (`101–103`) to pick settings and a completely separate set (`42–46`) to report final numbers.

## 2. 15 Likely Interview Questions & Short Honest Answers

1. **Why not just retrain the whole neural network every day?** Retraining is slower and can overfit a handful of new post-drift days; a 48-parameter affine head is fast, interpretable, and easy to audit.
2. **Is this a reproduction of SG-Net?** No. It is a small 4,001-parameter shared Graph-GRU used to isolate and test residual-triggered online adaptation.
3. **Why did you use synthetic data?** To control *when*, *where*, and *what kind* of drift happens, so we can measure detection delay, false alarms, and recovery cleanly before touching messy real data.
4. **How do you know your online loop doesn't leak the future?** In `experiment.py`, predictions are computed and saved *before* `detector.update` and `adapter.update` ever see `demand[t]`.
5. **What is the biggest weakness of a latching detector?** Once it alarms (even on noise or a false alarm), it updates forever. A cooldown/reset rule is an obvious next step.
6. **Why did adaptation fail on the noise shift?** Higher variance raises absolute error symmetrically around the mean; shifting a product's scale and bias cannot remove zero-mean random noise.
7. **Why did Page-Hinkley not beat CUSUM here?** On 6/9 scenarios they were identical; on 3/9 CUSUM was 0.2–0.8 steps faster because Page-Hinkley's running mean absorbed part of the early residual rise.
8. **Why did you get 20% false alarms on final seeds after 0% on dev seeds?** Three dev seeds is a small sample — getting 0/3 doesn't prove a 0% true false-alarm rate. That's why evaluating on held-out seeds is essential.
9. **Does adding the graph definitely help?** On our 5-seed synthetic sweep, yes modestly (`4/5` seeds on abrupt, gradual, and correlation, `t = 3.1–3.3`), but only on a hand-crafted graph — not proven for real supply chains.
10. **Always-on beat triggered in 5/5 seeds. Does that mean triggered failed?** Not completely: triggered trailed by only `0.004–0.017` MAE (`<1.1%`) while saving `20–24%` of updates. Whether that trade-off is worth it depends on update cost.
11. **Why did neither adapter "recover" on the abrupt shift (`0/5`)?** Under the strict criterion (`rolling MAE <= 1.25× pre-shift MAE` for 3 consecutive windows), MAE dropped roughly in half (`3.06 → 1.64`) but didn't return all the way to pre-shift error levels within 160 days.
12. **What is WAPE and when is it risky?** Weighted Absolute Percentage Error (`sum|err| / sum|actual| × 100`). It becomes unstable when total actual demand is near zero, which matters on sparse real datasets.
13. **Why didn't you evaluate SupplyGraph yet?** Inspection found a duplicate node ID (`POP001L12P`: 41 columns vs. 40 edge indices), 46.1% zeros, undocumented physical units, and only 221 days — better to resolve those first than run a flawed experiment.
14. **How would you strengthen this project for production or a paper?** Resolve/add real benchmarks, add variance-aware drift detection with reset/cooldown, compare against stronger online baselines (FSNet, OneNet), and test multi-step horizons.
15. **Why keep `paired_comparison.py` and unit tests?** Unit tests catch shape/math/leakage regressions early (`pytest`), and paired comparisons control for random seed variability so small differences aren't misread as noise.
