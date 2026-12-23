import sys

import pandas as pd

folder = sys.argv[1] if len(sys.argv) > 1 else "outputs/seed_sweep"
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)

runs = pd.read_csv(f"{folder}/benchmark_summary.csv")

# 1. Average MAE for each method under each kind of change (rows = method)
mae = runs.pivot_table(index="method", columns="shift_kind", values="MAE", aggfunc="mean")
print("Average test MAE over seeds (lower is better)")
print(mae.round(2).to_string(), "\n")

# 2. Spread across seeds, to judge whether differences are real or luck
std = runs.pivot_table(index="method", columns="shift_kind", values="MAE", aggfunc="std")
print("Standard deviation of MAE across seeds")
print(std.round(2).to_string(), "\n")

# 3. After the change only
post = runs.pivot_table(index="method", columns="shift_kind", values="post_shift_MAE", aggfunc="mean")
print("Average MAE AFTER the change")
print(post.round(2).to_string(), "\n")

# 4. Detector behaviour (one row per run, using the triggered method)
det = runs[runs["method"] == "graph_gru_drift_triggered_adapter"]
print("Detector results per run (delay < 0 means alarm BEFORE the change)")
print(det[["shift_kind", "seed", "first_alarm", "detection_delay_steps", "triggered_updates"]].to_string(index=False))