import sys

import numpy as np
import pandas as pd

folder = sys.argv[1] if len(sys.argv) > 1 else "outputs/seed_sweep"
runs = pd.read_csv(f"{folder}/benchmark_summary.csv")


def compare(method_a, method_b, label):
    """Per seed, compute MAE(method_b) - MAE(method_a). Positive = method_a is better."""
    print(f"\n{label}")
    print(f"(difference = MAE of {method_b} minus MAE of {method_a}; positive means {method_a} is better)")
    print(f"{'shift':<12}{'mean diff':>10}{'std':>8}{'wins':>8}{'t-stat':>9}")
    for kind, group in runs.groupby("shift_kind"):
        a = group[group["method"] == method_a].set_index("seed")["MAE"]
        b = group[group["method"] == method_b].set_index("seed")["MAE"]
        diff = (b - a).dropna()  # one number per seed
        n = len(diff)
        mean, std = diff.mean(), diff.std(ddof=1)
        t = mean / (std / np.sqrt(n)) if std > 0 else float("inf")
        wins = int((diff > 0).sum())
        print(f"{kind:<12}{mean:>10.3f}{std:>8.3f}{wins:>5}/{n:<3}{t:>9.1f}")


compare("graph_gru_frozen", "temporal_gru_frozen", "Does the graph help? (frozen models)")
compare("graph_gru_always_adapter", "graph_gru_drift_triggered_adapter",
        "Always-on vs drift-triggered adapter")