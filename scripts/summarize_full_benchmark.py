#!/usr/bin/env python
"""Generate aggregate tables, paired statistics, plots, and Markdown summary
from outputs/full_benchmark/final_runs.csv and traces/.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

METHOD_ORDER = [
    "last_value",
    "seasonal_naive_7",
    "ridge_ar",
    "temporal_gru_frozen",
    "graph_gru_frozen",
    "graph_gru_always_adapter",
    "graph_gru_cusum_triggered",
    "graph_gru_ph_triggered",
    "graph_gru_policy_triggered",
    "graph_gru_var_aware_triggered",
]

SHORT_LABEL = {
    "last_value": "Last val",
    "seasonal_naive_7": "Seas-7",
    "ridge_ar": "Ridge AR",
    "temporal_gru_frozen": "Temp GRU",
    "graph_gru_frozen": "Graph GRU",
    "graph_gru_always_adapter": "Always",
    "graph_gru_cusum_triggered": "CUSUM",
    "graph_gru_ph_triggered": "Page-Hinkley",
    "graph_gru_policy_triggered": "Policy (2/3)",
    "graph_gru_var_aware_triggered": "Var-Aware",
}


def _paired_table(df: pd.DataFrame) -> pd.DataFrame:
    pairs = [
        ("temporal_gru_frozen", "graph_gru_frozen", "MAE", ">0 means graph better"),
        ("ridge_ar", "graph_gru_frozen", "MAE", ">0 means graph better"),
        ("graph_gru_cusum_triggered", "graph_gru_always_adapter", "MAE", ">0 means always better"),
        ("graph_gru_policy_triggered", "graph_gru_always_adapter", "MAE", ">0 means always better"),
        ("graph_gru_policy_triggered", "graph_gru_cusum_triggered", "MAE", ">0 means CUSUM better"),
        ("graph_gru_ph_triggered", "graph_gru_cusum_triggered", "MAE", ">0 means CUSUM better"),
        ("graph_gru_var_aware_triggered", "graph_gru_policy_triggered", "MAE", ">0 means Policy better"),
        ("graph_gru_var_aware_triggered", "graph_gru_cusum_triggered", "MAE", ">0 means CUSUM better"),
        ("graph_gru_var_aware_triggered", "graph_gru_always_adapter", "MAE", ">0 means always better"),
    ]
    rows = []
    for scenario in df["scenario"].unique():
        sub = df[df["scenario"] == scenario]
        for a, b, metric, note in pairs:
            da = sub[sub["method"] == a].set_index("seed")[metric]
            db = sub[sub["method"] == b].set_index("seed")[metric]
            common = da.index.intersection(db.index)
            if len(common) < 2:
                continue
            diff = (da.loc[common] - db.loc[common]).to_numpy(dtype=float)
            n = len(diff)
            mean = float(np.mean(diff))
            sd = float(np.std(diff, ddof=1))
            se = sd / np.sqrt(n) if n > 0 else np.nan
            t_crit = float(stats.t.ppf(0.975, df=n - 1)) if n > 1 else np.nan
            t_stat = float(mean / se) if se > 1e-12 else np.nan
            rows.append({
                "scenario": scenario,
                "method_a": a,
                "method_b": b,
                "metric": metric,
                "n_seeds": n,
                "mean_diff": mean,
                "std_diff": sd,
                "ci95_low": mean - t_crit * se,
                "ci95_high": mean + t_crit * se,
                "t_stat": t_stat,
                "wins_b_over_a": int(np.sum(diff > 0)),
                "interpretation": note,
            })
    return pd.DataFrame(rows)


def _plot_mae_bars(agg: pd.DataFrame, out_path: Path) -> None:
    scenarios = ["none", "abrupt_3.0", "abrupt_7.0", "gradual_7.0", "noise_3x", "correlation_0.62"]
    scenarios = [s for s in scenarios if s in set(agg["scenario"])]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharey=False)
    for ax, scen in zip(axes.flat, scenarios):
        sub = agg[agg["scenario"] == scen].set_index("method").reindex([m for m in METHOD_ORDER if m in set(agg["method"])])
        x = np.arange(len(sub))
        ax.bar(x, sub["MAE_mean"], yerr=sub["MAE_std"], capsize=3, alpha=0.85, color="#3b82f6")
        ax.set_xticks(x)
        ax.set_xticklabels([SHORT_LABEL.get(m, m) for m in sub.index], rotation=35, ha="right", fontsize=8)
        ax.set_title(scen)
        ax.set_ylabel("Test MAE")
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("10-Baseline Test MAE (mean ± std across held-out synthetic seeds 301–310)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_tradeoff(agg: pd.DataFrame, out_path: Path) -> None:
    shifted = ["abrupt_3.0", "abrupt_7.0", "gradual_7.0", "noise_3x", "correlation_0.62"]
    shifted = [s for s in shifted if s in set(agg["scenario"])]
    adaptive = [
        ("graph_gru_always_adapter", "o", "Always-on"),
        ("graph_gru_cusum_triggered", "s", "CUSUM (1/1)"),
        ("graph_gru_ph_triggered", "^", "Page-Hinkley"),
        ("graph_gru_policy_triggered", "D", "Policy (2/3)"),
        ("graph_gru_var_aware_triggered", "P", "Var-Aware"),
    ]
    fig, axes = plt.subplots(1, len(shifted), figsize=(3.4 * len(shifted), 3.8), sharey=False)
    if len(shifted) == 1:
        axes = [axes]
    for ax, scen in zip(axes, shifted):
        sub = agg[agg["scenario"] == scen].set_index("method")
        for m, marker, label in adaptive:
            if m in sub.index:
                ax.errorbar(
                    sub.loc[m, "updates_mean"], sub.loc[m, "MAE_mean"],
                    yerr=sub.loc[m, "MAE_std"], marker=marker, markersize=7,
                    capsize=3, label=label, linestyle="none",
                )
        ax.set_title(scen)
        ax.set_xlabel("Mean updates (/200)")
        ax.set_ylabel("Test MAE")
        ax.grid(True, alpha=0.25)
    axes[0].legend(fontsize=8)
    fig.suptitle("Accuracy vs. Update-Count Trade-off (synthetic seeds 301–310)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_trace(trace_path: Path, out_forecast: Path, out_signal: Path, title_prefix: str, shock_at: int | None) -> None:
    df = pd.read_csv(trace_path)
    t = df["time_index"]

    fig, ax = plt.subplots(figsize=(12, 4.6))
    ax.plot(t, df["actual_node0"], label="Actual (node 0)", linewidth=1.8, color="#111827")
    ax.plot(t, df["graph_frozen_node0"], label="Graph-GRU (frozen)", alpha=0.8)
    ax.plot(t, df["always_node0"], label="Always-on adapter", alpha=0.8)
    ax.plot(t, df["policy_node0"], label="Policy-triggered adapter", alpha=0.9, linestyle="--")
    if shock_at is not None:
        ax.axvline(shock_at, color="#dc2626", linestyle="--", label=f"True shift ({shock_at})")
    c_alarms = t[df["cusum_alarm"] == 1].tolist()
    p_alarms = t[df["policy_alarm"] == 1].tolist()
    if c_alarms:
        ax.axvline(c_alarms[0], color="#f59e0b", linestyle=":", linewidth=1.5, label=f"CUSUM alarm ({c_alarms[0]})")
    if p_alarms:
        ax.axvline(p_alarms[0], color="#10b981", linestyle="-.", linewidth=1.3, label=f"Policy alarm ({p_alarms[0]})")
    ax.set_title(f"{title_prefix}: observed vs. predicted (retrospective visualization)")
    ax.set_xlabel("Time index")
    ax.set_ylabel("Demand units (synthetic)")
    ax.legend(ncol=3, fontsize=8)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_forecast, dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 3.8))
    ax.plot(t, df["base_error_z"], label="Frozen graph-GRU standardized MAE", color="#2563eb")
    if shock_at is not None:
        ax.axvline(shock_at, color="#dc2626", linestyle="--", label=f"True shift ({shock_at})")
    for idx, a in enumerate(c_alarms[:5]):
        ax.axvline(a, color="#f59e0b", linestyle=":", alpha=0.8, label="CUSUM alarm" if idx == 0 else None)
    for idx, a in enumerate(p_alarms[:5]):
        ax.axvline(a, color="#10b981", linestyle="-.", alpha=0.8, label="Policy alarm" if idx == 0 else None)
    ax.set_title(f"{title_prefix}: residual monitoring signal and alarms")
    ax.set_xlabel("Time index")
    ax.set_ylabel("Mean abs. standardized residual")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_signal, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", help="Path containing final_runs.csv (e.g. outputs/full_benchmark)")
    parser.add_argument("--images-dir", default="docs/images")
    parser.add_argument("--summary-md", default="docs/BENCHMARK_SUMMARY.md")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    img_dir = Path(args.images_dir)
    img_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(run_dir / "final_runs.csv")
    meta = json.loads((run_dir / "benchmark_metadata.json").read_text(encoding="utf-8"))

    agg = df.groupby(["scenario", "method"], as_index=False).agg(
        n_seeds=("seed", "nunique"),
        MAE_mean=("MAE", "mean"),
        MAE_std=("MAE", "std"),
        RMSE_mean=("RMSE", "mean"),
        RMSE_std=("RMSE", "std"),
        WAPE_mean=("WAPE_pct", "mean"),
        pre_MAE_mean=("pre_shift_MAE", "mean"),
        post_MAE_mean=("post_shift_MAE", "mean"),
        detect_rate=("detected", "mean"),
        premature_count=("premature_alarm", lambda s: int(np.sum(s.fillna(False).astype(bool)))) if "premature_alarm" in df.columns else ("false_alarm", lambda s: int(np.sum(s.fillna(False).astype(bool)))),
        missed_count=("missed_detection", lambda s: int(np.sum(s.fillna(False).astype(bool)))) if "missed_detection" in df.columns else ("detected", lambda s: 0),
        fa_rate=("false_alarm", "mean"),
        delay_n=("detection_delay_steps", lambda s: int(np.isfinite(s.to_numpy(dtype=float)).sum())),
        delay_mean=("detection_delay_steps", "mean"),
        delay_std=("detection_delay_steps", "std"),
        offset_mean=("first_alarm_offset_signed", "mean") if "first_alarm_offset_signed" in df.columns else ("detection_delay_steps", lambda s: np.nan),
        updates_mean=("update_count", "mean"),
        update_frac_mean=("update_fraction", "mean"),
        recovered_count=("recovery_time_steps", lambda s: int(np.isfinite(s.to_numpy(dtype=float)).sum())),
        latency_ms_mean=("policy_loop_ms", "mean"),
    )
    agg.to_csv(run_dir / "aggregate_summary.csv", index=False)
    (run_dir / "aggregate_summary.json").write_text(
        json.dumps({"metadata": meta, "results": agg.to_dict(orient="records")}, indent=2),
        encoding="utf-8",
    )

    paired = _paired_table(df)
    paired.to_csv(run_dir / "paired_comparisons.csv", index=False)

    _plot_mae_bars(agg, img_dir / "benchmark_mae_bars.png")
    _plot_tradeoff(agg, img_dir / "benchmark_tradeoff_updates_mae.png")

    trace_seed = meta.get("trace_seed", 301)
    abrupt_trace = run_dir / "traces" / f"abrupt_7.0_seed_{trace_seed}.csv"
    if abrupt_trace.exists():
        _plot_trace(
            abrupt_trace,
            img_dir / "benchmark_forecast_abrupt.png",
            img_dir / "benchmark_detector_signal.png",
            f"Abrupt +7.0 (seed {trace_seed})",
            shock_at=560,
        )
    none_trace = run_dir / "traces" / f"none_seed_{trace_seed}.csv"
    if none_trace.exists():
        # Prefer a seed that actually triggered a false alarm if available in traces
        _plot_trace(
            none_trace,
            img_dir / "benchmark_no_shift_forecast.png",
            img_dir / "benchmark_no_shift_control.png",
            f"No-shift control (seed {trace_seed})",
            shock_at=None,
        )

    # Write plain-language Markdown summary directly from computed tables.
    lines = [
        "# Held-Out Synthetic Benchmark Summary (`v0.2.0`)",
        "",
        "*All results below are on **SYNTHETIC** data only (not real supply-chain validation).*",
        "",
        f"- **Held-out seeds:** `{meta['seeds']}` (`n = {len(meta['seeds'])}`)",
        f"- **Epochs:** `{meta['epochs']}` (CPU, `torch {meta['machine']['torch']}`, `python {meta['machine']['python']}`)",
        f"- **Frozen policy:** `{meta['frozen_policy']}`",
        f"- **Wall-clock time:** `{meta['total_wall_seconds']:.1f}s`",
        "",
        "## Test MAE (mean ± std across seeds)",
        "",
    ]
    scenarios = ["none", "abrupt_3.0", "abrupt_7.0", "gradual_7.0", "noise_3x", "correlation_0.62"]
    scenarios = [s for s in scenarios if s in set(agg["scenario"])]
    header = "| Method | " + " | ".join(scenarios) + " |"
    sep = "|---|" + "|".join(["---:" for _ in scenarios]) + "|"
    lines.extend([header, sep])
    for m in METHOD_ORDER:
        row_cells = []
        for s in scenarios:
            hit = agg[(agg["scenario"] == s) & (agg["method"] == m)]
            if hit.empty:
                row_cells.append("—")
            else:
                row_cells.append(f"{hit['MAE_mean'].iloc[0]:.3f} ± {hit['MAE_std'].iloc[0]:.3f}")
        lines.append(f"| `{m}` | " + " | ".join(row_cells) + " |")

    lines.extend([
        "",
        "## Adaptive Policies: False Alarms, Post-Shift Delay, and Update Cost",
        "",
        "*`Delay` reports **nonnegative post-shift detection delay** only over valid post-shift detections (`delay_n / n_seeds`). Premature pre-shift alarms from latching detectors are excluded from `Delay` and counted separately under `Premature / FA` and `Missed`.*",
        "",
        "| Scenario | Policy | Post-shift detect | Premature / FA rate | Missed | Post-shift delay (mean ± std, n) | Updates (/200) | Recovered |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for s in scenarios:
        for m in ["graph_gru_always_adapter", "graph_gru_cusum_triggered", "graph_gru_ph_triggered", "graph_gru_policy_triggered", "graph_gru_var_aware_triggered"]:
            hit = agg[(agg["scenario"] == s) & (agg["method"] == m)]
            if hit.empty:
                continue
            r = hit.iloc[0]
            if np.isfinite(r["delay_mean"]) and int(r["delay_n"]) > 0:
                delay_std = f"{r['delay_std']:.1f}" if np.isfinite(r["delay_std"]) else "0.0"
                delay_str = f"{r['delay_mean']:.1f} ± {delay_std} (n={int(r['delay_n'])})"
            else:
                delay_str = "—"
            rec_str = f"{int(r['recovered_count'])}/{int(r['n_seeds'])}" if s != "none" else "—"
            missed_str = f"{int(r['missed_count'])}/{int(r['n_seeds'])}" if (s != "none" and m != "graph_gru_always_adapter") else "—"
            lines.append(
                f"| `{s}` | `{SHORT_LABEL[m]}` | {r['detect_rate']:.2f} | {r['fa_rate']:.2f} | "
                f"{missed_str} | {delay_str} | {r['updates_mean']:.1f} ({100*r['update_frac_mean']:.1f}%) | {rec_str} |"
            )

    Path(args.summary_md).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {run_dir / 'aggregate_summary.csv'}, {run_dir / 'paired_comparisons.csv'}, {args.summary_md}, and plots in {img_dir}")


if __name__ == "__main__":
    main()
