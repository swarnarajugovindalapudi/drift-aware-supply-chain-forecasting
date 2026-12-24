#!/usr/bin/env python
"""Run reproducible synthetic-shift experiments over multiple seeds and shift types."""
from __future__ import annotations
import argparse
from pathlib import Path
import sys
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from drift_supply.data import generate_synthetic_supply_chain
from drift_supply.config import load_yaml_config, DEFAULT_CONFIG
from drift_supply.experiment import ExperimentConfig, run_experiment


def main() -> None:
    config_probe = argparse.ArgumentParser(add_help=False)
    config_probe.add_argument("--config", default=str(DEFAULT_CONFIG))
    probe_args, _ = config_probe.parse_known_args()
    cfg = load_yaml_config(probe_args.config)
    synth = cfg.get("synthetic", {})
    default_seed = int(cfg.get("seed", 42))

    p = argparse.ArgumentParser(description=__doc__, parents=[config_probe])
    p.add_argument("--out-dir", default="outputs/seed_sweep")
    p.add_argument("--seeds", type=int, nargs="+", default=[default_seed, default_seed + 1, default_seed + 2])
    p.add_argument("--shift-kinds", nargs="+", choices=["abrupt", "gradual", "noise", "correlation", "none"], default=["abrupt", "gradual", "noise", "correlation"])
    p.add_argument("--epochs", type=int, default=cfg.get("epochs", 35))
    p.add_argument("--steps", type=int, default=synth.get("total_steps", 720))
    p.add_argument("--nodes", type=int, default=synth.get("num_nodes", 24))
    p.add_argument("--shock-at", type=int, default=synth.get("shock_at", 560))
    p.add_argument("--train-end", type=int, default=cfg.get("train_end", 400))
    p.add_argument("--val-end", type=int, default=cfg.get("val_end", 520))
    p.add_argument("--lookback", type=int, default=cfg.get("lookback", 14))
    p.add_argument("--hidden-size", type=int, default=cfg.get("hidden_size", 32))
    p.add_argument("--batch-size", type=int, default=cfg.get("batch_size", 32))
    p.add_argument("--learning-rate", type=float, default=cfg.get("learning_rate", 0.003))
    p.add_argument("--weight-decay", type=float, default=cfg.get("weight_decay", 1e-5))
    p.add_argument("--dropout", type=float, default=cfg.get("dropout", 0.05))
    p.add_argument("--adapter-learning-rate", type=float, default=cfg.get("adapter_learning_rate", 0.015))
    p.add_argument("--drift-threshold-sigma", type=float, default=cfg.get("drift_threshold_sigma", 4.0))
    p.add_argument("--drift-allowance-fraction", type=float, default=cfg.get("drift_allowance_fraction", 1.0))
    p.add_argument("--detector-type", choices=["cusum", "page_hinkley"], default=cfg.get("detector_type", "cusum"))
    p.add_argument("--drift-confirm-window", type=int, default=cfg.get("drift_confirm_window", 1))
    p.add_argument("--drift-confirm-required", type=int, default=cfg.get("drift_confirm_required", 1))
    p.add_argument("--drift-cooldown-steps", type=int, default=cfg.get("drift_cooldown_steps", 0))
    p.add_argument("--drift-policy-mode", choices=["latch", "cooldown"], default=cfg.get("drift_policy_mode", "latch"))
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default=cfg.get("device", "auto"))
    args = p.parse_args()
    root_out = Path(args.out_dir)
    root_out.mkdir(parents=True, exist_ok=True)
    summaries = []
    for shift_kind in args.shift_kinds:
        for seed in args.seeds:
            run_dir = root_out / shift_kind / f"seed_{seed}"
            print(f"\n{'#' * 88}\nShift={shift_kind}; seed={seed}; output={run_dir}\n{'#' * 88}")
            demand, adjacency, metadata = generate_synthetic_supply_chain(
                total_steps=args.steps, num_nodes=args.nodes, shock_at=args.shock_at,
                shift_kind=shift_kind, seed=seed)
            cfg = ExperimentConfig(lookback=args.lookback, train_end=args.train_end, val_end=args.val_end,
                                  epochs=args.epochs, batch_size=args.batch_size, hidden_size=args.hidden_size,
                                  learning_rate=args.learning_rate, weight_decay=args.weight_decay, dropout=args.dropout,
                                  adapter_learning_rate=args.adapter_learning_rate,
                                  drift_threshold_sigma=args.drift_threshold_sigma,
                                  drift_allowance_fraction=args.drift_allowance_fraction,
                                  detector_type=args.detector_type,
                                  drift_confirm_window=args.drift_confirm_window,
                                  drift_confirm_required=args.drift_confirm_required,
                                  drift_cooldown_steps=args.drift_cooldown_steps,
                                  drift_policy_mode=args.drift_policy_mode,
                                  seed=seed, device=args.device)
            result = run_experiment(
                demand, adjacency, run_dir, cfg,
                shift_index=None if shift_kind == "none" else args.shock_at,
                metadata=metadata,
            )
            for record in result["metrics"].to_dict(orient="records"):
                row = {"shift_kind": shift_kind, "seed": seed, **record}
                row["first_alarm"] = result["metadata"]["detector"]["first_alarm"]
                row["detection_delay_steps"] = result["metadata"]["detector"]["detection_delay_steps"]
                row["triggered_updates"] = result["metadata"]["adapter"]["triggered_adapter_update_count"]
                summaries.append(row)
    summary_path = root_out / "benchmark_summary.csv"
    pd.DataFrame(summaries).to_csv(summary_path, index=False)
    agg = (pd.DataFrame(summaries)
           .groupby(["shift_kind", "method"], as_index=False)
           .agg(MAE_mean=("MAE", "mean"), MAE_std=("MAE", "std"), RMSE_mean=("RMSE", "mean"), WAPE_mean=("WAPE_pct", "mean")))
    agg.to_csv(root_out / "benchmark_aggregate.csv", index=False)
    print(f"\nSaved run-level summary: {summary_path}")
    print(f"Saved aggregated summary: {root_out / 'benchmark_aggregate.csv'}")

if __name__ == "__main__":
    main()
