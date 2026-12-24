#!/usr/bin/env python
"""Run the experiment on canonical demand-matrix and edge-list CSV files."""
from __future__ import annotations
import argparse
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from drift_supply.data import load_demand_matrix, load_adjacency_from_edges
from drift_supply.config import load_yaml_config, DEFAULT_CONFIG
from drift_supply.experiment import ExperimentConfig, run_experiment


def main() -> None:
    config_probe = argparse.ArgumentParser(add_help=False)
    config_probe.add_argument("--config", default=str(DEFAULT_CONFIG))
    probe_args, _ = config_probe.parse_known_args()
    cfg = load_yaml_config(probe_args.config)

    parser = argparse.ArgumentParser(description=__doc__, parents=[config_probe])
    parser.add_argument("--demand", required=True, help="Wide CSV: timestamp column + one column per node")
    parser.add_argument("--edges", required=True, help="CSV with src,dst columns")
    parser.add_argument("--time-col", default="timestamp")
    parser.add_argument("--out-dir", default="outputs/real_data")
    parser.add_argument("--lookback", type=int, default=cfg.get("lookback", 14))
    parser.add_argument("--train-end", type=int, required=True, help="Exclusive training target index")
    parser.add_argument("--val-end", type=int, required=True, help="Exclusive validation target index")
    parser.add_argument("--epochs", type=int, default=cfg.get("epochs", 35))
    parser.add_argument("--hidden-size", type=int, default=cfg.get("hidden_size", 32))
    parser.add_argument("--batch-size", type=int, default=cfg.get("batch_size", 32))
    parser.add_argument("--learning-rate", type=float, default=cfg.get("learning_rate", 0.003))
    parser.add_argument("--weight-decay", type=float, default=cfg.get("weight_decay", 1e-5))
    parser.add_argument("--dropout", type=float, default=cfg.get("dropout", 0.05))
    parser.add_argument("--adapter-learning-rate", type=float, default=cfg.get("adapter_learning_rate", 0.015))
    parser.add_argument("--drift-threshold-sigma", type=float, default=cfg.get("drift_threshold_sigma", 4.0))
    parser.add_argument("--drift-allowance-fraction", type=float, default=cfg.get("drift_allowance_fraction", 1.0))
    parser.add_argument("--detector-type", choices=["cusum", "page_hinkley"], default=cfg.get("detector_type", "cusum"))
    parser.add_argument("--drift-confirm-window", type=int, default=cfg.get("drift_confirm_window", 1))
    parser.add_argument("--drift-confirm-required", type=int, default=cfg.get("drift_confirm_required", 1))
    parser.add_argument("--drift-cooldown-steps", type=int, default=cfg.get("drift_cooldown_steps", 0))
    parser.add_argument("--drift-policy-mode", choices=["latch", "cooldown"], default=cfg.get("drift_policy_mode", "latch"))
    parser.add_argument("--seed", type=int, default=cfg.get("seed", 42))
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default=cfg.get("device", "auto"))
    args = parser.parse_args()
    demand, node_ids, timestamps = load_demand_matrix(args.demand, time_col=args.time_col)
    adjacency = load_adjacency_from_edges(args.edges, node_ids)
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
                           seed=args.seed, device=args.device)
    run_experiment(demand, adjacency, args.out_dir, cfg, timestamps=timestamps, shift_index=None,
                   metadata={"source": "user-provided canonical CSV", "node_ids": node_ids,
                             "demand_file": str(Path(args.demand).resolve()),
                             "edge_file": str(Path(args.edges).resolve())})

if __name__ == "__main__":
    main()
