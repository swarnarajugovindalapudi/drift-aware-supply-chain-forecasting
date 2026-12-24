#!/usr/bin/env python
"""Compare CUSUM and Page-Hinkley drift detectors on identical residual streams.

Development tuning mode (--mode dev) uses disjoint seeds [101, 102, 103].
Final evaluation mode (--mode final) uses frozen parameters on seeds [42, 43, 44, 45, 46].
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from drift_supply.data import Standardizer, generate_synthetic_supply_chain
from drift_supply.drift import build_drift_detector
from drift_supply.experiment import ExperimentConfig, _predict_one, _train_model, seed_everything, select_device
from drift_supply.online import NodeAffineAdapter


def _eval_detector_on_stream(
    detector_type: str,
    threshold_sigma: float,
    allowance_fraction: float,
    val_errors: np.ndarray,
    test_errors: np.ndarray,
    test_graph_pred_z: np.ndarray,
    test_actual_z: np.ndarray,
    test_actual: np.ndarray,
    scaler: Standardizer,
    val_end: int,
    shock_at: int | None,
    adapter_lr: float,
) -> dict:
    detector = build_drift_detector(
        detector_type,
        val_errors,
        threshold_sigma=threshold_sigma,
        allowance_fraction=allowance_fraction,
    )
    adapter = NodeAffineAdapter(test_actual.shape[1], adapter_lr)
    active = False
    first_alarm = None
    preds = []
    for i, err in enumerate(test_errors):
        t = val_end + i
        pred_z = adapter.predict(test_graph_pred_z[i]) if active else test_graph_pred_z[i]
        preds.append(scaler.inverse_transform(pred_z))
        alarm_now = detector.update(float(err))
        if alarm_now and not active:
            active = True
            first_alarm = t
        if active:
            adapter.update(test_graph_pred_z[i], test_actual_z[i])
    preds_arr = np.stack(preds)
    mae = float(np.mean(np.abs(preds_arr - test_actual)))
    delay = (first_alarm - shock_at) if (first_alarm is not None and shock_at is not None) else np.nan
    false_alarm = bool(first_alarm is not None) if shock_at is None else bool(first_alarm is not None and first_alarm < shock_at)
    return {
        "first_alarm": first_alarm,
        "detected": first_alarm is not None,
        "delay": delay,
        "false_alarm": false_alarm,
        "updates": int(adapter.update_count),
        "MAE": mae,
    }


def _collect_residual_stream(shift_kind: str, magnitude: float, seed: int, epochs: int) -> dict:
    cfg = ExperimentConfig(epochs=epochs, seed=seed, device="cpu")
    seed_everything(seed)
    device = select_device("cpu")
    demand, adj, _ = generate_synthetic_supply_chain(
        total_steps=720,
        num_nodes=24,
        shock_at=560,
        shift_kind=shift_kind,
        seed=seed,
        shift_magnitude=magnitude,
    )
    scaler = Standardizer.fit(demand[:cfg.train_end])
    demand_z = scaler.transform(demand)
    model, _ = _train_model(demand_z, adj, cfg, True, device)

    val_errors = []
    for t in range(cfg.train_end, cfg.val_end):
        pred_z = _predict_one(model, demand_z[t - cfg.lookback:t], adj, True, device)
        val_errors.append(float(np.mean(np.abs(pred_z - demand_z[t]))))
    val_errors_arr = np.asarray(val_errors, dtype=float)
    calib_len = max(20, len(val_errors_arr) // 2)
    calib_errors = val_errors_arr[-calib_len:]

    test_errors, test_pred_z, test_actual_z, test_actual = [], [], [], []
    for t in range(cfg.val_end, 720):
        pred_z = _predict_one(model, demand_z[t - cfg.lookback:t], adj, True, device)
        test_pred_z.append(pred_z)
        test_actual_z.append(demand_z[t])
        test_actual.append(demand[t])
        test_errors.append(float(np.mean(np.abs(pred_z - demand_z[t]))))

    return {
        "calib_errors": calib_errors,
        "test_errors": np.asarray(test_errors, dtype=float),
        "test_pred_z": np.stack(test_pred_z),
        "test_actual_z": np.stack(test_actual_z),
        "test_actual": np.stack(test_actual),
        "scaler": scaler,
        "val_end": cfg.val_end,
        "shock_at": None if shift_kind == "none" else 560,
        "adapter_lr": cfg.adapter_learning_rate,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["dev", "final"], required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--ph-threshold-sigma", type=float, default=4.0)
    parser.add_argument("--ph-allowance-fraction", type=float, default=1.0)
    parser.add_argument("--out-dir", default="outputs/detector_comparison")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "dev":
        seeds = [101, 102, 103]
        scenarios = [
            ("none", 0.0, "none"),
            ("abrupt", 1.5, "abrupt_1.5"),
            ("abrupt", 3.0, "abrupt_3.0"),
            ("abrupt", 7.0, "abrupt_7.0"),
            ("gradual", 7.0, "gradual_7.0"),
        ]
        ph_grid = [
            (3.0, 0.5),
            (4.0, 0.5),
            (4.0, 1.0),
            (5.0, 0.5),
            (5.0, 1.0),
            (6.0, 0.5),
            (6.0, 1.0),
            (8.0, 1.0),
        ]
        rows = []
        for shift_kind, mag, label in scenarios:
            for seed in seeds:
                stream = _collect_residual_stream(shift_kind, mag, seed, args.epochs)
                for th, al in ph_grid:
                    res = _eval_detector_on_stream(
                        "page_hinkley", th, al,
                        stream["calib_errors"], stream["test_errors"],
                        stream["test_pred_z"], stream["test_actual_z"], stream["test_actual"],
                        stream["scaler"], stream["val_end"], stream["shock_at"], stream["adapter_lr"],
                    )
                    rows.append({"scenario": label, "seed": seed, "threshold_sigma": th, "allowance_fraction": al, **res})
        df = pd.DataFrame(rows)
        df.to_csv(out_dir / "dev_tuning_raw.csv", index=False)

        ctrl = df[df["scenario"] == "none"].groupby(["threshold_sigma", "allowance_fraction"])["false_alarm"].mean()
        abrupt = df[df["scenario"].str.startswith("abrupt_")].groupby(["threshold_sigma", "allowance_fraction"]).agg(
            abrupt_detect_rate=("detected", "mean"),
            abrupt_mean_delay=("delay", "mean"),
            abrupt_early_fa=("false_alarm", "mean"),
        )
        grad = df[df["scenario"] == "gradual_7.0"].groupby(["threshold_sigma", "allowance_fraction"]).agg(
            grad_detect_rate=("detected", "mean"),
            grad_mean_delay=("delay", "mean"),
        )
        summary = abrupt.join(grad).copy()
        summary["none_false_alarm_rate"] = ctrl
        summary = summary.reset_index().sort_values(["none_false_alarm_rate", "abrupt_early_fa", "abrupt_mean_delay"])
        summary.to_csv(out_dir / "dev_tuning_summary.csv", index=False)
        print("=== DEV TUNING SUMMARY (seeds 101, 102, 103) ===")
        print(summary.to_string(index=False))
        return

    # Final mode: disjoint held-out seeds 42..46
    seeds = [42, 43, 44, 45, 46]
    scenarios = [
        ("none", 0.0, "none"),
        ("abrupt", 1.5, "abrupt_1.5"),
        ("abrupt", 3.0, "abrupt_3.0"),
        ("abrupt", 5.0, "abrupt_5.0"),
        ("abrupt", 7.0, "abrupt_7.0"),
        ("gradual", 3.0, "gradual_3.0"),
        ("gradual", 7.0, "gradual_7.0"),
        ("noise", 7.0, "noise_3x"),
        ("correlation", 7.0, "correlation_0.62"),
    ]
    rows = []
    for shift_kind, mag, label in scenarios:
        for seed in seeds:
            stream = _collect_residual_stream(shift_kind, mag, seed, args.epochs)
            for det_type, th, al in [
                ("cusum", 4.0, 1.0),
                ("page_hinkley", args.ph_threshold_sigma, args.ph_allowance_fraction),
            ]:
                res = _eval_detector_on_stream(
                    det_type, th, al,
                    stream["calib_errors"], stream["test_errors"],
                    stream["test_pred_z"], stream["test_actual_z"], stream["test_actual"],
                    stream["scaler"], stream["val_end"], stream["shock_at"], stream["adapter_lr"],
                )
                rows.append({
                    "scenario": label,
                    "shift_kind": shift_kind,
                    "seed": seed,
                    "detector": det_type,
                    "threshold_sigma": th,
                    "allowance_fraction": al,
                    **res,
                })
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "final_comparison_raw.csv", index=False)
    agg = df.groupby(["scenario", "detector"], as_index=False).agg(
        detect_rate=("detected", "mean"),
        false_alarm_rate=("false_alarm", "mean"),
        delay_mean=("delay", "mean"),
        delay_std=("delay", "std"),
        updates_mean=("updates", "mean"),
        MAE_mean=("MAE", "mean"),
        MAE_std=("MAE", "std"),
    )
    agg.to_csv(out_dir / "final_comparison_summary.csv", index=False)
    print(f"=== FINAL COMPARISON (seeds 42..46; CUSUM=(4.0, 1.0), PH=({args.ph_threshold_sigma}, {args.ph_allowance_fraction})) ===")
    print(agg.to_string(index=False))


if __name__ == "__main__":
    main()
