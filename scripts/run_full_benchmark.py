#!/usr/bin/env python
"""Reproducible 9-baseline synthetic benchmark with disjoint dev/final seeds.

Modes:
  --mode dev   : tunes DetectorPolicy on seeds 201-205 (disjoint from 42-46 and 101-103).
  --mode final : evaluates all 9 baselines on held-out seeds 301-310 using frozen policy.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from drift_supply.data import Standardizer, generate_synthetic_supply_chain
from drift_supply.drift import VarianceAwareDriftGate, build_detector_policy, score_alarm_outcome
from drift_supply.experiment import (
    ExperimentConfig,
    _metrics,
    _predict_one,
    _recovery_time_steps,
    _train_model,
    seed_everything,
    select_device,
)
from drift_supply.online import NodeAffineAdapter

SCENARIOS = [
    ("none", 0.0, "none"),
    ("abrupt", 3.0, "abrupt_3.0"),
    ("abrupt", 7.0, "abrupt_7.0"),
    ("gradual", 7.0, "gradual_7.0"),
    ("noise", 7.0, "noise_3x"),
    ("correlation", 7.0, "correlation_0.62"),
]

DEV_SEEDS = [201, 202, 203, 204, 205]
FINAL_SEEDS = [301, 302, 303, 304, 305, 306, 307, 308, 309, 310]


def _fit_ridge_ar(demand_z: np.ndarray, lookback: int, train_end: int, alpha: float = 1.0) -> Ridge:
    """Fit a shared per-node Ridge autoregression strictly on training targets."""
    xs, ys = [], []
    for t in range(lookback, train_end):
        # [lookback, nodes] -> [nodes, lookback]
        xs.append(demand_z[t - lookback:t, :].T)
        ys.append(demand_z[t, :])
    X = np.concatenate(xs, axis=0)
    y = np.concatenate(ys, axis=0)
    model = Ridge(alpha=alpha)
    model.fit(X, y)
    return model


def _predict_ridge_ar(model: Ridge, demand_z: np.ndarray, lookback: int, start_t: int, end_t: int) -> np.ndarray:
    """Causally predict [start_t, end_t) using only history strictly before each t."""
    preds = []
    for t in range(start_t, end_t):
        x_t = demand_z[t - lookback:t, :].T
        preds.append(model.predict(x_t).astype(np.float32))
    return np.stack(preds, axis=0)


def _eval_policy(
    detector_type: str,
    threshold_sigma: float,
    allowance_fraction: float,
    confirm_window: int,
    confirm_required: int,
    cooldown_steps: int,
    policy_mode: str,
    calib_errors: np.ndarray,
    test_errors: np.ndarray,
    test_pred_z: np.ndarray,
    test_actual_z: np.ndarray,
    scaler: Standardizer,
    val_end: int,
    shock_at: int | None,
    adapter_lr: float,
    always_on: bool = False,
) -> dict:
    """Run one online adaptation policy causally on a frozen residual stream."""
    num_nodes = test_pred_z.shape[1]
    adapter = NodeAffineAdapter(num_nodes, learning_rate=adapter_lr)
    policy = None if always_on else build_detector_policy(
        detector_type=detector_type,
        validation_errors=calib_errors,
        threshold_sigma=threshold_sigma,
        allowance_fraction=allowance_fraction,
        confirm_window=confirm_window,
        confirm_required=confirm_required,
        cooldown_steps=cooldown_steps,
        policy_mode=policy_mode,
    )
    active = always_on
    alarm_times: list[int] = []
    preds = []
    t0 = time.perf_counter()
    for i, err in enumerate(test_errors):
        t = val_end + i
        pred_z = adapter.predict(test_pred_z[i]) if active else test_pred_z[i]
        preds.append(scaler.inverse_transform(pred_z))
        if always_on:
            adapter.update(test_pred_z[i], test_actual_z[i])
        else:
            assert policy is not None
            decision = policy.step(float(err))
            if decision.confirmed_alarm:
                alarm_times.append(t)
            if decision.should_update:
                adapter.update(test_pred_z[i], test_actual_z[i])
            if policy_mode == "latch":
                active = active or decision.should_update
            else:
                active = decision.should_update
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    preds_arr = np.stack(preds, axis=0)
    outcome = score_alarm_outcome(alarm_times, shock_at, policy_mode=policy_mode)
    eligible = len(test_errors)
    return {
        "preds": preds_arr,
        "alarm_times": alarm_times,
        "first_alarm": outcome.first_alarm,
        "first_alarm_offset_signed": outcome.first_alarm_offset_signed,
        "alarm_count": len(alarm_times),
        "detected": outcome.detected_post_shift,
        "detected_post_shift": outcome.detected_post_shift,
        "premature_alarm": outcome.premature_alarm,
        "missed_detection": outcome.missed_detection,
        "no_shift_false_alarm": outcome.no_shift_false_alarm,
        "detection_status": outcome.detection_status,
        "false_alarm": (outcome.no_shift_false_alarm if shock_at is None else outcome.premature_alarm),
        "false_alarm_count_before_shift": outcome.false_alarm_count_before_shift,
        "detection_delay_steps": outcome.detection_delay_steps,
        "update_count": int(adapter.update_count),
        "eligible_steps": eligible,
        "update_fraction": float(adapter.update_count / eligible),
        "policy_loop_ms": float(elapsed_ms),
    }


def _score_method(
    scenario: str,
    shift_kind: str,
    magnitude: float,
    seed: int,
    method: str,
    actual: np.ndarray,
    preds: np.ndarray,
    test_times: np.ndarray,
    shock_at: int | None,
    extra: dict | None = None,
) -> dict:
    base = _metrics(actual, preds)
    row = {
        "scenario": scenario,
        "shift_kind": shift_kind,
        "shift_magnitude": magnitude,
        "seed": seed,
        "method": method,
        **base,
        "pre_shift_MAE": np.nan,
        "post_shift_MAE": np.nan,
        "recovery_time_steps": np.nan,
        "first_alarm": np.nan,
        "first_alarm_offset_signed": np.nan,
        "alarm_count": 0,
        "detected": False,
        "detected_post_shift": False,
        "premature_alarm": False,
        "missed_detection": False,
        "no_shift_false_alarm": False,
        "detection_status": "not_applicable",
        "false_alarm": False,
        "false_alarm_count_before_shift": 0,
        "detection_delay_steps": np.nan,
        "update_count": 0,
        "eligible_steps": len(test_times),
        "update_fraction": 0.0,
        "policy_loop_ms": np.nan,
    }
    if shock_at is not None:
        pre_mask = test_times < shock_at
        post_mask = test_times >= shock_at
        if pre_mask.any():
            row["pre_shift_MAE"] = _metrics(actual[pre_mask], preds[pre_mask])["MAE"]
        if post_mask.any():
            row["post_shift_MAE"] = _metrics(actual[post_mask], preds[post_mask])["MAE"]
        row["recovery_time_steps"] = _recovery_time_steps(actual, preds, test_times, shock_at)
    if extra:
        for k in row:
            if k in extra:
                row[k] = extra[k]
    return row


def _collect_scenario_seed(shift_kind: str, magnitude: float, seed: int, epochs: int) -> dict:
    cfg = ExperimentConfig(epochs=epochs, seed=seed, device="cpu")
    seed_everything(seed)
    device = select_device("cpu")
    demand, adj, _ = generate_synthetic_supply_chain(
        total_steps=720, num_nodes=24, shock_at=560, shift_kind=shift_kind,
        seed=seed, shift_magnitude=magnitude,
    )
    scaler = Standardizer.fit(demand[:cfg.train_end])
    demand_z = scaler.transform(demand)

    ridge_model = _fit_ridge_ar(demand_z, cfg.lookback, cfg.train_end, alpha=1.0)
    ridge_pred_z = _predict_ridge_ar(ridge_model, demand_z, cfg.lookback, cfg.val_end, 720)
    ridge_pred = scaler.inverse_transform(ridge_pred_z)

    graph_model, _ = _train_model(demand_z, adj, cfg, True, device)
    temporal_model, _ = _train_model(demand_z, adj, cfg, False, device)

    val_errors = []
    for t in range(cfg.train_end, cfg.val_end):
        pz = _predict_one(graph_model, demand_z[t - cfg.lookback:t], adj, True, device)
        val_errors.append(float(np.mean(np.abs(pz - demand_z[t]))))
    val_arr = np.asarray(val_errors, dtype=float)
    calib_len = max(20, len(val_arr) // 2)
    calib_errors = val_arr[-calib_len:]

    test_pred_z, test_graph, test_temp, test_actual_z, test_actual, test_errors = [], [], [], [], [], []
    for t in range(cfg.val_end, 720):
        win = demand_z[t - cfg.lookback:t]
        gz = _predict_one(graph_model, win, adj, True, device)
        tz = _predict_one(temporal_model, win, adj, False, device)
        test_pred_z.append(gz)
        test_graph.append(scaler.inverse_transform(gz))
        test_temp.append(scaler.inverse_transform(tz))
        test_actual_z.append(demand_z[t])
        test_actual.append(demand[t])
        test_errors.append(float(np.mean(np.abs(gz - demand_z[t]))))

    return {
        "cfg": cfg,
        "scaler": scaler,
        "demand": demand,
        "calib_errors": calib_errors,
        "test_errors": np.asarray(test_errors, dtype=float),
        "test_pred_z": np.stack(test_pred_z),
        "test_graph": np.stack(test_graph),
        "test_temp": np.stack(test_temp),
        "ridge_pred": ridge_pred,
        "test_actual_z": np.stack(test_actual_z),
        "test_actual": np.stack(test_actual),
        "val_signed_res": np.stack([
            _predict_one(graph_model, demand_z[t - cfg.lookback:t], adj, True, device) - demand_z[t]
            for t in range(cfg.train_end, cfg.val_end)
        ], axis=0)[-calib_len:],
        "test_signed_res": np.stack(test_pred_z) - np.stack(test_actual_z),
        "last_value": demand[cfg.val_end - 1:719],
        "seasonal_naive_7": demand[cfg.val_end - 7:713],
        "test_times": np.arange(cfg.val_end, 720),
        "shock_at": None if shift_kind == "none" else 560,
    }


def _eval_var_aware(
    val_signed_res: np.ndarray,
    test_signed_res: np.ndarray,
    test_pred_z: np.ndarray,
    test_actual_z: np.ndarray,
    scaler: Standardizer,
    val_end: int,
    shock_at: int | None,
    adapter_lr: float,
    window_size: int = 10,
    quantile: float = 0.75,
    threshold_sigma: float = 8.0,
    allowance_fraction: float = 2.0,
    confirm_window: int = 2,
    confirm_required: int = 2,
) -> dict:
    """Run VarianceAwareDriftGate causally on per-node signed residuals."""
    num_nodes = test_pred_z.shape[1]
    adapter = NodeAffineAdapter(num_nodes, learning_rate=adapter_lr)
    gate = VarianceAwareDriftGate.fit(
        val_signed_res,
        window_size=window_size,
        quantile=quantile,
        threshold_sigma=threshold_sigma,
        allowance_fraction=allowance_fraction,
        confirm_window=confirm_window,
        confirm_required=confirm_required,
    )
    active = False
    alarm_times: list[int] = []
    preds = []
    t0 = time.perf_counter()
    for i in range(len(test_signed_res)):
        t = val_end + i
        pred_z = adapter.predict(test_pred_z[i]) if active else test_pred_z[i]
        preds.append(scaler.inverse_transform(pred_z))
        decision = gate.step(test_signed_res[i])
        if decision.confirmed_alarm:
            alarm_times.append(t)
        if decision.should_update:
            adapter.update(test_pred_z[i], test_actual_z[i])
        active = active or decision.should_update
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    preds_arr = np.stack(preds, axis=0)
    outcome = score_alarm_outcome(alarm_times, shock_at, policy_mode="latch")
    eligible = len(test_signed_res)
    return {
        "preds": preds_arr,
        "alarm_times": alarm_times,
        "first_alarm": outcome.first_alarm,
        "first_alarm_offset_signed": outcome.first_alarm_offset_signed,
        "alarm_count": len(alarm_times),
        "detected": outcome.detected_post_shift,
        "detected_post_shift": outcome.detected_post_shift,
        "premature_alarm": outcome.premature_alarm,
        "missed_detection": outcome.missed_detection,
        "no_shift_false_alarm": outcome.no_shift_false_alarm,
        "detection_status": outcome.detection_status,
        "false_alarm": (outcome.no_shift_false_alarm if shock_at is None else outcome.premature_alarm),
        "false_alarm_count_before_shift": outcome.false_alarm_count_before_shift,
        "detection_delay_steps": outcome.detection_delay_steps,
        "update_count": int(adapter.update_count),
        "eligible_steps": eligible,
        "update_fraction": float(adapter.update_count / eligible),
        "policy_loop_ms": float(elapsed_ms),
    }


def _save_trace(path: Path, bundle: dict, always_res: dict, cusum_res: dict, ph_res: dict, policy_res: dict, va_res: dict | None = None) -> None:
    """Save compact per-step trace (mean across nodes + node 0) for plotting."""
    t = bundle["test_times"]
    actual = bundle["test_actual"]
    df = pd.DataFrame({
        "time_index": t,
        "base_error_z": bundle["test_errors"],
        "actual_mean": np.mean(actual, axis=1),
        "actual_node0": actual[:, 0],
        "graph_frozen_node0": bundle["test_graph"][:, 0],
        "always_node0": always_res["preds"][:, 0],
        "cusum_node0": cusum_res["preds"][:, 0],
        "ph_node0": ph_res["preds"][:, 0],
        "policy_node0": policy_res["preds"][:, 0],
        "cusum_alarm": np.isin(t, cusum_res["alarm_times"]).astype(int),
        "ph_alarm": np.isin(t, ph_res["alarm_times"]).astype(int),
        "policy_alarm": np.isin(t, policy_res["alarm_times"]).astype(int),
        **({
            "var_aware_node0": va_res["preds"][:, 0],
            "var_aware_alarm": np.isin(t, va_res["alarm_times"]).astype(int),
        } if va_res is not None else {}),
    })
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["dev", "dev_va", "final"], required=True)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--out-dir", default="outputs/full_benchmark")
    parser.add_argument("--policy-mode", choices=["latch", "cooldown"], default="latch")
    parser.add_argument("--confirm-window", type=int, default=3)
    parser.add_argument("--confirm-required", type=int, default=2)
    parser.add_argument("--cooldown-steps", type=int, default=0)
    parser.add_argument("--va-window", type=int, default=10)
    parser.add_argument("--va-threshold-sigma", type=float, default=8.0)
    parser.add_argument("--va-allowance-fraction", type=float, default=2.0)
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "dev_va":
        seeds = args.seeds or DEV_SEEDS
        va_grid = [
            (w, th, al)
            for w in (7, 10, 14)
            for th in (6.0, 8.0, 10.0)
            for al in (1.5, 2.0)
        ]
        rows = []
        t_start = time.perf_counter()
        for shift_kind, mag, label in SCENARIOS:
            for seed in seeds:
                b = _collect_scenario_seed(shift_kind, mag, seed, args.epochs)
                for w, th, al in va_grid:
                    res = _eval_var_aware(
                        b["val_signed_res"], b["test_signed_res"], b["test_pred_z"], b["test_actual_z"],
                        b["scaler"], b["cfg"].val_end, b["shock_at"], b["cfg"].adapter_learning_rate,
                        window_size=w, quantile=0.75, threshold_sigma=th, allowance_fraction=al,
                        confirm_window=2, confirm_required=2,
                    )
                    r = _score_method(label, shift_kind, mag, seed, f"va_w{w}_th{th}_al{al}",
                                      b["test_actual"], res["preds"], b["test_times"], b["shock_at"], res)
                    r.update({"va_window": w, "va_threshold_sigma": th, "va_allowance_fraction": al})
                    rows.append(r)
        df = pd.DataFrame(rows)
        df.to_csv(out_dir / "dev_va_raw.csv", index=False)
        ctrl = df[df["scenario"] == "none"].groupby(["va_window", "va_threshold_sigma", "va_allowance_fraction"]).agg(
            none_fa=("false_alarm", "mean"),
        )
        noise = df[df["scenario"] == "noise_3x"].groupby(["va_window", "va_threshold_sigma", "va_allowance_fraction"]).agg(
            noise_detect=("detected", "mean"),
            noise_fa=("false_alarm", "mean"),
            noise_updates=("update_count", "mean"),
        )
        ab7 = df[df["scenario"] == "abrupt_7.0"].groupby(["va_window", "va_threshold_sigma", "va_allowance_fraction"]).agg(
            ab7_detect=("detected", "mean"),
            ab7_mae=("MAE", "mean"),
            ab7_delay=("detection_delay_steps", "mean"),
        )
        summary = ctrl.join(noise).join(ab7).reset_index()
        summary["unhelpful_rate"] = summary["none_fa"] + summary["noise_detect"] + summary["noise_fa"]
        summary["meets_ab7"] = summary["ab7_detect"] >= 0.80
        summary = summary.sort_values(["meets_ab7", "unhelpful_rate", "ab7_mae", "ab7_delay"], ascending=[False, True, True, True])
        summary.to_csv(out_dir / "dev_va_summary.csv", index=False)
        print(f"Variance-aware dev tuning complete in {time.perf_counter() - t_start:.1f}s")
        print(summary.head(12).to_string(index=False))
        return

    if args.mode == "dev":
        seeds = args.seeds or DEV_SEEDS
        dev_grid = [
            ("latch", 1, 1, 0),
            ("latch", 2, 2, 0),
            ("latch", 3, 2, 0),
            ("latch", 3, 3, 0),
            ("latch", 5, 3, 0),
            ("cooldown", 3, 2, 5),
            ("cooldown", 3, 2, 10),
        ]
        rows = []
        t_start = time.perf_counter()
        for shift_kind, mag, label in SCENARIOS:
            for seed in seeds:
                b = _collect_scenario_seed(shift_kind, mag, seed, args.epochs)
                for pmode, cw, cr, cd in dev_grid:
                    res = _eval_policy(
                        "cusum", 4.0, 1.0, cw, cr, cd, pmode,
                        b["calib_errors"], b["test_errors"], b["test_pred_z"], b["test_actual_z"],
                        b["scaler"], b["cfg"].val_end, b["shock_at"], b["cfg"].adapter_learning_rate,
                    )
                    r = _score_method(label, shift_kind, mag, seed, f"{pmode}_w{cw}_r{cr}_c{cd}",
                                      b["test_actual"], res["preds"], b["test_times"], b["shock_at"], res)
                    r.update({"policy_mode": pmode, "confirm_window": cw, "confirm_required": cr, "cooldown_steps": cd})
                    rows.append(r)
        df = pd.DataFrame(rows)
        df.to_csv(out_dir / "dev_policy_raw.csv", index=False)
        ctrl = df[df["scenario"] == "none"].groupby(["policy_mode", "confirm_window", "confirm_required", "cooldown_steps"]).agg(
            none_fa_rate=("false_alarm", "mean"),
            none_mean_updates=("update_count", "mean"),
            none_mae=("MAE", "mean"),
        )
        shifted = df[df["scenario"] != "none"].groupby(["policy_mode", "confirm_window", "confirm_required", "cooldown_steps"]).agg(
            shifted_mean_mae=("MAE", "mean"),
            shifted_mean_delay=("detection_delay_steps", "mean"),
            shifted_detect_rate=("detected", "mean"),
            shifted_early_fa=("false_alarm", "mean"),
            shifted_mean_updates=("update_count", "mean"),
        )
        abrupt7 = df[df["scenario"] == "abrupt_7.0"].groupby(["policy_mode", "confirm_window", "confirm_required", "cooldown_steps"]).agg(
            abrupt7_mae=("MAE", "mean"),
            abrupt7_delay=("detection_delay_steps", "mean"),
        )
        summary = ctrl.join(shifted).join(abrupt7).reset_index().sort_values(
            ["none_fa_rate", "shifted_early_fa", "abrupt7_mae", "shifted_mean_delay"]
        )
        summary.to_csv(out_dir / "dev_policy_summary.csv", index=False)
        print(f"Dev tuning complete in {time.perf_counter() - t_start:.1f}s (seeds={seeds}, epochs={args.epochs})")
        print(summary.to_string(index=False))
        return

    # Final held-out mode
    seeds = args.seeds or FINAL_SEEDS
    rows = []
    t_start = time.perf_counter()
    trace_seed = seeds[0]
    for shift_kind, mag, label in SCENARIOS:
        for seed in seeds:
            b = _collect_scenario_seed(shift_kind, mag, seed, args.epochs)
            rows.append(_score_method(label, shift_kind, mag, seed, "last_value", b["test_actual"], b["last_value"], b["test_times"], b["shock_at"]))
            rows.append(_score_method(label, shift_kind, mag, seed, "seasonal_naive_7", b["test_actual"], b["seasonal_naive_7"], b["test_times"], b["shock_at"]))
            rows.append(_score_method(label, shift_kind, mag, seed, "ridge_ar", b["test_actual"], b["ridge_pred"], b["test_times"], b["shock_at"]))
            rows.append(_score_method(label, shift_kind, mag, seed, "temporal_gru_frozen", b["test_actual"], b["test_temp"], b["test_times"], b["shock_at"]))
            rows.append(_score_method(label, shift_kind, mag, seed, "graph_gru_frozen", b["test_actual"], b["test_graph"], b["test_times"], b["shock_at"]))

            always_res = _eval_policy(
                "cusum", 4.0, 1.0, 1, 1, 0, "latch",
                b["calib_errors"], b["test_errors"], b["test_pred_z"], b["test_actual_z"],
                b["scaler"], b["cfg"].val_end, b["shock_at"], b["cfg"].adapter_learning_rate, always_on=True,
            )
            cusum_res = _eval_policy(
                "cusum", 4.0, 1.0, 1, 1, 0, "latch",
                b["calib_errors"], b["test_errors"], b["test_pred_z"], b["test_actual_z"],
                b["scaler"], b["cfg"].val_end, b["shock_at"], b["cfg"].adapter_learning_rate,
            )
            ph_res = _eval_policy(
                "page_hinkley", 4.0, 1.0, 1, 1, 0, "latch",
                b["calib_errors"], b["test_errors"], b["test_pred_z"], b["test_actual_z"],
                b["scaler"], b["cfg"].val_end, b["shock_at"], b["cfg"].adapter_learning_rate,
            )
            policy_res = _eval_policy(
                "cusum", 4.0, 1.0, args.confirm_window, args.confirm_required, args.cooldown_steps, args.policy_mode,
                b["calib_errors"], b["test_errors"], b["test_pred_z"], b["test_actual_z"],
                b["scaler"], b["cfg"].val_end, b["shock_at"], b["cfg"].adapter_learning_rate,
            )
            va_res = _eval_var_aware(
                b["val_signed_res"], b["test_signed_res"], b["test_pred_z"], b["test_actual_z"],
                b["scaler"], b["cfg"].val_end, b["shock_at"], b["cfg"].adapter_learning_rate,
                window_size=args.va_window, quantile=0.75,
                threshold_sigma=args.va_threshold_sigma,
                allowance_fraction=args.va_allowance_fraction,
                confirm_window=2, confirm_required=2,
            )
            rows.append(_score_method(label, shift_kind, mag, seed, "graph_gru_always_adapter", b["test_actual"], always_res["preds"], b["test_times"], b["shock_at"], always_res))
            rows.append(_score_method(label, shift_kind, mag, seed, "graph_gru_cusum_triggered", b["test_actual"], cusum_res["preds"], b["test_times"], b["shock_at"], cusum_res))
            rows.append(_score_method(label, shift_kind, mag, seed, "graph_gru_ph_triggered", b["test_actual"], ph_res["preds"], b["test_times"], b["shock_at"], ph_res))
            rows.append(_score_method(label, shift_kind, mag, seed, "graph_gru_policy_triggered", b["test_actual"], policy_res["preds"], b["test_times"], b["shock_at"], policy_res))
            rows.append(_score_method(label, shift_kind, mag, seed, "graph_gru_var_aware_triggered", b["test_actual"], va_res["preds"], b["test_times"], b["shock_at"], va_res))

            if seed == trace_seed:
                _save_trace(out_dir / "traces" / f"{label}_seed_{seed}.csv", b, always_res, cusum_res, ph_res, policy_res, va_res)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "final_runs.csv", index=False)
    elapsed = time.perf_counter() - t_start
    meta = {
        "synthetic": True,
        "mode": "final",
        "seeds": seeds,
        "epochs": args.epochs,
        "scenarios": [s[2] for s in SCENARIOS],
        "frozen_policy": {
            "detector_type": "cusum",
            "threshold_sigma": 4.0,
            "allowance_fraction": 1.0,
            "policy_mode": args.policy_mode,
            "confirm_window": args.confirm_window,
            "confirm_required": args.confirm_required,
            "cooldown_steps": args.cooldown_steps,
        },
        "variance_aware_gate": {
            "window_size": args.va_window,
            "quantile": 0.75,
            "threshold_sigma": args.va_threshold_sigma,
            "allowance_fraction": args.va_allowance_fraction,
            "confirm_window": 2,
            "confirm_required": 2,
        },
        "machine": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "device": "cpu",
        },
        "total_wall_seconds": elapsed,
        "trace_seed": trace_seed,
    }
    with (out_dir / "benchmark_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"Final benchmark complete in {elapsed:.1f}s (seeds={seeds}, epochs={args.epochs}) -> {out_dir}")


if __name__ == "__main__":
    main()
