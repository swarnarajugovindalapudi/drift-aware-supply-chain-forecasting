"""Training and leakage-aware evaluation for graph-temporal drift adaptation."""
from __future__ import annotations

import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .data import Standardizer, normalize_adjacency, validate_demand
from .drift import build_detector_policy, score_alarm_outcome
from .models import GraphTemporalForecaster, count_trainable_parameters
from .online import NodeAffineAdapter


@dataclass
class ExperimentConfig:
    lookback: int = 14
    train_end: int = 400
    val_end: int = 520
    epochs: int = 35
    batch_size: int = 32
    hidden_size: int = 32
    learning_rate: float = 0.003
    weight_decay: float = 1e-5
    dropout: float = 0.05
    adapter_learning_rate: float = 0.015
    drift_threshold_sigma: float = 4.0
    drift_allowance_fraction: float = 1.0
    detector_type: str = "cusum"
    drift_confirm_window: int = 1
    drift_confirm_required: int = 1
    drift_cooldown_steps: int = 0
    drift_policy_mode: str = "latch"
    seed: int = 42
    device: str = "auto"

    def __post_init__(self) -> None:
        if self.lookback < 1:
            raise ValueError(f"lookback must be >= 1; got {self.lookback}.")
        if self.epochs < 1:
            raise ValueError(f"epochs must be >= 1; got {self.epochs}.")
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1; got {self.batch_size}.")
        if self.hidden_size < 1:
            raise ValueError(f"hidden_size must be >= 1; got {self.hidden_size}.")
        if self.learning_rate <= 0.0 or not np.isfinite(self.learning_rate):
            raise ValueError(f"learning_rate must be finite and > 0; got {self.learning_rate}.")
        if self.weight_decay < 0.0 or not np.isfinite(self.weight_decay):
            raise ValueError(f"weight_decay must be finite and >= 0; got {self.weight_decay}.")
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError(f"dropout must be in [0, 1); got {self.dropout}.")
        if self.adapter_learning_rate <= 0.0 or not np.isfinite(self.adapter_learning_rate):
            raise ValueError(f"adapter_learning_rate must be finite and > 0; got {self.adapter_learning_rate}.")
        if self.drift_threshold_sigma <= 0.0 or not np.isfinite(self.drift_threshold_sigma):
            raise ValueError(f"drift_threshold_sigma must be finite and > 0; got {self.drift_threshold_sigma}.")
        if self.drift_allowance_fraction < 0.0 or not np.isfinite(self.drift_allowance_fraction):
            raise ValueError(f"drift_allowance_fraction must be finite and >= 0; got {self.drift_allowance_fraction}.")
        if self.detector_type not in {"cusum", "page_hinkley"}:
            raise ValueError(f"Unsupported detector_type '{self.detector_type}'. Choose 'cusum' or 'page_hinkley'.")
        if self.drift_confirm_window < 1:
            raise ValueError(f"drift_confirm_window must be >= 1; got {self.drift_confirm_window}.")
        if not (1 <= self.drift_confirm_required <= self.drift_confirm_window):
            raise ValueError(
                f"drift_confirm_required must be in [1, drift_confirm_window ({self.drift_confirm_window})]; "
                f"got {self.drift_confirm_required}."
            )
        if self.drift_cooldown_steps < 0:
            raise ValueError(f"drift_cooldown_steps must be >= 0; got {self.drift_cooldown_steps}.")
        if self.drift_policy_mode not in {"latch", "cooldown"}:
            raise ValueError(f"Unsupported drift_policy_mode '{self.drift_policy_mode}'. Choose 'latch' or 'cooldown'.")
        if self.device not in {"auto", "cpu", "cuda"}:
            raise ValueError(f"Unsupported device '{self.device}'. Choose 'auto', 'cpu', or 'cuda'.")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False. Use --device cpu or install a CUDA PyTorch build.")
    return torch.device(device)


def _window_arrays(values: np.ndarray, lookback: int, start_target: int, end_target: int):
    xs, ys = [], []
    for target_t in range(start_target, end_target):
        if target_t - lookback < 0:
            continue
        xs.append(values[target_t - lookback:target_t, :])
        ys.append(values[target_t, :])
    if not xs:
        raise ValueError(f"No windows for targets [{start_target}, {end_target}) with lookback={lookback}.")
    return np.stack(xs).astype(np.float32), np.stack(ys).astype(np.float32)


def _train_model(
    values_z: np.ndarray,
    adjacency: np.ndarray,
    config: ExperimentConfig,
    use_graph: bool,
    device: torch.device,
) -> tuple[GraphTemporalForecaster, dict]:
    x_train, y_train = _window_arrays(values_z, config.lookback, config.lookback, config.train_end)
    x_val, y_val = _window_arrays(values_z, config.lookback, config.train_end, config.val_end)
    train_ds = TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train))
    generator = torch.Generator().manual_seed(config.seed)
    train_loader = DataLoader(train_ds, batch_size=config.batch_size, shuffle=True, generator=generator)

    model = GraphTemporalForecaster(config.hidden_size, use_graph=use_graph, dropout=config.dropout).to(device)
    adj_t = torch.as_tensor(adjacency, dtype=torch.float32, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    loss_fn = nn.MSELoss()
    best_state, best_val, best_epoch = None, float("inf"), 0
    train_losses, val_losses = [], []
    start = time.perf_counter()

    for epoch in range(1, config.epochs + 1):
        model.train()
        batch_losses = []
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(xb, adj_t if use_graph else None)
            loss = loss_fn(pred, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            batch_losses.append(float(loss.detach().cpu()))
        train_losses.append(float(np.mean(batch_losses)))

        model.eval()
        with torch.no_grad():
            pred_val = model(torch.from_numpy(x_val).to(device), adj_t if use_graph else None)
            val_loss = float(loss_fn(pred_val, torch.from_numpy(y_val).to(device)).cpu())
        val_losses.append(val_loss)
        if val_loss < best_val:
            best_val, best_epoch = val_loss, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    elapsed = time.perf_counter() - start
    metadata = {
        "use_graph": use_graph,
        "best_validation_mse_standardized": best_val,
        "best_epoch": best_epoch,
        "training_seconds": elapsed,
        "trainable_parameters": count_trainable_parameters(model),
        "train_curve": train_losses,
        "validation_curve": val_losses,
    }
    return model, metadata


def _predict_one(model, input_window: np.ndarray, adjacency: np.ndarray, use_graph: bool, device: torch.device) -> np.ndarray:
    x = torch.from_numpy(input_window[None, :, :]).to(device)
    adj_t = torch.as_tensor(adjacency, dtype=torch.float32, device=device)
    with torch.no_grad():
        pred = model(x, adj_t if use_graph else None)
    return pred.squeeze(0).detach().cpu().numpy().astype(np.float32)


def _metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    error = predicted - actual
    denominator = np.sum(np.abs(actual))
    return {
        "MAE": float(np.mean(np.abs(error))),
        "RMSE": float(np.sqrt(np.mean(error ** 2))),
        "WAPE_pct": float(100.0 * np.sum(np.abs(error)) / denominator) if denominator > 1e-9 else float("nan"),
    }


def _recovery_time_steps(actual: np.ndarray, predicted: np.ndarray, test_times: np.ndarray, shift_index: int | None,
                         rolling_window: int = 7, consecutive_windows: int = 3, tolerance: float = 1.25) -> float:
    """Return time steps from a known synthetic shift until errors recover.

    Recovery means the rolling mean absolute error stays below tolerance times
    the pre-shift test MAE for `consecutive_windows` successive window endpoints.
    Returns NaN when there are too few pre-shift points or recovery is not seen.
    """
    if shift_index is None:
        return float("nan")
    per_time_error = np.mean(np.abs(np.asarray(predicted) - np.asarray(actual)), axis=1)
    pre = per_time_error[np.asarray(test_times) < shift_index]
    if pre.size < max(5, rolling_window):
        return float("nan")
    baseline = float(np.mean(pre))
    if not np.isfinite(baseline) or baseline <= 1e-8:
        return float("nan")
    threshold = tolerance * baseline
    start_positions = np.where(np.asarray(test_times) >= shift_index)[0]
    if not len(start_positions):
        return float("nan")
    # rolling mean ending at index e; require several consecutive endpoints to be stable.
    rolling = np.full(len(per_time_error), np.nan, dtype=float)
    for e in range(rolling_window - 1, len(per_time_error)):
        rolling[e] = float(np.mean(per_time_error[e - rolling_window + 1:e + 1]))
    first = start_positions[0]
    for e in range(max(first + rolling_window - 1, rolling_window - 1), len(rolling) - consecutive_windows + 1):
        candidate = rolling[e:e + consecutive_windows]
        if np.isfinite(candidate).all() and np.all(candidate <= threshold):
            recovery_endpoint_time = int(test_times[e])
            return float(max(0, recovery_endpoint_time - shift_index))
    return float("nan")


def run_experiment(
    demand: np.ndarray,
    adjacency: np.ndarray,
    out_dir: str | Path,
    config: ExperimentConfig | None = None,
    timestamps: list[str] | None = None,
    shift_index: int | None = None,
    metadata: dict | None = None,
) -> dict:
    """Train baselines, run causal online adaptation, and save results.

    Split policy:
      train target indices: [lookback, train_end)
      validation target indices: [train_end, val_end)
      test target indices: [val_end, T)

    Every test prediction is formed from values strictly before its target time.
    Adapter updates and detector signals use the newly revealed target only after
    that target's prediction has already been made.
    """
    config = config or ExperimentConfig()
    demand = validate_demand(demand)
    adjacency = np.asarray(adjacency, dtype=np.float32)
    if adjacency.shape != (demand.shape[1], demand.shape[1]):
        raise ValueError(f"Adjacency shape {adjacency.shape} does not match {demand.shape[1]} nodes.")
    adjacency = normalize_adjacency(adjacency, add_self_loops=True)
    total_steps, num_nodes = demand.shape
    if not (config.lookback < config.train_end < config.val_end < total_steps):
        raise ValueError("Require lookback < train_end < val_end < total number of time steps.")
    if shift_index is not None and not (config.val_end <= shift_index < total_steps):
        raise ValueError("shift_index, when supplied, must be within the test period [val_end, T).")
    if timestamps is None:
        timestamps = [str(i) for i in range(total_steps)]
    if len(timestamps) != total_steps:
        raise ValueError("timestamps length must equal the number of demand rows.")

    seed_everything(config.seed)
    device = select_device(config.device)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    scaler = Standardizer.fit(demand[:config.train_end])
    demand_z = scaler.transform(demand)

    graph_model, graph_meta = _train_model(demand_z, adjacency, config, True, device)
    temporal_model, temporal_meta = _train_model(demand_z, adjacency, config, False, device)

    # Validation error calibration uses only validation observations, before test begins.
    val_raw_graph, val_actual, val_step_errors = [], [], []
    for t in range(config.train_end, config.val_end):
        pred_z = _predict_one(graph_model, demand_z[t-config.lookback:t], adjacency, True, device)
        pred = scaler.inverse_transform(pred_z)
        val_raw_graph.append(pred)
        val_actual.append(demand[t])
        # Detector calibration and test signals must use the same standardized error scale.
        val_step_errors.append(float(np.mean(np.abs(pred_z - demand_z[t]))))
    val_raw_graph = np.stack(val_raw_graph)
    val_actual = np.stack(val_actual)
    val_step_errors = np.asarray(val_step_errors, dtype=float)
    # Calibrate on the most recent validation segment so slow validation-period
    # evolution does not dominate the detector baseline. This segment remains
    # strictly before the test interval and is never selected using test outcomes.
    calibration_length = max(20, len(val_step_errors) // 2)
    calibration_errors = val_step_errors[-calibration_length:]
    detector_policy = build_detector_policy(
        config.detector_type,
        calibration_errors,
        threshold_sigma=config.drift_threshold_sigma,
        allowance_fraction=config.drift_allowance_fraction,
        confirm_window=config.drift_confirm_window,
        confirm_required=config.drift_confirm_required,
        cooldown_steps=config.drift_cooldown_steps,
        policy_mode=config.drift_policy_mode,
    )

    graph_adapter_always = NodeAffineAdapter(num_nodes, config.adapter_learning_rate)
    graph_adapter_triggered = NodeAffineAdapter(num_nodes, config.adapter_learning_rate)
    adapter_active = False
    alarm_times: list[int] = []
    rows = []
    test_graph_raw, test_temporal = [], []
    all_test_actual = []
    online_update_times = []

    inference_start = time.perf_counter()
    for t in range(config.val_end, total_steps):
        x_window = demand_z[t-config.lookback:t]
        graph_pred_z = _predict_one(graph_model, x_window, adjacency, True, device)
        temporal_pred_z = _predict_one(temporal_model, x_window, adjacency, False, device)
        graph_pred = scaler.inverse_transform(graph_pred_z)
        temporal_pred = scaler.inverse_transform(temporal_pred_z)
        actual = demand[t]

        # Predictions are captured before actual[t] is used to update anything.
        always_pred_z = graph_adapter_always.predict(graph_pred_z)
        triggered_pred_z = graph_adapter_triggered.predict(graph_pred_z) if adapter_active else graph_pred_z.copy()
        always_pred = scaler.inverse_transform(always_pred_z)
        triggered_pred = scaler.inverse_transform(triggered_pred_z)

        base_error_z = float(np.mean(np.abs(graph_pred_z - demand_z[t])))
        decision = detector_policy.step(base_error_z)
        if decision.confirmed_alarm:
            alarm_times.append(t)
        # Always-update: update after seeing this timestep's ground truth.
        graph_adapter_always.update(graph_pred_z, demand_z[t])
        # Triggered method updates only when permitted by the detector policy.
        if decision.should_update:
            graph_adapter_triggered.update(graph_pred_z, demand_z[t])
            online_update_times.append(t)
        if config.drift_policy_mode == "latch":
            adapter_active = adapter_active or decision.should_update
        else:
            adapter_active = decision.should_update

        test_graph_raw.append(graph_pred)
        test_temporal.append(temporal_pred)
        all_test_actual.append(actual)
        rows.append({
            "time_index": t,
            "timestamp": timestamps[t],
            "is_post_shift": bool(shift_index is not None and t >= shift_index),
            "base_error_z": base_error_z,
            "raw_drift_alarm": bool(decision.raw_alarm),
            "drift_alarm": bool(decision.confirmed_alarm),
            "in_cooldown": bool(decision.in_cooldown),
            "triggered_updated_this_step": bool(decision.should_update),
            "adapter_active_for_next_step": bool(adapter_active),
            **{f"actual_node_{i}": float(actual[i]) for i in range(num_nodes)},
            **{f"last_value_node_{i}": float(demand[t-1, i]) for i in range(num_nodes)},
            **{f"graph_frozen_node_{i}": float(graph_pred[i]) for i in range(num_nodes)},
            **{f"temporal_frozen_node_{i}": float(temporal_pred[i]) for i in range(num_nodes)},
            **{f"graph_always_adapter_node_{i}": float(always_pred[i]) for i in range(num_nodes)},
            **{f"graph_triggered_adapter_node_{i}": float(triggered_pred[i]) for i in range(num_nodes)},
        })
    test_inference_seconds = time.perf_counter() - inference_start
    actual_arr = np.stack(all_test_actual)
    graph_arr = np.stack(test_graph_raw)
    temporal_arr = np.stack(test_temporal)

    # Reconstruct exact online predictions from recorded table (before updates).
    pred_arrays = {
        "last_value": demand[config.val_end-1:total_steps-1],
        "temporal_gru_frozen": temporal_arr,
        "graph_gru_frozen": graph_arr,
        "graph_gru_always_adapter": np.array([[r[f"graph_always_adapter_node_{i}"] for i in range(num_nodes)] for r in rows], dtype=np.float32),
        "graph_gru_drift_triggered_adapter": np.array([[r[f"graph_triggered_adapter_node_{i}"] for i in range(num_nodes)] for r in rows], dtype=np.float32),
    }
    summary = []
    test_times = np.arange(config.val_end, total_steps)
    for method, prediction in pred_arrays.items():
        item = {"method": method, **_metrics(actual_arr, prediction)}
        if shift_index is not None:
            item["recovery_time_steps"] = _recovery_time_steps(actual_arr, prediction, test_times, shift_index)
        if shift_index is not None:
            post_mask = np.arange(config.val_end, total_steps) >= shift_index
            pre_mask = ~post_mask
            if pre_mask.any():
                item.update({f"pre_shift_{k}": v for k, v in _metrics(actual_arr[pre_mask], prediction[pre_mask]).items()})
            if post_mask.any():
                item.update({f"post_shift_{k}": v for k, v in _metrics(actual_arr[post_mask], prediction[post_mask]).items()})
        summary.append(item)
    summary_df = pd.DataFrame(summary).sort_values("MAE")
    summary_df.to_csv(out_dir / "metrics.csv", index=False)
    pd.DataFrame(rows).to_csv(out_dir / "predictions.csv", index=False)

    # Plot a selected node with true demand and method predictions.
    node_to_plot = int(np.argmax(np.std(actual_arr, axis=0)))
    fig, ax = plt.subplots(figsize=(13, 5.5))
    ax.plot(test_times, actual_arr[:, node_to_plot], label="Actual demand", linewidth=2.2)
    ax.plot(test_times, pred_arrays["graph_gru_frozen"][:, node_to_plot], label="Frozen graph-GRU", alpha=0.85)
    ax.plot(test_times, pred_arrays["graph_gru_always_adapter"][:, node_to_plot], label="Always-update adapter", alpha=0.85)
    ax.plot(test_times, pred_arrays["graph_gru_drift_triggered_adapter"][:, node_to_plot], label="Drift-triggered adapter", alpha=0.9)
    if shift_index is not None:
        ax.axvline(shift_index, linestyle="--", label="Synthetic shift time")
    for alarm_t in alarm_times:
        ax.axvline(alarm_t, color="gray", linestyle=":", alpha=0.6)
    ax.set_title(f"Next-step demand forecast: node {node_to_plot}")
    ax.set_xlabel("Time index")
    ax.set_ylabel("Demand units")
    ax.legend(ncol=2)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "forecast_demo.png", dpi=160)
    plt.close(fig)

    # Plot base forecast error and the detector threshold/reference.
    test_step_errors = np.array([r["base_error_z"] for r in rows])
    fig, ax = plt.subplots(figsize=(13, 4.5))
    ax.plot(test_times, test_step_errors, label="Frozen graph-model standardized error")
    ax.axhline(detector_policy.baseline_mean, linestyle="--", label="Validation baseline mean error")
    if shift_index is not None:
        ax.axvline(shift_index, linestyle="--", label="Synthetic shift time")
    for alarm_t in alarm_times:
        ax.axvline(alarm_t, color="red", linestyle=":", alpha=0.65)
    ax.set_title("Residual monitoring and detected drift")
    ax.set_xlabel("Time index")
    ax.set_ylabel("Mean absolute error (standardized)")
    ax.legend()
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "drift_monitor.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5))
    plot_methods = ["last_value", "temporal_gru_frozen", "graph_gru_frozen", "graph_gru_always_adapter", "graph_gru_drift_triggered_adapter"]
    plot_metrics = summary_df.set_index("method").loc[plot_methods, "MAE"]
    ax.bar(plot_metrics.index, plot_metrics.values)
    ax.set_title("Test MAE by method (lower is better)")
    ax.set_ylabel("MAE")
    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "mae_comparison.png", dpi=160)
    plt.close(fig)

    eligible_test_steps = int(total_steps - config.val_end)
    alarm_outcome = score_alarm_outcome(alarm_times, shift_index, policy_mode=config.drift_policy_mode)
    run_metadata = {
        "config": asdict(config),
        "device": str(device),
        "num_time_steps": total_steps,
        "num_nodes": num_nodes,
        "train_interval": [config.lookback, config.train_end],
        "validation_interval": [config.train_end, config.val_end],
        "test_interval": [config.val_end, total_steps],
        "shift_index_for_evaluation_only": shift_index,
        "detector": {
            "detector_type": config.detector_type,
            "policy_mode": config.drift_policy_mode,
            "confirm_window": config.drift_confirm_window,
            "confirm_required": config.drift_confirm_required,
            "cooldown_steps": config.drift_cooldown_steps,
            "baseline_mean_error_standardized": detector_policy.baseline_mean,
            "baseline_std_error_standardized": detector_policy.baseline_std,
            "calibration_points": len(calibration_errors),
            "calibration_policy": "most recent max(20, half of validation errors)",
            "threshold": detector_policy.threshold,
            "allowance": detector_policy.allowance,
            "alarm_times": alarm_times,
            "alarm_count": len(alarm_times),
            "first_alarm": alarm_outcome.first_alarm,
            "first_alarm_offset_signed": alarm_outcome.first_alarm_offset_signed,
            "detection_delay_steps": (
                None if np.isnan(alarm_outcome.detection_delay_steps) else float(alarm_outcome.detection_delay_steps)
            ),
            "detected_post_shift": alarm_outcome.detected_post_shift,
            "premature_alarm": alarm_outcome.premature_alarm,
            "missed_detection": alarm_outcome.missed_detection,
            "no_shift_false_alarm": alarm_outcome.no_shift_false_alarm,
            "detection_status": alarm_outcome.detection_status,
            "false_alarm_before_known_shift": (alarm_outcome.premature_alarm if shift_index is not None else None),
            "false_alarm_count_before_shift": alarm_outcome.false_alarm_count_before_shift,
        },
        "adapter": {
            "parameters_updated_per_node": 2,
            "total_adapter_parameters": graph_adapter_triggered.parameter_count(),
            "eligible_test_steps": eligible_test_steps,
            "always_adapter_update_count": graph_adapter_always.update_count,
            "always_adapter_update_fraction": float(graph_adapter_always.update_count / eligible_test_steps),
            "triggered_adapter_update_count": graph_adapter_triggered.update_count,
            "triggered_adapter_update_fraction": float(graph_adapter_triggered.update_count / eligible_test_steps),
            "triggered_adapter_active": adapter_active,
        },
        "models": {"graph_gru": graph_meta, "temporal_gru": temporal_meta},
        "test_loop_wall_seconds": test_inference_seconds,
        "metadata": metadata or {},
        "important_interpretation": (
            "Synthetic shift location is known only for evaluation/plotting. It is never supplied to the detector or model. "
            "Test-time predictions are generated before the corresponding target is used for adaptation."
        ),
    }
    with open(out_dir / "run_metadata.json", "w", encoding="utf-8") as f:
        json.dump(run_metadata, f, indent=2)

    # Keep a reproducibility/implementation trace.
    with open(out_dir / "training_curves.json", "w", encoding="utf-8") as f:
        json.dump({"graph_gru": graph_meta, "temporal_gru": temporal_meta}, f, indent=2)

    print("\nTest metrics (lower is better):")
    print(summary_df[["method", "MAE", "RMSE", "WAPE_pct"]].to_string(index=False))
    print(f"\nDevice: {device}; graph-model parameters: {graph_meta['trainable_parameters']:,}")
    print(f"Detector alarms: {alarm_times if alarm_times else 'none'}")
    print(f"Results saved to: {out_dir.resolve()}")
    return {"metrics": summary_df, "metadata": run_metadata, "predictions": pd.DataFrame(rows)}
