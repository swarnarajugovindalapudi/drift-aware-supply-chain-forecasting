import inspect
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from drift_supply.data import (
    Standardizer,
    generate_synthetic_supply_chain,
    load_adjacency_from_edges,
    load_demand_matrix,
    normalize_adjacency,
)
from drift_supply.drift import (
    CUSUMDriftDetector,
    DetectorPolicy,
    PageHinkleyDriftDetector,
    VarianceAwareDriftGate,
    build_detector_policy,
    build_drift_detector,
    score_alarm_outcome,
)
from drift_supply.experiment import ExperimentConfig, run_experiment
from drift_supply.models import GraphTemporalForecaster
from drift_supply.online import NodeAffineAdapter


def _val_errors() -> np.ndarray:
    return np.array([0.9, 1.0, 1.05, 0.95, 1.02, 0.98, 1.0, 0.97], dtype=float)


def test_synthetic_shapes_and_normalized_adjacency():
    demand, adjacency, meta = generate_synthetic_supply_chain(total_steps=180, num_nodes=8, shock_at=140, seed=2)
    assert demand.shape == (180, 8)
    assert adjacency.shape == (8, 8)
    assert np.isfinite(demand).all()
    assert np.allclose(normalize_adjacency(adjacency).sum(axis=1), 1.0, atol=1e-5)
    assert meta["synthetic"] is True


def test_no_shift_control_matches_pre_shift_and_magnitude():
    demand_none, _, meta_none = generate_synthetic_supply_chain(
        total_steps=180, num_nodes=8, shock_at=140, shift_kind="none", seed=7
    )
    demand_abrupt, _, meta_abrupt = generate_synthetic_supply_chain(
        total_steps=180, num_nodes=8, shock_at=140, shift_kind="abrupt", seed=7, shift_magnitude=7.0
    )
    assert meta_none["affected_nodes"] == []
    assert meta_abrupt["shift_magnitude"] == 7.0
    # Strictly before shock_at, the control and shifted series are identical.
    assert np.allclose(demand_none[:140], demand_abrupt[:140])
    # After shock_at, affected nodes are higher in the abrupt shift series.
    assert np.mean(demand_abrupt[140:, :2]) > np.mean(demand_none[140:, :2])


def test_graph_model_output_shape():
    model = GraphTemporalForecaster(hidden_size=16, use_graph=True)
    x = torch.randn(4, 12, 7)
    a = torch.eye(7)
    out = model(x, a)
    assert tuple(out.shape) == (4, 7)


def test_cusum_stable_vs_shifted_and_validation():
    val = _val_errors()
    detector = CUSUMDriftDetector.fit(val, threshold_sigma=2.0)
    assert not any(detector.update(1.0) for _ in range(30))
    alarms = [detector.update(2.5) for _ in range(10)]
    assert any(alarms)
    assert detector.alarms == 1

    # Guard against zero-variance calibration stream
    flat = CUSUMDriftDetector.fit(np.ones(10), threshold_sigma=3.0)
    assert np.isfinite(flat.baseline_std) and flat.baseline_std > 0

    with pytest.raises(ValueError):
        CUSUMDriftDetector.fit(val, threshold_sigma=0.0)
    with pytest.raises(ValueError):
        CUSUMDriftDetector.fit(val, allowance_fraction=-0.1)
    with pytest.raises(ValueError):
        CUSUMDriftDetector.fit(np.array([1.0, 1.0, 1.0]))


def test_page_hinkley_detects_shift_and_avoids_flat_false_alarm():
    val = _val_errors()
    ph = PageHinkleyDriftDetector.fit(val, threshold_sigma=4.0, allowance_fraction=0.5)
    assert not any(ph.update(1.0) for _ in range(50))
    alarms = [ph.update(2.5) for _ in range(15)]
    assert any(alarms)
    ph.reset()
    assert not ph.alarmed
    assert not ph.last_raw_alarm
    assert ph.cumulative_sum == 0.0
    assert isinstance(build_drift_detector("page_hinkley", val), PageHinkleyDriftDetector)

    with pytest.raises(ValueError):
        build_drift_detector("unknown", val)


def test_detector_policy_persistence_and_cooldown():
    val = _val_errors()
    # Persistence rule: require 2 raw threshold crossings within 3 steps in latch mode.
    policy_latch = build_detector_policy(
        "cusum", val, threshold_sigma=2.0, allowance_fraction=0.5,
        confirm_window=3, confirm_required=2, cooldown_steps=0, policy_mode="latch",
    )
    # Single spike below sustained shift should not confirm on first crossing alone.
    decisions = [policy_latch.step(2.5) for _ in range(10)]
    first_raw = next(i for i, d in enumerate(decisions) if d.raw_alarm)
    first_confirmed = next(i for i, d in enumerate(decisions) if d.confirmed_alarm)
    assert first_confirmed > first_raw
    assert all(d.should_update for d in decisions[first_confirmed:])
    assert policy_latch.confirmed_alarms == 1

    # Cooldown mode: after confirmed alarm, suppress repeated alarms and updates during cooldown.
    cooldown = 3
    policy_cd = build_detector_policy(
        "cusum", val, threshold_sigma=2.0, allowance_fraction=0.5,
        confirm_window=1, confirm_required=1, cooldown_steps=cooldown, policy_mode="cooldown",
    )
    cd_decisions = [policy_cd.step(3.0) for _ in range(12)]
    alarm_indices = [i for i, d in enumerate(cd_decisions) if d.confirmed_alarm]
    assert len(alarm_indices) >= 2
    first_a = alarm_indices[0]
    for step_after in range(1, cooldown + 1):
        d = cd_decisions[first_a + step_after]
        assert d.in_cooldown is True
        assert d.confirmed_alarm is False
        assert d.should_update is False
    # After cooldown expires, monitoring resumes and can confirm again.
    assert alarm_indices[1] > first_a + cooldown


def test_detector_has_no_shift_metadata_parameter():
    for cls_or_fn in (CUSUMDriftDetector.update, PageHinkleyDriftDetector.update, DetectorPolicy.step):
        params = set(inspect.signature(cls_or_fn).parameters.keys())
        assert params == {"self", "error"}
    gate_params = set(inspect.signature(VarianceAwareDriftGate.step).parameters.keys())
    assert gate_params == {"self", "signed_residual"}


def test_variance_aware_gate_separates_location_from_noise():
    rng = np.random.default_rng(123)
    val_res = rng.normal(0.0, 1.0, size=(60, 12))
    gate = VarianceAwareDriftGate.fit(
        val_res, window_size=10, quantile=0.75,
        threshold_sigma=8.0, allowance_fraction=2.0,
        confirm_window=2, confirm_required=2,
    )
    # Stationary stream should stay quiet.
    stationary_alarms = [gate.step(rng.normal(0.0, 1.0, size=12)).confirmed_alarm for _ in range(40)]
    assert not any(stationary_alarms)

    # Pure 3x zero-mean variance inflation should NOT trigger a location-shift alarm.
    gate_noise = VarianceAwareDriftGate.fit(
        val_res, window_size=10, quantile=0.75,
        threshold_sigma=8.0, allowance_fraction=2.0,
        confirm_window=2, confirm_required=2,
    )
    noise_alarms = [gate_noise.step(rng.normal(0.0, 3.0, size=12)).confirmed_alarm for _ in range(60)]
    assert not any(noise_alarms)

    # Directional level shift on 4/12 (33%) nodes MUST trigger.
    gate_shift = VarianceAwareDriftGate.fit(
        val_res, window_size=10, quantile=0.75,
        threshold_sigma=8.0, allowance_fraction=2.0,
        confirm_window=2, confirm_required=2,
    )
    shift_alarms = []
    for _ in range(25):
        vec = rng.normal(0.0, 1.0, size=12)
        vec[:4] -= 3.5
        shift_alarms.append(gate_shift.step(vec).confirmed_alarm)
    assert any(shift_alarms)

    # Non-finite residual vector is handled safely without raising or alarming.
    nan_decision = gate_shift.step(np.full(12, np.nan))
    assert nan_decision.raw_alarm is False
    assert nan_decision.confirmed_alarm is False


def test_score_alarm_outcome_all_seven_cases():
    # 1. Valid alarm after shock
    o1 = score_alarm_outcome([563], shock_at=560, policy_mode="latch")
    assert o1.first_alarm == 563
    assert o1.first_alarm_offset_signed == 3
    assert o1.detection_delay_steps == 3.0
    assert o1.detected_post_shift is True
    assert o1.premature_alarm is False
    assert o1.missed_detection is False
    assert o1.no_shift_false_alarm is False
    assert o1.detection_status == "detected_post_shift"

    # 2. Alarm exactly at shock
    o2 = score_alarm_outcome([560], shock_at=560, policy_mode="latch")
    assert o2.first_alarm == 560
    assert o2.first_alarm_offset_signed == 0
    assert o2.detection_delay_steps == 0.0
    assert o2.detected_post_shift is True
    assert o2.premature_alarm is False
    assert o2.missed_detection is False
    assert o2.detection_status == "detected_post_shift"

    # 3. Premature alarm before shock in non-latched (cooldown) policy with later valid post-shift alarm
    o3 = score_alarm_outcome([550, 562], shock_at=560, policy_mode="cooldown")
    assert o3.first_alarm == 550
    assert o3.first_alarm_offset_signed == -10
    assert o3.premature_alarm is True
    assert o3.false_alarm_count_before_shift == 1
    assert o3.detected_post_shift is True
    assert o3.detection_delay_steps == 2.0
    assert o3.missed_detection is False
    assert o3.detection_status == "premature_then_detected"

    # 4. No alarm after a shock
    o4 = score_alarm_outcome([], shock_at=560, policy_mode="latch")
    assert o4.first_alarm is None
    assert o4.first_alarm_offset_signed is None
    assert np.isnan(o4.detection_delay_steps)
    assert o4.detected_post_shift is False
    assert o4.premature_alarm is False
    assert o4.missed_detection is True
    assert o4.detection_status == "missed"

    # 5. No-shift control with no alarm
    o5 = score_alarm_outcome([], shock_at=None, policy_mode="latch")
    assert o5.first_alarm is None
    assert o5.first_alarm_offset_signed is None
    assert np.isnan(o5.detection_delay_steps)
    assert o5.detected_post_shift is False
    assert o5.no_shift_false_alarm is False
    assert o5.false_alarm_count_before_shift == 0
    assert o5.detection_status == "no_shift_clean"

    # 6. No-shift control with false alarm
    o6 = score_alarm_outcome([540], shock_at=None, policy_mode="latch")
    assert o6.first_alarm == 540
    assert o6.first_alarm_offset_signed is None
    assert np.isnan(o6.detection_delay_steps)
    assert o6.detected_post_shift is False
    assert o6.no_shift_false_alarm is True
    assert o6.false_alarm_count_before_shift == 1
    assert o6.detection_status == "no_shift_false_alarm"

    # 7. Latched detector that alarms prematurely cannot legitimately detect the later shock
    o7 = score_alarm_outcome([523], shock_at=560, policy_mode="latch")
    assert o7.first_alarm == 523
    assert o7.first_alarm_offset_signed == -37
    assert np.isnan(o7.detection_delay_steps)
    assert o7.detected_post_shift is False
    assert o7.premature_alarm is True
    assert o7.missed_detection is True
    assert o7.false_alarm_count_before_shift == 1
    assert o7.detection_status == "premature_latched"


def test_experiment_config_validation():
    with pytest.raises(ValueError):
        ExperimentConfig(drift_confirm_window=0)
    with pytest.raises(ValueError):
        ExperimentConfig(drift_confirm_window=2, drift_confirm_required=3)
    with pytest.raises(ValueError):
        ExperimentConfig(drift_cooldown_steps=-1)
    with pytest.raises(ValueError):
        ExperimentConfig(drift_policy_mode="invalid")
    with pytest.raises(ValueError):
        ExperimentConfig(detector_type="invalid")
    with pytest.raises(ValueError):
        ExperimentConfig(drift_threshold_sigma=-1.0)
    with pytest.raises(ValueError):
        ExperimentConfig(dropout=1.0)
    with pytest.raises(ValueError):
        ExperimentConfig(device="tpu")


def test_adapter_updates_and_clips_parameters():
    adapter = NodeAffineAdapter(3, learning_rate=0.1)
    base = np.array([1.0, -0.5, 2.0], dtype=np.float32)
    target = np.array([3.0, 0.0, 1.0], dtype=np.float32)
    adapter.update(base, target)
    assert adapter.update_count == 1
    assert np.all(adapter.scale >= 0.5) and np.all(adapter.scale <= 1.5)
    assert np.any(np.abs(adapter.bias) > 0)


def test_standardizer_fit_only_on_train_slice():
    rng = np.random.default_rng(0)
    train = rng.normal(10.0, 1.0, size=(100, 4)).astype(np.float32)
    test = rng.normal(1000.0, 50.0, size=(20, 4)).astype(np.float32)
    full = np.vstack([train, test])
    scaler_train_only = Standardizer.fit(full[:100])
    assert np.all(np.abs(scaler_train_only.mean - 10.0) < 2.0)
    assert np.all(scaler_train_only.scale < 5.0)
    roundtrip = scaler_train_only.inverse_transform(scaler_train_only.transform(train))
    assert np.allclose(roundtrip, train, atol=1e-4)


def test_experiment_determinism_causality_metrics_and_no_shift_leakage(tmp_path: Path):
    demand, adj, meta = generate_synthetic_supply_chain(
        total_steps=140, num_nodes=6, shock_at=110, shift_kind="abrupt", seed=11
    )
    cfg = ExperimentConfig(
        lookback=10, train_end=70, val_end=90, epochs=2, hidden_size=8, batch_size=16,
        detector_type="cusum", drift_confirm_window=2, drift_confirm_required=1,
        drift_cooldown_steps=0, drift_policy_mode="latch", seed=11, device="cpu",
    )
    res_a = run_experiment(demand, adj, tmp_path / "run_a", cfg, shift_index=110, metadata=meta)
    res_b = run_experiment(demand, adj, tmp_path / "run_b", cfg, shift_index=110, metadata=meta)
    res_no_shift_idx = run_experiment(demand, adj, tmp_path / "run_none", cfg, shift_index=None, metadata=meta)

    # Determinism across repeated runs with identical seed.
    assert np.allclose(res_a["metrics"]["MAE"].to_numpy(), res_b["metrics"]["MAE"].to_numpy(), atol=1e-6)
    assert res_a["metadata"]["detector"]["alarm_times"] == res_b["metadata"]["detector"]["alarm_times"]

    # Passing shift_index=None cannot change detector alarms or predictions.
    assert res_a["metadata"]["detector"]["alarm_times"] == res_no_shift_idx["metadata"]["detector"]["alarm_times"]
    assert np.allclose(
        res_a["predictions"]["graph_triggered_adapter_node_0"].to_numpy(),
        res_no_shift_idx["predictions"]["graph_triggered_adapter_node_0"].to_numpy(),
    )

    # Metrics are finite and pre/post-shift weighted MAE equals overall MAE.
    metrics = res_a["metrics"]
    for col in ["MAE", "RMSE", "WAPE_pct", "pre_shift_MAE", "post_shift_MAE"]:
        assert np.isfinite(metrics[col].to_numpy()).all()
    n_pre = 110 - 90
    n_post = 140 - 110
    reconstructed = (n_pre * metrics["pre_shift_MAE"] + n_post * metrics["post_shift_MAE"]) / (n_pre + n_post)
    assert np.allclose(reconstructed, metrics["MAE"], atol=1e-6)

    # Adapter update counts/fractions are consistent.
    adapter_meta = res_a["metadata"]["adapter"]
    assert adapter_meta["eligible_test_steps"] == 50
    assert adapter_meta["always_adapter_update_count"] == 50
    assert np.isclose(adapter_meta["always_adapter_update_fraction"], 1.0)
    assert 0 <= adapter_meta["triggered_adapter_update_count"] <= 50
    assert np.isclose(
        adapter_meta["triggered_adapter_update_fraction"],
        adapter_meta["triggered_adapter_update_count"] / 50.0,
    )

    # Strict causality: perturbing target at t=105 must NOT change predictions at t<=105.
    demand_mod = demand.copy()
    demand_mod[105] += 50.0
    res_mod = run_experiment(demand_mod, adj, tmp_path / "run_mod", cfg, shift_index=110, metadata=meta)
    pred_a = res_a["predictions"]
    pred_mod = res_mod["predictions"]
    rows_up_to_105 = pred_a["time_index"] <= 105
    for i in range(6):
        assert np.allclose(
            pred_a.loc[rows_up_to_105, f"graph_triggered_adapter_node_{i}"],
            pred_mod.loc[rows_up_to_105, f"graph_triggered_adapter_node_{i}"],
            atol=1e-6,
        )


def test_csv_and_edge_list_validation(tmp_path: Path):
    # Duplicate header must fail with a clear diagnostic.
    dup_csv = tmp_path / "dup.csv"
    lines = ["timestamp,A,A"] + [f"2023-01-{i+1:02d},1.0,2.0" for i in range(12)]
    dup_csv.write_text("\n".join(lines), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate column header"):
        load_demand_matrix(dup_csv)

    # Missing cell must fail.
    na_csv = tmp_path / "na.csv"
    lines_na = ["timestamp,A,B"] + [f"2023-01-{i+1:02d},1.0,2.0" for i in range(11)] + ["2023-01-12,,2.0"]
    na_csv.write_text("\n".join(lines_na), encoding="utf-8")
    with pytest.raises(ValueError, match="missing/nonnumeric"):
        load_demand_matrix(na_csv)

    # Valid demand + edges round-trip.
    ok_csv = tmp_path / "ok.csv"
    lines_ok = ["timestamp,A,B,C"] + [f"2023-01-{i+1:02d},1.0,2.0,3.0" for i in range(12)]
    ok_csv.write_text("\n".join(lines_ok), encoding="utf-8")
    demand, nodes, ts = load_demand_matrix(ok_csv)
    assert demand.shape == (12, 3) and nodes == ["A", "B", "C"] and len(ts) == 12

    edges_csv = tmp_path / "edges.csv"
    edges_csv.write_text("src,dst\nA,B\nB,C\n", encoding="utf-8")
    adj = load_adjacency_from_edges(edges_csv, nodes)
    assert adj.shape == (3, 3)
    assert np.allclose(adj.sum(axis=1), 1.0, atol=1e-5)

    # Missing src/dst column, NaN endpoint, and duplicate node_ids rejected.
    bad_cols = tmp_path / "bad_cols.csv"
    bad_cols.write_text("from,to\nA,B\n", encoding="utf-8")
    with pytest.raises(ValueError, match="columns"):
        load_adjacency_from_edges(bad_cols, nodes)

    nan_edges = tmp_path / "nan_edges.csv"
    nan_edges.write_text("src,dst\nA,\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing src/dst"):
        load_adjacency_from_edges(nan_edges, nodes)

    with pytest.raises(ValueError, match="unique"):
        load_adjacency_from_edges(edges_csv, ["A", "A", "B"])

    no_match = tmp_path / "no_match.csv"
    no_match.write_text("src,dst\nX,Y\n", encoding="utf-8")
    with pytest.raises(ValueError, match="No matching edges"):
        load_adjacency_from_edges(no_match, nodes)
