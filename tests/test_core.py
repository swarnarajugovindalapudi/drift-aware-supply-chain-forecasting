from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from drift_supply.data import generate_synthetic_supply_chain, normalize_adjacency
from drift_supply.drift import CUSUMDriftDetector
from drift_supply.models import GraphTemporalForecaster
from drift_supply.online import NodeAffineAdapter


def test_synthetic_shapes_and_normalized_adjacency():
    demand, adjacency, meta = generate_synthetic_supply_chain(total_steps=180, num_nodes=8, shock_at=140, seed=2)
    assert demand.shape == (180, 8)
    assert adjacency.shape == (8, 8)
    assert np.isfinite(demand).all()
    assert np.allclose(normalize_adjacency(adjacency).sum(axis=1), 1.0, atol=1e-5)
    assert meta["synthetic"] is True


def test_graph_model_output_shape():
    model = GraphTemporalForecaster(hidden_size=16, use_graph=True)
    x = torch.randn(4, 12, 7)
    a = torch.eye(7)
    out = model(x, a)
    assert tuple(out.shape) == (4, 7)


def test_cusum_signals_sustained_error_increase():
    detector = CUSUMDriftDetector.fit(np.array([0.9, 1.0, 1.05, 0.95, 1.02, 0.98, 1.0, 0.97]), threshold_sigma=2.0)
    alarms = [detector.update(2.5) for _ in range(10)]
    assert any(alarms)


def test_adapter_updates_and_clips_parameters():
    adapter = NodeAffineAdapter(3, learning_rate=0.1)
    base = np.array([1.0, -0.5, 2.0], dtype=np.float32)
    target = np.array([3.0, 0.0, 1.0], dtype=np.float32)
    adapter.update(base, target)
    assert adapter.update_count == 1
    assert np.all(adapter.scale >= 0.5) and np.all(adapter.scale <= 1.5)
    assert np.any(np.abs(adapter.bias) > 0)
