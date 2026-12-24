"""Data generation, validation, preprocessing, and graph helpers.

The research pipeline expects demand as a dense array with shape [time, nodes].
Rows must be sorted chronologically; columns must follow a documented node order.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class Standardizer:
    """Per-node standardization fitted only on the training period."""
    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, values: np.ndarray) -> Standardizer:
        values = validate_demand(values)
        mean = values.mean(axis=0)
        scale = values.std(axis=0)
        scale = np.where(scale < 1e-8, 1.0, scale)
        return cls(mean=mean.astype(np.float32), scale=scale.astype(np.float32))

    def transform(self, values: np.ndarray) -> np.ndarray:
        return ((np.asarray(values, dtype=np.float32) - self.mean) / self.scale).astype(np.float32)

    def inverse_transform(self, values: np.ndarray) -> np.ndarray:
        return (np.asarray(values, dtype=np.float32) * self.scale + self.mean).astype(np.float32)


def validate_demand(values: np.ndarray) -> np.ndarray:
    """Validate a [time, nodes] numeric demand matrix."""
    arr = np.asarray(values, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Demand must have shape [time, nodes]; got {arr.shape}.")
    if arr.shape[0] < 10 or arr.shape[1] < 2:
        raise ValueError("Demand matrix needs at least 10 time steps and 2 nodes.")
    if not np.isfinite(arr).all():
        raise ValueError("Demand contains NaN/inf. Resolve missing values explicitly before training.")
    return arr


def normalize_adjacency(adjacency: np.ndarray, add_self_loops: bool = True) -> np.ndarray:
    """Symmetrize and row-normalize an adjacency matrix."""
    adj = np.asarray(adjacency, dtype=np.float32)
    if adj.ndim != 2 or adj.shape[0] != adj.shape[1]:
        raise ValueError("Adjacency must be a square matrix.")
    if not np.isfinite(adj).all():
        raise ValueError("Adjacency contains NaN/inf.")
    adj = np.maximum(adj, 0.0)
    adj = np.maximum(adj, adj.T)
    if add_self_loops:
        np.fill_diagonal(adj, np.maximum(np.diag(adj), 1.0))
    degree = adj.sum(axis=1)
    inv_degree = np.divide(1.0, degree, out=np.zeros_like(degree), where=degree > 0)
    return (inv_degree[:, None] * adj).astype(np.float32)


def ring_cluster_adjacency(num_nodes: int) -> np.ndarray:
    """Deterministic synthetic graph: ring edges plus within-cluster edges."""
    if num_nodes < 2:
        raise ValueError("num_nodes must be at least 2")
    adj = np.zeros((num_nodes, num_nodes), dtype=np.float32)
    for i in range(num_nodes):
        adj[i, (i + 1) % num_nodes] = 1.0
        adj[i, (i - 1) % num_nodes] = 1.0
        # Add one within-group link, making the graph more than a simple chain.
        group_start = (i // 4) * 4
        group_end = min(group_start + 4, num_nodes)
        for j in range(group_start, group_end):
            if i != j:
                adj[i, j] = 1.0
    return normalize_adjacency(adj, add_self_loops=False)


def generate_synthetic_supply_chain(
    total_steps: int = 720,
    num_nodes: int = 24,
    shock_at: int = 560,
    shift_kind: str = "abrupt",
    seed: int = 42,
    shift_magnitude: float = 7.0,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Generate synthetic correlated demand for an end-to-end demo.

    The series is synthetic and must never be described as real industry data.
    Supported shifts: abrupt, gradual, noise, correlation, and none (control).
    """
    if total_steps < 100:
        raise ValueError("total_steps should be >= 100 for train/validation/test splits.")
    if not 0 < shock_at < total_steps:
        raise ValueError("shock_at must be inside the series.")
    if shift_kind not in {"abrupt", "gradual", "noise", "correlation", "none"}:
        raise ValueError("shift_kind must be abrupt, gradual, noise, correlation, or none.")

    rng = np.random.default_rng(seed)
    adj = ring_cluster_adjacency(num_nodes)
    t = np.arange(total_steps, dtype=np.float32)
    base = rng.uniform(18.0, 32.0, size=num_nodes).astype(np.float32)
    amp = rng.uniform(1.5, 4.5, size=num_nodes).astype(np.float32)
    phase = rng.uniform(0.0, 2.0 * np.pi, size=num_nodes).astype(np.float32)
    trend = rng.uniform(-0.0015, 0.0015, size=num_nodes).astype(np.float32)
    season = amp[None, :] * np.sin((2 * np.pi / 7.0) * t[:, None] + phase[None, :])
    latent = np.zeros((total_steps, num_nodes), dtype=np.float32)
    latent[0] = base + season[0] + rng.normal(0, 1.0, num_nodes)
    affected = np.arange(max(1, int(num_nodes * 0.35)))
    ramp_end = min(total_steps, shock_at + 50)

    for ti in range(1, total_steps):
        coupling = 0.18
        if shift_kind == "correlation" and ti >= shock_at:
            coupling = 0.62
        neighbor_signal = adj @ (latent[ti - 1] - base)
        noise_scale = 1.0 if not (shift_kind == "noise" and ti >= shock_at) else 3.0
        mean = base + trend * ti + season[ti] + coupling * neighbor_signal
        if shift_kind == "abrupt" and ti >= shock_at:
            mean[affected] += shift_magnitude
        elif shift_kind == "gradual" and ti >= shock_at:
            ramp = min(1.0, (ti - shock_at + 1) / max(1, ramp_end - shock_at))
            mean[affected] += shift_magnitude * ramp
        latent[ti] = mean + rng.normal(0.0, noise_scale, num_nodes)

    # Demand units are positive; clipping is part of the synthetic generator only.
    demand = np.maximum(latent, 0.1).astype(np.float32)
    metadata = {
        "synthetic": True,
        "total_steps": total_steps,
        "num_nodes": num_nodes,
        "shock_at": shock_at,
        "shift_kind": shift_kind,
        "shift_magnitude": float(shift_magnitude),
        "affected_nodes": [] if shift_kind == "none" else affected.tolist(),
        "seed": seed,
        "description": "Synthetic, graph-correlated demand series with a controlled distribution shift.",
    }
    return demand, adj, metadata


def load_demand_matrix(path: str | Path, time_col: str = "timestamp") -> tuple[np.ndarray, list[str], list[str]]:
    """Load canonical wide CSV: one row/time step, one column per node.

    Missing values and duplicate column headers (including pandas-mangled
    `.1`, `.2` suffixes produced from raw duplicate headers) are rejected
    rather than silently imputed or merged. Input timestamps are returned as
    strings so the output can be joined to predictions for plotting.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Demand matrix not found: {path}")
    # Check raw CSV header before pandas renames duplicate columns.
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        header_line = handle.readline().strip()
    if not header_line:
        raise ValueError("Demand matrix CSV is empty.")
    import csv as _csv
    raw_headers = next(_csv.reader([header_line]))
    seen: set[str] = set()
    dup_headers: list[str] = []
    for col in raw_headers:
        if col in seen:
            dup_headers.append(col)
        seen.add(col)
    if dup_headers:
        raise ValueError(
            f"Demand matrix CSV contains duplicate column header(s): {sorted(set(dup_headers))}. "
            "Resolve duplicate node/product IDs explicitly before running experiments."
        )
    frame = pd.read_csv(path)
    if frame.empty:
        raise ValueError("Demand matrix CSV is empty.")
    if time_col in frame.columns:
        timestamps = frame[time_col].astype(str).tolist()
        node_cols = [c for c in frame.columns if c != time_col]
    else:
        timestamps = [str(i) for i in range(len(frame))]
        node_cols = list(frame.columns)
    if len(node_cols) < 2:
        raise ValueError("Expected at least two node columns in the demand matrix.")
    numeric = frame[node_cols].apply(pd.to_numeric, errors="coerce")
    if numeric.isna().any().any():
        missing_count = int(numeric.isna().sum().sum())
        raise ValueError(f"Demand matrix has {missing_count} missing/nonnumeric cells. Impute explicitly first.")
    demand = validate_demand(numeric.to_numpy(dtype=np.float32))
    if len(timestamps) != demand.shape[0]:
        raise RuntimeError("Timestamp count does not match demand rows.")
    return demand, node_cols, timestamps


def load_adjacency_from_edges(path: str | Path, node_ids: Iterable[str]) -> np.ndarray:
    """Build adjacency from an edge CSV with columns src,dst.

    Edges outside node_ids are ignored and counted in a warning; graph direction is
    symmetrized for this baseline. For directed supply-chain relationships, consider
    preserving direction in a later research extension.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Edge CSV not found: {path}")
    edge_df = pd.read_csv(path)
    if edge_df.empty:
        raise ValueError("Edge CSV is empty.")
    required = {"src", "dst"}
    if not required.issubset(edge_df.columns):
        raise ValueError(f"Edge CSV must include columns {sorted(required)}.")
    if edge_df[["src", "dst"]].isna().any().any():
        raise ValueError("Edge CSV contains missing src/dst endpoints. Resolve them explicitly first.")
    node_ids = [str(x) for x in node_ids]
    if len(set(node_ids)) != len(node_ids):
        raise ValueError("node_ids must be unique when building adjacency.")
    index = {node_id: i for i, node_id in enumerate(node_ids)}
    adjacency = np.zeros((len(node_ids), len(node_ids)), dtype=np.float32)
    ignored = 0
    for src, dst in edge_df[["src", "dst"]].itertuples(index=False, name=None):
        src, dst = str(src), str(dst)
        if src not in index or dst not in index:
            ignored += 1
            continue
        if src != dst:
            adjacency[index[src], index[dst]] = 1.0
            adjacency[index[dst], index[src]] = 1.0
    if ignored:
        print(f"WARNING: ignored {ignored} edge rows whose endpoints are absent from the demand matrix.")
    if adjacency.sum() == 0:
        raise ValueError("No matching edges found. Check node IDs in demand and edge files.")
    return normalize_adjacency(adjacency, add_self_loops=True)


def pivot_long_format(
    input_path: str | Path,
    output_path: str | Path,
    date_col: str,
    node_col: str,
    target_col: str,
    missing_policy: str = "error",
) -> Path:
    """Convert timestamp/node/target long format into a canonical wide matrix."""
    if missing_policy not in {"error", "zero", "time_interpolate"}:
        raise ValueError("missing_policy must be error, zero, or time_interpolate")
    frame = pd.read_csv(input_path)
    required = {date_col, node_col, target_col}
    if not required.issubset(frame.columns):
        raise ValueError(f"Input CSV must include {sorted(required)}; found {list(frame.columns)}")
    frame = frame[[date_col, node_col, target_col]].copy()
    frame[date_col] = pd.to_datetime(frame[date_col], errors="raise")
    frame[target_col] = pd.to_numeric(frame[target_col], errors="coerce")
    if frame[target_col].isna().any():
        raise ValueError("Target column contains missing or nonnumeric values.")
    if frame.duplicated([date_col, node_col]).any():
        dups = int(frame.duplicated([date_col, node_col]).sum())
        raise ValueError(f"Found {dups} duplicate (time,node) rows. Aggregate/resolve them explicitly first.")
    wide = frame.pivot(index=date_col, columns=node_col, values=target_col).sort_index()
    wide.columns = wide.columns.astype(str)
    wide.columns.name = None
    if wide.isna().any().any():
        missing = int(wide.isna().sum().sum())
        if missing_policy == "error":
            raise ValueError(
                f"Pivot produced {missing} missing time-node cells. Choose --missing-policy zero only if "
                "missing truly means zero demand, or time_interpolate if interpolation is defensible."
            )
        if missing_policy == "zero":
            wide = wide.fillna(0.0)
        else:
            wide = wide.interpolate(method="time", axis=0, limit_direction="both")
            if wide.isna().any().any():
                raise ValueError("Time interpolation left missing cells; inspect sparse nodes or remove them explicitly.")
    wide.index.name = "timestamp"
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    wide.to_csv(output_path, float_format="%.8g")
    print(f"Saved canonical demand matrix: {output_path} | shape={wide.shape}")
    return output_path
