"""Lightweight Streamlit dashboard for inspecting completed experiment outputs.

Run after scripts/run_synthetic_demo.py has created outputs/synthetic_demo.
"""
from __future__ import annotations
import json
from pathlib import Path
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Drift-Aware Supply-Chain Forecasting", layout="wide")
st.title("Drift-Aware Online Learning for Supply-Chain Forecasting")
st.caption("Research demo: graph-temporal forecasting, residual monitoring, and lightweight online correction.")

out_dir = Path(st.sidebar.text_input("Experiment output directory", "outputs/synthetic_demo"))
metrics_path = out_dir / "metrics.csv"
predictions_path = out_dir / "predictions.csv"
metadata_path = out_dir / "run_metadata.json"
if not (metrics_path.exists() and predictions_path.exists() and metadata_path.exists()):
    st.warning("No completed run found at this path.")
    st.code("python scripts/run_synthetic_demo.py --out-dir outputs/synthetic_demo")
    st.stop()

metrics = pd.read_csv(metrics_path)
pred = pd.read_csv(predictions_path)
with metadata_path.open(encoding="utf-8") as f:
    metadata = json.load(f)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Graph-model parameters", f"{metadata['models']['graph_gru']['trainable_parameters']:,}")
m2.metric("Adapter parameters", f"{metadata['adapter']['total_adapter_parameters']:,}")
first_alarm = metadata["detector"].get("first_alarm")
m3.metric("First drift alarm", "Not detected" if first_alarm is None else str(first_alarm))
m4.metric("Device", metadata.get("device", "unknown"))

st.subheader("Held-out test metrics")
metric_cols = [c for c in ["method", "MAE", "RMSE", "WAPE_pct", "pre_shift_MAE", "post_shift_MAE", "recovery_time_steps"] if c in metrics.columns]
st.dataframe(metrics[metric_cols], use_container_width=True, hide_index=True)

node_cols = [c for c in pred.columns if c.startswith("actual_node_")]
if not node_cols:
    st.error("No node-level prediction columns were found in predictions.csv.")
    st.stop()
node_names = [c.removeprefix("actual_") for c in node_cols]
selected_node = st.sidebar.selectbox("Node to inspect", node_names, index=0)
node_idx = int(selected_node.split("_")[-1])
actual_col = f"actual_node_{node_idx}"
series = pd.DataFrame({
    "time_index": pred["time_index"],
    "Actual": pred[actual_col],
    "Last-value baseline": pred[f"last_value_node_{node_idx}"],
    "Temporal GRU (frozen)": pred[f"temporal_frozen_node_{node_idx}"],
    "Graph-GRU (frozen)": pred[f"graph_frozen_node_{node_idx}"],
    "Graph-GRU + always adapter": pred[f"graph_always_adapter_node_{node_idx}"],
    "Graph-GRU + drift adapter": pred[f"graph_triggered_adapter_node_{node_idx}"],
})
series = series.set_index("time_index")
st.subheader(f"Forecast comparison: node {node_idx}")
st.line_chart(series, height=420)

st.subheader("Residual monitoring")
residual_frame = pd.DataFrame({
    "time_index": pred["time_index"],
    "Frozen graph-model MAE": [
        sum(abs(pred.loc[i, f"graph_frozen_node_{j}"] - pred.loc[i, f"actual_node_{j}"]) for j in range(len(node_cols))) / len(node_cols)
        for i in range(len(pred))
    ],
    "Drift alarm": pred["drift_alarm"].astype(int),
}).set_index("time_index")
st.line_chart(residual_frame, height=280)
st.caption("Vertical shift markers are available in the saved PNG plots. The synthetic shift time is evaluation metadata only and is not given to the detector.")

with st.expander("Experiment configuration and caveats"):
    st.json(metadata)
    st.markdown("""
    - Synthetic runs demonstrate mechanics; they are not evidence of performance on real supply-chain data.
    - The base graph-temporal model is frozen in this starter implementation. Only the node-wise affine correction adapter is updated online.
    - A drift alarm is based on post-prediction residuals, so it cannot prevent the first error spike. It can influence subsequent predictions.
    - For real data, confirm the target definition, timestamp frequency, missing-data semantics, edge meaning, and chronological split before interpreting results.
    """)
