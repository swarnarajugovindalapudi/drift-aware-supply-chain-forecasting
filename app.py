"""Research demonstration website for Drift-Aware Supply-Chain Demand Forecasting.

Reads precomputed tracked files from `demo_data/` and `results/research-quality-cleanup/`.
Does NOT train models or run benchmarks on page load.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parent
DEMO_DIR = REPO_ROOT / "demo_data"
PRIMARY_RESULTS_DIR = REPO_ROOT / "results" / "final-benchmark-v0.3"
LEGACY_RESULTS_DIR = REPO_ROOT / "results" / "research-quality-cleanup"
RESULTS_DIR = PRIMARY_RESULTS_DIR if (PRIMARY_RESULTS_DIR / "aggregate_summary.csv").exists() else LEGACY_RESULTS_DIR
IMAGES_DIR = REPO_ROOT / "docs" / "images"
GITHUB_URL = "https://github.com/swarnarajugovindalapudi/Drift-Triggered-Adaptive-Demand-Forecasting-for-Supply-Chains-Using-Graph-Neural-Networks"

DETECTOR_METHODS = {
    "graph_gru_cusum_triggered",
    "graph_gru_ph_triggered",
    "graph_gru_policy_triggered",
    "graph_gru_var_aware_triggered",
}

METHOD_LABELS = {
    "last_value": "Last value",
    "seasonal_naive_7": "Seasonal naive (lag 7)",
    "ridge_ar": "Ridge AR (train-only)",
    "temporal_gru_frozen": "Temporal GRU (frozen)",
    "graph_gru_frozen": "Graph-GRU (frozen)",
    "graph_gru_always_adapter": "Graph-GRU + always adapter",
    "graph_gru_cusum_triggered": "Graph-GRU + CUSUM (1/1)",
    "graph_gru_ph_triggered": "Graph-GRU + Page-Hinkley",
    "graph_gru_policy_triggered": "Graph-GRU + Policy (2/3)",
    "graph_gru_var_aware_triggered": "Graph-GRU + Var-Aware gate",
}

SCENARIO_LABELS = {
    "none": "No-shift control (none)",
    "abrupt_3.0": "Abrupt shift (+3.0)",
    "abrupt_7.0": "Abrupt shift (+7.0)",
    "gradual_7.0": "Gradual shift (+7.0, 50 steps)",
    "noise_3x": "Noise shift (3× std)",
    "correlation_0.62": "Correlation shift (0.18 → 0.62)",
}

st.set_page_config(
    page_title="Drift-Triggered Adaptive Demand Forecasting for Supply Chains Using Graph Neural Networks",
    page_icon=":material/monitoring:",
    layout="wide",
)


@st.cache_data
def load_demo_run(run_dir: str) -> tuple[pd.DataFrame, pd.DataFrame, dict] | None:
    """Load metrics.csv, predictions.csv, and run_metadata.json if present."""
    path = Path(run_dir)
    m_path = path / "metrics.csv"
    p_path = path / "predictions.csv"
    meta_path = path / "run_metadata.json"
    if not (m_path.exists() and p_path.exists() and meta_path.exists()):
        return None
    metrics = pd.read_csv(m_path)
    preds = pd.read_csv(p_path)
    with meta_path.open(encoding="utf-8") as handle:
        meta = json.load(handle)
    return metrics, preds, meta


@st.cache_data
def load_benchmark_bundle(results_dir: str) -> dict | None:
    """Load tracked held-out benchmark tables and metadata."""
    path = Path(results_dir)
    agg_path = path / "aggregate_summary.csv"
    paired_path = path / "paired_comparisons.csv"
    dev_path = path / "dev_policy_summary.csv"
    meta_path = path / "benchmark_metadata.json"
    if not (agg_path.exists() and paired_path.exists() and meta_path.exists()):
        return None
    return {
        "agg": pd.read_csv(agg_path),
        "paired": pd.read_csv(paired_path),
        "dev": pd.read_csv(dev_path) if dev_path.exists() else None,
        "meta": json.loads(meta_path.read_text(encoding="utf-8")),
    }


st.title("Drift-Triggered Adaptive Demand Forecasting for Supply Chains Using Graph Neural Networks")
st.caption(
    "Research prototype · Graph-temporal forecasting with residual-triggered online affine calibration · "
    "IIT Roorkee Research Internship"
)
st.warning(
    "All quantitative results, forecasts, and benchmarks shown on this website are from a controlled "
    "**SYNTHETIC** simulator — **not** real-world industrial validation. SupplyGraph remains inspection-only.",
    title="Synthetic data disclaimer",
)

demo_data = load_demo_run(str(DEMO_DIR))
bench = load_benchmark_bundle(str(RESULTS_DIR))

with st.sidebar:
    st.header("Navigation & controls")
    section = st.radio(
        "Section",
        [
            "Project overview",
            "Forecasting demo",
            "Drift detection",
            "Benchmark results",
            "Methodology",
            "Limitations & future work",
            "Reproducibility & references",
        ],
        label_visibility="collapsed",
    )
    st.divider()
    if demo_data is not None:
        _, demo_preds_sidebar, demo_meta_sidebar = demo_data
        st.caption(
            f"Demo run: `{demo_meta_sidebar.get('metadata', {}).get('shift_kind', 'abrupt')}` shift, "
            f"seed `{demo_meta_sidebar.get('config', {}).get('seed', '?')}`, "
            f"detector `{demo_meta_sidebar.get('detector', {}).get('detector_type', 'cusum')}`"
        )
    st.link_button("View on GitHub", GITHUB_URL, width="stretch")

# ---------------------------------------------------------------------------
# 1. Project Overview
# ---------------------------------------------------------------------------
if section == "Project overview":
    st.subheader("Research question")
    st.info(
        "Under controlled shifts in supply-chain demand, can a residual-triggered online calibration policy "
        "maintain next-step forecasting accuracy while using fewer updates than always-on adaptation, "
        "without producing excessive false alarms when no drift occurs?"
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Baselines / methods", str(len(bench["agg"]["method"].unique())) if bench is not None else "10")
    k2.metric("Held-out synthetic seeds", "10 (301–310)")
    k3.metric("Graph-GRU parameters", "4,001 (frozen)")
    k4.metric("Online adapter parameters", "48 (affine head)")

    c1, c2 = st.columns(2)
    with c1, st.container(border=True):
        st.markdown("### Objectives & contributions")
        st.markdown(
            "- **Leakage-audited causal pipeline:** strict chronological train/val/test splits, "
            "train-only scaling, and `predict → reveal → detect → update` ordering.\n"
            "- **Detector policy layer:** rolling confirmation vote (`confirm_window`, `confirm_required`) "
            "and cooldown/latch modes around validation-calibrated CUSUM and Page-Hinkley detectors.\n"
            "- **Corrected delay semantics:** separates premature pre-shift alarms, missed detections, "
            "no-shift false alarms, and nonnegative post-shift detection delay.\n"
            "- **Honest empirical reporting:** includes strong simple baselines (`seasonal_naive_7`, "
            "`ridge_ar`) and preserves negative results (`noise_3x`, non-recovery on `abrupt_7.0`)."
        )
    with c2, st.container(border=True):
        st.markdown("### Architecture (Graph-GRU + affine adapter)")
        st.markdown(
            "- **Base forecaster (`frozen` after training):** shared per-node GRU (`hidden_size=32`) "
            "taking `[own_demand, one_hop_neighbor_avg]` over a 14-day lookback window.\n"
            "- **Drift monitor:** one-sided CUSUM (default) or Page-Hinkley over the frozen model's "
            "mean absolute standardized residual, calibrated on the last 60 validation steps.\n"
            "- **Online adapter:** per-node affine head `adapted = scale * base + bias` "
            "(2 parameters/node, clipped to `scale ∈ [0.5, 1.5]`, `bias ∈ [-2.5, 2.5]`). "
            "Neural backbone weights are **not** fine-tuned online."
        )

    with st.container(border=True):
        st.markdown("### Workflow")
        st.markdown(
            "1. **Train** base temporal-only and graph-temporal GRUs on days `[14, 400)` (synthetic).\n"
            "2. **Calibrate** drift detector baseline mean/std on late validation residuals `[460, 520)`.\n"
            "3. **Deploy causally** on test days `[520, 720)`: predict → reveal actual → compute error → "
            "update detector policy → conditionally update affine adapter.\n"
            "4. **Evaluate** accuracy (`MAE`, `RMSE`, `WAPE`), false alarms, nonnegative post-shift delay, "
            "update counts, and recovery criterion."
        )

# ---------------------------------------------------------------------------
# 2. Forecasting Demonstration
# ---------------------------------------------------------------------------
elif section == "Forecasting demo":
    st.subheader("Interactive forecasting demonstration (SYNTHETIC demo run)")
    if demo_data is None:
        st.error(
            f"Demo files not found in `{DEMO_DIR}`. Expected `metrics.csv`, `predictions.csv`, "
            "and `run_metadata.json`."
        )
        st.code("python scripts/run_synthetic_demo.py --shift-kind abrupt --seed 301 --epochs 15 --out-dir demo_data")
        st.stop()

    metrics_df, pred_df, meta = demo_data
    node_cols = [c for c in pred_df.columns if c.startswith("actual_node_")]
    node_indices = [int(c.split("_")[-1]) for c in node_cols]

    selected_idx = st.selectbox(
        "Select product / node series",
        options=node_indices,
        index=0,
        format_func=lambda i: f"Node {i}" + (" (shift-affected)" if i in meta.get("metadata", {}).get("affected_nodes", []) else " (unaffected)"),
    )

    series = pd.DataFrame(
        {
            "time_index": pred_df["time_index"],
            "Actual demand": pred_df[f"actual_node_{selected_idx}"],
            "Last value": pred_df[f"last_value_node_{selected_idx}"],
            "Temporal GRU (frozen)": pred_df[f"temporal_frozen_node_{selected_idx}"],
            "Graph-GRU (frozen)": pred_df[f"graph_frozen_node_{selected_idx}"],
            "Graph-GRU + always adapter": pred_df[f"graph_always_adapter_node_{selected_idx}"],
            "Graph-GRU + drift policy": pred_df[f"graph_triggered_adapter_node_{selected_idx}"],
        }
    ).set_index("time_index")

    st.line_chart(series, height=400)
    shift_idx = meta.get("shift_index_for_evaluation_only")
    alarm_t = meta.get("detector", {}).get("first_alarm")
    st.caption(
        f"Synthetic `{meta.get('metadata', {}).get('shift_kind', 'abrupt')}` shift at time index `{shift_idx}` "
        f"(evaluation metadata only); first confirmed policy alarm at `{alarm_t}`."
    )

    st.markdown("### Held-out test metrics across all 24 nodes")
    display_cols = [
        c for c in ["method", "MAE", "RMSE", "WAPE_pct", "pre_shift_MAE", "post_shift_MAE", "recovery_time_steps"]
        if c in metrics_df.columns
    ]
    st.dataframe(metrics_df[display_cols], width="stretch", hide_index=True)

    chart_df = metrics_df[["method", "MAE"]].set_index("method")
    st.bar_chart(chart_df, height=280)

# ---------------------------------------------------------------------------
# 3. Drift Detection
# ---------------------------------------------------------------------------
elif section == "Drift detection":
    st.subheader("Residual-based drift detection & alarm semantics")
    c1, c2 = st.columns(2)
    with c1, st.container(border=True):
        st.markdown("### CUSUM (default)")
        st.markdown(
            "One-sided cumulative sum over the frozen graph model's mean absolute standardized error "
            "using a **fixed** late-validation baseline mean and std (`ddof=1`, guarded against "
            "near-zero variance). Fires when cumulative positive deviation exceeds `h = 4.0 × σ` "
            "with allowance `k = 1.0 × σ`."
        )
    with c2, st.container(border=True):
        st.markdown("### Page-Hinkley (comparison baseline)")
        st.markdown(
            "Warm-started with late-validation mean and sample count, updating its **running mean** "
            "online as new residuals arrive. Tracks `U_t − min(U)` against `4.0 × σ`. "
            "On held-out tests, Page-Hinkley did not outperform CUSUM."
        )

    st.info(
        "**Alarm ≠ Update ≠ Improvement.** A drift alarm only flags elevated residual error. "
        "An online update adjusts the 48-parameter affine head (keeping neural weights frozen). "
        "Actual forecasting improvement must be verified via held-out MAE/RMSE — for example, "
        "under `noise_3x` the detector alarms on `10/10` seeds with no MAE gain.",
        title="Key scientific distinction",
    )

    if demo_data is not None:
        _, pred_df, meta = demo_data
        det = meta.get("detector", {})
        adm = meta.get("adapter", {})
        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Detector / policy", f"{det.get('detector_type', 'cusum')} / {det.get('policy_mode', 'latch')}")
        d2.metric("First confirmed alarm", str(det.get("first_alarm", "None")))
        d3.metric("Post-shift delay (steps)", str(det.get("detection_delay_steps", "N/A")))
        d4.metric(
            "Triggered updates",
            f"{adm.get('triggered_adapter_update_count', '?')} / {adm.get('eligible_test_steps', '?')}",
        )

        node_cols = [c for c in pred_df.columns if c.startswith("actual_node_")]
        if "base_error_z" in pred_df.columns:
            err_series = pred_df["base_error_z"]
            err_label = "Mean abs. standardized residual"
        else:
            err_series = sum(
                (pred_df[f"graph_frozen_node_{j}"] - pred_df[f"actual_node_{j}"]).abs()
                for j in range(len(node_cols))
            ) / len(node_cols)
            err_label = "Frozen graph-GRU MAE"

        monitor_df = pd.DataFrame(
            {
                "time_index": pred_df["time_index"],
                err_label: err_series,
                "Confirmed alarm (0/1)": pred_df["drift_alarm"].astype(int),
            }
        ).set_index("time_index")
        st.line_chart(monitor_df, height=340)

    abrupt_sig = IMAGES_DIR / "benchmark_detector_signal.png"
    none_sig = IMAGES_DIR / "benchmark_no_shift_control.png"
    if abrupt_sig.exists() and none_sig.exists():
        i1, i2 = st.columns(2)
        with i1:
            st.image(str(abrupt_sig), caption="Representative abrupt +7.0 residual signal and alarms (seed 301, synthetic)")
        with i2:
            st.image(str(none_sig), caption="No-shift control example (seed 301, synthetic)")

# ---------------------------------------------------------------------------
# 4. Benchmark Results
# ---------------------------------------------------------------------------
elif section == "Benchmark results":
    st.subheader("Primary held-out benchmark: 10 methods × 6 scenarios (SYNTHETIC)")
    if bench is None:
        st.error(f"Tracked benchmark files not found in `{RESULTS_DIR}`.")
        st.stop()

    agg = bench["agg"]
    paired = bench["paired"]
    dev = bench["dev"]
    bmeta = bench["meta"]

    st.caption(
        f"Held-out seeds: `{bmeta['seeds']}` (`n = {len(bmeta['seeds'])}`) · "
        f"Dev tuning seeds: `[201, 202, 203, 204, 205]` (disjoint) · "
        f"Epochs: `{bmeta['epochs']}` · Base commit: `{bmeta.get('base_commit', 'not recorded')[:7]}`"
    )

    scenarios = [s for s in SCENARIO_LABELS if s in set(agg["scenario"])]
    chosen_scenario = st.selectbox(
        "Filter scenario",
        options=scenarios,
        index=scenarios.index("abrupt_7.0") if "abrupt_7.0" in scenarios else 0,
        format_func=lambda s: SCENARIO_LABELS.get(s, s),
    )

    sub = agg[agg["scenario"] == chosen_scenario].copy().sort_values("MAE_mean")
    required_cols = {"method", "MAE_mean", "MAE_std", "RMSE_mean"}
    if not required_cols.issubset(sub.columns):
        st.error(f"Benchmark schema missing required columns: {sorted(required_cols - set(sub.columns))}")
        st.stop()

    def _fmt_row(r: pd.Series) -> dict:
        uses_det = r["method"] in DETECTOR_METHODS
        is_adaptive = uses_det or r["method"] == "graph_gru_always_adapter"
        n_s = int(r["n_seeds"]) if "n_seeds" in r and pd.notna(r["n_seeds"]) else 10
        if not uses_det:
            det_str = "N/A"
            prem_str = "N/A"
            missed_str = "N/A"
            delay_str = "N/A"
        else:
            det_str = "N/A" if chosen_scenario == "none" else f"{100 * r['detect_rate']:.0f}%"
            prem_str = f"{100 * r['fa_rate']:.0f}%"
            missed_str = "N/A" if chosen_scenario == "none" else f"{int(r['missed_count'])}/{n_s}"
            if chosen_scenario != "none" and pd.notna(r.get("delay_mean")) and int(r.get("delay_n", 0)) > 0:
                ds = f"{r['delay_std']:.1f}" if pd.notna(r.get("delay_std")) else "0.0"
                delay_str = f"{r['delay_mean']:.1f} ± {ds} (n={int(r['delay_n'])})"
            else:
                delay_str = "—"
        upd_str = f"{r['updates_mean']:.1f} ({100 * r['update_frac_mean']:.1f}%)" if is_adaptive else "0 (0%)"
        rec_str = "N/A" if chosen_scenario == "none" else f"{int(r['recovered_count'])}/{n_s}"
        return {
            "Method": METHOD_LABELS.get(r["method"], r["method"]),
            "MAE (mean ± std)": f"{r['MAE_mean']:.3f} ± {r['MAE_std']:.3f}",
            "RMSE": f"{r['RMSE_mean']:.3f}",
            "Post-shift detect": det_str,
            "Premature / FA": prem_str,
            "Missed": missed_str,
            "Delay (steps)": delay_str,
            "Updates (/200)": upd_str,
            "Recovered": rec_str,
        }

    formatted_df = pd.DataFrame([_fmt_row(row) for _, row in sub.iterrows()])
    st.markdown(f"#### Results for `{chosen_scenario}` (mean ± std across 10 synthetic seeds)")
    st.caption("`N/A` marks detector metrics that do not apply to methods without a drift detector (never shown as `0`).")
    st.dataframe(formatted_df, width="stretch", hide_index=True)

    sub["label"] = sub["method"].map(lambda m: METHOD_LABELS.get(m, m))
    st.bar_chart(sub.set_index("label")["MAE_mean"], height=300)

    with st.expander("Paired seed-level differences (95% t-intervals)"):
        st.dataframe(paired[paired["scenario"] == chosen_scenario], width="stretch", hide_index=True)

    if dev is not None:
        with st.expander("Development policy tuning summary (disjoint seeds 201–205)"):
            st.dataframe(dev, width="stretch", hide_index=True)

    mae_img = IMAGES_DIR / "benchmark_mae_bars.png"
    tradeoff_img = IMAGES_DIR / "benchmark_tradeoff_updates_mae.png"
    if mae_img.exists():
        st.image(str(mae_img), caption="Test MAE with std error bars across 10 held-out synthetic seeds")
    if tradeoff_img.exists():
        st.image(str(tradeoff_img), caption="Accuracy vs. update-count trade-off across adaptive policies (synthetic)")

# ---------------------------------------------------------------------------
# 5. Research Methodology
# ---------------------------------------------------------------------------
elif section == "Methodology":
    st.subheader("Experimental protocol, leakage audit & metric definitions")
    m1, m2 = st.columns(2)
    with m1, st.container(border=True):
        st.markdown("### Chronological split (`T = 720`, `N = 24`)")
        st.markdown(
            "- **Train targets:** `[14, 400)` (`386` days)\n"
            "- **Validation targets:** `[400, 520)` (`120` days; detector uses last `60`)\n"
            "- **Test targets:** `[520, 720)` (`200` eligible days)\n"
            "- **Synthetic shift location (when present):** day `560` (hidden from model & detector)"
        )
    with m2, st.container(border=True):
        st.markdown("### Leakage prevention checklist")
        st.markdown(
            "- No shuffling across chronological train/val/test boundaries.\n"
            "- `Standardizer` and `ridge_ar` fitted strictly on train days `[:400]`.\n"
            "- Input window strictly precedes target `t` (`[t-14, t-1]`).\n"
            "- Causal loop: `predict → reveal actual → compute residual → update detector → adapt`.\n"
            "- Disjoint seed split: dev tuning `201–205` vs. held-out final `301–310`."
        )

    with st.container(border=True):
        st.markdown("### Corrected detection-delay & alarm definitions")
        st.markdown(
            "- **`detection_delay_steps`:** nonnegative post-shift delay (`post_alarm − shock_at`) computed "
            "**only** for valid post-shift detections. Set to `NaN` for missed detections, premature latched alarms, "
            "and no-shift control runs.\n"
            "- **`first_alarm_offset_signed`:** diagnostic signed offset (`first_alarm − shock_at`); "
            "never conflated with post-shift delay.\n"
            "- **`premature_alarm` / `missed_detection` / `no_shift_false_alarm`:** tracked as distinct columns.\n"
            "- **`recovery_time_steps`:** first endpoint where 7-day rolling MAE stays `≤ 1.25×` pre-shift MAE "
            "for 3 consecutive endpoints (`NaN` if not recovered)."
        )

    with st.container(border=True):
        st.markdown("### Detector policy & online update")
        st.markdown(
            "`DetectorPolicy` wraps either CUSUM or Page-Hinkley with a rolling confirmation vote "
            "(`confirm_window`, `confirm_required`) and supports both `latch` and `cooldown` modes. "
            "The primary held-out benchmark uses the dev-selected `latch (window=3, required=2, cooldown=0)` "
            "configuration because `cooldown` severely degraded `abrupt_7.0` MAE (`2.88–2.95`)."
        )

# ---------------------------------------------------------------------------
# 6. Limitations & Future Work
# ---------------------------------------------------------------------------
elif section == "Limitations & future work":
    st.subheader("Honest limitations & next research steps")
    st.markdown(
        "- **Synthetic-only benchmark evidence:** All reported metrics come from a controlled Gaussian "
        "ring-plus-cluster simulator. They validate pipeline mechanics and trade-offs, not real industrial demand.\n"
        "- **SupplyGraph real-data status (inspection-only):** The upstream SupplyGraph repository (`LGPL-2.1`) "
        "was inspected locally but **not evaluated**. `Nodes.csv` has 41 rows with duplicate ID `POP001L12P`, "
        "`Sales Order.csv` contains two **non-identical** series (`POP001L12P` vs. `POP001L12P.1`), "
        "`EdgesIndex` spans only `0..39` (40 nodes), and `code.ipynb` provides no authoritative disambiguation. "
        "Physical units for `Unit/` vs. `Weight/` are undocumented.\n"
        "- **Strong simple baselines:** `seasonal_naive_7` (`1.219` MAE) outperformed all GRUs on `abrupt_7.0`, "
        "and `ridge_ar` beat `graph_gru_frozen` on 4 of 5 shifted scenarios.\n"
        "- **Noise-shift failure:** Under `noise_3x` (pure variance inflation), detectors alarm `10/10` with "
        "no MAE benefit (`2.213` frozen vs. `2.209` always / `2.214` policy; `0/10` recovered).\n"
        "- **Non-recovery on severe jumps:** `0/10` adaptive runs attained the strict `1.25×` rolling-MAE "
        "recovery threshold on `abrupt_7.0` within 160 post-shift days.\n"
        "- **Not reproduced here:** SG-Net, FSNet, OneNet, and CGLM are discussed in `docs/RELATED_WORK.md` "
        "as future comparison baselines."
    )
    st.success(
        "Evaluate on **real demand data** with a verified target and graph. The variance-aware gate "
        "is implemented and was rechecked on new synthetic seeds (`401–410`).",
        title="Single highest-value next research step",
    )

# ---------------------------------------------------------------------------
# 7. Reproducibility & References
# ---------------------------------------------------------------------------
else:
    st.subheader("Reproducibility, repository links & references")
    l1, l2, l3 = st.columns(3)
    with l1:
        st.link_button("GitHub repository", GITHUB_URL, width="stretch")
    with l2:
        st.link_button("Technical report (docs/REPORT.md)", f"{GITHUB_URL}/blob/main/docs/REPORT.md", width="stretch")
    with l3:
        st.link_button("Experiment protocol", f"{GITHUB_URL}/blob/main/docs/EXPERIMENT_PROTOCOL.md", width="stretch")

    st.markdown("### Run locally")
    st.code(
        "# Clone and install full research + demo dependencies\n"
        "git clone https://github.com/swarnarajugovindalapudi/Drift-Triggered-Adaptive-Demand-Forecasting-for-Supply-Chains-Using-Graph-Neural-Networks.git\n"
        "cd Drift-Triggered-Adaptive-Demand-Forecasting-for-Supply-Chains-Using-Graph-Neural-Networks\n"
        "python -m pip install -e \".[dev,demo]\"\n\n"
        "# Run unit tests and launch this showcase\n"
        "python -m pytest -q\n"
        "streamlit run app.py\n\n"
        "# Reproduce the 10-method held-out benchmark (synthetic)\n"
        "python scripts/run_full_benchmark.py --mode dev --epochs 15 --out-dir outputs/full_benchmark\n"
        "python scripts/run_full_benchmark.py --mode final --epochs 15 --out-dir outputs/full_benchmark \\\n"
        "  --policy-mode latch --confirm-window 3 --confirm-required 2 --cooldown-steps 0 \\\n"
        "  --va-window 7 --va-threshold-sigma 10.0 --va-allowance-fraction 2.0\n"
        "python scripts/summarize_full_benchmark.py outputs/full_benchmark",
        language="bash",
    )

    st.markdown("### Key references")
    st.markdown(
        "- **SupplyGraph** (`arXiv:2401.15299`, LGPL-2.1, inspection-only): https://github.com/CIOL-SUST/SupplyGraph\n"
        "- **Concept drift survey:** Gama et al. (2014), *A survey on concept drift adaptation*, ACM CSUR.\n"
        "- **Sequential detection:** Page (1954), *Continuous inspection schemes*; Hinkley (1971), "
        "*Inference about the change-point from cumulative sum tests*.\n"
        "- **Related online baselines (not reproduced here):** FSNet (ICLR 2023), OneNet (NeurIPS 2023), "
        "CGLM (IEEE TCyb 2025). See `docs/RELATED_WORK.md` for verification status."
    )
