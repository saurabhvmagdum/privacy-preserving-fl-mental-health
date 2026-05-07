"""
Streamlit Dashboard
====================
Visualize training metrics, privacy-utility curves, per-client
performance, and blockchain audit logs.

Run with: streamlit run dashboard/app.py
"""

import json
import os
import sys

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# ---- Page config ----
st.set_page_config(
    page_title="Privacy-Preserving FL Dashboard",
    page_icon="🧠",
    layout="wide",
)

st.title("🧠 Privacy-Preserving Federated Learning Dashboard")
st.caption("Mental Health Recommendation System")


# ---- Sidebar ----
st.sidebar.header("Configuration")
results_dir = st.sidebar.text_input("Results Directory", "experiments/results")


def load_results(results_dir: str):
    """Load experiment results from JSON files."""
    results = {}
    if os.path.exists(results_dir):
        for fname in os.listdir(results_dir):
            if fname.endswith(".json"):
                with open(os.path.join(results_dir, fname), "r") as f:
                    results[fname.replace(".json", "")] = json.load(f)
    return results


results = load_results(results_dir)

# ---- Tab layout ----
tab1, tab2, tab3, tab4 = st.tabs([
    "📈 Training Progress",
    "🔒 Privacy-Utility",
    "👥 Per-Client Metrics",
    "⛓️ Blockchain Audit",
])

# ==================================================================
# Tab 1: Training Progress
# ==================================================================
with tab1:
    st.subheader("Federated Training Progress")

    if "training_metrics" in results:
        metrics = results["training_metrics"]
        rounds = list(range(1, len(metrics.get("accuracy", [])) + 1))

        col1, col2 = st.columns(2)

        with col1:
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=rounds,
                y=metrics.get("accuracy", []),
                mode="lines+markers",
                name="Accuracy",
                line=dict(color="#2196F3", width=2),
            ))
            fig.update_layout(
                title="Global Accuracy per Round",
                xaxis_title="Round",
                yaxis_title="Accuracy",
                yaxis_range=[0, 1],
            )
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=rounds,
                y=metrics.get("loss", []),
                mode="lines+markers",
                name="Loss",
                line=dict(color="#F44336", width=2),
            ))
            fig.update_layout(
                title="Global Loss per Round",
                xaxis_title="Round",
                yaxis_title="Loss",
            )
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No training metrics found. Run an experiment first.")
        st.code("python run_experiment.py --phase all", language="bash")

# ==================================================================
# Tab 2: Privacy-Utility Trade-off
# ==================================================================
with tab2:
    st.subheader("Privacy-Utility Trade-off (ε Sweep)")

    if "epsilon_sweep" in results:
        sweep = results["epsilon_sweep"]
        df = pd.DataFrame(sweep)

        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(go.Scatter(
            x=df["epsilon"], y=df["accuracy"],
            mode="lines+markers", name="Accuracy",
            line=dict(color="#4CAF50", width=3),
        ))
        if "f1_macro" in df.columns:
            fig.add_trace(go.Scatter(
                x=df["epsilon"], y=df["f1_macro"],
                mode="lines+markers", name="F1 (macro)",
                line=dict(color="#FF9800", width=2, dash="dash"),
            ))
        
        fig.update_layout(
            title="Privacy-Utility Trade-off",
            xaxis_title="Privacy Budget (ε)",
            yaxis_title="Score",
        )
        st.plotly_chart(fig, use_container_width=True)

        # Targets table
        st.markdown("### Paper Targets vs Achieved")
        targets = {
            "ε=∞ (no DP)": {"target": "~88.3%"},
            "ε=8.0": {"target": "~86.1%"},
            "ε=4.0": {"target": "~84.7%"},
            "ε=2.0": {"target": "~82.6%"},
            "ε=1.0": {"target": "~78.3%"},
        }
        st.table(pd.DataFrame(targets).T)
    else:
        st.info("No ε sweep results found.")

# ==================================================================
# Tab 3: Per-Client Metrics
# ==================================================================
with tab3:
    st.subheader("Per-Client Performance Heatmap")

    if "client_metrics" in results:
        client_data = results["client_metrics"]
        df = pd.DataFrame(client_data)

        fig = px.imshow(
            df.values,
            labels=dict(x="Metric", y="Client ID", color="Value"),
            x=df.columns.tolist(),
            y=[f"Client {i}" for i in range(len(df))],
            color_continuous_scale="RdYlGn",
            aspect="auto",
        )
        fig.update_layout(title="Per-Client Performance Heatmap")
        st.plotly_chart(fig, use_container_width=True)

        # Data distribution
        st.markdown("### Client Data Distribution")
        if "partition_sizes" in results:
            sizes = results["partition_sizes"]
            fig = px.bar(
                x=[f"Client {i}" for i in range(len(sizes))],
                y=sizes,
                labels={"x": "Client", "y": "Num Samples"},
                title="Samples per Client (Non-IID)",
            )
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No per-client metrics found.")

# ==================================================================
# Tab 4: Blockchain Audit
# ==================================================================
with tab4:
    st.subheader("Blockchain Audit Log (Sepolia)")

    if "blockchain_audit" in results:
        audit = results["blockchain_audit"]
        df = pd.DataFrame(audit)
        st.dataframe(df, use_container_width=True)

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Rounds Logged", len(df))
        with col2:
            total_gas = df.get("gas_used", pd.Series([0])).sum()
            st.metric("Total Gas Used", f"{total_gas:,.0f}")
        with col3:
            avg_latency = df.get("latency_s", pd.Series([0])).mean()
            st.metric("Avg Latency", f"{avg_latency:.1f}s")
    else:
        st.info("No blockchain audit data found.")
        st.markdown("""
        After running experiments with blockchain enabled, audit logs 
        will appear here showing:
        - Transaction hashes
        - Gas costs per round
        - Privacy budget spent
        - IPFS model CIDs
        """)

# ---- Footer ----
st.divider()
st.caption(
    "Privacy-Preserving Federated Learning for Mental Health Recommendations | "
    "DistilBERT + Flower + Opacus + Ethereum"
)
