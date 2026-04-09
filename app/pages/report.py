from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.components.widgets import glass_card, render_risk_panel
from data.processing import load_reference_dataset
from models.health_engine import run_report_pipeline
from models.tabular_predictor import predict_risk


def render() -> None:
    st.title("📄 Generated Health Report")
    st.caption("Patient-level summary for clinical review")

    patient = st.session_state.get("active_patient")
    if patient is None:
        df = load_reference_dataset().head(1)
        _, details, _ = predict_risk(df)
        patient = details[0]
        st.info("Showing fallback sample. Upload patient CSV to generate a real patient report.")
    report = run_report_pipeline(patient)

    r1, r2 = st.columns([1.1, 1], gap="large")
    with r1:
        glass_card("HSI Score", "Moderate risk profile", value=str(report["hsi"]))
        st.markdown("### Summary")
        st.markdown(
            f"<div class='glass-card'>- Hormonal imbalance signal detected<br/>- Cycle irregularity: {report['cycle_irregularity']}%<br/>- {report['early_warning']}</div>",
            unsafe_allow_html=True,
        )
    with r2:
        st.markdown("### Risk Overview")
        render_risk_panel([(name, f"{val['risk_percent']}% ({val['risk_label']})") for name, val in report["risk_overview"].items()])

    st.markdown("### Hormone Levels")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[1, 4, 7, 10, 13, 16], y=[44, 52, 60, 57, 49, 54], mode="lines+markers", name="Estrogen"))
    fig.add_trace(go.Scatter(x=[1, 4, 7, 10, 13, 16], y=[64, 62, 59, 56, 50, 48], mode="lines+markers", name="Progesterone"))
    fig.update_layout(height=250, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(255,255,255,0.02)", font=dict(color="#e8ebff"))
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Recommendations")
    for rec in report["recommendations"]:
        st.markdown(f"- {rec}")

    export_df = pd.DataFrame(
        [{"disease": k, "risk_score": v["risk_score"], "risk_label": v["risk_label"], "explanation": v["explanation"]} for k, v in report["risk_overview"].items()]
    )
    st.download_button(
        "Download Report CSV",
        data=export_df.to_csv(index=False),
        file_name="patient_report.csv",
        mime="text/csv",
    )
