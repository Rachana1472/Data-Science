from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from data.processing import load_reference_dataset
from models.tabular_predictor import predict_all


def render() -> None:
    st.title("📈 Risk Analytics")
    st.caption("Cause-impact analytics, disease comparisons, radar profile, and trend simulation")

    patient = st.session_state.get("active_patient")
    if patient is None:
        df = load_reference_dataset().head(1)
        _, details, _ = predict_all(df)
        patient = details[0]
        st.info("Showing fallback sample. Upload patient data for real risk analytics.")
    causes = patient["root_cause"][:5]

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("### Cause vs Impact")
        factors = [x["factor"] for x in causes]
        impacts = [x["impact"] for x in causes]
        fig = go.Figure(go.Bar(x=factors, y=impacts, marker_color="#6f8bff"))
        fig.update_layout(height=280, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(255,255,255,0.02)", font=dict(color="#e8ebff"))
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        st.markdown("### Disease Comparison")
        diseases = ["PCOS", "Diabetes", "Thyroid", "Fibroid", "PMS"]
        vals = [patient["disease_risks"][d]["risk_percent"] for d in diseases]
        fig2 = go.Figure(go.Bar(x=diseases, y=vals, marker_color=["#8a9dff", "#5fd1a8", "#f7b84b", "#ff6b6b", "#b28cff"]))
        fig2.update_layout(height=280, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(255,255,255,0.02)", font=dict(color="#e8ebff"))
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("### Health Radar Profile")
    radar_labels = ["PCOS", "Diabetes", "Thyroid", "Fibroid", "PMS", "Endometriosis"]
    radar_vals = [patient["disease_risks"][d]["risk_percent"] for d in radar_labels]
    radar_vals.append(radar_vals[0])
    radar_labels.append(radar_labels[0])
    fig3 = go.Figure(
        data=go.Scatterpolar(r=radar_vals, theta=radar_labels, fill="toself", line_color="#7ac7ff")
    )
    fig3.update_layout(height=340, paper_bgcolor="rgba(0,0,0,0)", font=dict(color="#e8ebff"), polar=dict(bgcolor="rgba(255,255,255,0.02)", radialaxis=dict(range=[0, 100])))
    st.plotly_chart(fig3, use_container_width=True)

    st.markdown("### Trend Simulation")
    sim = pd.DataFrame({"Month": ["M1", "M2", "M3", "M4", "M5", "M6"], "Risk %": [52, 57, 61, 65, 63, 68]})
    fig4 = go.Figure(go.Scatter(x=sim["Month"], y=sim["Risk %"], mode="lines+markers", line=dict(color="#ff8d5c", width=3)))
    fig4.update_layout(height=260, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(255,255,255,0.02)", font=dict(color="#e8ebff"))
    st.plotly_chart(fig4, use_container_width=True)
