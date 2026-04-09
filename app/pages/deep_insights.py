from __future__ import annotations

import streamlit as st

from app.components.widgets import glass_card, trend_bar
from data.processing import load_reference_dataset
from models.health_engine import run_report_pipeline
from models.tabular_predictor import predict_all


def render() -> None:
    st.title("🧠 Deep Insights")
    st.caption("Why each disease is predicted, what caused it, and what to improve")

    patient = st.session_state.get("active_patient")
    if patient is None:
        df = load_reference_dataset().head(1)
        _, details, _ = predict_all(df)
        patient = details[0]
        st.info("Showing fallback sample. Upload patient data for deep personalized insights.")
    report = run_report_pipeline(patient)

    l, r = st.columns([1.2, 1], gap="large")
    with l:
        st.markdown("### Why Disease Risk is Predicted")
        for disease, d in patient["disease_risks"].items():
            st.markdown(
                f"<div class='glass-card'><b>{disease}</b><br/>Risk: <b>{d['risk_percent']}% ({d['risk_label']})</b><br/>{d['explanation']}</div>",
                unsafe_allow_html=True,
            )

    with r:
        glass_card("AI Summary", report["ai_insight"], "Insight")
        glass_card("Early Warning", report["early_warning"], "Signal")
        st.markdown("### Improvement Priorities")
        trend_bar(patient["root_cause"])

    st.markdown("### Action Plan")
    for rec in report["recommendations"]:
        st.markdown(f"- {rec}")
