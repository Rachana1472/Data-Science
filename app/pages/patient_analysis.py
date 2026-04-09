from __future__ import annotations

import pandas as pd
import streamlit as st

from app.components.widgets import contribution_bars, glass_card, render_risk_panel, render_warning_panel, trend_bar
from data.processing import save_results
from models.health_engine import run_patient_pipeline, run_report_pipeline


def render() -> None:
    st.title("👩 Patient Analysis")
    st.caption("Clinical risk scoring, root cause analysis, and AI doctor insight")

    left, right = st.columns([1, 1.2], gap="large")

    with left:
        st.markdown("### Input Panel (CSV)")
        uploaded_file = st.file_uploader("Upload patient CSV", type=["csv"], key="patient_csv")
        if uploaded_file is None:
            st.info("Upload a CSV to run predictions.")
            return
        try:
            input_df = pd.read_csv(uploaded_file)
        except Exception as exc:
            st.error(f"Unable to parse CSV: {exc}")
            return
        st.dataframe(input_df.head(20), use_container_width=True)

    with right:
        st.markdown("### AI Predictions")
        try:
            with st.spinner("Running disease risk analysis..."):
                summary_df, patient_details, warnings = run_patient_pipeline(input_df)
        except Exception as exc:
            st.error(f"Prediction failed safely: {exc}")
            return

        render_warning_panel(warnings)

        output_path = save_results(summary_df)
        st.success(f"Results saved: {output_path}")
        st.dataframe(summary_df, use_container_width=True)

        if patient_details:
            if len(patient_details) == 1:
                st.caption("Showing single available patient record.")
                patient = patient_details[0]
            else:
                selected = st.slider("Patient Record", 1, len(patient_details), 1)
                patient = patient_details[selected - 1]
            st.session_state["active_patient"] = patient

            c1, c2 = st.columns(2)
            c1.metric("Hormonal Stability Index", round(patient["hormonal_stability_index"], 2))
            c2.metric("Cycle Irregularity", f"{round(patient['cycle_irregularity'], 2)}%")

            st.markdown("#### Risk Assessment")
            render_risk_panel(
                [
                    (
                        disease,
                        f"{details['risk_percent']}% ({details['risk_label']})",
                    )
                    for disease, details in patient["disease_risks"].items()
                ]
            )

            d1, d2 = st.columns(2)
            with d1:
                glass_card("Early Warning Signal", patient["early_warning"], value="Signal")
            with d2:
                glass_card("AI Doctor Insight", patient["ai_insight"], value="Clinical Summary")

            st.markdown("#### Key Contributors to Risk")
            trend_bar(patient["root_cause"])
            contribution_bars("Contribution to Diabetes Risk", patient.get("diabetes_contributors", {}))

            report = run_report_pipeline(patient)
            with st.expander("Generated Recommendations", expanded=True):
                for rec in report["recommendations"]:
                    st.markdown(f"- {rec}")

            with st.expander("Detailed Disease Explanations"):
                for disease, details in patient["disease_risks"].items():
                    st.markdown(
                        f"**{disease}** | Score: `{details['risk_score']}` | Risk: `{details['risk_percent']}% ({details['risk_label']})`  \n"
                        f"{details['explanation']}"
                    )

            with st.expander("Model Input Report Format", expanded=False):
                st.markdown(
                    "- Required core fields: `age`, `cycle_length`, `cycle_variability`, `stress_score`, `sleep_hours`, `bmi`  \n"
                    "- Recommended endocrine fields: `tsh`, `fatigue`, `cramps`, `pms_severity`, `pcos_symptom_score`, `thyroid_symptom_score`, `fibroid_symptom_score`  \n"
                    "- Optional enrichment: `glucose`, `prolactin`  \n"
                    "- Missing fields are auto-imputed (mean/median/mode), then model predicts risk percentages."
                )
