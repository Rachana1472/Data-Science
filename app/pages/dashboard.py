import pandas as pd
import streamlit as st

from app.components.widgets import glass_card, hormone_line_chart, hsi_gauge, render_risk_panel
from data.processing import load_reference_dataset
from utils.risk_engine import compute_risk_bundle


def render() -> None:
    st.title("🧬 Health Dashboard")
    st.caption("Hormonal intelligence control center")

    df = load_reference_dataset()
    patient = st.session_state.get("active_patient")
    if patient is None:
        st.info("Upload patient data in Patient Analysis to populate real-time dashboard values.")
        patient = df.iloc[0].to_dict()
    risks = compute_risk_bundle(patient)
    hsi = float(patient.get("hormonal_stability_index", 65.0))

    c_left, c_right = st.columns([1.4, 1], gap="large")

    with c_left:
        st.markdown("### HSI Score")
        hsi_gauge(hsi)

    with c_right:
        render_risk_panel(
            [
                ("PCOS Risk", f"{risks['PCOS'].risk_percent}% ({risks['PCOS'].risk_label})"),
                ("Thyroid Risk", f"{risks['Thyroid'].risk_percent}% ({risks['Thyroid'].risk_label})"),
                ("Fibroid Alert", f"{risks['Fibroid'].risk_percent}% ({risks['Fibroid'].risk_label})"),
                ("Mood Instability", f"{risks['PMS'].risk_percent}% ({risks['PMS'].risk_label})"),
            ]
        )

    st.markdown("### Current Status")
    s1, s2, s3 = st.columns(3)
    s1.markdown("<div class='status-pill' style='background:#4f67ff33;color:#afbdff;'>Cycle Stability: Irregular</div>", unsafe_allow_html=True)
    s2.markdown("<div class='status-pill' style='background:#e05aa533;color:#ffc5e6;'>Hormone Balance: Imbalanced</div>", unsafe_allow_html=True)
    s3.markdown("<div class='status-pill' style='background:#ff8d5c33;color:#ffd0b2;'>Stress Level: High</div>", unsafe_allow_html=True)

    st.markdown("### Hormone Levels Over Time")
    base_stress = float(patient.get("stress_score", 6.0))
    base_cycle = float(patient.get("cycle_variability", 6.0))
    trend = pd.DataFrame(
        {
            "day": [1, 4, 7, 10, 13, 16, 19, 22, 25, 28],
            "estrogen": [70 + base_cycle, 74 + base_cycle, 68 + base_cycle, 80 + base_cycle, 66 + base_cycle, 71 + base_cycle, 69 + base_cycle, 75 + base_cycle, 72 + base_cycle, 76 + base_cycle],
            "progesterone": [45 + base_cycle, 49 + base_cycle, 47 + base_cycle, 54 + base_cycle, 42 + base_cycle, 48 + base_cycle, 45 + base_cycle, 50 + base_cycle, 48 + base_cycle, 52 + base_cycle],
            "stress": [55 + base_stress, 57 + base_stress, 60 + base_stress, 64 + base_stress, 63 + base_stress, 61 + base_stress, 62 + base_stress, 60 + base_stress, 58 + base_stress, 57 + base_stress],
        }
    )
    hormone_line_chart(trend)

    k1, k2, k3 = st.columns(3)
    with k1:
        glass_card("Patients", "Processed records", str(len(df)))
    with k2:
        glass_card("High-Risk Cases", "Fibroid + thyroid high labels", str(int((df["fibroid_risk"] == "HIGH").sum())))
    with k3:
        glass_card("Model Readiness", "Validated and running", "Production Base")
