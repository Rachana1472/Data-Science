from __future__ import annotations

import streamlit as st

from app.pages import dashboard, deep_insights, image_analysis, insights, patient_analysis, report, risk_analytics
from app.ui import apply_theme


def main() -> None:
    st.set_page_config(page_title="Hormonal Health AI", layout="wide")
    apply_theme()

    st.sidebar.title("🧬 Women Health AI")
    st.sidebar.caption("Premium Hormonal Intelligence Suite")
    page = st.sidebar.radio(
        "Navigation",
        [
            "🏠 Dashboard",
            "👩 Patient Analysis",
            "🖼️ Image Analysis",
            "📈 Risk Analytics",
            "📊 Reports & Insights",
            "📄 Report",
            "🧠 Deep Insights",
        ],
    )

    if page == "🏠 Dashboard":
        dashboard.render()
    elif page == "👩 Patient Analysis":
        patient_analysis.render()
    elif page == "🖼️ Image Analysis":
        image_analysis.render()
    elif page == "📈 Risk Analytics":
        risk_analytics.render()
    elif page == "📊 Reports & Insights":
        insights.render()
    elif page == "📄 Report":
        report.render()
    elif page == "🧠 Deep Insights":
        deep_insights.render()


if __name__ == "__main__":
    main()
