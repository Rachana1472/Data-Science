import streamlit as st


def apply_theme() -> None:
    st.markdown(
        """
        <style>
            .stApp {
                background: radial-gradient(circle at 10% 10%, #20273f 0%, #0c0f1d 45%, #090b14 100%);
                color: #e8ebff;
            }
            .glass-card {
                background: rgba(255, 255, 255, 0.06);
                border: 1px solid rgba(255, 255, 255, 0.12);
                border-radius: 16px;
                padding: 1rem 1.2rem;
                margin-bottom: 0.9rem;
                box-shadow: 0 8px 28px rgba(0, 0, 0, 0.28);
                backdrop-filter: blur(8px);
            }
            .kpi {
                font-size: 1.4rem;
                font-weight: 700;
                color: #9ec5ff;
                margin-bottom: 0.2rem;
            }
            .soft-text {
                color: #b9c2ff;
                font-size: 0.9rem;
            }
            .risk-row {
                display:flex;
                justify-content:space-between;
                align-items:center;
                margin-bottom:10px;
                color:#e8ecff;
                font-size:0.95rem;
            }
            [data-testid="stSidebar"] {
                background: linear-gradient(180deg, rgba(41,56,108,0.45), rgba(12,15,31,0.85));
                border-right: 1px solid rgba(255,255,255,0.12);
            }
            [data-testid="stSidebarNav"], [data-testid="stSidebarUserContent"] {
                padding-top: 0.5rem;
            }
            .stProgress > div > div > div > div {
                background: linear-gradient(90deg, #5b7cff, #64e3b5);
                transition: width 0.6s ease-in-out;
            }
            .status-pill {
                padding: 6px 10px;
                border-radius: 999px;
                display: inline-block;
                font-weight: 600;
            }
            .warning-pill {
                background: rgba(247, 184, 75, 0.14);
                border: 1px solid rgba(247, 184, 75, 0.35);
                border-radius: 12px;
                padding: 0.55rem 0.8rem;
                margin-bottom: 0.45rem;
                color: #ffd796;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def card(title: str, body: str) -> None:
    st.markdown(
        f"""
        <div class="glass-card">
            <div class="kpi">{title}</div>
            <div class="soft-text">{body}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
