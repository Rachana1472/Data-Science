from __future__ import annotations

from typing import Iterable, List, Tuple

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


RISK_COLORS = {"LOW": "#42d392", "MODERATE": "#f7b84b", "HIGH": "#ff6b6b"}


def glass_card(title: str, subtitle: str = "", value: str = "", color: str = "#8ab4ff") -> None:
    st.markdown(
        f"""
        <div class="glass-card">
            <div style="color:#cfd8ff;font-size:0.85rem;">{title}</div>
            <div style="font-size:1.7rem;font-weight:700;color:{color};margin:4px 0;">{value}</div>
            <div class="soft-text">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def risk_chip(name: str, label: str) -> str:
    normalized = "HIGH" if "HIGH" in label else "MODERATE" if "MODERATE" in label else "LOW" if "LOW" in label else label
    color = RISK_COLORS.get(normalized, "#8ab4ff")
    return (
        f"<div class='risk-row'><span>{name}</span>"
        f"<span style='background:{color};padding:2px 10px;border-radius:999px;color:#0a0f1a;font-weight:700;'>{label}</span></div>"
    )


def render_risk_panel(risks: List[Tuple[str, str]]) -> None:
    html = "".join([risk_chip(name, label) for name, label in risks])
    st.markdown(f"<div class='glass-card'><h4>Risk Assessment</h4>{html}</div>", unsafe_allow_html=True)


def render_warning_panel(messages: List[str], title: str = "Data Quality Notices") -> None:
    if not messages:
        return
    items = "".join([f"<div class='warning-pill'>{m}</div>" for m in messages[:8]])
    st.markdown(f"<div class='glass-card'><h4>{title}</h4>{items}</div>", unsafe_allow_html=True)


def hsi_gauge(value: float) -> None:
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=value,
            number={"font": {"color": "#f6f7ff", "size": 34}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#9aa7d9"},
                "bar": {"color": "#6f8bff"},
                "bgcolor": "rgba(0,0,0,0)",
                "steps": [
                    {"range": [0, 40], "color": "#453545"},
                    {"range": [40, 70], "color": "#665b34"},
                    {"range": [70, 100], "color": "#2f553f"},
                ],
            },
        )
    )
    fig.update_layout(height=220, margin=dict(l=8, r=8, t=20, b=8), paper_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, use_container_width=True)


def hormone_line_chart(df: pd.DataFrame) -> None:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["day"], y=df["estrogen"], mode="lines+markers", name="Estrogen"))
    fig.add_trace(go.Scatter(x=df["day"], y=df["progesterone"], mode="lines+markers", name="Progesterone"))
    fig.add_trace(go.Scatter(x=df["day"], y=df["stress"], mode="lines+markers", name="Stress Marker"))
    fig.update_layout(
        height=250,
        margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,0.02)",
        legend_font_color="#d8defe",
        xaxis_title="Cycle Day",
        yaxis_title="Score",
        font=dict(color="#e8ebff"),
    )
    st.plotly_chart(fig, use_container_width=True)


def trend_bar(contributors: Iterable[dict]) -> None:
    rows = list(contributors)
    for row in rows:
        factor = str(row.get("factor", "Factor"))
        impact = float(row.get("impact", 0.0))
        st.markdown(f"**{factor}**")
        st.progress(int(max(1, min(100, impact))))


def contribution_bars(title: str, contrib: dict) -> None:
    st.markdown(f"#### {title}")
    for k, v in contrib.items():
        st.markdown(f"**{k}: {v}%**")
        st.progress(int(max(1, min(100, float(v)))))
