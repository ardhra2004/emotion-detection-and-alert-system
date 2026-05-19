import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from utils.styles import render_navbar, EMOTION_COLORS, ZONES
from utils.db import get_emotion_trend, get_dashboard_stats, get_alerts


# ✅ Plotly-compatible RGBA converter
def hex_to_rgba(hex_color, alpha=0.4):
    hex_color = hex_color.lstrip("#")
    r, g, b = tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def render():
    render_navbar()
    st.markdown('<div class="page-title">Dashboard</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-sub">Emotion analytics and crowd behaviour insights</div>', unsafe_allow_html=True)

    # -------- FILTERS --------
    fc = st.columns([1, 1, 1, 1, 2])

    with fc[0]:
        time_window = st.selectbox(
        "Time window",
        ["All", 5, 30, 60, 120],
        index=3,
        format_func=lambda x: "All time" if x == "All" else f"Last {x} min"
    )

    with fc[1]:
        zone_filter = st.selectbox("Zone", ["All"] + ZONES)

    zone = None if zone_filter == "All" else zone_filter

    # -------- DATA --------
    minutes = None if time_window == "All" else time_window

    df = get_emotion_trend(minutes=minutes, zone=zone)
    stats = get_dashboard_stats(minutes=minutes, zone=zone)

    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)

    # -------- TOP METRICS --------
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Total sessions", stats["total_sessions"])
    m2.metric("Total alerts", stats["total_alerts"])
    m3.metric("Critical alerts", stats["critical_alerts"])
    m4.metric("Top emotion", stats["top_emotion"])
    m5.metric("Peak alert hour", stats["peak_alert_hour"])

    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)

    if df.empty:
        st.markdown(
            "<div style='text-align:center;padding:60px;color:#334155;font-size:14px;'>"
            "No data yet — start the Live Monitor to collect emotion data.</div>",
            unsafe_allow_html=True
        )
        return

    # -------- NEGATIVE RATIO TREND --------
    row1 = st.columns([2, 1])

    with row1[0]:
        st.markdown('<div class="card"><div class="card-title">Negative ratio over time</div>', unsafe_allow_html=True)
        fig_ratio = go.Figure()
        fig_ratio.add_trace(go.Scatter(
            x=df["timestamp"], y=df["negative_ratio"] * 100,
            mode="lines", fill="tozeroy",
            line=dict(color="#ef4444", width=2),
            fillcolor="rgba(239,68,68,0.1)",
            name="Negative ratio %"
        ))
        fig_ratio.add_hline(
            y=40, line_dash="dash",
            line_color="#f97316",
            annotation_text="Threshold 40%",
            annotation_font_color="#f97316"
        )
        fig_ratio.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#94a3b8", size=12),
            margin=dict(l=0, r=0, t=10, b=0), height=220,
            xaxis=dict(gridcolor="#1e293b", showgrid=True),
            yaxis=dict(gridcolor="#1e293b", showgrid=True,
                       ticksuffix="%", range=[0, 100]),
            showlegend=False
        )
        st.plotly_chart(fig_ratio, width="stretch")
        st.markdown("</div>", unsafe_allow_html=True)

    with row1[1]:
        st.markdown('<div class="card"><div class="card-title">Avg negative ratio</div>', unsafe_allow_html=True)
        avg_ratio = df["negative_ratio"].mean() * 100
        bar_color = "#ef4444" if avg_ratio >= 40 else "#22c55e"

        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=round(avg_ratio, 1),
            number={"suffix": "%", "font": {"color": "#f1f5f9", "size": 28}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#475569"},
                "bar": {"color": bar_color},
                "bgcolor": "#0f172a",
                "bordercolor": "#1e293b",
                "steps": [
                    {"range": [0, 40],   "color": "#052e16"},
                    {"range": [40, 70],  "color": "#422006"},
                    {"range": [70, 100], "color": "#450a0a"},
                ],
                "threshold": {
                    "line": {"color": "#f97316", "width": 2},
                    "thickness": 0.75,
                    "value": 40
                }
            }
        ))
        fig_gauge.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#94a3b8"),
            margin=dict(l=10, r=10, t=10, b=10),
            height=220
        )
        st.plotly_chart(fig_gauge, width="stretch")
        st.markdown("</div>", unsafe_allow_html=True)

    # -------- EMOTION BREAKDOWN --------
    row2 = st.columns([1, 1])

    emotion_cols = {
        "Angry":   "emotion_angry",
        "Disgust": "emotion_disgust",
        "Fear":    "emotion_fear",
        "Happy":   "emotion_happy",
        "Sad":     "emotion_sad",
        "Surprise":"emotion_surprise",
        "Neutral": "emotion_neutral"
    }
    available = {k: v for k, v in emotion_cols.items() if v in df.columns}

    with row2[0]:
        st.markdown('<div class="card"><div class="card-title">Emotion distribution (total)</div>', unsafe_allow_html=True)
        totals = {k: int(df[v].sum()) for k, v in available.items() if df[v].sum() > 0}
        if totals:
            fig_pie = go.Figure(go.Pie(
                labels=list(totals.keys()),
                values=list(totals.values()),
                marker_colors=[EMOTION_COLORS.get(e, "#888888") for e in totals.keys()],
                hole=0.55,
                textfont_color="#f1f5f9",
                textinfo="percent+label"
            ))
            fig_pie.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#94a3b8", size=12),
                margin=dict(l=0, r=0, t=0, b=0),
                height=240,
                showlegend=False
            )
            st.plotly_chart(fig_pie, width="stretch")
        st.markdown("</div>", unsafe_allow_html=True)

    with row2[1]:
        st.markdown('<div class="card"><div class="card-title">Emotion stacked area over time</div>', unsafe_allow_html=True)
        fig_area = go.Figure()
        for emo, col in available.items():
            if df[col].sum() > 0:
                emo_color = EMOTION_COLORS.get(emo, "#888888")
                fig_area.add_trace(go.Scatter(
                    x=df["timestamp"], y=df[col],
                    name=emo, stackgroup="one", mode="none",
                    fillcolor=hex_to_rgba(emo_color, 0.4),
                    line=dict(color=emo_color)
                ))
        fig_area.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#94a3b8", size=11),
            margin=dict(l=0, r=0, t=10, b=0), height=240,
            xaxis=dict(gridcolor="#1e293b"),
            yaxis=dict(gridcolor="#1e293b"),
            legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=10))
        )
        st.plotly_chart(fig_area, width="stretch")
        st.markdown("</div>", unsafe_allow_html=True)

    # -------- FACE COUNT + HEATMAP --------
    row3 = st.columns([1, 1])

    with row3[0]:
        st.markdown('<div class="card"><div class="card-title">Face count over time</div>', unsafe_allow_html=True)
        fig_faces = go.Figure()
        fig_faces.add_trace(go.Bar(
            x=df["timestamp"], y=df["face_count"],
            marker_color="#378ADD", name="Faces"
        ))
        fig_faces.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#94a3b8", size=11),
            margin=dict(l=0, r=0, t=10, b=0), height=200,
            xaxis=dict(gridcolor="#1e293b"),
            yaxis=dict(gridcolor="#1e293b"),
            showlegend=False
        )
        st.plotly_chart(fig_faces, width="stretch")
        st.markdown("</div>", unsafe_allow_html=True)

    with row3[1]:
        st.markdown('<div class="card"><div class="card-title">Emotion by hour heatmap</div>', unsafe_allow_html=True)
        df2 = df.copy()
        df2["hour"] = df2["timestamp"].dt.strftime("%H:00")
        if available:
            heat_data = df2.groupby("hour")[list(available.values())].sum().reset_index()
            heat_data.columns = ["Hour"] + list(available.keys())
            heat_melt = heat_data.melt(id_vars="Hour", var_name="Emotion", value_name="Count")
            if not heat_melt.empty and heat_melt["Count"].sum() > 0:
                fig_heat = px.density_heatmap(
                    heat_melt, x="Hour", y="Emotion", z="Count",
                    color_continuous_scale=["#0a0f1e", "#185FA5", "#ef4444"]
                )
                fig_heat.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#94a3b8", size=11),
                    margin=dict(l=0, r=0, t=10, b=0), height=200,
                    coloraxis_showscale=False
                )
                st.plotly_chart(fig_heat, width="stretch")
        st.markdown("</div>", unsafe_allow_html=True)

    # -------- RECENT ALERTS --------
    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)
    st.markdown('<div class="card-title">Recent alerts</div>', unsafe_allow_html=True)

    alerts = get_alerts(limit=10, zone=zone)

    if alerts:
        html = ""
        for a in alerts[:5]:
            t = a["timestamp"][:19].replace("T", " ")
            html += (
                f"<div style='display:flex;align-items:center;gap:10px;padding:8px 0;"
                f"border-bottom:1px solid #1e293b;font-size:12px;'>"
                f"<span style='color:#475569;min-width:70px;'>{t[11:]}</span>"
                f"<span class='badge badge-{a['level']}'>{a['level'].upper()}</span>"
                f"<span style='color:#94a3b8;flex:1;'>{a['message']}</span>"
                f"<span style='color:#334155;'>{a['zone']}</span>"
                f"</div>"
            )
        st.markdown(html, unsafe_allow_html=True)
    else:
        st.markdown(
            "<div style='color:#334155;font-size:13px;'>No alerts in this time window.</div>",
            unsafe_allow_html=True
        )