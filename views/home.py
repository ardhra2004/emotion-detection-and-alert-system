import streamlit as st
from utils.styles import render_navbar
from utils.db import get_dashboard_stats, get_alerts, get_sessions
from utils.styles import render_alert_box, LEVEL_CONFIG


def render():
    render_navbar()

    st.markdown('<div class="page-title">Welcome back</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-sub">Real-Time Behaviour Alert System · AI-powered crowd emotion monitoring</div>',
        unsafe_allow_html=True
    )

    stats = get_dashboard_stats()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total sessions", stats["total_sessions"])
    c2.metric("Total alerts", stats["total_alerts"])
    c3.metric("Critical alerts", stats["critical_alerts"])
    c4.metric("Top emotion", stats["top_emotion"])

    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)

    left, right = st.columns([1, 1])

    with left:
        st.markdown('<div class="card"><div class="card-title">Recent alerts</div>', unsafe_allow_html=True)
        alerts = get_alerts(limit=6)
        if alerts:
            html = ""
            for a in alerts:
                t = a["timestamp"][:19].replace("T", " ")
                html += render_alert_box(a["level"], a["message"], timestamp=t)
            st.markdown(html + "</div>", unsafe_allow_html=True)
        else:
            st.markdown(
                render_alert_box("info", "No alerts yet — start the live monitor to begin.") + "</div>",
                unsafe_allow_html=True
            )

    with right:
        st.markdown('<div class="card"><div class="card-title">Quick start</div>', unsafe_allow_html=True)
        st.markdown(
            """
            <div style="font-size:13px;color:#94a3b8;line-height:1.8;">
            <b style="color:#f1f5f9;">1.</b> Go to <b style="color:#f1f5f9;">Live Monitor</b> and enable the webcam.<br>
            <b style="color:#f1f5f9;">2.</b> Set your confidence and crowd thresholds in <b style="color:#f1f5f9;">Settings</b>.<br>
            <b style="color:#f1f5f9;">3.</b> View real-time emotion analysis with face tracking.<br>
            <b style="color:#f1f5f9;">4.</b> Check the <b style="color:#f1f5f9;">Dashboard</b> for trends and charts.<br>
            <b style="color:#f1f5f9;">5.</b> Review and acknowledge alerts in <b style="color:#f1f5f9;">Alert History</b>.
            </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)

    st.markdown('<div class="card"><div class="card-title">Session history</div>', unsafe_allow_html=True)
    sessions = get_sessions(limit=5)
    if sessions:
        import pandas as pd
        df = pd.DataFrame(sessions)
        df["started_at"] = df["started_at"].str[:19].str.replace("T", " ")
        df["ended_at"] = df["ended_at"].fillna("Active").str[:19].str.replace("T", " ")
        df = df[["id", "zone", "started_at", "ended_at", "total_frames", "peak_faces", "dominant_emotion"]]
        df.columns = ["ID", "Zone", "Started", "Ended", "Frames", "Peak Faces", "Top Emotion"]
        st.dataframe(df, width="stretch", hide_index=True)
    else:
        st.markdown(
            "<div style='color:#475569;font-size:13px;'>No sessions recorded yet.</div>",
            unsafe_allow_html=True
        )
    st.markdown("</div>", unsafe_allow_html=True)
