import streamlit as st
from utils.styles import render_navbar, ZONES


def render():
    render_navbar()
    st.markdown('<div class="page-title">Settings</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-sub">Configure detection parameters and system preferences</div>', unsafe_allow_html=True)

    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<div class="card"><div class="card-title">Detection settings</div>', unsafe_allow_html=True)

        st.markdown("<div style='font-size:13px;color:#94a3b8;margin-bottom:4px;'>Confidence threshold</div>", unsafe_allow_html=True)
        conf = st.slider("", 10, 95, 40, key="s_conf", label_visibility="collapsed")
        st.markdown(
            f"<div style='font-size:11px;color:#475569;margin-bottom:12px;'>"
            f"Predictions below {conf}% confidence are labelled Neutral.</div>",
            unsafe_allow_html=True
        )

        st.markdown("<div style='font-size:13px;color:#94a3b8;margin-bottom:4px;'>Crowd alert threshold</div>", unsafe_allow_html=True)
        crowd = st.slider("", 0.1, 1.0, 0.4, 0.05, key="s_crowd", label_visibility="collapsed")
        st.markdown(
            f"<div style='font-size:11px;color:#475569;margin-bottom:12px;'>"
            f"Alert fires when {crowd*100:.0f}% or more faces show negative emotions.</div>",
            unsafe_allow_html=True
        )

        st.markdown("<div style='font-size:13px;color:#94a3b8;margin-bottom:4px;'>Behaviour change sensitivity</div>", unsafe_allow_html=True)
        sens = st.slider("", 0, 5, 1, key="s_sens", label_visibility="collapsed")
        st.markdown(
            f"<div style='font-size:11px;color:#475569;margin-bottom:12px;'>"
            f"Triggers when {sens+1}+ distinct emotions detected in a 10-frame window.</div>",
            unsafe_allow_html=True
        )

        st.markdown("<div style='font-size:13px;color:#94a3b8;margin-bottom:4px;'>Alert cooldown (seconds)</div>", unsafe_allow_html=True)
        cooldown = st.slider("", 10, 300, 60, 10, key="s_cooldown", label_visibility="collapsed")
        st.markdown(
            f"<div style='font-size:11px;color:#475569;margin-bottom:12px;'>"
            f"Minimum {cooldown}s between repeated alerts for the same face/event.</div>",
            unsafe_allow_html=True
        )

        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="card"><div class="card-title">Camera & zone settings</div>', unsafe_allow_html=True)

        st.markdown("<div style='font-size:13px;color:#94a3b8;margin-bottom:4px;'>Default zone</div>", unsafe_allow_html=True)
        default_zone = st.selectbox("", ZONES, key="s_zone", label_visibility="collapsed")

        st.markdown("<div style='font-size:13px;color:#94a3b8;margin-bottom:4px;margin-top:12px;'>Camera source</div>", unsafe_allow_html=True)
        cam = st.selectbox("", ["Webcam 0", "Webcam 1", "RTSP stream"], key="s_cam", label_visibility="collapsed")

        if cam == "RTSP stream":
            st.markdown("<div style='font-size:13px;color:#94a3b8;margin-bottom:4px;margin-top:12px;'>RTSP URL</div>", unsafe_allow_html=True)
            rtsp = st.text_input("", placeholder="rtsp://user:pass@ip:port/stream", label_visibility="collapsed")

        st.markdown("<div style='font-size:13px;color:#94a3b8;margin-bottom:4px;margin-top:12px;'>Log interval (frames)</div>", unsafe_allow_html=True)
        log_interval = st.slider("", 1, 60, 10, key="s_log_interval", label_visibility="collapsed")
        st.markdown(
            f"<div style='font-size:11px;color:#475569;margin-bottom:12px;'>"
            f"Write to database every {log_interval} frames.</div>",
            unsafe_allow_html=True
        )

        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="card"><div class="card-title">Snapshot settings</div>', unsafe_allow_html=True)
        snap_on_alert = st.toggle("Save snapshot on critical alert", value=True, key="s_snap")
        st.markdown(
            "<div style='font-size:11px;color:#475569;'>Snapshots are saved to /snapshots/ "
            "and linked to alerts in the database.</div>",
            unsafe_allow_html=True
        )
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)

    # -------- NEGATIVE EMOTIONS TOGGLE --------
    st.markdown('<div class="card"><div class="card-title">Negative emotion set</div>', unsafe_allow_html=True)
    st.markdown(
        "<div style='font-size:12px;color:#475569;margin-bottom:10px;'>"
        "Select which emotions count toward the crowd negative ratio:</div>",
        unsafe_allow_html=True
    )
    ecols = st.columns(7)
    emo_defaults = {
        "Angry": True, "Disgust": True, "Fear": True,
        "Happy": False, "Sad": False, "Surprise": True, "Neutral": False
    }
    for i, (emo, default) in enumerate(emo_defaults.items()):
        with ecols[i]:
            st.checkbox(emo, value=default, key=f"emo_{emo}")
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)

    # -------- DANGER ZONE --------
    st.markdown('<div class="card" style="border-color:#450a0a;"><div class="card-title" style="color:#ef4444;">Danger zone</div>', unsafe_allow_html=True)
    dcols = st.columns([1, 1, 2])
    with dcols[0]:
        if st.button("Clear all alerts"):
            import sqlite3, os
            db_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data.db")
            conn = sqlite3.connect(db_path)
            conn.execute("DELETE FROM alert_log")
            conn.commit()
            conn.close()
            st.success("Alert log cleared.")
    with dcols[1]:
        if st.button("Clear emotion history"):
            import sqlite3, os
            db_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data.db")
            conn = sqlite3.connect(db_path)
            conn.execute("DELETE FROM emotion_log")
            conn.execute("DELETE FROM sessions")
            conn.commit()
            conn.close()
            st.success("History cleared.")
    st.markdown("</div>", unsafe_allow_html=True)

    if st.button("Save settings"):
        st.success("Settings saved to session state. These will apply to the next monitoring session.")
