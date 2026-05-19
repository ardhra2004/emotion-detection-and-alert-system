import streamlit as st
import pandas as pd
import io
from utils.styles import render_navbar, render_alert_box, LEVEL_CONFIG, ZONES
from utils.db import get_alerts, acknowledge_alert


def render():
    render_navbar()

    st.markdown("""
    <style>
    .ack-btn button {
        font-size: 6px !important;
        padding: 2px 6px !important;
        border-radius: 4px !important;
    }
    </style>
    """, unsafe_allow_html=True)

    st.markdown('<div class="page-title">Alert History</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-sub">Full log of all detected behaviour and crowd alerts</div>', unsafe_allow_html=True)

    # -------- FILTERS --------
    fc = st.columns([1, 1, 1, 1, 1])
    with fc[0]:
        level_filter = st.selectbox("Severity", ["All", "danger", "warning"])
    with fc[1]:
        zone_filter = st.selectbox("Zone", ["All"] + ZONES)
    with fc[2]:
        ack_filter = st.selectbox("Status", ["All", "Unacknowledged", "Acknowledged"])
    with fc[3]:
        limit = st.selectbox("Show", [25, 50, 100], index=0)
    with fc[4]:
        search = st.text_input("Search", placeholder="Filter by message...")

    level = None if level_filter == "All" else level_filter
    zone = None if zone_filter == "All" else zone_filter
    acknowledged = None
    if ack_filter == "Acknowledged":
        acknowledged = True
    elif ack_filter == "Unacknowledged":
        acknowledged = False

    alerts = get_alerts(limit=limit, level=level, zone=zone, acknowledged=acknowledged)

    if search:
        alerts = [a for a in alerts if search.lower() in a["message"].lower()]

    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)

    # -------- SUMMARY ROW --------
    all_alerts = get_alerts(limit=10000)
    danger_count  = sum(1 for a in all_alerts if a["level"] == "danger")
    warning_count = sum(1 for a in all_alerts if a["level"] == "warning")
    unack_count   = sum(1 for a in all_alerts if not a["acknowledged"])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total alerts", len(all_alerts))
    c2.metric("Critical", danger_count)
    c3.metric("Warnings", warning_count)
    c4.metric("Unacknowledged", unack_count)

    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)

    # -------- EXPORT --------
    exp_col, _ = st.columns([1, 3])
    with exp_col:
        if alerts:
            df_exp = pd.DataFrame(alerts)
            csv_buf = io.StringIO()
            df_exp.to_csv(csv_buf, index=False)
            st.download_button(
                "Export CSV",
                data=csv_buf.getvalue(),
                file_name="alerts_export.csv",
                mime="text/csv"
            )

    st.markdown("<br>", unsafe_allow_html=True)

    # -------- ALERT LIST --------
    if not alerts:
        st.markdown(
            "<div style='text-align:center;padding:60px;color:#334155;font-size:14px;'>"
            "No alerts match your filters.</div>",
            unsafe_allow_html=True
        )
        return

    for a in alerts:
        ts = a["timestamp"][:19].replace("T", " ")
        ack = bool(a["acknowledged"])
        cfg = LEVEL_CONFIG.get(a["level"], LEVEL_CONFIG["info"])
        alert_level = a["level"]
        alert_msg = a["message"]
        alert_zone = a["zone"]
        alert_id = a["id"]
        label = cfg["label"]
        icon = cfg["icon"]

        row_cols = st.columns([0.05, 3, 0.6, 0.6, 0.6])

        with row_cols[0]:
            st.markdown(
                f"<div style='font-size:18px;padding-top:6px;'>{icon}</div>",
                unsafe_allow_html=True
            )

        with row_cols[1]:
            ack_style = "opacity:0.45;" if ack else ""
            st.markdown(
                f"<div style='{ack_style}padding:6px 0;'>"
                f"<div style='font-size:13px;color:#f1f5f9;'>{alert_msg}</div>"
                f"<div style='font-size:11px;color:#475569;margin-top:2px;'>"
                f"{ts} · {alert_zone}</div>"
                f"</div>",
                unsafe_allow_html=True
            )

        with row_cols[2]:
            st.markdown(
                f"<div style='padding-top:8px;'>"
                f"<span class='badge badge-{alert_level}'>{label}</span>"
                f"</div>",
                unsafe_allow_html=True
            )

        with row_cols[3]:
            reviewed_color = "#22c55e" if ack else "#475569"
            reviewed_text = "Reviewed" if ack else "Pending"
            st.markdown(
                f"<div style='padding-top:8px;font-size:11px;color:{reviewed_color};'>"
                f"{reviewed_text}</div>",
                unsafe_allow_html=True
            )

        with row_cols[4]:
            if not ack:
                if st.button("Acknowledge", key=f"ack_{alert_id}"):
                    acknowledge_alert(alert_id)
                    st.rerun()

        st.markdown("<hr style='border-color:#1e293b;margin:4px 0;'>", unsafe_allow_html=True)