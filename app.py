import streamlit as st

from utils.db import init_db, get_dashboard_stats
from utils.styles import apply_styles

st.set_page_config(
    page_title="Behaviour Alert System",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

init_db()
apply_styles()


with st.sidebar:

    # -------- HEADER --------
    st.markdown(
        """
        <div style='padding:12px 0 10px;'>
            <div style='font-size:24px;font-weight:600;color:#f1f5f9;'>🧠 BehaviourAI</div>
            <div style='font-size:15px;color:#64748b;'>Real-Time Monitoring System</div>
            <div style='font-size:14px;color:#22c55e;margin-top:4px;'>● System Active</div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("<hr style='border-color:#1e293b;'>", unsafe_allow_html=True)

    # -------- STYLE --------
    st.markdown("""
    <style>
    /* hide radio circles */
    div[role="radiogroup"] > label > div:first-child {
        display: none;
    }

    /* spacing + text */
    div[role="radiogroup"] label {
        padding: 6px 6px;
        margin: 0;
        font-size: 14px;
        color: #94a3b8;
    }

    /* hover */
    div[role="radiogroup"] label:hover {
        background-color: rgba(30, 41, 59, 0.4);
        color: #f1f5f9;
    }

    /* active */
    div[role="radiogroup"] input:checked + div {
        color: #f1f5f9 !important;
        font-weight: 500;
        border-left: 3px solid #38bdf8;
        padding-left: 6px;
    }
    </style>
    """, unsafe_allow_html=True)

    # -------- NAV --------
    page = st.radio(
        "",
        [
            "🏠 Home",
            "📹 Live Monitor",
            "📊 Dashboard",
            "🚨 Alert History",
            "⚙️ Settings",
            "ℹ️ About",
        ],
        label_visibility="collapsed",
    )

    st.markdown("<hr style='border-color:#1e293b;'>", unsafe_allow_html=True)

    # -------- ALERT BADGE --------
    @st.cache_data
    def cached_stats():
        return get_dashboard_stats()

    stats = cached_stats()
    unack = stats.get("unack_alerts", 0)

    if unack > 0:
        st.markdown(
            f"""
            <div style='background:#450a0a;border:1px solid #ef4444;
            border-radius:8px;padding:10px;font-size:12px;color:#fca5a5;'>
            🚨 <b>{unack}</b> unacknowledged alert{'s' if unack != 1 else ''}
            </div>
            """,
            unsafe_allow_html=True
        )

# ---------------- ROUTING ----------------
page_map = {
    "🏠 Home": "home",
    "📹 Live Monitor": "live_monitor",
    "📊 Dashboard": "dashboard",
    "🚨 Alert History": "alert_history",
    "⚙️ Settings": "settings",
    "ℹ️ About": "about",
}

selected_page = page_map.get(page)

if selected_page:
    module = __import__(f"views.{selected_page}", fromlist=["render"])
    module.render()

# ---------------- FOOTER ----------------
st.markdown(
    """
    <hr style='border-color:#1e293b;margin-top:40px;'>
    <div style='text-align:center;font-size:12px;color:#64748b;'>
    BehaviourAI • Real-Time Behaviour Monitoring System • Version 1.0
    </div>
    """,
    unsafe_allow_html=True
)