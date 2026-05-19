EMOTION_LABELS = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
NEGATIVE_EMOTIONS = {'Angry', 'Fear', 'Disgust', 'Surprise'}
ZONES = ["Gate A", "Gate B", "Main Hall", "Entrance", "Exit"]

EMOTION_COLORS = {
    'Happy':    '#22c55e',
    'Neutral':  '#94a3b8',
    'Sad':      '#818cf8',
    'Angry':    '#ef4444',
    'Fear':     '#f97316',
    'Disgust':  '#a855f7',
    'Surprise': '#eab308',
}

LEVEL_CONFIG = {
    'danger':  {'icon': '🚨', 'bg': '#450a0a', 'border': '#ef4444', 'text': '#fca5a5', 'label': 'Critical'},
    'warning': {'icon': '⚠️',  'bg': '#422006', 'border': '#f97316', 'text': '#fdba74', 'label': 'Warning'},
    'info':    {'icon': 'ℹ️',  'bg': '#0c1a2e', 'border': '#3b82f6', 'text': '#93c5fd', 'label': 'Info'},
    'success': {'icon': '✅', 'bg': '#052e16', 'border': '#22c55e', 'text': '#86efac', 'label': 'Resolved'},
}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}
[data-testid="stAppViewContainer"] {
    background-color: #0a0f1e;
}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f172a 0%, #0a0f1e 100%);
    border-right: 1px solid #1e293b;
}
[data-testid="stSidebar"] .stRadio label {
    font-size: 14px;
    color: #94a3b8;
    padding: 6px 0;
}
[data-testid="stMetric"] {
    background: #0f172a;
    border: 1px solid #1e293b;
    border-radius: 12px;
    padding: 14px 18px;
}
[data-testid="stMetricLabel"] p { color: #64748b !important; font-size: 12px !important; }
[data-testid="stMetricValue"] { color: #f1f5f9 !important; }
[data-testid="stMetricDelta"] { font-size: 12px !important; }

.card {
    background: #0f172a;
    border: 1px solid #1e293b;
    border-radius: 12px;
    padding: 16px 18px;
    margin-bottom: 12px;
}
.card-title {
    font-size: 11px;
    font-weight: 600;
    color: #475569;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-bottom: 10px;
}
.stat-big {
    font-size: 28px;
    font-weight: 600;
    color: #f1f5f9;
    line-height: 1.1;
}
.stat-sub {
    font-size: 12px;
    color: #475569;
    margin-top: 3px;
}
.alert-box {
    display: flex;
    align-items: flex-start;
    gap: 10px;
    padding: 10px 14px;
    border-radius: 8px;
    margin-bottom: 8px;
    font-size: 13px;
    line-height: 1.5;
    border-left: 3px solid;
}
.alert-danger  { background:#450a0a; border-color:#ef4444; color:#fca5a5; }
.alert-warning { background:#422006; border-color:#f97316; color:#fdba74; }
.alert-success { background:#052e16; border-color:#22c55e; color:#86efac; }
.alert-info    { background:#0c1a2e; border-color:#3b82f6; color:#93c5fd; }
.badge {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 20px;
    font-size: 11px;
    font-weight: 600;
    margin-left: 6px;
}
.badge-danger  { background:#450a0a; color:#ef4444; }
.badge-warning { background:#422006; color:#f97316; }
.badge-info    { background:#0c1a2e; color:#3b82f6; }
.badge-success { background:#052e16; color:#22c55e; }
.live-dot {
    display:inline-block;
    width:8px; height:8px;
    border-radius:50%;
    background:#ef4444;
    animation: blink 1.2s ease-in-out infinite;
    margin-right:6px;
    vertical-align:middle;
}
@keyframes blink { 0%,100%{opacity:1} 50%{opacity:0.2} }
.face-tag {
    display:inline-block;
    padding:3px 10px;
    border-radius:20px;
    font-size:11px;
    font-weight:600;
    margin:2px;
}
.section-divider {
    border: none;
    border-top: 1px solid #1e293b;
    margin: 16px 0;
}
.page-title {
    font-size: 20px;
    font-weight: 600;
    color: #f1f5f9;
    margin-bottom: 2px;
}
.page-sub {
    font-size: 13px;
    color: #475569;
    margin-bottom: 16px;
}
.stButton > button {
    background: transparent !important;
    border: 1px solid #334155 !important;
    color: #94a3b8 !important;
    border-radius: 8px !important;
    font-size: 13px !important;
    padding: 6px 14px !important;
    transition: all 0.15s;
}
.stButton > button:hover {
    background: #1e293b !important;
    color: #f1f5f9 !important;
    border-color: #475569 !important;
}
.stSelectbox > div, .stSlider > div label, .stCheckbox > label {
    color: #94a3b8 !important;
    font-size: 13px !important;
}
div[data-baseweb="select"] > div {
    background: #0f172a !important;
    border-color: #334155 !important;
    color: #f1f5f9 !important;
    border-radius: 8px !important;
}
.stDataFrame { border-radius: 10px; overflow: hidden; }
</style>
"""


def apply_styles():
    import streamlit as st
    st.markdown(CSS, unsafe_allow_html=True)


def render_alert_box(level, message, timestamp=None, extra=""):
    cfg = LEVEL_CONFIG.get(level, LEVEL_CONFIG['info'])
    time_str = f'<span style="opacity:0.5;font-size:11px;margin-left:auto;">{timestamp}</span>' if timestamp else ""
    return (
        f'<div class="alert-box alert-{level}">'
        f'<span style="font-size:14px;flex-shrink:0;">{cfg["icon"]}</span>'
        f'<span style="flex:1;">{message}{extra}</span>'
        f'{time_str}'
        f'</div>'
    )


def render_navbar(active_page=""):
    import streamlit as st
    st.markdown(
        f"""
        <div style="display:flex;align-items:center;justify-content:space-between;
             padding:10px 0 14px;border-bottom:1px solid #1e293b;margin-bottom:16px;">
          <div>
            <span style="font-size:26px;font-weight:600;color:#f1f5f9;">
              Behaviour Alert System
            </span>
            <span style="font-size:15px;color:#475569;margin-left:10px;">v1.0</span>
          </div>
          <div style="font-size:15px;color:#475569;">
            AI-Powered Crowd Monitoring
          </div>
        </div>
        """,
        unsafe_allow_html=True
    )
