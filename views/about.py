import streamlit as st
from utils.styles import render_navbar


def render():
    render_navbar()
    st.markdown('<div class="page-title">About this system</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-sub">Real-Time Behaviour Alert System Using Facial Emotion Recognition</div>', unsafe_allow_html=True)

    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)

    col1, col2 = st.columns([1.6, 1])

    with col1:
        st.markdown("""
        <div class="card">
          <div class="card-title">Project overview</div>
          <div style="font-size:15px;color:#94a3b8;line-height:1.9;">
            This system uses real-time computer vision and deep learning to detect human emotions
            from facial expressions in live video streams. It leverages <b style="color:#f1f5f9;">MediaPipe-based face detection</b>
            and a CNN trained on the FER2013 dataset to classify emotions with high efficiency and low latency.
            <br><br>
            A threaded video capture pipeline ensures smooth frame acquisition without UI blocking, while
            centroid-based tracking maintains persistent face identities across frames. Behavioural patterns
            are analyzed over time to detect sudden emotional changes and crowd-level anomalies.
            <br><br>
            All data is stored locally using SQLite, and no personally identifiable facial data is retained.
            The system is designed as a <b style="color:#f1f5f9;">decision-support tool</b>, requiring human validation before action.
            Designed for real-world deployment scenarios such as public safety, smart surveillance,
            and human-aware environments, the platform provides actionable insights while maintaining
            strict data privacy — no identity storage, no biometric persistence.
          </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="card">
          <div class="card-title">Processing pipeline</div>
          <div style="font-size:15px;color:#94a3b8;line-height:2;">
            <b style="color:#f1f5f9;">1. Frame capture</b> — Threaded camera stream for non-blocking real-time input.<br>
            <b style="color:#f1f5f9;">2. Face detection</b> — MediaPipe BlazeFace (optimized for speed and stability).<br>
            <b style="color:#f1f5f9;">3. Preprocessing</b> — Grayscale conversion, resize to 48×48, normalization.<br>
            <b style="color:#f1f5f9;">4. Emotion classification</b> — CNN model (FER2013) outputs 7-class probabilities.<br>
            <b style="color:#f1f5f9;">5. Confidence handling</b> — Low-confidence predictions adjusted dynamically.<br>
            <b style="color:#f1f5f9;">6. Face tracking</b> — Centroid tracker assigns consistent IDs across frames.<br>
            <b style="color:#f1f5f9;">7. Behaviour analysis</b> — Sliding window detects sudden emotional transitions.<br>
            <b style="color:#f1f5f9;">8. Crowd analysis</b> — Negative emotion ratio triggers real-time alerts.<br>
            <b style="color:#f1f5f9;">9. Logging</b> — Events, metrics, and snapshots stored in SQLite database.
          </div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="card">
          <div class="card-title">Detected emotions</div>
          <div style="font-size:15px;line-height:2.2;">
            <span style="color:#ef4444;">● Angry</span><br>
            <span style="color:#a855f7;">● Disgust</span><br>
            <span style="color:#f97316;">● Fear</span><br>
            <span style="color:#22c55e;">● Happy</span><br>
            <span style="color:#818cf8;">● Sad</span><br>
            <span style="color:#eab308;">● Surprise</span><br>
            <span style="color:#94a3b8;">● Neutral</span>
          </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="card">
          <div class="card-title">Technologies</div>
          <div style="font-size:15px;color:#94a3b8;line-height:2;">
            Python 3.10+<br>
            Streamlit (UI & dashboard)<br>
            TensorFlow / Keras (CNN model)<br>
            MediaPipe (Face detection)<br>
            OpenCV (image processing)<br>
            SQLite3 (data storage)<br>
            NumPy · Pandas<br>
            Multithreading (real-time capture)
          </div>
        </div>
        """, unsafe_allow_html=True)


