import cv2
import numpy as np
import pandas as pd
import streamlit as st
import os
import time
from collections import Counter, deque
from datetime import datetime

from utils.db import (
    start_session, end_session, log_emotion_frame,
    add_alert, save_snapshot, get_alerts,
)
from utils.styles import (
    render_navbar, render_alert_box, EMOTION_COLORS,
    NEGATIVE_EMOTIONS, ZONES,
)
from utils.tracker import (
    CentroidTracker, BehaviourTracker,
    predict_emotion, draw_face_box,
)
from utils.face_detector import MediaPipeFaceDetector, ThreadedCamera
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from tensorflow.keras.models import load_model

SNAPSHOT_DIR = "snapshots"
ALERT_COOLDOWN = 60         

# Cached model load
@st.cache_resource
def load_model_cached():
    return load_model("emotion_model.h5", compile=False)


def _can_alert(key: str) -> bool:
    now = time.time()
    last = st.session_state.last_alert_time.get(key, 0)
    if now - last > ALERT_COOLDOWN:
        st.session_state.last_alert_time[key] = now
        return True
    return False


# Main render()
def render():
    render_navbar()

    st.markdown('<div class="page-title">Live Monitor</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-sub">Real-time facial emotion recognition and behaviour analysis</div>',
        unsafe_allow_html=True,
    )

    # ── UI controls ────
    bar = st.columns([1.2, 1.2, 1, 1, 1, 0.8])
    with bar[0]:
        zone = st.selectbox("Zone", ZONES, key="lm_zone")
    with bar[1]:
        cam_src = st.selectbox("Camera", ["Webcam 0", "Webcam 1"], key="lm_cam")
    with bar[2]:
        conf_thresh = st.slider("Confidence %", 10, 95, 40)
    with bar[3]:
        crowd_thresh = st.slider("Crowd threshold", 0.1, 1.0, 0.4, 0.05)
    with bar[4]:
        sensitivity = st.slider("Behaviour sensitivity", 0, 5, 1)
    with bar[5]:
        
        st.toggle("▶ Start", key="lm_run")

    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)

    # Session-state initialisation
    defaults = {
        "session_id":      None,
        "frame_count":     0,
        "peak_faces":      0,
        "live_alerts":     deque(maxlen=30),
        "last_alert_time": {},
        "fps_times":       deque(maxlen=30),
        "lm_run":          False,   # ← BUG FIX: initialise before while-loop
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    # ── Placeholder metrics ──
    top_cols = st.columns(4)
    faces_ph  = top_cols[0].empty()
    ratio_ph  = top_cols[1].empty()
    fps_ph    = top_cols[2].empty()
    status_ph = top_cols[3].empty()

    feed_col, side_col = st.columns([2, 1])
    with feed_col:
        crowd_banner = st.empty()
        feed_ph = st.empty()
    with side_col:
        st.markdown('<div class="card-title">Emotion distribution</div>', unsafe_allow_html=True)
        dist_ph = st.empty()
        st.markdown('<div class="card-title" style="margin-top:10px;">Dominant emotion</div>', unsafe_allow_html=True)
        dominant_ph = st.empty()
        st.markdown('<div class="card-title" style="margin-top:10px;">Active faces</div>', unsafe_allow_html=True)
        faces_list_ph = st.empty()

    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)
    st.markdown('<div class="card-title">Live alert log</div>', unsafe_allow_html=True)
    alert_log_ph = st.empty()

    # ── Idle state ───
    if not st.session_state.lm_run:
        if st.session_state.session_id is not None:
            end_session(
                st.session_state.session_id,
                st.session_state.frame_count,
                st.session_state.peak_faces,
                "Session Ended",
            )
            st.session_state.session_id = None

        faces_ph.metric("Faces detected", "—")
        ratio_ph.metric("Negative ratio", "—")
        fps_ph.metric("FPS", "—")
        status_ph.metric("Status", "Idle")
        feed_ph.info("Start monitoring to begin analysis.")
        feed_ph.markdown(
            "<div style='background:#0f172a;border:1px solid #1e293b;border-radius:12px;"
            "height:280px;display:flex;align-items:center;justify-content:center;"
            "color:#334155;font-size:14px;'>Enable the toggle above to start monitoring</div>",
            unsafe_allow_html=True
        )
        alert_log_ph.markdown(
            render_alert_box("info", "Monitoring is off. Toggle 'Start' to begin."),
            unsafe_allow_html=True
        )
        return

    # ── Start session 
    if st.session_state.session_id is None:
        st.session_state.session_id = start_session(zone)

    model = load_model_cached()

    # ── Initialise detectors and trackers 
    cam_index = 0 if "0" in cam_src else 1

    # ThreadedCamera
    camera = ThreadedCamera(src=cam_index, width=640, height=480)
    time.sleep(0.3)   

    face_detector    = MediaPipeFaceDetector(
        model_selection=0,              
        min_detection_confidence=0.45,
        skip_frames=2,                  
        smooth_alpha=0.55,              
    )
    centroid_tracker = CentroidTracker(max_disappeared=20)
    behaviour_tracker = BehaviourTracker(window=10)

    frame_id = 0

    # ── Main capture loop ───
    try:
        while st.session_state.lm_run:
            t0 = time.time()

            ok, frame = camera.read()
            if not ok or frame is None:
                time.sleep(0.05)
                continue

            st.session_state.frame_count += 1
            frame_id += 1

            frame = cv2.resize(frame, (640, 480))
            gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            rects, mp_confs = face_detector.detect_with_confidence(frame)
            objects = centroid_tracker.update(rects)

            emotions_frame = []
            negative_count = 0
            face_details   = []

            for i, (x, y, w, h) in enumerate(rects):
                cx, cy = x + w // 2, y + h // 2
                face_id = _match_face_id(objects, cx, cy)
                if face_id is None:
                    face_id = i

                x, y, w, h = face_detector.smooth_box(face_id, (x, y, w, h))

                emotion, confidence, probs = predict_emotion(
                    model, gray, x, y, w, h, conf_thresh
                )
                emotions_frame.append(emotion)

                behaviour_tracker.update(face_id, emotion)
                changed, prev_e, curr_e = behaviour_tracker.detect_change(
                    face_id, sensitivity
                )

                alert_flag = False
                if changed and prev_e and curr_e and prev_e != curr_e:
                    if _can_alert(f"change_{face_id}"):
                        msg = f"Sudden behaviour change — Face #{face_id}: {prev_e} → {curr_e} ({zone})"
                        aid = add_alert(st.session_state.session_id, zone, "danger", msg)
                        st.session_state.live_alerts.appendleft(
                            {"level": "danger", "msg": msg,
                            "time": datetime.now().strftime("%H:%M:%S")}
                        )
                        if aid:
                            snap_path = os.path.join(
                                SNAPSHOT_DIR,
                                f"alert_{aid}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
                            )
                            cv2.imwrite(snap_path, frame)
                            save_snapshot(aid, snap_path)
                        alert_flag = True

                if emotion in NEGATIVE_EMOTIONS:
                    negative_count += 1

                face_details.append({
                    "id": face_id, "emotion": emotion,
                    "confidence": confidence, "alert": alert_flag
                })

                mp_conf = mp_confs[i] if i < len(mp_confs) else 0.0
                frame = draw_face_box(
                    frame, x, y, w, h,
                    emotion, confidence,
                    face_id, alert_flag, probs,
                    mp_conf=mp_conf,
                )

            n_faces = len(rects)
            ratio   = (negative_count / n_faces) if n_faces else 0.0

            if n_faces == 0:
                crowd_banner.markdown(
                    render_alert_box("info", "No faces detected — system monitoring..."),
                    unsafe_allow_html=True
                )
            elif ratio >= crowd_thresh:
                crowd_banner.markdown(
                    render_alert_box("danger", f"Crowd alert — {ratio*100:.0f}% negative emotions detected"),
                    unsafe_allow_html=True
                )
            else:
                crowd_banner.markdown(
                    render_alert_box("success", f"Crowd normal — negative ratio {ratio*100:.0f}%"),
                    unsafe_allow_html=True
                )

            if st.session_state.frame_count % 10 == 0 and n_faces:
                log_emotion_frame(
                    st.session_state.session_id,
                    zone,
                    n_faces,
                    ratio,
                    Counter(emotions_frame).most_common(1)[0][0] if emotions_frame else "Neutral",
                    dict(Counter(emotions_frame)),
                )

            # ── FPS ─
            elapsed = time.time() - t0
            st.session_state.fps_times.append(elapsed)
            avg_t = sum(st.session_state.fps_times) / len(st.session_state.fps_times)
            fps   = int(1 / avg_t) if avg_t > 0 else 0

            st.session_state.peak_faces = max(st.session_state.peak_faces, n_faces)

            # ── Update metrics ──
            faces_ph.metric("Faces detected", n_faces)
            ratio_ph.metric("Negative ratio", f"{ratio * 100:.0f}%")
            fps_ph.metric("FPS", fps)
            status_ph.metric("Status", "🟢 Live")

            # ── Video feed 
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            feed_ph.image(rgb, width="stretch")

            # ── Side panel 
            if emotions_frame:
                dist_data = Counter(emotions_frame)
                df_d = pd.DataFrame(
                    [(e, dist_data.get(e, 0)) for e in
                    ["Happy", "Neutral", "Angry", "Fear", "Disgust", "Sad", "Surprise"]],
                    columns=["Emotion", "Count"]
                ).set_index("Emotion")
                dist_ph.bar_chart(df_d, height=160)
                dominant_emotion = dist_data.most_common(1)[0][0]
                dom_color = EMOTION_COLORS.get(dominant_emotion, "#f1f5f9")
                face_word = "face" if dist_data[dominant_emotion] == 1 else "faces"
                dominant_ph.markdown(
                    f"<div class='card' style='text-align:center;padding:12px;'>"
                    f"<div style='font-size:28px;font-weight:600;color:{dom_color};'>{dominant_emotion}</div>"
                    f"<div style='font-size:11px;color:#475569;margin-top:4px;'>"
                    f"{dist_data[dominant_emotion]} {face_word}</div>"
                    f"</div>",
                    unsafe_allow_html=True
                )

            if face_details:
                faces_list_ph.dataframe(
                    [
                        {
                            "ID":         d["id"],
                            "Emotion":    d["emotion"],
                            "Confidence": f"{d['confidence']:.1f}%",
                            "Alert":      "🔴" if d["alert"] else "",
                        }
                        for d in face_details
                    ],
                    width="stretch",
                )

            # ── Alert log 
            if st.session_state.live_alerts:
                log_html = ""
                for entry in list(st.session_state.live_alerts)[:6]:
                    log_html += render_alert_box(entry["level"], entry["msg"], timestamp=entry["time"])
                alert_log_ph.markdown(log_html, unsafe_allow_html=True)

    finally:
        camera.release()
        face_detector.close()


# Utility
def _match_face_id(objects: dict, cx: int, cy: int, tol: int = 40) -> int | None:
    """Return the tracked object ID whose centroid is within `tol` px of (cx,cy)."""
    for oid, centroid in objects.items():
        if abs(centroid[0] - cx) < tol and abs(centroid[1] - cy) < tol:
            return oid
    return None
