import sqlite3
import os
from datetime import datetime

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data.db")


def get_conn():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_conn()
    c = conn.cursor()
    c.executescript("""
        CREATE TABLE IF NOT EXISTS sessions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            started_at TEXT NOT NULL,
            ended_at TEXT,
            zone TEXT DEFAULT 'Gate A',
            total_frames INTEGER DEFAULT 0,
            peak_faces INTEGER DEFAULT 0,
            dominant_emotion TEXT
        );

        CREATE TABLE IF NOT EXISTS emotion_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id INTEGER,
            timestamp TEXT NOT NULL,
            zone TEXT DEFAULT 'Gate A',
            face_count INTEGER DEFAULT 0,
            negative_ratio REAL DEFAULT 0.0,
            dominant_emotion TEXT,
            emotion_angry INTEGER DEFAULT 0,
            emotion_disgust INTEGER DEFAULT 0,
            emotion_fear INTEGER DEFAULT 0,
            emotion_happy INTEGER DEFAULT 0,
            emotion_sad INTEGER DEFAULT 0,
            emotion_surprise INTEGER DEFAULT 0,
            emotion_neutral INTEGER DEFAULT 0,
            FOREIGN KEY (session_id) REFERENCES sessions(id)
        );

        CREATE TABLE IF NOT EXISTS alert_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id INTEGER,
            timestamp TEXT NOT NULL,
            zone TEXT DEFAULT 'Gate A',
            level TEXT NOT NULL,
            message TEXT NOT NULL,
            acknowledged INTEGER DEFAULT 0,
            FOREIGN KEY (session_id) REFERENCES sessions(id)
        );

        CREATE TABLE IF NOT EXISTS snapshots (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            alert_id INTEGER,
            timestamp TEXT NOT NULL,
            filepath TEXT NOT NULL,
            FOREIGN KEY (alert_id) REFERENCES alert_log(id)
        );
    """)
    conn.commit()
    conn.close()


def start_session(zone="Gate A"):
    conn = get_conn()
    c = conn.cursor()
    c.execute(
        "INSERT INTO sessions (started_at, zone) VALUES (?, ?)",
        (datetime.now().isoformat(), zone)
    )
    conn.commit()
    sid = c.lastrowid
    conn.close()
    return sid


def end_session(session_id, total_frames, peak_faces, dominant_emotion):
    conn = get_conn()
    conn.execute(
        "UPDATE sessions SET ended_at=?, total_frames=?, peak_faces=?, dominant_emotion=? WHERE id=?",
        (datetime.now().isoformat(), total_frames, peak_faces, dominant_emotion, session_id)
    )
    conn.commit()
    conn.close()


def log_emotion_frame(session_id, zone, face_count, negative_ratio, dominant, counts):
    conn = get_conn()
    conn.execute(
        """INSERT INTO emotion_log
           (session_id, timestamp, zone, face_count, negative_ratio, dominant_emotion,
            emotion_angry, emotion_disgust, emotion_fear, emotion_happy,
            emotion_sad, emotion_surprise, emotion_neutral)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            session_id, datetime.now().isoformat(), zone,
            face_count, negative_ratio, dominant,
            counts.get("Angry", 0), counts.get("Disgust", 0),
            counts.get("Fear", 0), counts.get("Happy", 0),
            counts.get("Sad", 0), counts.get("Surprise", 0),
            counts.get("Neutral", 0),
        )
    )
    conn.commit()
    conn.close()


def add_alert(session_id, zone, level, message):
    conn = get_conn()
    c = conn.cursor()
    c.execute(
        "INSERT INTO alert_log (session_id, timestamp, zone, level, message) VALUES (?,?,?,?,?)",
        (session_id, datetime.now().isoformat(), zone, level, message)
    )
    conn.commit()
    alert_id = c.lastrowid
    conn.close()
    return alert_id


def acknowledge_alert(alert_id):
    conn = get_conn()
    conn.execute("UPDATE alert_log SET acknowledged=1 WHERE id=?", (alert_id,))
    conn.commit()
    conn.close()


def get_alerts(limit=200, level=None, zone=None, acknowledged=None):
    conn = get_conn()
    query = "SELECT * FROM alert_log WHERE 1=1"
    params = []
    if level:
        query += " AND level=?"
        params.append(level)
    if zone:
        query += " AND zone=?"
        params.append(zone)
    if acknowledged is not None:
        query += " AND acknowledged=?"
        params.append(int(acknowledged))
    query += " ORDER BY id DESC LIMIT ?"
    params.append(limit)
    rows = [dict(r) for r in conn.execute(query, params).fetchall()]
    conn.close()
    return rows


def get_emotion_trend(minutes=30, zone=None):
    import pandas as pd
    from datetime import datetime, timedelta

    conn = get_conn()

    # -------- BASE QUERY --------
    query = """
        SELECT timestamp, face_count, negative_ratio, dominant_emotion,
               emotion_angry, emotion_disgust, emotion_fear, emotion_happy,
               emotion_sad, emotion_surprise, emotion_neutral
        FROM emotion_log
        WHERE 1=1
    """
    params = []

    # ✅ ONLY apply time filter if minutes is NOT None
    if minutes is not None:
        cutoff = (datetime.now() - timedelta(minutes=minutes)).isoformat()
        query += " AND timestamp >= ?"
        params.append(cutoff)

    # Zone filter
    if zone:
        query += " AND zone=?"
        params.append(zone)

    query += " ORDER BY timestamp ASC"

    df = pd.read_sql_query(query, conn, params=params)
    conn.close()

    if not df.empty:
        df["timestamp"] = pd.to_datetime(df["timestamp"])

    return df


def get_dashboard_stats(minutes=None, zone=None):
    from datetime import datetime, timedelta

    conn = get_conn()
    stats = {}

    query_base = " FROM alert_log WHERE 1=1"
    params = []

    # ✅ Apply time filter ONLY if minutes is valid
    if minutes is not None and isinstance(minutes, (int, float)):
        cutoff = (datetime.now() - timedelta(minutes=minutes)).isoformat()
        query_base += " AND timestamp >= ?"
        params.append(cutoff)

    if zone:
        query_base += " AND zone=?"
        params.append(zone)

    # -------- STATS --------
    stats["total_sessions"] = conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]

    stats["total_alerts"] = conn.execute(
        "SELECT COUNT(*)" + query_base, params
    ).fetchone()[0]

    stats["critical_alerts"] = conn.execute(
        "SELECT COUNT(*)" + query_base + " AND level='danger'", params
    ).fetchone()[0]

    stats["unack_alerts"] = conn.execute(
        "SELECT COUNT(*)" + query_base + " AND acknowledged=0", params
    ).fetchone()[0]

    # -------- TOP EMOTION --------
    emo_query = " FROM emotion_log WHERE 1=1"
    emo_params = []

    if minutes is not None and isinstance(minutes, (int, float)):
        cutoff = (datetime.now() - timedelta(minutes=minutes)).isoformat()
        emo_query += " AND timestamp >= ?"
        emo_params.append(cutoff)

    if zone:
        emo_query += " AND zone=?"
        emo_params.append(zone)

    row = conn.execute(
        "SELECT dominant_emotion, COUNT(*) as cnt " + emo_query +
        " GROUP BY dominant_emotion ORDER BY cnt DESC LIMIT 1",
        emo_params
    ).fetchone()

    stats["top_emotion"] = row["dominant_emotion"] if row else "—"

    # -------- PEAK ALERT HOUR --------
    row2 = conn.execute(
        "SELECT strftime('%H:00', timestamp) as hr, COUNT(*) as cnt " +
        query_base +
        " GROUP BY hr ORDER BY cnt DESC LIMIT 1",
        params
    ).fetchone()

    stats["peak_alert_hour"] = row2["hr"] if row2 else "—"

    conn.close()
    return stats


def get_sessions(limit=20):
    conn = get_conn()
    rows = [dict(r) for r in conn.execute(
        "SELECT * FROM sessions ORDER BY id DESC LIMIT ?", (limit,)
    ).fetchall()]
    conn.close()
    return rows


def save_snapshot(alert_id, filepath):
    conn = get_conn()
    conn.execute(
        "INSERT INTO snapshots (alert_id, timestamp, filepath) VALUES (?,?,?)",
        (alert_id, datetime.now().isoformat(), filepath)
    )
    conn.commit()
    conn.close()
