import cv2
import numpy as np
from collections import OrderedDict, deque
from scipy.spatial import distance as dist


# ─────────────────────────────────────────────
# Centroid Tracker  (IOU + centroid matching)
# ─────────────────────────────────────────────
class CentroidTracker:
    """
    Assigns persistent integer IDs to faces across frames.
    Uses centroid distance matching; deregisters faces that have been
    absent for `max_disappeared` consecutive frames.
    """

    def __init__(self, max_disappeared: int = 20, max_distance: int = 80):
        self.next_id = 0
        self.objects: OrderedDict[int, np.ndarray] = OrderedDict()   # id → centroid
        self.disappeared: OrderedDict[int, int] = OrderedDict()      # id → frame count
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance

    # ── public ────────────────────────────────────────────────────────────
    def update(self, rects: list[tuple]) -> OrderedDict:
        """
        rects: list of (x, y, w, h)
        Returns the current {id: centroid_array} mapping.
        """
        if not rects:
            for oid in list(self.disappeared):
                self.disappeared[oid] += 1
                if self.disappeared[oid] > self.max_disappeared:
                    self._deregister(oid)
            return self.objects

        input_centroids = np.array(
            [(x + w // 2, y + h // 2) for x, y, w, h in rects], dtype=int
        )

        if not self.objects:
            for c in input_centroids:
                self._register(c)
            return self.objects

        obj_ids = list(self.objects.keys())
        obj_centroids = np.array(list(self.objects.values()))

        D = dist.cdist(obj_centroids, input_centroids)
        rows = D.min(axis=1).argsort()
        cols = D.argmin(axis=1)[rows]

        used_rows, used_cols = set(), set()
        for r, c in zip(rows, cols):
            if r in used_rows or c in used_cols:
                continue
            if D[r, c] > self.max_distance:
                continue
            oid = obj_ids[r]
            self.objects[oid] = input_centroids[c]
            self.disappeared[oid] = 0
            used_rows.add(r)
            used_cols.add(c)

        for r in set(range(len(obj_ids))) - used_rows:
            oid = obj_ids[r]
            self.disappeared[oid] += 1
            if self.disappeared[oid] > self.max_disappeared:
                self._deregister(oid)

        for c in set(range(len(input_centroids))) - used_cols:
            self._register(input_centroids[c])

        return self.objects

    # ── internal ─────────────────────────────────────────────────────────
    def _register(self, centroid):
        self.objects[self.next_id] = centroid
        self.disappeared[self.next_id] = 0
        self.next_id += 1

    def _deregister(self, oid):
        del self.objects[oid]
        del self.disappeared[oid]


# ─────────────────────────────────────────────
# Behaviour Tracker
# ─────────────────────────────────────────────
class BehaviourTracker:
    """
    Tracks emotion history per face ID and detects sudden emotional shifts.
    """

    def __init__(self, window: int = 10):
        self.window = window
        self._history: dict[int, deque] = {}
        self._prev_emotion: dict[int, str | None] = {}

    def update(self, face_id: int, emotion: str) -> str | None:
        if face_id not in self._history:
            self._history[face_id] = deque(maxlen=self.window)
            self._prev_emotion[face_id] = emotion
        prev = self._prev_emotion[face_id]
        self._history[face_id].append(emotion)
        self._prev_emotion[face_id] = emotion
        return prev

    def detect_change(
        self, face_id: int, sensitivity: int = 1
    ) -> tuple[bool, str | None, str | None]:
        """
        Returns (changed, prev_emotion, curr_emotion).
        A change is detected when the last `sensitivity+1` emotions differ
        from the one before them.
        """
        if face_id not in self._history:
            return False, None, None
        hist = list(self._history[face_id])
        if len(hist) < 2:
            return False, None, None
        window = max(1, sensitivity + 1)
        if len(hist) < window + 1:
            return False, None, None
        recent = hist[-window:]
        prev = hist[-(window + 1)]
        if all(e == recent[0] for e in recent) and recent[0] != prev:
            return True, prev, recent[0]
        return False, None, None

    def dominant(self, face_id: int) -> str | None:
        if face_id not in self._history or not self._history[face_id]:
            return None
        from collections import Counter
        return Counter(self._history[face_id]).most_common(1)[0][0]


# ─────────────────────────────────────────────
# Emotion prediction
# ─────────────────────────────────────────────
EMOTION_LABELS = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]

def predict_emotion(
    model,
    gray_frame: np.ndarray,
    x: int, y: int, w: int, h: int,
    conf_thresh: float = 40,
) -> tuple[str, float, np.ndarray]:
    """
    Crops the face ROI from a grayscale frame, runs the CNN, and returns
    (emotion_label, confidence_pct, prob_array).
    conf_thresh is in percent (0–100).
    """
    roi = gray_frame[y: y + h, x: x + w]
    if roi.size == 0:
        return "Neutral", 0.0, np.zeros(len(EMOTION_LABELS))

    roi = cv2.resize(roi, (48, 48))
    roi = roi.astype("float32") / 255.0
    roi = np.expand_dims(roi, axis=(0, -1))   # (1, 48, 48, 1)

    probs = model(roi, training=False).numpy()[0]
    # Class weights to boost underrepresented emotions
    CLASS_WEIGHTS = np.array([
        1.3,  # Angry
        1.4,  # Disgust
        1.4,  # Fear
        1.0,  # Happy
        1.2,  # Sad
        1.1,  # Surprise
        0.9   # Neutral (slightly suppress)
    ])

    probs = probs * CLASS_WEIGHTS
    probs = probs / probs.sum()  # re-normalize
    
    sorted_idx = np.argsort(probs)[::-1]

    top_idx = sorted_idx[0]
    second_idx = sorted_idx[1]

    confidence = float(probs[top_idx]) * 100

    if confidence >= conf_thresh:
        label = EMOTION_LABELS[top_idx]

    elif confidence >= (conf_thresh - 15):
        # allow second best if it's meaningful
        if probs[second_idx] > 0.2:
            label = EMOTION_LABELS[second_idx]
        else:
            label = EMOTION_LABELS[top_idx]

    else:
        # only fallback to neutral if model is REALLY unsure
        if probs[top_idx] < 0.25:
            label = "Neutral"
        else:
            label = EMOTION_LABELS[top_idx]

    if label == "Surprise" and confidence < 50:
        label = "Neutral"

    return label, confidence, probs


# ─────────────────────────────────────────────
# Drawing helper
# ─────────────────────────────────────────────
def draw_face_box(
    frame: np.ndarray,
    x: int, y: int, w: int, h: int,
    emotion: str,
    confidence: float,
    face_id: int,
    alert: bool,
    probs: np.ndarray,
    mp_conf: float = 0.0,
) -> np.ndarray:
    """
    Draws a bounding box + emotion label on the frame.
    Red box when alert, blue otherwise.
    """
    color = (0, 0, 220) if alert else (41, 182, 246)   # red or blue
    thickness = 2 if not alert else 3

    cv2.rectangle(frame, (x, y), (x + w, y + h), color, thickness)

    label = f"#{face_id} {emotion} {confidence:.0f}%"
    if mp_conf > 0:
        label += f" [{mp_conf*100:.0f}%]"

    label_y = y - 8 if y > 20 else y + h + 16
    cv2.putText(
        frame, label, (x, label_y),
        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA,
    )
    return frame