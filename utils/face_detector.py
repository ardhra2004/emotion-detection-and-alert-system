"""
utils/face_detector.py
MediaPipe-based face detector with frame-skipping and box smoothing.
Replaces all Haar Cascade / cv2.CascadeClassifier logic.

Compatibility
─────────────
• mediapipe < 0.10  → uses mp.solutions.face_detection  (legacy API)
• mediapipe ≥ 0.10  → uses mediapipe.tasks.vision.FaceDetector (Tasks API)

  For mediapipe ≥ 0.10, download the BlazeFace model once and place it
  in the same folder as this file (or adjust MODEL_PATH below):

    https://storage.googleapis.com/mediapipe-models/face_detector/
    blaze_face_short_range/float16/latest/blaze_face_short_range.tflite
"""

import cv2
import numpy as np
import threading
import time
import os

import mediapipe as mp

# ── Version detection ─────────────────────────────────────────────────────────
try:
    from packaging.version import Version as _V
except ImportError:
    # packaging may not be installed; parse manually
    class _V:
        def __init__(self, s):
            self._t = tuple(int(x) for x in s.split(".")[:3])
        def __ge__(self, other):
            return self._t >= other._t

_MP_VERSION   = _V(mp.__version__)
_USE_TASKS_API = _MP_VERSION >= _V("0.10.0")

# Path to BlazeFace TFLite model (only needed for mediapipe ≥ 0.10)
MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "blaze_face_short_range.tflite",
)

if _USE_TASKS_API:
    from mediapipe.tasks import python as _mp_python
    from mediapipe.tasks.python import vision as _mp_vision
    from mediapipe.tasks.python.vision.face_detector import FaceDetector as _TasksFD
    try:
        from mediapipe.tasks.python.vision.core.vision_task_running_mode import (
            VisionTaskRunningMode as _RunMode,
        )
    except ImportError:
        from mediapipe.tasks.python.core.base_options import BaseOptions  # noqa
        from mediapipe.tasks.python.vision import RunningMode as _RunMode


# ─────────────────────────────────────────────
# Exponential smoothing for bounding boxes
# ─────────────────────────────────────────────
class BoxSmoother:
    """Per-face exponential moving average to reduce jitter."""

    def __init__(self, alpha: float = 0.55):
        self.alpha = alpha
        self._state: dict = {}

    def smooth(self, face_id: int, box: tuple) -> tuple:
        b = np.array(box, dtype=float)
        if face_id not in self._state:
            self._state[face_id] = b
        else:
            self._state[face_id] = self.alpha * b + (1 - self.alpha) * self._state[face_id]
        return tuple(self._state[face_id].astype(int))

    def remove(self, face_id: int):
        self._state.pop(face_id, None)

    def clear(self):
        self._state.clear()


# ─────────────────────────────────────────────
# Threaded Camera Capture
# ─────────────────────────────────────────────
class ThreadedCamera:
    """
    Reads frames in a background thread so the main loop never blocks on
    cap.read().  Always returns the most recent frame.
    """

    def __init__(self, src: int = 0, width: int = 640, height: int = 480):
        self.cap = cv2.VideoCapture(src)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self._lock  = threading.Lock()
        self._frame = None
        self._ok    = False
        self._stop  = threading.Event()

        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()

    def _reader(self):
        while not self._stop.is_set():
            ok, frame = self.cap.read()
            with self._lock:
                self._ok    = ok
                self._frame = frame
            if not ok:
                time.sleep(0.05)

    def read(self):
        with self._lock:
            if self._frame is None:
                return False, None
            return self._ok, self._frame.copy()

    def release(self):
        self._stop.set()
        self._thread.join(timeout=2)
        self.cap.release()

    @property
    def is_opened(self):
        return self.cap.isOpened()


# ─────────────────────────────────────────────
# MediaPipe Face Detector  (version-agnostic)
# ─────────────────────────────────────────────
class MediaPipeFaceDetector:
    
    DETECT_SIZE = (416, 416)
    OUTPUT_SIZE = (640, 480)

    def __init__(
        self,
        model_selection: int = 0,
        min_detection_confidence: float = 0.5,
        skip_frames: int = 2,
        smooth_alpha: float = 0.55,
    ):
        self.skip_frames    = skip_frames
        self._frame_counter = 0
        self._last_rects: list = []
        self._last_confs: list = []
        self._smoother      = BoxSmoother(alpha=smooth_alpha)
        self._min_conf      = min_detection_confidence

        if _USE_TASKS_API:
            # ── mediapipe ≥ 0.10: Tasks API ──────────────────────────────
            if not os.path.exists(MODEL_PATH):
                raise FileNotFoundError(
                    "\n\nmediapipe ≥ 0.10 requires the BlazeFace TFLite model file.\n"
                    "Download it with:\n\n"
                    "  curl -o utils/blaze_face_short_range.tflite \\\n"
                    "    https://storage.googleapis.com/mediapipe-models/face_detector/"
                    "blaze_face_short_range/float16/latest/blaze_face_short_range.tflite\n\n"
                    f"Expected path: {MODEL_PATH}"
                )
            base_opts = _mp_python.BaseOptions(model_asset_path=MODEL_PATH)
            opts = _mp_vision.FaceDetectorOptions(
                base_options=base_opts,
                running_mode=_RunMode.IMAGE,
                min_detection_confidence=min_detection_confidence,
            )
            self._detector = _TasksFD.create_from_options(opts)
            self._use_tasks = True
        else:
            # ── mediapipe < 0.10: legacy solutions API ────────────────────
            self._mp_fd = mp.solutions.face_detection
            self._detector = self._mp_fd.FaceDetection(
                model_selection=model_selection,
                min_detection_confidence=min_detection_confidence,
            )
            self._use_tasks = False

    # ── public API ────────────────────────────────────────────────────────
    def detect(self, frame_bgr: np.ndarray, frame_ts_ms: int = 0) -> list:
        """Returns list of (x, y, w, h). Runs MediaPipe every skip_frames frames."""
        self._frame_counter += 1
        if self._frame_counter % self.skip_frames == 0:
            self._last_rects, self._last_confs = self._run_mediapipe(frame_bgr)
        return self._last_rects

    def detect_with_confidence(self, frame_bgr: np.ndarray) -> tuple:
        """Same as detect() but also returns per-face confidence scores."""
        self._frame_counter += 1
        if self._frame_counter % self.skip_frames == 0:
            self._last_rects, self._last_confs = self._run_mediapipe(frame_bgr)
        return self._last_rects, self._last_confs

    def smooth_box(self, face_id: int, box: tuple) -> tuple:
        return self._smoother.smooth(face_id, box)

    def reset(self):
        self._frame_counter = 0
        self._last_rects    = []
        self._last_confs    = []
        self._smoother.clear()

    def close(self):
        try:
            self._detector.close()
        except Exception:
            pass

    # ── internal ─────────────────────────────────────────────────────────
    def _run_mediapipe(self, frame_bgr: np.ndarray) -> tuple:
        h_orig, w_orig = frame_bgr.shape[:2]
        small = cv2.resize(frame_bgr, self.DETECT_SIZE)
        rgb   = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

        rects, confs = [], []

        if self._use_tasks:
            # Tasks API path (mediapipe ≥ 0.10)
            mp_image   = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result     = self._detector.detect(mp_image)
            detections = result.detections or []

            for det in detections:
                score = det.categories[0].score if det.categories else 0.0
                if score < self._min_conf:
                    continue
                bb = det.bounding_box
                # bb.origin_x/y and bb.width/height are in pixel coords of the
                # *resized* image — scale back to original resolution
                dw, dh = self.DETECT_SIZE
                x = int(bb.origin_x / dw * w_orig)
                y = int(bb.origin_y / dh * h_orig)
                w = int(bb.width    / dw * w_orig)
                h = int(bb.height   / dh * h_orig)
                x, y = max(0, x), max(0, y)
                w = min(w, w_orig - x)
                h = min(h, h_orig - y)
                if w > 10 and h > 10:
                    rects.append((x, y, w, h))
                    confs.append(round(float(score), 3))
        else:
            # Legacy solutions API path (mediapipe < 0.10)
            results    = self._detector.process(rgb)
            detections = results.detections or []

            dw, dh = self.DETECT_SIZE
            for det in detections:
                score = det.score[0] if det.score else 0.0
                bb    = det.location_data.relative_bounding_box
                x = int(bb.xmin  * w_orig)
                y = int(bb.ymin  * h_orig)
                w = int(bb.width  * w_orig)
                h = int(bb.height * h_orig)
                x, y = max(0, x), max(0, y)
                w = min(w, w_orig - x)
                h = min(h, h_orig - y)
                if w > 10 and h > 10:
                    rects.append((x, y, w, h))
                    confs.append(round(float(score), 3))

        return rects, confs