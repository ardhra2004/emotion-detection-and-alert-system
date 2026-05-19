import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import cv2
import numpy as np
import time
from tensorflow.keras.models import load_model

# Load model
model = load_model("emotion_model.h5", compile=False)

emotion_labels = [
    'Angry', 'Disgust', 'Fear',
    'Happy', 'Sad', 'Surprise', 'Neutral'
]

# Face detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("ERROR: Webcam not accessible")
    exit()

# -------- Tuned Behaviour Settings --------
emotion_history = {}
ALERT_THRESHOLD = 5
TIME_WINDOW = 8
CONF_THRESHOLD = 60

# -------- Crowd Alert Setting --------
CROWD_ALERT_THRESHOLD = 0.4  # 40%

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    current_time = time.time()

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.2,
        minNeighbors=5,
        minSize=(48, 48)
    )

    negative_count = 0  # for crowd alert

    for i, (x, y, w, h) in enumerate(faces):
        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (48, 48))
        face = face.astype("float32") / 255.0
        face = np.expand_dims(face, axis=(0, -1))

        pred = model(face, training=False).numpy()
        idx = np.argmax(pred)
        confidence = pred[0][idx] * 100

        # -------- Noise Reduction --------
        if confidence < CONF_THRESHOLD:
            emotion = "Neutral"
        else:
            emotion = emotion_labels[idx]

        # -------- Crowd Logic --------
        if emotion in ['Angry', 'Fear', 'Surprise']:
            negative_count += 1

        # -------- Behaviour Tracking --------
        if i not in emotion_history:
            emotion_history[i] = []

        emotion_history[i].append((emotion, current_time))

        emotion_history[i] = [
            (e, t) for (e, t) in emotion_history[i]
            if current_time - t <= TIME_WINDOW
        ]

        changes = 0
        for j in range(1, len(emotion_history[i])):
            if emotion_history[i][j][0] != emotion_history[i][j-1][0]:
                changes += 1

        alert = changes >= ALERT_THRESHOLD

        # -------- Drawing --------
        color = (0, 0, 255) if alert else (0, 255, 0)

        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)

        cv2.putText(
            frame,
            f"{emotion} ({confidence:.1f}%)",
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2
        )

        if alert:
            cv2.putText(
                frame,
                "ALERT: Sudden Behaviour Change",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 0, 255),
                3
            )

    # -------- Crowd Alert --------
    if len(faces) > 0:
        ratio = negative_count / len(faces)

        if ratio >= CROWD_ALERT_THRESHOLD:
            cv2.putText(
                frame,
                "CROWD ALERT!",
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                3
            )

    # Optional: show number of faces
    cv2.putText(
        frame,
        f"Faces: {len(faces)}",
        (20, frame.shape[0] - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.imshow("Emotion Detection", frame)

    # ESC to exit
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()