import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Load emotion model
emotion_labels = ['Angry','Disgust','Fear','Happy','Sad','Surprise','Neutral']
model = load_model("emotion_model.h5")

# Load Haar Cascade (face detector)
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# Read image
img_color = cv2.imread("test_face.jpeg")

if img_color is None:
    print("Error: Image not found")
    exit()

# Convert to grayscale
gray = cv2.cvtColor(img_color, cv2.COLOR_BGR2GRAY)

# Detect faces
faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

if len(faces) == 0:
    print("No face detected")
else:
    for (x, y, w, h) in faces:
        # Crop face
        face = gray[y:y+h, x:x+w]

        # Resize to model input
        face = cv2.resize(face, (48, 48))
        face = face / 255.0
        face = face.reshape(1, 48, 48, 1)

        # Predict emotion
        pred = model.predict(face)
        emotion = emotion_labels[np.argmax(pred)]
        confidence = np.max(pred)

        print(f"Predicted Emotion: {emotion} ({confidence:.2f})")
