# Emotion Detection Web Application

A real-time behaviour alert and emotion recognition system built using Deep Learning, Computer Vision, and Streamlit. The application detects human emotions from live video streams using facial expressions and provides real-time analytics, alerts, and behavioural monitoring.

## Features

- Real-time facial emotion detection
- Live webcam/video stream analysis
- MediaPipe-based face detection and tracking
- CNN-based emotion classification
- Crowd behaviour monitoring
- Real-time alert generation
- Emotion trend analysis
- Session logging with SQLite
- Interactive Streamlit dashboard

## Detected Emotions

- Angry
- Disgust
- Fear
- Happy
- Sad
- Surprise
- Neutral

## Processing Pipeline

1. Capture live video frames using threaded streaming  
2. Detect faces using MediaPipe BlazeFace  
3. Preprocess face images (grayscale, resize, normalization)  
4. Predict emotions using CNN trained on FER2013  
5. Track faces using centroid tracking  
6. Analyze emotional behaviour over time  
7. Trigger alerts for abnormal emotional patterns  
8. Store logs and metrics in SQLite database  

## Technologies Used

### Backend & AI
- Python
- TensorFlow / Keras
- OpenCV
- MediaPipe
- NumPy
- Pandas

### Frontend
- Streamlit

### Database
- SQLite3

## Applications

- Smart surveillance systems
- Public safety monitoring
- Human behaviour analysis
- Mental wellness monitoring
- Human-computer interaction systems

## Future Improvements

- Audio emotion analysis
- Cloud deployment support
- Mobile device integration
