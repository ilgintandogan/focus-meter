# 🎯 Real-Time Focus Meter Using Computer Vision

A real-time computer vision application that estimates user focus level based on facial landmark analysis using a webcam.

## ✨ Features
- Face detection using MediaPipe Face Mesh
- Eye open / closed detection (Eye Aspect Ratio)
- Head orientation analysis (looking center vs away)
- Dynamic focus score (0–100)
- Visual focus progress bar
- Attention loss warning overlay

## 🧠 How It Works
1. Webcam captures live video
2. Facial landmarks are extracted in real time
3. Eye openness and head orientation are analyzed
4. A dynamic focus score is updated based on user behavior
5. Visual feedback and warnings are displayed on screen

## 🛠️ Tech Stack
- Python
- OpenCV
- MediaPipe
- NumPy

## ▶️ Run
```bash
python app.py
