import cv2
import mediapipe as mp

print("OpenCV version:", cv2.__version__)
print("MediaPipe version:", mp.__version__)

model_path = "models/hand_landmarker.task"

import os
print("Model exists:", os.path.exists(model_path))

if os.path.exists(model_path):
    print("Setup successful!")
else:
    print("Model file is missing.")