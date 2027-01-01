"""
Snap-Fit - Task T-06: detect body keypoints in a photo with MediaPipe Pose.

How to run (inside the ml folder):
    python pose_test.py front.jpg

Output:
    - prints the 33 body points (x, y in pixels) in the terminal
    - saves output_keypoints.jpg with the points drawn on the photo

The first run downloads the pose model (about 9 MB), so internet is needed once.
"""
import os
import sys
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

MODEL_FILE = "pose_landmarker_full.task"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
             "pose_landmarker_full/float16/latest/pose_landmarker_full.task")

# 1. Download the model once
if not os.path.exists(MODEL_FILE):
    print("Downloading pose model (one time only)...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_FILE)

# 2. Read the photo
image_path = sys.argv[1] if len(sys.argv) > 1 else "front.jpg"
image = cv2.imread(image_path)
if image is None:
    print("Photo not found:", image_path)
    sys.exit(1)
h, w = image.shape[:2]

# 3. Detect the body points
options = vision.PoseLandmarkerOptions(
    base_options=mp_tasks.BaseOptions(model_asset_path=MODEL_FILE),
    running_mode=vision.RunningMode.IMAGE,
    num_poses=1,
)
rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
with vision.PoseLandmarker.create_from_options(options) as detector:
    result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))

if not result.pose_landmarks:
    print("No body detected. Use a clear photo with the full body visible.")
    sys.exit(1)

landmarks = result.pose_landmarks[0]

# 4. Print every point in pixels
points = []
for name, lm in zip(vision.PoseLandmark, landmarks):
    x, y = int(lm.x * w), int(lm.y * h)
    points.append((x, y))
    print(f"{name.name:18s} x={x:5d}  y={y:5d}  visible={lm.visibility:.2f}")

# 5. Draw the skeleton and save the result
for c in vision.PoseLandmarksConnections.POSE_LANDMARKS:
    cv2.line(image, points[c.start], points[c.end], (0, 255, 0), 3)
for p in points:
    cv2.circle(image, p, 6, (0, 0, 255), -1)
cv2.imwrite("output_keypoints.jpg", image)
print("\nDone: 33 body points found. Result saved as output_keypoints.jpg")
