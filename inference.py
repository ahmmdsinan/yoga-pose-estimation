
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp
from keras.models import load_model

# Project directory
BASE_DIR = Path(__file__).resolve().parent

# Load trained model and pose labels
model = load_model(BASE_DIR / "model2.h5", compile=False)
labels = np.load(BASE_DIR / "labels2.npy", allow_pickle=False)

CONFIDENCE_THRESHOLD = 0.80

# Validate model and labels
if model.input_shape[-1] != 66:
    raise ValueError("Expected 66 input features.")

if model.output_shape[-1] != len(labels):
    raise ValueError("Model and labels do not match.")

# Initialize MediaPipe
mp_pose = mp.solutions.pose
drawing = mp.solutions.drawing_utils


def in_frame(landmarks):
    """Check the visibility of wrists and ankles."""
    return all(
        landmarks[i].visibility > 0.6
        for i in [15, 16, 27, 28]
    )


# Initialize webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    cap.release()
    raise RuntimeError("Unable to open webcam.")

print("Yoga Pose Estimation started.")
print("Press ESC to exit.")

try:
    with mp_pose.Pose(
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as pose:

        while True:
            ret, frame = cap.read()

            if not ret:
                print("Unable to read webcam frame.")
                break

            frame = cv2.flip(frame, 1)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = pose.process(rgb)

            message = "Make sure your full body is visible"
            color = (0, 0, 255)

            if result.pose_landmarks:

                landmarks = result.pose_landmarks.landmark

                # Draw pose skeleton
                drawing.draw_landmarks(
                    frame,
                    result.pose_landmarks,
                    mp_pose.POSE_CONNECTIONS
                )

                if in_frame(landmarks):

                    features = []
                    nose = landmarks[0]

                    # Extract 66 landmark features
                    for landmark in landmarks:
                        features.append(landmark.x - nose.x)
                        features.append(landmark.y - nose.y)

                    features = np.array(
                        features, dtype=np.float32
                    ).reshape(1, 66)

                    # Predict yoga pose
                    prediction = model.predict(
                        features, verbose=0
                    )[0]

                    index = int(np.argmax(prediction))
                    confidence = float(prediction[index])

                    if confidence >= CONFIDENCE_THRESHOLD:
                        pose_name = labels[index].title()

                        message = (
                            f"{pose_name} | {confidence:.1%}"
                        )
                        color = (0, 255, 0)

                    else:
                        message = "Uncertain pose"
                        color = (0, 165, 255)

            # Display prediction
            cv2.putText(
                frame,
                message,
                (15, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2
            )

            cv2.imshow("Yoga AI - Pose Estimation", frame)

            if cv2.waitKey(1) & 0xFF == 27:
                break

finally:
    cap.release()
    cv2.destroyAllWindows()

print("Yoga Pose Estimation stopped.")
