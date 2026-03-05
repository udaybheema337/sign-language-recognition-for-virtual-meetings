import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import os

# Setup
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False,
                       max_num_hands=2,
                       min_detection_confidence=0.5)
mp_draw = mp.solutions.drawing_utils

# File setup
dataset_file = "dataset.csv"
if not os.path.exists(dataset_file):
    pd.DataFrame().to_csv(dataset_file, index=False)

# Extract landmarks (126 features: 21*3*2 hands with padding)
def extract_hand_landmarks(results):
    features = []
    for hand_landmarks in results.multi_hand_landmarks if results.multi_hand_landmarks else []:
        for lm in hand_landmarks.landmark:
            features.extend([lm.x, lm.y, lm.z])

    # Pad to 126 features
    while len(features) < 126:
        features.extend([0.0, 0.0, 0.0])
    return features[:126]

# Collect data
gesture_name = input("Enter gesture label: ")
max_samples = 500  # fixed samples per gesture

cap = cv2.VideoCapture(0)
print(f"🎥 Collecting {max_samples} samples for gesture '{gesture_name}'...")

all_data = []
count = 0   # sample counterSPACE

while True:
    ret, frame = cap.read()
    if not ret:
        break

    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    if results.multi_hand_landmarks:
        row = extract_hand_landmarks(results)
        row.append(gesture_name)
        all_data.append(row)
        count += 1

        # Draw landmarks
        for lm in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, lm, mp_hands.HAND_CONNECTIONS)

    # Show live count on screen
    cv2.putText(frame, f"Gesture: {gesture_name} | Count: {count}/{max_samples}",
                (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("Collecting Data", frame)

    # Stop when 300 samples are collected
    if count >= max_samples:
        print(f"✅ Collected {max_samples} samples for '{gesture_name}'")
        break

    if cv2.waitKey(1) & 0xFF == ord('q'):  # manual exit option
        break

cap.release()
cv2.destroyAllWindows()

# Save data
df = pd.DataFrame(all_data)
header = [f"f{i}" for i in range(126)] + ["label"]

if os.path.getsize(dataset_file) == 0:
    df.to_csv(dataset_file, index=False, header=header)
else:
    df.to_csv(dataset_file, mode="a", header=False, index=False)

print(f"💾 Saved {count} samples for '{gesture_name}' into {dataset_file}")
