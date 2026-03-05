import joblib
import cv2
import mediapipe as mp
import numpy as np
import pyttsx3   # ✅ For text-to-speech
import time      # ✅ For cooldown timing
import threading  # ✅ To avoid blocking speech

# ✅ Load the trained model
model = joblib.load("sign_model.pkl")   # <-- fix filename here

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.7)
mp_drawing = mp.solutions.drawing_utils

# ✅ Buffers for building sentence
current_word = ""
sentence = ""
last_prediction = ""
stability_counter = 0
STABILITY_THRESHOLD = 7  # to avoid flickering predictions

# ✅ Cooldown setup
last_prediction_time = 0
cooldown = 2.0   # seconds


# ✅ Function to speak (non-blocking)q
def speak_text(text):
    def run_speech():
        engine = pyttsx3.init()
        engine.setProperty('rate', 150)
        engine.say(text)
        engine.runAndWait()
        engine.stop()
    threading.Thread(target=run_speech, daemon=True).start()


cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    

    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(image)
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    if results.multi_hand_landmarks:
        features = []
        for hand_landmarks in results.multi_hand_landmarks:
            for lm in hand_landmarks.landmark:
                features.extend([lm.x, lm.y, lm.z])
        # ✅ Pad to 126 features
        while len(features) < 126:
            features.append(0.0)

        prediction = model.predict([features])[0]

        # ✅ Stability check (avoid flicker)
        if prediction == last_prediction:
            stability_counter += 1
        else:
            stability_counter = 0
        last_prediction = prediction

        # ✅ Apply 1.5 sec cooldown
        current_time = time.time()
        if stability_counter > STABILITY_THRESHOLD and (current_time - last_prediction_time > cooldown):
            stability_counter = 0
            last_prediction_time = current_time  # update time

            if prediction == "SPACE":   # Space = word complete
                sentence += current_word + " "
                current_word = ""

            elif prediction == "OK":    # OK = speak sentence
                sentence += current_word
                current_word = ""
                if sentence.strip():
                    print(f"🗣 Speaking: {sentence}")
                    speak_text(sentence)  # ✅ Non-blocking speech
                sentence = ""  # reset after speaking

            elif prediction == "DEL":   # ✅ Backspace / delete last letter
                if len(current_word) > 0:
                    current_word = current_word[:-1]

            else:
                current_word += prediction  # build letters into word

        cv2.putText(image, f"Letter: {prediction}", (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(image, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    # ✅ Show current word + sentence
    cv2.putText(image, f"Word: {current_word}", (50, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
    cv2.putText(image, f"Sentence: {sentence}", (50, 150),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    cv2.imshow("Sign Language Recognition", image)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
