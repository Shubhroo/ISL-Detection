import cv2
import numpy as np
import mediapipe as mp
from tensorflow.keras.models import load_model

# Load model and labels
model = load_model("gesture_model.h5")
labels = np.load("labels.npy")

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

def preprocess(hand_img):
    gray = cv2.cvtColor(hand_img, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (64, 64))
    norm = resized.reshape(1, 64, 64, 1) / 255.0
    return norm

cap = cv2.VideoCapture(0)
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=2, min_detection_confidence=0.75)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(image_rgb)

    predicted_label = "0"

    if result.multi_hand_landmarks:
        h, w, _ = frame.shape
        all_x, all_y = [], []

        for hand_landmarks in result.multi_hand_landmarks:
            for lm in hand_landmarks.landmark:
                all_x.append(int(lm.x * w))
                all_y.append(int(lm.y * h))
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        # Bounding box for 1 or 2 hands
        x_min, x_max = max(0, min(all_x) - 20), min(w, max(all_x) + 20)
        y_min, y_max = max(0, min(all_y) - 20), min(h, max(all_y) + 20)

        hand_region = frame[y_min:y_max, x_min:x_max]
        if hand_region.size > 0:
            gray = cv2.cvtColor(hand_region, cv2.COLOR_BGR2GRAY)
            resized = cv2.resize(gray, (64, 64))
            input_img = resized.reshape(1, 64, 64, 1) / 255.0

            pred = model.predict(input_img)
            confidence = np.max(pred)

            if confidence >= 0.90:
                predicted_label = labels[np.argmax(pred)]

    # Display result
    cv2.putText(frame, f"Prediction: {predicted_label}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow("MediaPipe ISL Prediction", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
