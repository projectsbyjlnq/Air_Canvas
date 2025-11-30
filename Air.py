import cv2
import mediapipe as mp
import numpy as np
import pickle

# -----------------------------
# Load Your Gesture Classifier
# -----------------------------
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

CLASS_NAMES = ["draw", "change_color", "erase", "terminate"]

# -----------------------------
# Mediapipe Hands
# -----------------------------
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

# -----------------------------
# Canvas + Drawing Setup
# -----------------------------
canvas = np.zeros((720, 1280, 3), dtype=np.uint8)
current_color = (0, 0, 255)  # start with red
last_point = None
is_drawing = False

# Color cycle list
color_list = [
    (0, 0, 255),    # red
    (0, 255, 0),    # green
    (255, 0, 0),    # blue
    (0, 255, 255),  # yellow
    (255, 0, 255),  # magenta
    (255, 255, 255) # white
]
color_index = 0

# Eraser settings
ERASER_SIZE = 40

# -----------------------------
# Helper: Extract Hand Features
# -----------------------------
def extract_landmarks(hand):
    """
    Extracts 63 values (21 landmarks * XYZ)
    Normalized for model prediction.
    """
    lm = []
    for point in hand.landmark:
        lm.append(point.x)
        lm.append(point.y)
        lm.append(point.z)
    return np.array(lm).reshape(1, -1)

# -----------------------------
# Main
# -----------------------------
cap = cv2.VideoCapture(0)
cap.set(3, 1280)
cap.set(4, 720)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    gesture = None
    index_finger = None

    # -----------------------------
    # Detect Hands
    # -----------------------------
    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:

            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Extract fingertip
            h, w, _ = frame.shape
            x = int(hand_landmarks.landmark[8].x * w)
            y = int(hand_landmarks.landmark[8].y * h)
            index_finger = (x, y)

            # Predict gesture
            features = extract_landmarks(hand_landmarks)
            pred = model.predict(features)[0]
            gesture = CLASS_NAMES[pred]

            cv2.putText(frame, f"Gesture: {gesture}", (10, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)

    # -----------------------------
    # Perform Gesture Actions
    # -----------------------------
    if gesture == "terminate":
        break

    if index_finger is not None:

        # DRAW MODE
        if gesture == "draw":
            if last_point is None:
                last_point = index_finger
            cv2.line(canvas, last_point, index_finger, current_color, 8)
            last_point = index_finger

        # CHANGE COLOR
        elif gesture == "change_color":
            color_index = (color_index + 1) % len(color_list)
            current_color = color_list[color_index]
            cv2.putText(frame, "COLOR CHANGED", (10, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, current_color, 3)
            last_point = None

        # ERASE MODE
        elif gesture == "erase":
            cv2.circle(canvas, index_finger, ERASER_SIZE, (0, 0, 0), -1)
            last_point = None

        # No gesture
        else:
            last_point = None

    else:
        last_point = None

    # -----------------------------
    # Merge canvas with video
    # -----------------------------
    combined = cv2.addWeighted(frame, 0.7, canvas, 1, 0)

    cv2.imshow("Air Canvas", combined)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC to quit
        break

cap.release()
cv2.destroyAllWindows()
