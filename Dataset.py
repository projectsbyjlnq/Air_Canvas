import cv2
import os
import mediapipe as mp

# -------------------------
# Configuration
# -------------------------
CLASS_NAMES = ["draw", "change_color", "erase", "terminate"]
MAX_IMAGES = 20  # max images per class
DATASET_DIR = "dataset"

# Create folders
for cls in CLASS_NAMES:
    os.makedirs(os.path.join(DATASET_DIR, cls), exist_ok=True)

# Mediapipe setup
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    model_complexity=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

# Video capture
cap = cv2.VideoCapture(0)

current_class_index = 0
current_class = CLASS_NAMES[current_class_index]

print("Controls:")
print("1 q= draw")
print("2 = change_color")
print("3 = erase")
print("4 = terminate")
print("Press Q to capture images")
print("ESC to exit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    # Draw hand landmarks if detected
    if result.multi_hand_landmarks:
        for handLms in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, handLms, mp_hands.HAND_CONNECTIONS)

    # Count images in current folder
    folder_path = os.path.join(DATASET_DIR, current_class)
    img_count = len(os.listdir(folder_path))

    # Display class + count
    cv2.putText(frame, f"Class: {current_class} ({img_count}/{MAX_IMAGES})",
                (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("Hand Dataset Capture", frame)

    key = cv2.waitKey(1)

    # Quit program
    if key == 27:  # ESC
        break

    # Class selector keys
    if key in [ord('1'), ord('2'), ord('3'), ord('4')]:
        current_class_index = int(chr(key)) - 1
        current_class = CLASS_NAMES[current_class_index]
        print(f"Switched to: {current_class}")

    # Capture image when pressing 'Q'
    if key == ord('q') and img_count < MAX_IMAGES:
        save_path = os.path.join(folder_path, f"{img_count}.jpg")
        cv2.imwrite(save_path, frame)
        print(f"Saved: {save_path}")

        # Update count after saving
        img_count += 1

cap.release()
cv2.destroyAllWindows()
