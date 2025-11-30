import os
import cv2
import pickle
import numpy as np
import mediapipe as mp
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# ----------------------------
# Dataset Setup
# ----------------------------
DATASET_DIR = "dataset"
CLASS_NAMES = ["draw", "change_color", "erase", "terminate"]

# ----------------------------
# Mediapipe Setup
# ----------------------------
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=True,
    max_num_hands=1,
    min_detection_confidence=0.5
)

def extract_landmarks(hand):
    """Extracts 63 values (x, y, z for each of the 21 landmarks)."""
    lm = []
    for pt in hand.landmark:
        lm.extend([pt.x, pt.y, pt.z])
    return lm

def process_image(path):
    """Load image → detect hand → extract landmarks."""
    img = cv2.imread(path)
    if img is None:
        return None

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if not result.multi_hand_landmarks:
        return None

    return extract_landmarks(result.multi_hand_landmarks[0])

# ----------------------------
# Load Dataset + Extract Features
# ----------------------------
X = []
y = []

print("\nExtracting landmarks from dataset...\n")

for label_index, class_name in enumerate(CLASS_NAMES):
    folder = os.path.join(DATASET_DIR, class_name)
    image_files = os.listdir(folder)

    print(f"[{class_name}] {len(image_files)} images")

    for img_name in image_files:
        img_path = os.path.join(folder, img_name)

        features = process_image(img_path)
        if features is not None:
            X.append(features)
            y.append(label_index)

X = np.array(X)
y = np.array(y)

print(f"\nTotal samples extracted: {len(X)}")
print("Training classifier...\n")

# ----------------------------
# Train Classifier (KNN)
# ----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

clf = KNeighborsClassifier(n_neighbors=5)
clf.fit(X_train, y_train)

# ----------------------------
# Evaluate Accuracy
# ----------------------------
pred = clf.predict(X_test)
acc = accuracy_score(y_test, pred)

print(f"Validation Accuracy: {acc*100:.2f}%")

# ----------------------------
# Save Model
# ----------------------------
with open("model.pkl", "wb") as f:
    pickle.dump(clf, f)

print("\nmodel.pkl has been saved successfully!")
