import os
import cv2
import numpy as np
from skimage.feature import hog
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

# ----------------------------
# SETTINGS
# ----------------------------
IMG_SIZE = 64
DATA_PATH = "dataset_small"   # change if needed

# ----------------------------
# LOAD IMAGES
# ----------------------------
def load_images(folder):
    X, y = [], []

    for label_name in ["Cat", "Dog"]:
        path = os.path.join(folder, label_name)
        label = 0 if label_name == "Cat" else 1

        if not os.path.exists(path):
            print(f"❌ Missing folder: {path}")
            continue

        for file in os.listdir(path):
            img_path = os.path.join(path, file)

            img = cv2.imread(img_path)
            if img is None:
                continue

            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

            X.append(gray)
            y.append(label)

    print(f"✅ Loaded {len(X)} images")
    return np.array(X), np.array(y)

    X, y = load_images(DATA_PATH)
    print("X shape:", X.shape)
# ----------------------------
# HOG FEATURES
# ----------------------------
def extract_features(images):
    features = []

    for img in images:
        feat = hog(
            img,
            orientations=9,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2),
            block_norm='L2-Hys'
        )
        features.append(feat)

    return np.array(features)

# ----------------------------
# MAIN
# ----------------------------
print("Loading images...")
X, y = load_images(DATA_PATH)

print("Extracting features...")
X_features = extract_features(X)

print("Scaling features...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_features)

print("Splitting data...")
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

print("Training SVM...")
model = SVC(kernel='rbf', C=10, gamma='scale')
model.fit(X_train, y_train)

print("Evaluating...")
y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# ----------------------------
# PREDICT SINGLE IMAGE
# ----------------------------
def predict_image(path):
    img = cv2.imread(path)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    feat = extract_features([gray])
    feat = scaler.transform(feat)

    pred = model.predict(feat)[0]
    return "Dog 🐶" if pred == 1 else "Cat 🐱"

# Example:
# print(predict_image("data/test/cat.1001.jpg"))