import os
import numpy as np
import tensorflow as tf

from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing import image

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import confusion_matrix, precision_recall_curve

import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# CONFIG
# ==========================================
SELECTED_COUNTRY = "india"

BASE_DIR = "submission"
DATASET_PATH = os.path.join(BASE_DIR, "data", "dl_dataset", SELECTED_COUNTRY)

TRAIN_DIR = os.path.join(DATASET_PATH, "train")
VAL_DIR = os.path.join(DATASET_PATH, "val")

IMG_SIZE = (224, 224)

# ==========================================
# LOAD MODEL (FEATURE EXTRACTOR)
# ==========================================
print("\n--- Loading MobileNet Feature Extractor ---")

base_model = MobileNetV2(
    weights='imagenet',
    include_top=False,
    pooling='avg',
    input_shape=(224, 224, 3)
)

# ==========================================
# FEATURE EXTRACTION FUNCTION
# ==========================================
def extract_features(folder):
    features = []
    labels = []

    class_map = {"non_anemic": 0, "anemic": 1}

    for class_name in ["non_anemic", "anemic"]:
        class_path = os.path.join(folder, class_name)

        for file in os.listdir(class_path):
            img_path = os.path.join(class_path, file)

            try:
                img = image.load_img(img_path, target_size=IMG_SIZE)
                img_array = image.img_to_array(img)
                img_array = np.expand_dims(img_array, axis=0)
                img_array = preprocess_input(img_array)

                feature = base_model.predict(img_array, verbose=0)
                features.append(feature.flatten())
                labels.append(class_map[class_name])

            except:
                continue

    return np.array(features), np.array(labels)

# ==========================================
# EXTRACT FEATURES
# ==========================================
print("\n--- Extracting TRAIN features ---")
X_train, y_train = extract_features(TRAIN_DIR)

print("\n--- Extracting VAL features ---")
X_val, y_val = extract_features(VAL_DIR)

print(f"Train shape: {X_train.shape}")
print(f"Val shape: {X_val.shape}")

# ==========================================
# TRAIN ML MODEL
# ==========================================
print("\n--- Training Logistic Regression ---")

clf = LogisticRegression(max_iter=1000)
clf.fit(X_train, y_train)

# ==========================================
# EVALUATE
# ==========================================
print("\n--- Evaluating ---")

y_pred = clf.predict(X_val)

acc = accuracy_score(y_val, y_pred)
prec = precision_score(y_val, y_pred, zero_division=0)
rec = recall_score(y_val, y_pred, zero_division=0)
f1 = f1_score(y_val, y_pred, zero_division=0)

print("\n" + "="*40)
print(f" HYBRID RESULTS ({SELECTED_COUNTRY.upper()}) ")
print("="*40)
print(f"Accuracy : {acc:.4f}")
print(f"Precision: {prec:.4f}")
print(f"Recall   : {rec:.4f}")
print(f"F1 Score : {f1:.4f}")
print("="*40)

# ==========================================
# CONFUSION MATRIX
# ==========================================
cm = confusion_matrix(y_val, y_pred)

plt.figure(figsize=(5,5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Non-Anemic', 'Anemic'],
            yticklabels=['Non-Anemic', 'Anemic'])

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title(f"Confusion Matrix ({SELECTED_COUNTRY.upper()})")

plt.tight_layout()
plt.savefig(f"hybrid_confusion_matrix_{SELECTED_COUNTRY}.png")
plt.show()

# ==========================================
# PRECISION-RECALL CURVE
# ==========================================
y_probs = clf.predict_proba(X_val)[:, 1]

precision_vals, recall_vals, _ = precision_recall_curve(y_val, y_probs)

plt.figure(figsize=(6,5))
plt.plot(recall_vals, precision_vals)

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title(f"Precision-Recall Curve ({SELECTED_COUNTRY.upper()})")

plt.grid()
plt.tight_layout()
plt.savefig(f"hybrid_pr_curve_{SELECTED_COUNTRY}.png")
plt.show()