import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.optimizers import Adam

from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# ==========================================
# CONFIG
# ==========================================
SELECTED_COUNTRY = "italy"   # change to "italy" if needed

BASE_DIR = "submission"
DATASET_PATH = os.path.join(BASE_DIR, "data", "dl_dataset", SELECTED_COUNTRY)

TRAIN_DIR = os.path.join(DATASET_PATH, "train")
VAL_DIR = os.path.join(DATASET_PATH, "val")

IMG_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS_PHASE1 = 10
EPOCHS_PHASE2 = 10

# ==========================================
# DATA GENERATORS
# ==========================================
print(f"\n--- Loading {SELECTED_COUNTRY.upper()} dataset ---")

train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=30,
    width_shift_range=0.15,
    height_shift_range=0.15,
    zoom_range=0.3,
    horizontal_flip=True,
    brightness_range=[0.7, 1.3]
)

val_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary',
    shuffle=True
)

val_generator = val_datagen.flow_from_directory(
    VAL_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary',
    shuffle=False
)

# ==========================================
# CLASS WEIGHTS
# ==========================================
class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(train_generator.classes),
    y=train_generator.classes
)

class_weights = dict(enumerate(class_weights))
print("Class Weights:", class_weights)

# ==========================================
# MODEL
# ==========================================
print("\n--- Building Model ---")

base_model = MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights='imagenet'
)

base_model.trainable = False

model = Sequential([
    base_model,
    GlobalAveragePooling2D(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(1, activation='sigmoid')
])

model.compile(
    optimizer=Adam(learning_rate=1e-4),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

model.summary()

# ==========================================
# PHASE 1 TRAINING (FROZEN BASE)
# ==========================================
print("\n--- Phase 1: Training Top Layers ---")

history1 = model.fit(
    train_generator,
    epochs=EPOCHS_PHASE1,
    validation_data=val_generator,
    class_weight=class_weights
)

# ==========================================
# PHASE 2 TRAINING (FINE-TUNING)
# ==========================================
print("\n--- Phase 2: Fine-tuning ---")

for layer in base_model.layers[-40:]:
    layer.trainable = True

model.compile(
    optimizer=Adam(learning_rate=1e-5),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

history2 = model.fit(
    train_generator,
    epochs=EPOCHS_PHASE2,
    validation_data=val_generator,
    class_weight=class_weights
)

# ==========================================
# EVALUATION
# ==========================================
print("\n--- Evaluating Model ---")

val_generator.reset()
pred_probs = model.predict(val_generator)
y_true = val_generator.classes

# 🔥 Threshold tuning
thresholds = np.arange(0.2, 0.8, 0.05)
best_f1 = 0
best_thresh = 0.5

for t in thresholds:
    y_pred_temp = (pred_probs > t).astype(int).flatten()
    f1 = f1_score(y_true, y_pred_temp, zero_division=0)
    if f1 > best_f1:
        best_f1 = f1
        best_thresh = t

print(f"Best Threshold: {best_thresh}")

# Final predictions
y_pred = (pred_probs > best_thresh).astype(int).flatten()

acc = accuracy_score(y_true, y_pred)
prec = precision_score(y_true, y_pred, zero_division=0)
rec = recall_score(y_true, y_pred, zero_division=0)
f1 = f1_score(y_true, y_pred, zero_division=0)

print("\n" + "="*40)
print(f" FINAL RESULTS ({SELECTED_COUNTRY.upper()}) ")
print("="*40)
print(f"Accuracy : {acc:.4f}")
print(f"Precision: {prec:.4f}")
print(f"Recall   : {rec:.4f}")
print(f"F1 Score : {f1:.4f}")
print("="*40)

# ==========================================
# SAVE MODEL
# ==========================================
model.save(f"mobilenet_{SELECTED_COUNTRY}.h5")
print(f"\nModel saved as mobilenet_{SELECTED_COUNTRY}.h5")

# ==========================================
# PLOT
# ==========================================
def plot_history(h1, h2):
    acc = h1.history['accuracy'] + h2.history['accuracy']
    val_acc = h1.history['val_accuracy'] + h2.history['val_accuracy']
    loss = h1.history['loss'] + h2.history['loss']
    val_loss = h1.history['val_loss'] + h2.history['val_loss']

    plt.figure(figsize=(12,5))

    plt.subplot(1,2,1)
    plt.plot(acc, label='Train')
    plt.plot(val_acc, label='Val')
    plt.title('Accuracy')
    plt.legend()

    plt.subplot(1,2,2)
    plt.plot(loss, label='Train')
    plt.plot(val_loss, label='Val')
    plt.title('Loss')
    plt.legend()

    plt.tight_layout()
    plt.savefig(f"training_{SELECTED_COUNTRY}.png")

plot_history(history1, history2)