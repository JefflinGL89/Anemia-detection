import os
import cv2
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


# ==========================================================
# FEATURE EXTRACTION
# ==========================================================

def extract_features_from_image(image_path):
    """
    Extract distribution + histogram features from palpebral image.
    Uses consistent white masking logic (BGR threshold).
    """

    image_bgr = cv2.imread(image_path)

    if image_bgr is None:
        return None

    # -----------------------------
    # White background mask (consistent with previous pipeline)
    # -----------------------------
    mask = (
        (image_bgr[:, :, 0] < 250) |
        (image_bgr[:, :, 1] < 250) |
        (image_bgr[:, :, 2] < 250)
    )

    if not np.any(mask):
        return None

    # -----------------------------
    # Extract BGR masked pixels
    # -----------------------------
    filtered_bgr = image_bgr[mask]

    # Compute EI = R - G
    EI_pixels = filtered_bgr[:, 2].astype(float) - filtered_bgr[:, 1].astype(float)

    # Convert to LAB
    image_lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    filtered_lab = image_lab[mask]

    L_pixels = filtered_lab[:, 0].astype(float)

    # =====================================================
    # DISTRIBUTION FEATURES
    # =====================================================
    features = {
        "EI_mean": np.mean(EI_pixels),
        "EI_std": np.std(EI_pixels),
        "EI_p25": np.percentile(EI_pixels, 25),
        "EI_p75": np.percentile(EI_pixels, 75),

        "L_mean": np.mean(L_pixels),
        "L_std": np.std(L_pixels),
        "L_p25": np.percentile(L_pixels, 25),
        "L_p75": np.percentile(L_pixels, 75),
    }

    # =====================================================
    # HISTOGRAM FEATURES (Fixed Range)
    # =====================================================
    # Fixed EI range ensures consistent bins across images
    hist_counts, _ = np.histogram(EI_pixels, bins=5, range=(-255, 255))

    hist_normalized = hist_counts / hist_counts.sum()

    for i in range(5):
        features[f"EI_bin_{i+1}"] = hist_normalized[i]

    return features


# ==========================================================
# DATASET BUILDER
# ==========================================================

def build_feature_dataset(labels_csv_path, raw_data_dir, output_csv_path):

    print("Starting feature extraction...")

    df_labels = pd.read_csv(labels_csv_path)

    feature_rows = []

    for _, row in df_labels.iterrows():

        number = int(row["Number"])
        country = row["Country"]
        label = row["Label"]

        folder_path = os.path.join(raw_data_dir, country, str(number))

        if not os.path.exists(folder_path):
            continue

        # Dynamically find palpebral file
        files = os.listdir(folder_path)
        palpebral_file = None

        for f in files:
            if "palpebral" in f.lower() and f.lower().endswith(".png"):
                palpebral_file = f
                break

        if palpebral_file is None:
            continue

        img_path = os.path.join(folder_path, palpebral_file)

        features = extract_features_from_image(img_path)

        if features is not None:
            features["Label"] = label
            feature_rows.append(features)

    df_features = pd.DataFrame(feature_rows)

    os.makedirs(os.path.dirname(output_csv_path), exist_ok=True)
    df_features.to_csv(output_csv_path, index=False)

    print(f"Feature extraction complete. Saved to {output_csv_path}")
    print(f"Total samples: {len(df_features)}\n")


# ==========================================================
# MODEL TRAINING WITH 5-FOLD CV
# ==========================================================

def train_and_evaluate(features_csv_path):

    print("=" * 50)
    print(" LOGISTIC REGRESSION WITH 5-FOLD CV ")
    print("=" * 50)

    df = pd.read_csv(features_csv_path)

    X = df.drop(columns=["Label"]).values
    y = df["Label"].values

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    model = LogisticRegression(
        penalty="l2",
        max_iter=2000,
        random_state=42
    )

    accuracies = []
    precisions = []
    recalls = []
    f1_scores = []

    fold = 1

    for train_idx, test_idx in skf.split(X, y):

        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        # Scaling inside fold (no leakage)
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)

        accuracies.append(acc)
        precisions.append(prec)
        recalls.append(rec)
        f1_scores.append(f1)

        print(f"Fold {fold} Accuracy: {acc:.4f}")
        fold += 1

    print("\n--- Final 5-Fold CV Results ---")
    print(f"Mean Accuracy:  {np.mean(accuracies):.4f}")
    print(f"Std Accuracy:   {np.std(accuracies):.4f}")
    print(f"Mean Precision: {np.mean(precisions):.4f}")
    print(f"Mean Recall:    {np.mean(recalls):.4f}")
    print(f"Mean F1-Score:  {np.mean(f1_scores):.4f}")
    print("=" * 50 + "\n")


# ==========================================================
# MAIN
# ==========================================================

if __name__ == "__main__":

    LABELS_CSV = "data/processed/labels.csv"
    RAW_DATA_DIR = "data/raw"
    FEATURES_CSV = "data/features/features_stage1.csv"

    build_feature_dataset(LABELS_CSV, RAW_DATA_DIR, FEATURES_CSV)

    train_and_evaluate(FEATURES_CSV)