import os
import cv2
import numpy as np
import pandas as pd

from skimage.feature import graycomatrix, graycoprops
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


# ==========================================================
# FEATURE EXTRACTION
# ==========================================================

def extract_features(image_path):

    image_bgr = cv2.imread(image_path)
    if image_bgr is None:
        return None

    # -------------------------
    # STRICT WHITE MASK
    # -------------------------
    mask = (
        (image_bgr[:, :, 0] < 250) |
        (image_bgr[:, :, 1] < 250) |
        (image_bgr[:, :, 2] < 250)
    )

    if not np.any(mask):
        return None

    # Convert to RGB and LAB
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    image_lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)

    R = image_rgb[:, :, 0].astype(float)
    G = image_rgb[:, :, 1].astype(float)
    L = image_lab[:, :, 0].astype(float)

    # Masked pixels
    R_masked = R[mask]
    G_masked = G[mask]
    L_masked = L[mask]

    EI_masked = R_masked - G_masked

    # =====================================================
    # DISTRIBUTION FEATURES (8)
    # =====================================================
    features = {
        "EI_mean": np.mean(EI_masked),
        "EI_std": np.std(EI_masked),
        "EI_p25": np.percentile(EI_masked, 25),
        "EI_p75": np.percentile(EI_masked, 75),

        "L_mean": np.mean(L_masked),
        "L_std": np.std(L_masked),
        "L_p25": np.percentile(L_masked, 25),
        "L_p75": np.percentile(L_masked, 75),
    }

    # =====================================================
    # HISTOGRAM FEATURES (5 bins, fixed range)
    # =====================================================
    hist_counts, _ = np.histogram(EI_masked, bins=5, range=(-255, 255))

    if hist_counts.sum() > 0:
        hist_norm = hist_counts / hist_counts.sum()
    else:
        hist_norm = np.zeros(5)

    for i in range(5):
        features[f"EI_bin_{i+1}"] = hist_norm[i]

    # =====================================================
    # TEXTURE FEATURES (GLCM)
    # =====================================================

    # 1️⃣ Find bounding box of mask
    ys, xs = np.where(mask)

    min_y, max_y = ys.min(), ys.max()
    min_x, max_x = xs.min(), xs.max()

    # 2️⃣ Crop L channel to tissue region
    L_crop = L[min_y:max_y+1, min_x:max_x+1].astype(np.uint8)

    # 3️⃣ Resize for stability (important)
    L_crop = cv2.resize(L_crop, (128, 128))

    # 4️⃣ Compute GLCM (multi-angle)
    glcm = graycomatrix(
        L_crop,
        distances=[1],
        angles=[0, np.pi/4, np.pi/2, 3*np.pi/4],
        levels=256,
        symmetric=True,
        normed=True
    )

    # 5️⃣ Extract and average properties across angles
    contrast = graycoprops(glcm, 'contrast').mean()
    homogeneity = graycoprops(glcm, 'homogeneity').mean()
    energy = graycoprops(glcm, 'energy').mean()
    correlation = graycoprops(glcm, 'correlation').mean()

    features["contrast"] = contrast
    features["homogeneity"] = homogeneity
    features["energy"] = energy
    features["correlation"] = correlation

    return features


# ==========================================================
# BUILD DATASET
# ==========================================================

def build_dataset(labels_csv, output_csv):

    print("Starting Stage 2 Feature Extraction...")

    df_labels = pd.read_csv(labels_csv)
    feature_rows = []

    for _, row in df_labels.iterrows():

        number = str(int(row["Number"]))
        country = row["Country"]
        label = row["Label"]

        dir_path = os.path.join("data", "preprocessed_v2", country, number)

        if not os.path.exists(dir_path):
            continue

        # Find palpebral PNG
        palpebral_file = None
        for f in os.listdir(dir_path):
            if "palpebral" in f.lower() and f.lower().endswith(".png"):
                palpebral_file = os.path.join(dir_path, f)
                break

        if palpebral_file is None:
            continue

        features = extract_features(palpebral_file)

        if features is not None:
            features["Label"] = label
            features["Country"] = country
            feature_rows.append(features)

    df_features = pd.DataFrame(feature_rows)

    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    df_features.to_csv(output_csv, index=False)

    print(f"Feature extraction complete.")
    print(f"Saved to {output_csv}")
    print(f"Total samples: {len(df_features)}\n")


# ==========================================================
# MODEL TRAINING
# ==========================================================

def run_ml_pipeline(features_csv):

    print("=" * 60)
    print(" STAGE 2 MODEL EVALUATION (5-FOLD STRATIFIED CV) ")
    print("=" * 60)

    df = pd.read_csv(features_csv)

    X = df.drop(columns=["Label", "Country"]).values
    y = df["Label"].values

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42)
    }

    for model_name, model in models.items():

        print(f"\nEvaluating {model_name}...")

        acc_list, prec_list, rec_list, f1_list = [], [], [], []

        for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), 1):

            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]

            if model_name == "Logistic Regression":
                scaler = StandardScaler()
                X_train = scaler.fit_transform(X_train)
                X_test = scaler.transform(X_test)

            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

            acc_list.append(accuracy_score(y_test, y_pred))
            prec_list.append(precision_score(y_test, y_pred, zero_division=0))
            rec_list.append(recall_score(y_test, y_pred, zero_division=0))
            f1_list.append(f1_score(y_test, y_pred, zero_division=0))

        print(f"Mean Accuracy:  {np.mean(acc_list):.4f}")
        print(f"Std Accuracy:   {np.std(acc_list):.4f}")
        print(f"Mean Precision: {np.mean(prec_list):.4f}")
        print(f"Mean Recall:    {np.mean(rec_list):.4f}")
        print(f"Mean F1:        {np.mean(f1_list):.4f}")
        print("-" * 40)

# ==========================================================
# CROSS-COUNTRY VALIDATION
# ==========================================================

def cross_country_validation(features_csv):

    print("\n" + "=" * 60)
    print(" CROSS-COUNTRY VALIDATION ")
    print("=" * 60)

    df = pd.read_csv(features_csv)

    # IMPORTANT: we need Country column for this
    # If your features file doesn't contain it, we must rebuild features to include it.
    if "Country" not in df.columns:
        print("ERROR: 'Country' column missing in features file.")
        print("You must modify build_dataset() to store Country as well.")
        return

    X_cols = [col for col in df.columns if col not in ["Label", "Country"]]

    # -------------------------------
    # Experiment A: Train Italy → Test India
    # -------------------------------
    train_df = df[df["Country"] == "Italy"]
    test_df  = df[df["Country"] == "India"]

    X_train = train_df[X_cols].values
    y_train = train_df["Label"].values
    X_test  = test_df[X_cols].values
    y_test  = test_df["Label"].values

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)

    rf = RandomForestClassifier(n_estimators=200, random_state=42)
    rf.fit(X_train_scaled, y_train)
    y_pred = rf.predict(X_test_scaled)

    print("\nTrain Italy → Test India (Random Forest)")
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("Precision:", precision_score(y_test, y_pred, zero_division=0))
    print("Recall:", recall_score(y_test, y_pred, zero_division=0))
    print("F1:", f1_score(y_test, y_pred, zero_division=0))

    # -------------------------------
    # Experiment B: Train India → Test Italy
    # -------------------------------
    train_df = df[df["Country"] == "India"]
    test_df  = df[df["Country"] == "Italy"]

    X_train = train_df[X_cols].values
    y_train = train_df["Label"].values
    X_test  = test_df[X_cols].values
    y_test  = test_df["Label"].values

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)

    rf = RandomForestClassifier(n_estimators=200, random_state=42)
    rf.fit(X_train_scaled, y_train)
    y_pred = rf.predict(X_test_scaled)

    print("\nTrain India → Test Italy (Random Forest)")
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("Precision:", precision_score(y_test, y_pred, zero_division=0))
    print("Recall:", recall_score(y_test, y_pred, zero_division=0))
    print("F1:", f1_score(y_test, y_pred, zero_division=0))

# ==========================================================
# MAIN
# ==========================================================

if __name__ == "__main__":

    LABELS_CSV = "data/processed/labels.csv"
    FEATURES_CSV = "data/features/features_stage2_preprocessed_v2.csv"

    build_dataset(LABELS_CSV, FEATURES_CSV)

    run_ml_pipeline(FEATURES_CSV)
    
    cross_country_validation(FEATURES_CSV)