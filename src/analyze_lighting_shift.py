import os
import cv2
import numpy as np
import pandas as pd

def analyze_dataset(labels_csv):

    df_labels = pd.read_csv(labels_csv)

    results = []

    for _, row in df_labels.iterrows():

        number = str(int(row["Number"]))
        country = row["Country"]

        dir_path = os.path.join("data", "raw", country, number)

        if not os.path.exists(dir_path):
            continue

        # Find palpebral file
        palpebral_file = None
        for f in os.listdir(dir_path):
            if "palpebral" in f.lower() and f.lower().endswith(".png"):
                palpebral_file = os.path.join(dir_path, f)
                break

        if palpebral_file is None:
            continue

        image = cv2.imread(palpebral_file)
        if image is None:
            continue

        # White mask (same as pipeline)
        mask = (
            (image[:, :, 0] < 250) |
            (image[:, :, 1] < 250) |
            (image[:, :, 2] < 250)
        )

        if not np.any(mask):
            continue

        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image_lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)

        R = image_rgb[:, :, 0][mask].astype(float)
        G = image_rgb[:, :, 1][mask].astype(float)
        B = image_rgb[:, :, 2][mask].astype(float)
        L = image_lab[:, :, 0][mask].astype(float)

        EI = R - G

        result = {
            "Country": country,
            "Mean_L": np.mean(L),
            "Std_L": np.std(L),
            "Mean_R": np.mean(R),
            "Mean_G": np.mean(G),
            "Mean_B": np.mean(B),
            "Mean_EI": np.mean(EI),
            "R_G_ratio": np.mean(R / (G + 1e-6)),
            "R_B_ratio": np.mean(R / (B + 1e-6)),
            "Bright_pixels_pct": np.mean(L > 200),
            "Dark_pixels_pct": np.mean(L < 50),
        }

        results.append(result)

    df_results = pd.DataFrame(results)

    print("\n===== COUNTRY COMPARISON =====\n")

    grouped = df_results.groupby("Country").mean()

    print(grouped)

    print("\n===== STANDARD DEVIATIONS =====\n")
    print(df_results.groupby("Country").std())

    return df_results


if __name__ == "__main__":

    LABELS_CSV = "data/processed/labels.csv"

    analyze_dataset(LABELS_CSV)