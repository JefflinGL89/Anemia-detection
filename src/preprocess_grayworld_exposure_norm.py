import os
import cv2
import numpy as np
import pandas as pd

TARGET_L_MEAN = 60.0  # global target brightness

def gray_world(image):
    """
    Gray World color constancy.
    """
    img = image.astype(np.float32)

    avg_b = np.mean(img[:, :, 0])
    avg_g = np.mean(img[:, :, 1])
    avg_r = np.mean(img[:, :, 2])

    avg_gray = (avg_b + avg_g + avg_r) / 3.0

    scale_b = avg_gray / (avg_b + 1e-6)
    scale_g = avg_gray / (avg_g + 1e-6)
    scale_r = avg_gray / (avg_r + 1e-6)

    img[:, :, 0] *= scale_b
    img[:, :, 1] *= scale_g
    img[:, :, 2] *= scale_r

    img = np.clip(img, 0, 255)
    return img.astype(np.uint8)


def normalize_l_channel(image):
    """
    Normalize global brightness so mean L equals TARGET_L_MEAN.
    """
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    L, A, B = cv2.split(lab)

    L = L.astype(np.float32)

    current_mean = np.mean(L)
    scale = TARGET_L_MEAN / (current_mean + 1e-6)

    L_scaled = L * scale
    L_scaled = np.clip(L_scaled, 0, 255)

    lab_scaled = cv2.merge((L_scaled.astype(np.uint8), A, B))
    return cv2.cvtColor(lab_scaled, cv2.COLOR_LAB2BGR)


def preprocess_dataset(labels_csv):

    df = pd.read_csv(labels_csv)

    for _, row in df.iterrows():

        number = str(int(row["Number"]))
        country = row["Country"]

        raw_dir = os.path.join("data", "raw", country, number)
        save_dir = os.path.join("data", "preprocessed_v2", country, number)

        if not os.path.exists(raw_dir):
            continue

        os.makedirs(save_dir, exist_ok=True)

        for f in os.listdir(raw_dir):

            if "palpebral" in f.lower() and f.lower().endswith(".png"):

                img_path = os.path.join(raw_dir, f)
                img = cv2.imread(img_path)

                if img is None:
                    continue

                # Step 1: Gray World
                img_gw = gray_world(img)

                # Step 2: Global Exposure Normalization
                img_final = normalize_l_channel(img_gw)

                save_path = os.path.join(save_dir, f)
                cv2.imwrite(save_path, img_final)

    print("Preprocessing complete.")
    print("Images saved to data/preprocessed_v2/")


if __name__ == "__main__":

    LABELS_CSV = "data/processed/labels.csv"
    preprocess_dataset(LABELS_CSV)