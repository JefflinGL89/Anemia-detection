import os
import cv2
import numpy as np
import pandas as pd

def gray_world(image):
    """
    Applies Gray World color constancy.
    Balances R, G, B channels so their averages are equal.
    """
    img = image.astype(np.float32)

    avg_b = np.mean(img[:, :, 0])
    avg_g = np.mean(img[:, :, 1])
    avg_r = np.mean(img[:, :, 2])

    avg_gray = (avg_b + avg_g + avg_r) / 3

    scale_b = avg_gray / (avg_b + 1e-6)
    scale_g = avg_gray / (avg_g + 1e-6)
    scale_r = avg_gray / (avg_r + 1e-6)

    img[:, :, 0] *= scale_b
    img[:, :, 1] *= scale_g
    img[:, :, 2] *= scale_r

    img = np.clip(img, 0, 255)
    return img.astype(np.uint8)


def apply_clahe_lab(image):
    """
    Applies CLAHE to L channel in LAB space.
    """
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    L, A, B = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    L_clahe = clahe.apply(L)

    lab_clahe = cv2.merge((L_clahe, A, B))
    return cv2.cvtColor(lab_clahe, cv2.COLOR_LAB2BGR)


def preprocess_dataset(labels_csv):
    df = pd.read_csv(labels_csv)

    for _, row in df.iterrows():

        number = str(int(row["Number"]))
        country = row["Country"]

        raw_dir = os.path.join("data", "raw", country, number)
        save_dir = os.path.join("data", "preprocessed", country, number)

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

                # Step 2: CLAHE on L channel
                img_final = apply_clahe_lab(img_gw)

                save_path = os.path.join(save_dir, f)
                cv2.imwrite(save_path, img_final)

    print("Preprocessing complete. Images saved to data/preprocessed/")


if __name__ == "__main__":

    LABELS_CSV = "data/processed/labels.csv"
    preprocess_dataset(LABELS_CSV)