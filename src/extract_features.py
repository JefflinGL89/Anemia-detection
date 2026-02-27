import os
import cv2
import pandas as pd
import numpy as np

# Paths
labels_path = "data/processed/labels.csv"
raw_base_path = "data/raw"
output_path = "data/features/features.csv"

# Load labels
df = pd.read_csv(labels_path)

feature_rows = []

def extract_masked_means(image_bgr):

    # Create mask using BGR definition of white
    mask = (image_bgr[:,:,0] < 250) | \
           (image_bgr[:,:,1] < 250) | \
           (image_bgr[:,:,2] < 250)

    # Apply mask to BGR
    filtered_bgr = image_bgr[mask]

    # Convert to LAB
    image_lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)

    # Apply same mask to LAB
    filtered_lab = image_lab[mask]

    if len(filtered_bgr) == 0:
        return None

    mean_bgr = np.mean(filtered_bgr, axis=0)
    mean_lab = np.mean(filtered_lab, axis=0)

    # Erythema Index (R - G)
    mean_ei = mean_bgr[2] - mean_bgr[1]

    return mean_bgr, mean_lab, mean_ei


for _, row in df.iterrows():

    country = row["Country"]
    number = int(row["Number"])
    label = row["Label"]

    folder_path = os.path.join(raw_base_path, country, str(number))
    # Automatically find palpebral file
    files = os.listdir(folder_path)

    palpebral_file = None
    for f in files:
        if "palpebral" in f.lower() and f.lower().endswith(".png"):
            palpebral_file = f
            break

    if palpebral_file is None:
        print("No palpebral file found in:", folder_path)
        continue

    img_path = os.path.join(folder_path, palpebral_file)
    
    image = cv2.imread(img_path)

    if image is None:
        print("Failed to load:", img_path)
        continue

    result = extract_masked_means(image)

    if result is None:
        print("No valid pixels for:", img_path)
        continue

    mean_bgr, mean_lab, mean_ei = result

    feature_rows.append({
        "Number": number,
        "Country": country,
        "Mean_B": mean_bgr[0],
        "Mean_G": mean_bgr[1],
        "Mean_R": mean_bgr[2],
        "Mean_L": mean_lab[0],
        "Mean_A": mean_lab[1],
        "Mean_B_LAB": mean_lab[2],
        "Mean_EI": mean_ei,
        "Label": label
    })


# Convert to DataFrame
features_df = pd.DataFrame(feature_rows)

# Save
features_df.to_csv(output_path, index=False)

print("Feature extraction complete.")
print("Total feature rows:", len(features_df))