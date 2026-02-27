import os
import cv2
import pandas as pd
import numpy as np

# Load labels
labels_path = "data/processed/labels.csv"
df = pd.read_csv(labels_path)

# Separate one anemic and one non-anemic patient
anemic_row = df[df["Label"] == 1].iloc[0]
non_anemic_row = df[df["Label"] == 0].iloc[0]

def load_palpebral(row):
    country = row["Country"]
    number = int(row["Number"])
    
    folder_path = os.path.join("data/raw", country, str(number))
    
    # Format number as 3-digit (001, 045, etc.)
    filename = f"{number:03d}_palpebral.png"
    
    img_path = os.path.join(folder_path, filename)
    
    print("Trying to load:", img_path)
    
    image = cv2.imread(img_path)
    
    return image, img_path

# Load images
anemic_img, a_path = load_palpebral(anemic_row)
non_anemic_img, n_path = load_palpebral(non_anemic_row)

print("Anemic image path:", a_path)
print("Non-anemic image path:", n_path)

# Basic shape info
print("Anemic shape:", anemic_img.shape)
print("Non-anemic shape:", non_anemic_img.shape)

# Compute mean BGR values (OpenCV loads in BGR)
def compute_means(image_bgr):

    # Create mask using BGR image
    mask = (image_bgr[:,:,0] < 250) | \
           (image_bgr[:,:,1] < 250) | \
           (image_bgr[:,:,2] < 250)

    # Apply mask to BGR
    filtered_bgr = image_bgr[mask]

    # Convert to LAB
    image_lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)

    # Apply SAME mask to LAB
    filtered_lab = image_lab[mask]

    # Compute means
    mean_bgr = np.mean(filtered_bgr, axis=0)
    mean_lab = np.mean(filtered_lab, axis=0)

    return mean_bgr, mean_lab


print("\nMasked Means:")

a_bgr, a_lab = compute_means(anemic_img)
n_bgr, n_lab = compute_means(non_anemic_img)

print("Anemic BGR:", a_bgr)
print("Non-anemic BGR:", n_bgr)

print("\nAnemic LAB:", a_lab)
print("Non-anemic LAB:", n_lab)