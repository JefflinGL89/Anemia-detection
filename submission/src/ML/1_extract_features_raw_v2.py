import os
import cv2
import numpy as np
import pandas as pd
from scipy.stats import skew
from skimage.feature import graycomatrix, graycoprops

def get_image_path(base_dir, country, number):
    """
    Constructs the path to the palpebral.png file.
    Handles float-to-int conversion for folder names.
    """
    try:
        # Convert float number (e.g., 1.0) to integer string (e.g., "1")
        folder_name = str(int(number))
        
        # Path: submission/data/raw/<Country>/<Number>/
        folder_path = os.path.join(base_dir, country, folder_name)
        
        if not os.path.exists(folder_path):
            return None
            
        # robustly find the png file
        for file in os.listdir(folder_path):
            if "palpebral" in file.lower() and file.lower().endswith(".png"):
                return os.path.join(folder_path, file)
                
        return None
    except Exception as e:
        print(f"Error constructing path for {country} - {number}: {e}")
        return None

def extract_features(image_path):
    """
    Extracts 25 features from the image using strict masking and specific logic.
    """
    # 1. Load Image
    img = cv2.imread(image_path)
    if img is None:
        return None
        
    # 2. Strict White Masking (Exclude B>=250 & G>=250 & R>=250)
    # OpenCV loads as BGR
    B, G, R_channel = cv2.split(img)
    
    # Create mask: True where pixel is VALID (not white background)
    white_pixels = (B >= 250) & (G >= 250) & (R_channel >= 250)
    mask = ~white_pixels # Invert to get valid pixels
    
    if not np.any(mask):
        return None # Skip empty images
        
    # 3. Channel Extraction
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    
    # Extract valid pixels as 1D arrays
    R_vals = img_rgb[:,:,0][mask].astype(float)
    G_vals = img_rgb[:,:,1][mask].astype(float)
    L_vals = img_lab[:,:,0][mask].astype(float)
    A_vals = img_lab[:,:,1][mask].astype(float)
    
    EI_vals = R_vals - G_vals
    
    features = {}
    
    # --- (3) EI Distribution (4 features) ---
    features['EI_mean'] = np.mean(EI_vals)
    features['EI_std'] = np.std(EI_vals)
    features['EI_p25'] = np.percentile(EI_vals, 25)
    features['EI_p75'] = np.percentile(EI_vals, 75)
    
    # --- (4) L Distribution (4 features) ---
    features['L_mean'] = np.mean(L_vals)
    features['L_std'] = np.std(L_vals)
    features['L_p25'] = np.percentile(L_vals, 25)
    features['L_p75'] = np.percentile(L_vals, 75)
    
    # --- (5) A Distribution (4 features) ---
    features['A_mean'] = np.mean(A_vals)
    features['A_std'] = np.std(A_vals)
    features['A_p25'] = np.percentile(A_vals, 25)
    features['A_p75'] = np.percentile(A_vals, 75)
    
    # --- (6) EI Histogram (8 bins) ---
    # Range -255 to 255, 8 bins, normalized
    hist, _ = np.histogram(EI_vals, bins=8, range=(-255, 255))
    hist_norm = hist / hist.sum() if hist.sum() > 0 else np.zeros(8)
    
    for i in range(8):
        features[f'EI_bin_{i+1}'] = hist_norm[i]

    # --- (7) EI Skewness (1 feature) ---
    features['EI_skew'] = skew(EI_vals)
        
    # --- (8) Texture Features (GLCM) (4 features) ---
    # Prepare L channel image
    L_img = img_lab[:,:,0]
    
    # Find bounding box of valid pixels
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]

    # Crop L channel and Mask to the bounding box
    L_crop_full = L_img[rmin:rmax+1, cmin:cmax+1]
    mask_crop = mask[rmin:rmax+1, cmin:cmax+1]

    # Handle background pixels inside the crop:
    # Instead of setting them to 0 (which creates a sharp black edge that GLCM detects as high contrast),
    # we fill them with the mean value of the valid tissue.
    if np.any(mask_crop):
        local_mean = np.mean(L_crop_full[mask_crop])
        # Create a copy to avoid modifying original image if needed
        L_crop_processed = L_crop_full.copy()
        L_crop_processed[~mask_crop] = local_mean
    else:
        L_crop_processed = L_crop_full

    # Resize to 128x128
    L_resized = cv2.resize(L_crop_processed, (128, 128), interpolation=cv2.INTER_AREA)
    L_resized_uint8 = L_resized.astype(np.uint8)
    
    # Compute GLCM
    # distances=[1], angles=[0, 45, 90, 135] (in radians)
    angles = [0, np.pi/4, np.pi/2, 3*np.pi/4]
    glcm = graycomatrix(L_resized_uint8, distances=[1], angles=angles, 
                        levels=256, symmetric=True, normed=True)
    
    # Extract properties and average across angles
    features['contrast'] = np.mean(graycoprops(glcm, 'contrast'))
    features['homogeneity'] = np.mean(graycoprops(glcm, 'homogeneity'))
    features['energy'] = np.mean(graycoprops(glcm, 'energy'))
    features['correlation'] = np.mean(graycoprops(glcm, 'correlation'))
    
    return features

def main():
    # Define paths relative to the script execution or absolute
    BASE_DIR = "submission" 
    RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
    LABELS_FILE = os.path.join(BASE_DIR, "data", "labels.csv")
    OUTPUT_INDIA = os.path.join(BASE_DIR, "data", "features_india_raw_v2.csv")
    OUTPUT_ITALY = os.path.join(BASE_DIR, "data", "features_italy_raw_v2.csv")
    
    print("--- Starting Feature Extraction Pipeline V2 ---")
    
    # Check labels file
    if not os.path.exists(LABELS_FILE):
        print(f"CRITICAL ERROR: Labels file not found at {LABELS_FILE}")
        return
        
    df = pd.read_csv(LABELS_FILE)
    
    india_features = []
    italy_features = []
    
    print(f"Processing {len(df)} samples from labels file...")
    
    for index, row in df.iterrows():
        number = row['Number']
        country = row['Country']
        label = row['Label']
        
        # Validate Country
        if country not in ["India", "Italy"]:
            continue
            
        # Get Image Path
        img_path = get_image_path(RAW_DIR, country, number)
        
        if img_path:
            # Extract Features
            feats = extract_features(img_path)
            
            if feats:
                # Add Label
                feats['Label'] = label
                
                if country == "India":
                    india_features.append(feats)
                else:
                    italy_features.append(feats)
            else:
                print(f"Skipped {country} {number}: Extraction failed (empty mask/read error).")
        else:
            print(f"Missing Image: {country} {number}")
            
    # Save DataFrames
    print("\n--- Saving V2 Results ---")
    
    if india_features:
        df_india = pd.DataFrame(india_features)
        df_india.to_csv(OUTPUT_INDIA, index=False)
        print(f"Saved {OUTPUT_INDIA} | Total Samples: {len(df_india)}")
    else:
        print("No India samples extracted.")
        
    if italy_features:
        df_italy = pd.DataFrame(italy_features)
        df_italy.to_csv(OUTPUT_ITALY, index=False)
        print(f"Saved {OUTPUT_ITALY} | Total Samples: {len(df_italy)}")
        
    print("\nFeature extraction complete.")

if __name__ == "__main__":
    main()