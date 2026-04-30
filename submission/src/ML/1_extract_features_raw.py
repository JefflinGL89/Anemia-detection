import os
import cv2
import numpy as np
import pandas as pd
from skimage.feature import graycomatrix, graycoprops

def get_image_path(base_dir, country, number):
    """
    Constructs the path to the palpebral.png file.
    Note: 'Number' in CSV is float, but folder names are likely integers/strings.
    """
    try:
        # Convert float number (e.g., 1.0) to integer string (e.g., "1")
        folder_name = str(int(number))
        
        # Path structure: submission/data/raw/<Country>/<Number>/palpebral.png
        # We search for any file containing 'palpebral' and ending in '.png'
        # inside the specific folder to be robust.
        folder_path = os.path.join(base_dir, country, folder_name)
        
        if not os.path.exists(folder_path):
            return None
            
        for file in os.listdir(folder_path):
            if "palpebral" in file.lower() and file.lower().endswith(".png"):
                return os.path.join(folder_path, file)
                
        return None
    except Exception as e:
        print(f"Error constructing path for {country} - {number}: {e}")
        return None

def extract_features(image_path):
    """
    Extracts 18 features from the given image path using strict masking
    and specific logic for EI, L, GLCM, and Vessel Sharpness.
    """
    # 1. Load Image
    img = cv2.imread(image_path)
    if img is None:
        return None
        
    # 2. Strict White Masking (Exclude B>=250 & G>=250 & R>=250)
    # Note: OpenCV loads as BGR
    B, G, R_channel = cv2.split(img)
    
    # Create mask: True where pixel is VALID (not white background)
    # The requirement is to exclude pixels where ALL channels are >= 250
    white_pixels = (B >= 250) & (G >= 250) & (R_channel >= 250)
    mask = ~white_pixels # Invert to get valid pixels
    
    if not np.any(mask):
        return None # Skip empty images
        
    # 3. Channel Extraction
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    
    R_vals = img_rgb[:,:,0][mask].astype(float)
    G_vals = img_rgb[:,:,1][mask].astype(float)
    L_vals = img_lab[:,:,0][mask].astype(float)
    
    EI_vals = R_vals - G_vals
    
    features = {}
    
    # --- (1) EI Distribution (4 features) ---
    features['EI_mean'] = np.mean(EI_vals)
    features['EI_std'] = np.std(EI_vals)
    features['EI_p25'] = np.percentile(EI_vals, 25)
    features['EI_p75'] = np.percentile(EI_vals, 75)
    
    # --- (2) L Distribution (4 features) ---
    features['L_mean'] = np.mean(L_vals)
    features['L_std'] = np.std(L_vals)
    features['L_p25'] = np.percentile(L_vals, 25)
    features['L_p75'] = np.percentile(L_vals, 75)
    
    # --- (3) EI Histogram (5 bins) ---
    # Range -255 to 255, 5 bins, normalized
    hist, _ = np.histogram(EI_vals, bins=5, range=(-255, 255))
    hist_norm = hist / hist.sum() if hist.sum() > 0 else np.zeros(5)
    
    for i in range(5):
        features[f'EI_bin_{i+1}'] = hist_norm[i]
        
    # --- PREPARE FOR TEXTURE/SHARPNESS (Bounding Box & Crop) ---
    # Find bounding box of valid pixels in the mask
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]
    
    # Crop L channel to valid region
    L_channel = img_lab[:,:,0]
    L_masked_full = np.zeros_like(L_channel)
    L_masked_full[mask] = L_channel[mask]
    L_crop = L_masked_full[rmin:rmax+1, cmin:cmax+1]
    
    # Resize to 128x128
    L_resized = cv2.resize(L_crop, (128, 128), interpolation=cv2.INTER_AREA)
    L_resized = L_resized.astype(np.uint8)
    # --- (4) Texture Features (GLCM) ---
    # Distances=[1], Angles=[0, 45, 90, 135] (in radians)
    angles = [0, np.pi/4, np.pi/2, 3*np.pi/4]
    glcm = graycomatrix(L_resized, distances=[1], angles=angles, 
                        levels=256, symmetric=True, normed=True)
    
    # Extract and average across angles
    features['contrast'] = np.mean(graycoprops(glcm, 'contrast'))
    features['homogeneity'] = np.mean(graycoprops(glcm, 'homogeneity'))
    features['energy'] = np.mean(graycoprops(glcm, 'energy'))
    features['correlation'] = np.mean(graycoprops(glcm, 'correlation'))
    
    # --- (5) Vessel Sharpness Feature ---
    # Local 3x3 window mean absolute difference
    # We use a kernel to compute the mean of the 3x3 neighborhood
    kernel = np.ones((3,3), np.float32) / 9.0
    L_float = L_resized.astype(np.float32)
    
    local_mean = cv2.filter2D(L_float, -1, kernel)
    
    # Compute absolute difference
    abs_diff = np.abs(L_float - local_mean)
    
    # Exclude borders (filter2D handles borders, but strict 3x3 validity requires
    # ignoring the 1-pixel edge to avoid padding artifacts if desired. 
    # Standard practice is often just mean of valid output.)
    # We will exclude the 1-pixel border to be safe and precise.
    valid_diff = abs_diff[1:-1, 1:-1]
    
    features['vessel_sharpness_mean'] = np.mean(valid_diff)
    
    return features

def main():
    # Define paths
    BASE_DIR = "submission" # Assuming script runs from root or paths are relative
    RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
    LABELS_FILE = os.path.join(BASE_DIR, "data", "labels.csv")
    OUTPUT_INDIA = os.path.join(BASE_DIR, "data", "features_india_raw.csv")
    OUTPUT_ITALY = os.path.join(BASE_DIR, "data", "features_italy_raw.csv")
    
    print("--- Starting Feature Extraction Pipeline ---")
    
    # Load Labels
    if not os.path.exists(LABELS_FILE):
        print(f"CRITICAL ERROR: Labels file not found at {LABELS_FILE}")
        return
        
    df = pd.read_csv(LABELS_FILE)
    
    india_features = []
    italy_features = []
    
    print(f"Loaded labels for {len(df)} samples.")
    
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
                # Add Label to features
                feats['Label'] = label
                
                if country == "India":
                    india_features.append(feats)
                else:
                    italy_features.append(feats)
            else:
                print(f"Skipped {country} {number}: Extraction failed (empty mask or read error).")
        else:
            print(f"Missing Image: {country} {number}")
            
    # Save DataFrames
    print("\n--- Saving Results ---")
    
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