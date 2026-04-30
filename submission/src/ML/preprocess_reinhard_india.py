import os
import cv2
import numpy as np
import pandas as pd

def get_image_path(base_dir, country, number):
    """
    Constructs the path to the palpebral.png file.
    """
    try:
        folder_name = str(int(number))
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

def compute_global_target_stats(image_paths):
    """
    Pass 1: Computes the global mean and standard deviation for L, A, and B channels
    across all provided images to serve as the Reinhard target.
    """
    print(f"Computing global LAB statistics across {len(image_paths)} images...")
    
    l_means, a_means, b_means = [], [], []
    l_stds, a_stds, b_stds = [], [], []
    
    for path in image_paths:
        img = cv2.imread(path)
        if img is None:
            continue
            
        # OpenCV converts 8-bit images to LAB with ranges L: 0-255, A: 0-255, B: 0-255
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        
        l_means.append(np.mean(l))
        a_means.append(np.mean(a))
        b_means.append(np.mean(b))
        
        l_stds.append(np.std(l))
        a_stds.append(np.std(a))
        b_stds.append(np.std(b))
        
    target_stats = {
        'L_mean': np.mean(l_means), 'L_std': np.mean(l_stds),
        'A_mean': np.mean(a_means), 'A_std': np.mean(a_stds),
        'B_mean': np.mean(b_means), 'B_std': np.mean(b_stds)
    }
    
    return target_stats

def apply_reinhard(img, target_stats):
    """
    Pass 2: Applies Reinhard normalization to a single image using the target stats.
    """
    # Convert to float32 to prevent overflow/underflow during calculations
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    l, a, b = cv2.split(lab)
    
    # Image specific stats
    l_mean, l_std = np.mean(l), np.std(l)
    a_mean, a_std = np.mean(a), np.std(a)
    b_mean, b_std = np.mean(b), np.std(b)
    
    # Prevent division by zero if an image has zero variance in a channel
    l_std = l_std if l_std > 0 else 1.0
    a_std = a_std if a_std > 0 else 1.0
    b_std = b_std if b_std > 0 else 1.0
    
    # Reinhard Equation
    l_norm = (l - l_mean) * (target_stats['L_std'] / l_std) + target_stats['L_mean']
    a_norm = (a - a_mean) * (target_stats['A_std'] / a_std) + target_stats['A_mean']
    b_norm = (b - b_mean) * (target_stats['B_std'] / b_std) + target_stats['B_mean']
    
    # Clamp to valid OpenCV uint8 LAB ranges [0, 255]
    l_norm = np.clip(l_norm, 0, 255)
    a_norm = np.clip(a_norm, 0, 255)
    b_norm = np.clip(b_norm, 0, 255)
    
    # Merge and convert back to BGR
    lab_norm = cv2.merge((l_norm, a_norm, b_norm)).astype(np.uint8)
    bgr_norm = cv2.cvtColor(lab_norm, cv2.COLOR_LAB2BGR)
    
    return bgr_norm

def main():
    BASE_DIR = "submission"
    RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
    LABELS_FILE = os.path.join(BASE_DIR, "data", "labels.csv")
    OUTPUT_DIR = os.path.join(BASE_DIR, "data", "india_reinhard")
    
    print("--- Starting Reinhard Normalization Pipeline (India) ---\n")
    
    if not os.path.exists(LABELS_FILE):
        print(f"CRITICAL ERROR: Labels file not found at {LABELS_FILE}")
        return
        
    df = pd.read_csv(LABELS_FILE)
    
    # Filter for India
    df_india = df[df['Country'] == "India"].copy()
    print(f"Found {len(df_india)} India samples in labels file.\n")
    
    # Gather valid image paths
    valid_tasks = []
    for index, row in df_india.iterrows():
        number = row['Number']
        img_path = get_image_path(RAW_DIR, "India", number)
        
        if img_path:
            valid_tasks.append((number, img_path))
        else:
            print(f"Skipping India {number}: Image not found.")
            
    if not valid_tasks:
        print("No valid images found to process.")
        return
        
    # Pass 1: Compute Target Statistics
    image_paths_only = [task[1] for task in valid_tasks]
    target_stats = compute_global_target_stats(image_paths_only)
    
    print("\nGlobal Target Statistics:")
    for k, v in target_stats.items():
        print(f"  {k}: {v:.2f}")
    print("\nStarting Normalization...\n")
    
    # Pass 2: Normalize and Save
    processed_count = 0
    total_images = len(valid_tasks)
    
    for number, img_path in valid_tasks:
        img = cv2.imread(img_path)
        
        if img is None:
            print(f"Skipping India {number}: Could not read image file.")
            continue
            
        # Apply Reinhard
        norm_img = apply_reinhard(img, target_stats)
        
        # Ensure output directory exists for this specific number
        out_folder = os.path.join(OUTPUT_DIR, str(int(number)))
        os.makedirs(out_folder, exist_ok=True)
        
        # Save image
        out_file = os.path.join(out_folder, "palpebral.png")
        cv2.imwrite(out_file, norm_img)
        
        processed_count += 1
        
        if processed_count % 10 == 0 or processed_count == total_images:
            print(f"Processed {processed_count} / {total_images} images")
            
    print(f"\nReinhard Normalization Complete! Saved {processed_count} images to {OUTPUT_DIR}")

if __name__ == "__main__":
    main()