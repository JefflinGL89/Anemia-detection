import os
import shutil
import pandas as pd
from sklearn.model_selection import train_test_split

def create_directory_structure(output_dir):
    countries = ['india', 'italy']
    splits = ['train', 'val']
    classes = ['anemic', 'non_anemic']
    
    for country in countries:
        for split in splits:
            for cls in classes:
                dir_path = os.path.join(output_dir, country, split, cls)
                os.makedirs(dir_path, exist_ok=True)
                
    print(f"Created deep learning directory structure at: {output_dir}")


def find_palpebral_image(raw_dir, country, number):
    """
    Locates the specific palpebral.png image within the nested raw directory.
    """
    try:
        folder_name = str(int(float(number)))
        folder_path = os.path.join(raw_dir, country, folder_name)
        
        if not os.path.exists(folder_path):
            return None
            
        for file in os.listdir(folder_path):
            if "palpebral" in file.lower() and file.lower().endswith(".png"):
                return os.path.join(folder_path, file)
                
        return None
    except Exception as e:
        print(f"Error constructing path for {country} - {number}: {e}")
        return None

def main():
    # Define paths
    BASE_DIR = "submission"
    RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
    LABELS_FILE = os.path.join(BASE_DIR, "data", "labels.csv")
    OUTPUT_DIR = os.path.join(BASE_DIR, "data", "dl_dataset")
    
    print("--- Starting Deep Learning Dataset Preparation ---\n")
    
    if not os.path.exists(LABELS_FILE):
        print(f"CRITICAL ERROR: Labels file not found at {LABELS_FILE}")
        return
        
    df = pd.read_csv(LABELS_FILE)
    
    # 1. Verify valid images and prepare metadata
    valid_samples = []
    
    print(f"Scanning {len(df)} rows in labels.csv...")
    for index, row in df.iterrows():
        number = row['Number']
        country = row['Country']
        label_val = row['Label']
        
        # Determine class folder name
        class_name = "anemic" if label_val == 1 else "non_anemic"
        
        # Find the source image
        src_image_path = find_palpebral_image(RAW_DIR, country, number)
        
        if src_image_path:
            # Construct new filename: <Country>_<Number>.png
            new_filename = f"{country}_{int(float(number))}.png"
            
            valid_samples.append({
                'src_path': src_image_path,
                'new_filename': new_filename,
                'class_name': class_name,
                'label': label_val,
                'Country': country
            })
        else:
            print(f"  Skipped: {country} {number} (Image or folder missing)")
            
    valid_df = pd.DataFrame(valid_samples)
    total_valid = len(valid_df)
    
    if total_valid == 0:
        print("No valid images found. Exiting.")
        return
        
    print(f"\nFound {total_valid} valid images. Proceeding to split and copy...\n")
    
    # 2. Train/Validation Split (80/20 with stratification)
    train_df, val_df = train_test_split(
        valid_df, 
        test_size=0.20, 
        stratify=valid_df['label'], 
        random_state=42
    )
    
    # 3. Create Output Directories
    create_directory_structure(OUTPUT_DIR)
    
    # 4. Copy Files Function
    def copy_files(subset_df, split_name):
        count = 0
        for _, row in subset_df.iterrows():
            dest_dir = os.path.join(OUTPUT_DIR, row['Country'].lower(), split_name, row['class_name'])
            dest_path = os.path.join(dest_dir, row['new_filename'])
            
            shutil.copy(row['src_path'], dest_path)
            count += 1
        return count

    # Copy train and val files
    train_copied = copy_files(train_df, 'train')
    val_copied = copy_files(val_df, 'val')
    
    # 5. Print Final Statistics
    print("\n" + "="*45)
    print(" DEEP LEARNING DATASET STATISTICS")
    print("="*45)
    print(f"Total valid images processed: {total_valid}")
    print(f"Images in TRAIN set:          {train_copied} (80%)")
    print(f"Images in VAL set:            {val_copied} (20%)")
    print("-" * 45)
    
    print("Class Distribution (Train):")
    train_counts = train_df['class_name'].value_counts()
    for cls, count in train_counts.items():
        print(f"  - {cls}: {count}")
        
    print("\nClass Distribution (Validation):")
    val_counts = val_df['class_name'].value_counts()
    for cls, count in val_counts.items():
        print(f"  - {cls}: {count}")
    print("="*45 + "\n")

if __name__ == "__main__":
    main()