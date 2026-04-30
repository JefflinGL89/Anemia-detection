import os
import cv2

BASE_DIR = "submission/data/dl_dataset"

def clean_folder(folder_path):
    removed = 0
    total = 0

    for root, _, files in os.walk(folder_path):
        for file in files:
            file_path = os.path.join(root, file)
            total += 1

            try:
                img = cv2.imread(file_path)
                if img is None:
                    os.remove(file_path)
                    removed += 1
            except:
                os.remove(file_path)
                removed += 1

    return total, removed


if __name__ == "__main__":
    print("Cleaning dataset...\n")

    total, removed = clean_folder(BASE_DIR)

    print(f"Total files checked: {total}")
    print(f"Removed corrupted files: {removed}")
    print(f"Remaining valid files: {total - removed}")