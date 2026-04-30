import os
import cv2

BASE_DIR = "submission/data/dl_dataset"

def fix_images(folder_path):
    fixed = 0
    total = 0

    for root, _, files in os.walk(folder_path):
        for file in files:
            file_path = os.path.join(root, file)
            total += 1

            try:
                img = cv2.imread(file_path)

                if img is None:
                    continue

                # overwrite image cleanly (removes corrupt metadata)
                cv2.imwrite(file_path, img)
                fixed += 1

            except:
                continue

    return total, fixed


if __name__ == "__main__":
    print("Fixing image files...\n")

    total, fixed = fix_images(BASE_DIR)

    print(f"Total images processed: {total}")
    print(f"Images re-saved (fixed): {fixed}")