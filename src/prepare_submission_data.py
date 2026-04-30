import os
import shutil

# ==============================
# PATH CONFIGURATION
# ==============================

SOURCE_RAW = "data/raw"
SOURCE_LABELS = "data/processed/labels.csv"

DEST_BASE = "submission/data"
DEST_RAW = os.path.join(DEST_BASE, "raw")
DEST_LABELS = os.path.join(DEST_BASE, "labels.csv")

# ==============================
# CREATE DESTINATION FOLDERS
# ==============================

os.makedirs(DEST_RAW, exist_ok=True)

# ==============================
# COPY RAW DATA
# ==============================

print("Copying raw image folders...")

for country in ["India", "Italy"]:
    src_country_path = os.path.join(SOURCE_RAW, country)
    dest_country_path = os.path.join(DEST_RAW, country)

    if os.path.exists(dest_country_path):
        print(f"Skipping {country}, already exists.")
    else:
        shutil.copytree(src_country_path, dest_country_path)
        print(f"Copied {country} folder.")

# ==============================
# COPY LABELS FILE
# ==============================

print("Copying labels.csv...")

shutil.copy2(SOURCE_LABELS, DEST_LABELS)

print("\nData successfully prepared inside submission/data/")