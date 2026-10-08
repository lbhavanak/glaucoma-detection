from pathlib import Path
from PIL import Image
import hashlib

PROJECT_DIR = Path(r"C:\Users\HP\Downloads\glaucoma_project")

DATASETS = {
    "DRISHTI-GS": PROJECT_DIR / "processed_data" / "classification" / "train",
    "ACRIMA": PROJECT_DIR / "processed_data" / "classification" / "train",
    "RIM-ONE": PROJECT_DIR / "processed_data" / "classification" / "train"
}

# We need the original processed classification folders
BASE = PROJECT_DIR / "processed_data" / "classification"

hashes = {}
duplicates = []

for dataset in ["DRISHTI-GS", "ACRIMA", "RIM-ONE"]:
    print("\nChecking:", dataset)

    # Find images belonging to this dataset using metadata
    # We'll use the metadata to identify the correct files.
    
import pandas as pd

metadata_file = (
    PROJECT_DIR
    / "processed_data"
    / "classification_metadata_split.csv"
)

df = pd.read_csv(metadata_file)

for _, row in df.iterrows():

    image_path = Path(row["image_path"])

    try:
        with open(image_path, "rb") as f:
            file_hash = hashlib.md5(f.read()).hexdigest()

        if file_hash in hashes:

            previous = hashes[file_hash]

            if previous["dataset"] != row["dataset"]:

                duplicates.append({
                    "current_dataset": row["dataset"],
                    "current_image": str(image_path),
                    "previous_dataset": previous["dataset"],
                    "previous_image": previous["image"]
                })

        else:
            hashes[file_hash] = {
                "dataset": row["dataset"],
                "image": str(image_path)
            }

    except Exception as e:
        print("Error:", image_path)
        print(e)


print("\n" + "=" * 60)
print("CROSS-DATASET DUPLICATE CHECK")
print("=" * 60)

print("Images checked:", len(df))
print("Cross-dataset duplicates:", len(duplicates))

if duplicates:

    print("\nDuplicates found:")

    for item in duplicates:

        print("\nCurrent:")
        print(item["current_dataset"])
        print(item["current_image"])

        print("Same as:")
        print(item["previous_dataset"])
        print(item["previous_image"])

else:

    print("\n✓ No cross-dataset duplicates found.")