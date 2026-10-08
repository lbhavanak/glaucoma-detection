from pathlib import Path
import pandas as pd

# Original dataset locations
DRISHTI = Path(r"C:\Users\HP\Downloads\archive (2)\DRISHTI-GS\DRISHTI-GS")
ACRIMA = Path(r"C:\Users\HP\Downloads\archive (2)\ACRIMA\ACRIMA")
RIM_ONE = Path(r"C:\Users\HP\Downloads\archive (2)\RIM-ONE\RIM-ONE")

records = []


def add_images(dataset_name, folder, split):
    for label in ["glaucoma", "normal"]:
        label_folder = folder / label

        if not label_folder.exists():
            print("Folder not found:", label_folder)
            continue

        for image_path in label_folder.rglob("*"):
            if image_path.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp"]:
                
                records.append({
                    "image_id": image_path.stem,
                    "dataset": dataset_name,
                    "image_path": str(image_path),
                    "label": label,
                    "split": split
                })


# -----------------------------
# DRISHTI-GS
# -----------------------------

add_images(
    "DRISHTI-GS",
    DRISHTI / "Training",
    "train"
)

add_images(
    "DRISHTI-GS",
    DRISHTI / "Testing",
    "test"
)


# -----------------------------
# ACRIMA - PARTITIONED only
# -----------------------------

add_images(
    "ACRIMA",
    ACRIMA / "PARTITIONED" / "Training",
    "train"
)

add_images(
    "ACRIMA",
    ACRIMA / "PARTITIONED" / "Testing",
    "test"
)


# -----------------------------
# RIM-ONE - PARTITIONED only
# -----------------------------

add_images(
    "RIM-ONE",
    RIM_ONE / "PARTITIONED" / "Training",
    "train"
)

add_images(
    "RIM-ONE",
    RIM_ONE / "PARTITIONED" / "Testing",
    "test"
)


# Create DataFrame
df = pd.DataFrame(records)

# Create metadata folder
output_folder = Path(
    r"C:\Users\HP\Downloads\glaucoma_project\processed_data"
)
output_folder.mkdir(parents=True, exist_ok=True)

# Save CSV
output_file = output_folder / "classification_metadata.csv"

df.to_csv(output_file, index=False)

print("\nMetadata created successfully!")
print("Total images:", len(df))
print("\nDataset counts:")
print(df["dataset"].value_counts())

print("\nLabel counts:")
print(df["label"].value_counts())

print("\nSplit counts:")
print(df["split"].value_counts())

print("\nDataset + Label:")
print(pd.crosstab(df["dataset"], df["label"]))

print("\nDataset + Split:")
print(pd.crosstab(df["dataset"], df["split"]))

print("\nSaved to:")
print(output_file)