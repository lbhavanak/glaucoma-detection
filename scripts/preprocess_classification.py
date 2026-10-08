from pathlib import Path
import pandas as pd
from PIL import Image

# -------------------------------------------------
# Paths
# -------------------------------------------------

PROJECT_DIR = Path(r"C:\Users\HP\Downloads\glaucoma_project")

METADATA_FILE = (
    PROJECT_DIR
    / "processed_data"
    / "classification_metadata_split.csv"
)

OUTPUT_DIR = (
    PROJECT_DIR
    / "processed_data"
    / "classification"
)

# Image size required for transfer learning
IMAGE_SIZE = (224, 224)


# -------------------------------------------------
# Read metadata
# -------------------------------------------------

df = pd.read_csv(METADATA_FILE)

print("Total images:", len(df))


# -------------------------------------------------
# Create output folders
# -------------------------------------------------

for split in ["train", "val", "test"]:
    for label in ["glaucoma", "normal"]:
        folder = OUTPUT_DIR / split / label
        folder.mkdir(parents=True, exist_ok=True)


# -------------------------------------------------
# Process images
# -------------------------------------------------

processed = 0
failed = 0

for _, row in df.iterrows():

    image_path = Path(row["image_path"])
    split = row["split"]
    label = row["label"]
    image_id = row["image_id"]

    output_folder = OUTPUT_DIR / split / label

    # Keep original image extension as JPG
    output_path = output_folder / f"{image_id}.jpg"

    try:

        with Image.open(image_path) as img:

            # Convert all images to RGB
            img = img.convert("RGB")

            # Resize
            img = img.resize(
                IMAGE_SIZE,
                Image.Resampling.LANCZOS
            )

            # Save processed image
            img.save(
                output_path,
                "JPEG",
                quality=95
            )

        processed += 1

    except Exception as e:

        failed += 1

        print("\nFailed:", image_path)
        print("Reason:", e)


# -------------------------------------------------
# Final results
# -------------------------------------------------

print("\n" + "=" * 50)
print("Classification preprocessing completed")
print("=" * 50)

print("Total images:", len(df))
print("Successfully processed:", processed)
print("Failed:", failed)

print("\nOutput folder:")
print(OUTPUT_DIR)

print("\nImages by split:")

for split in ["train", "val", "test"]:

    count = len(list((OUTPUT_DIR / split).rglob("*.jpg")))

    print(split, ":", count)