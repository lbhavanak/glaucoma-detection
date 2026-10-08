from pathlib import Path
from PIL import Image

PROJECT_DIR = Path(r"C:\Users\HP\Downloads\glaucoma_project")

CLASSIFICATION_DIR = (
    PROJECT_DIR / "processed_data" / "classification"
)

total = 0
wrong_size = 0
wrong_mode = 0
corrupted = 0

print("=" * 60)
print("CLASSIFICATION DATASET VERIFICATION")
print("=" * 60)

for split in ["train", "val", "test"]:

    print(f"\n--- {split.upper()} ---")

    split_total = 0

    for label in ["glaucoma", "normal"]:

        folder = CLASSIFICATION_DIR / split / label

        files = list(folder.glob("*.jpg"))

        print(f"{label}: {len(files)}")

        for image_path in files:

            total += 1
            split_total += 1

            try:
                with Image.open(image_path) as img:

                    if img.size != (224, 224):
                        wrong_size += 1

                    if img.mode != "RGB":
                        wrong_mode += 1

            except Exception:
                corrupted += 1
                print("Corrupted:", image_path)

    print("Total:", split_total)


print("\n" + "=" * 60)
print("VERIFICATION RESULTS")
print("=" * 60)

print("Total images:", total)
print("Wrong size:", wrong_size)
print("Wrong color mode:", wrong_mode)
print("Corrupted images:", corrupted)

if (
    total == 1291
    and wrong_size == 0
    and wrong_mode == 0
    and corrupted == 0
):
    print("\n✓ ALL CLASSIFICATION IMAGES ARE VALID")
else:
    print("\n⚠ CHECK THE RESULTS ABOVE")