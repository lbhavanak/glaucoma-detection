from pathlib import Path
from PIL import Image
import numpy as np

BASE = Path(r"C:\Users\HP\Downloads\glaucoma_project\processed_data")

# ============================================================
# 1. CLASSIFICATION DATASET
# ============================================================

print("\n" + "=" * 60)
print("CLASSIFICATION DATASET")
print("=" * 60)

classification = BASE / "classification"

for split in ["train", "val", "test"]:

    split_folder = classification / split

    total = 0
    wrong_size = 0
    wrong_mode = 0
    corrupted = 0

    for label in ["glaucoma", "normal"]:

        folder = split_folder / label

        for image_path in folder.glob("*.jpg"):

            total += 1

            try:
                with Image.open(image_path) as img:

                    img.verify()

                with Image.open(image_path) as img:

                    if img.size != (224, 224):
                        wrong_size += 1

                    if img.mode != "RGB":
                        wrong_mode += 1

            except Exception:
                corrupted += 1

    print(f"\n{split.upper()}")
    print("Total images:", total)
    print("Wrong size:", wrong_size)
    print("Wrong mode:", wrong_mode)
    print("Corrupted:", corrupted)


# ============================================================
# 2. REFUGE2 U-NET DATASET
# ============================================================

print("\n" + "=" * 60)
print("REFUGE2 U-NET DATASET")
print("=" * 60)

refuge = BASE / "segmentation" / "REFUGE2"

for split in ["train", "val", "test"]:

    image_folder = refuge / split / "images"
    mask_folder = refuge / split / "unet_masks"

    image_count = 0
    mask_count = 0

    wrong_image_size = 0
    wrong_mask_size = 0
    wrong_mask_values = 0

    corrupted_images = 0
    corrupted_masks = 0

    # --------------------------------------------------------
    # Check fundus images
    # --------------------------------------------------------

    for image_path in image_folder.glob("*"):

        image_count += 1

        try:
            with Image.open(image_path) as img:

                img.verify()

            with Image.open(image_path) as img:

                if img.size != (256, 256):
                    wrong_image_size += 1

        except Exception:
            corrupted_images += 1

    # --------------------------------------------------------
    # Check U-Net masks
    # --------------------------------------------------------

    for mask_path in mask_folder.glob("*.png"):

        mask_count += 1

        try:
            # First verify the file
            with Image.open(mask_path) as mask_img:
                mask_img.verify()

            # Reopen after verify
            with Image.open(mask_path) as mask_img:

                if mask_img.size != (256, 256):
                    wrong_mask_size += 1

                mask = np.array(mask_img)

                unique_values = set(np.unique(mask))

                if not unique_values.issubset({0, 1, 2}):
                    wrong_mask_values += 1

        except Exception:
            corrupted_masks += 1

    print(f"\n{split.upper()}")
    print("Images:", image_count)
    print("U-Net masks:", mask_count)
    print("Wrong image size:", wrong_image_size)
    print("Wrong mask size:", wrong_mask_size)
    print("Invalid mask values:", wrong_mask_values)
    print("Corrupted images:", corrupted_images)
    print("Corrupted masks:", corrupted_masks)


print("\n" + "=" * 60)
print("FINAL PREPROCESSING CHECK COMPLETED")
print("=" * 60)