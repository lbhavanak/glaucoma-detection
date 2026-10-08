from pathlib import Path
from PIL import Image
import numpy as np


# ------------------------------------------------------------
# Paths
# ------------------------------------------------------------

REFUGE_PATH = Path(
    r"C:\Users\HP\Downloads\archive (2)\refuge\REFUGE2"
)

INPUT_IMAGE_FOLDER = REFUGE_PATH / "train" / "images"
INPUT_MASK_FOLDER = REFUGE_PATH / "train" / "mask"

OUTPUT_IMAGE_FOLDER = Path(
    r"C:\Users\HP\Downloads\glaucoma_project\processed_data"
) / "segmentation" / "REFUGE2" / "train" / "images"

OUTPUT_MASK_FOLDER = Path(
    r"C:\Users\HP\Downloads\glaucoma_project\processed_data"
) / "segmentation" / "REFUGE2" / "train" / "masks"


# ------------------------------------------------------------
# Create output folders
# ------------------------------------------------------------

OUTPUT_IMAGE_FOLDER.mkdir(parents=True, exist_ok=True)
OUTPUT_MASK_FOLDER.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------
# Get image files
# ------------------------------------------------------------

image_files = sorted(
    INPUT_IMAGE_FOLDER.glob("*")
)


print("Total training images found:", len(image_files))


# ------------------------------------------------------------
# Process images and masks
# ------------------------------------------------------------

processed_count = 0

for image_path in image_files:

    # Find corresponding mask
    mask_path = INPUT_MASK_FOLDER / (
        image_path.stem + ".bmp"
    )

    if not mask_path.exists():

        # Some masks may use PNG format
        mask_path = INPUT_MASK_FOLDER / (
            image_path.stem + ".png"
        )

    if not mask_path.exists():

        print("Mask not found for:", image_path.name)
        continue


    # --------------------------------------------------------
    # Open image
    # --------------------------------------------------------

    image = Image.open(image_path).convert("RGB")


    # Resize image to 256 x 256
    image = image.resize(
        (256, 256),
        Image.Resampling.LANCZOS
    )


    # --------------------------------------------------------
    # Normalize image: 0-255 → 0-1
    # --------------------------------------------------------

    image_array = np.array(image, dtype=np.float32)

    image_array = image_array / 255.0


    # --------------------------------------------------------
    # Convert back to 8-bit for saving
    #
    # Important:
    # We don't save 0-1 floating-point values as JPG.
    # We restore them to 0-255 for image storage.
    # The training code can normalize them again when loading.
    # --------------------------------------------------------

    image_array = np.clip(
        image_array * 255.0,
        0,
        255
    ).astype(np.uint8)

    processed_image = Image.fromarray(
        image_array
    )


    # --------------------------------------------------------
    # Open mask
    # --------------------------------------------------------

    mask = Image.open(mask_path).convert("L")


    # Resize mask using NEAREST
    mask = mask.resize(
        (256, 256),
        Image.Resampling.NEAREST
    )


    # --------------------------------------------------------
    # Check mask values
    # --------------------------------------------------------

    mask_array = np.array(mask)

    unique_values = np.unique(mask_array)

    if not set(unique_values).issubset(
        {0, 128, 255}
    ):

        print(
            "WARNING: Unexpected mask values in:",
            mask_path.name,
            unique_values
        )


    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    image_output_path = (
        OUTPUT_IMAGE_FOLDER /
        image_path.name
    )

    mask_output_path = (
        OUTPUT_MASK_FOLDER /
        (image_path.stem + ".png")
    )


    processed_image.save(
        image_output_path,
        quality=95
    )

    mask.save(
        mask_output_path
    )


    processed_count += 1


# ------------------------------------------------------------
# Final result
# ------------------------------------------------------------

print()
print("Processing completed.")
print("Images processed:", processed_count)
print("Output image folder:")
print(OUTPUT_IMAGE_FOLDER)

print("Output mask folder:")
print(OUTPUT_MASK_FOLDER)