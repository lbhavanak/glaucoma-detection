
import os
import numpy as np
import tensorflow as tf
from PIL import Image

BASE = r"C:\Users\HP\Downloads\glaucoma_project"

IMAGE_DIR = os.path.join(
    BASE, "processed_data", "segmentation",
    "REFUGE2", "val", "images"
)

MASK_DIR = os.path.join(
    BASE, "processed_data", "segmentation",
    "REFUGE2", "val", "unet_masks"
)

MODEL_PATH = os.path.join(
    BASE, "models", "unet_refuge_improved.keras"
)


def dice_score(y_true, y_pred):
    y_true = y_true.astype(bool)
    y_pred = y_pred.astype(bool)

    intersection = np.logical_and(y_true, y_pred).sum()
    denominator = y_true.sum() + y_pred.sum()

    if denominator == 0:
        return 1.0

    return (2.0 * intersection) / denominator


print("Loading existing model...")

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

image_files = sorted([
    f for f in os.listdir(IMAGE_DIR)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
])

cup_scores = []
disc_scores = []
missing = []

print("Validation images:", len(image_files))

for start in range(0, len(image_files), 4):

    batch_files = image_files[start:start + 4]
    batch_images = []

    for filename in batch_files:

        image_path = os.path.join(IMAGE_DIR, filename)

        image = np.array(
            Image.open(image_path).convert("RGB")
        ).astype("float32") / 255.0

        if image.shape != (256, 256, 3):
            raise ValueError(
                f"Unexpected image dimensions: {filename}, {image.shape}"
            )

        batch_images.append(image)

    predictions = model.predict(
        np.array(batch_images),
        verbose=0
    )

    for filename, prediction in zip(batch_files, predictions):

        mask_filename = os.path.splitext(filename)[0] + ".png"
        mask_path = os.path.join(MASK_DIR, mask_filename)

        if not os.path.exists(mask_path):
            missing.append(mask_filename)
            continue

        predicted = np.argmax(prediction, axis=-1)

        ground_truth = np.array(
            Image.open(mask_path)
        )

        # Class 0 = Optic cup
        cup_scores.append(
            dice_score(
                ground_truth == 0,
                predicted == 0
            )
        )

        # Classes 0 and 1 together = Full optic disc
        disc_scores.append(
            dice_score(
                np.isin(ground_truth, [0, 1]),
                np.isin(predicted, [0, 1])
            )
        )

    print(
        f"Processed {min(start + 4, len(image_files))}"
        f"/{len(image_files)}"
    )

if missing:
    print("Missing masks:", missing)

if not cup_scores:
    raise RuntimeError("No validation images were evaluated.")

mean_cup = np.mean(cup_scores)
mean_disc = np.mean(disc_scores)
mean_dice = (mean_cup + mean_disc) / 2

print("\n===================================")
print("U-NET VALIDATION RESULTS")
print("===================================")
print("Images evaluated:", len(cup_scores))
print(f"Optic Cup Dice : {mean_cup:.4f}")
print(f"Optic Disc Dice: {mean_disc:.4f}")
print(f"Mean Dice      : {mean_dice:.4f}")
print("===================================")
