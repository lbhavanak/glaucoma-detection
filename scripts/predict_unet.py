import os
import numpy as np
from PIL import Image
import tensorflow as tf
import sys

# Allow importing U-Net model
sys.path.append("scripts")
from unet_model import build_unet


# ---------------- PATHS ----------------

BASE = r"C:\Users\HP\Downloads\glaucoma_project"

TEST_IMAGES = os.path.join(
    BASE,
    "processed_data",
    "segmentation",
    "REFUGE2",
    "test",
    "images"
)

MODEL_PATH = os.path.join(BASE,"models","unet_refuge_improved.keras")
OUTPUT_DIR = os.path.join(
    BASE,
    "processed_data",
    "segmentation",
    "REFUGE2",
    "test",
    "predicted_masks"
)


# Create output folder
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ---------------- LOAD MODEL ----------------

print("Loading trained U-Net model...")

model = tf.keras.models.load_model(MODEL_PATH, compile=False)

print("Model loaded successfully!")


# ---------------- GET TEST IMAGES ----------------

image_files = [
    f for f in os.listdir(TEST_IMAGES)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
]

image_files.sort()

print("Number of test images:", len(image_files))


# ---------------- PREDICTION ----------------

print("Generating predicted masks...")


for index, filename in enumerate(image_files, start=1):

    image_path = os.path.join(
        TEST_IMAGES,
        filename
    )

    # Load image
    image = Image.open(image_path).convert("RGB")

    # Resize to U-Net input size
    image = image.resize((256, 256))

    # Convert to numpy
    image_array = np.array(image).astype(np.float32)

    # Normalize
    image_array = image_array / 255.0

    # Add batch dimension
    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    # Predict
    prediction = model.predict(
        image_array,
        verbose=0
    )

    # Get class with highest probability
    predicted_mask = np.argmax(
        prediction[0],
        axis=-1
    ).astype(np.uint8)

    # Save predicted mask
    output_path = os.path.join(
        OUTPUT_DIR,
        os.path.splitext(filename)[0] + ".png"
    )

    Image.fromarray(
        predicted_mask
    ).save(output_path)

    print(
        f"[{index}/{len(image_files)}] "
        f"Saved: {os.path.basename(output_path)}"
    )


print()
print("Prediction completed!")
print("Predicted masks saved at:")
print(OUTPUT_DIR)