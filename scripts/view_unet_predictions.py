import os
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image


BASE = r"C:\Users\HP\Downloads\glaucoma_project"

IMAGES = os.path.join(
    BASE,
    "processed_data",
    "segmentation",
    "REFUGE2",
    "test",
    "images"
)

GROUND_TRUTH = os.path.join(
    BASE,
    "processed_data",
    "segmentation",
    "REFUGE2",
    "test",
    "unet_masks"
)

PREDICTED = os.path.join(
    BASE,
    "processed_data",
    "segmentation",
    "REFUGE2",
    "test",
    "predicted_masks"
)


files = ["T0001.jpg", "T0002.jpg", "T0003.jpg", "T0004.jpg", "T0005.jpg"]


for filename in files:

    image_path = os.path.join(IMAGES, filename)

    base_name = os.path.splitext(filename)[0]

    true_path = os.path.join(
        GROUND_TRUTH,
        base_name + ".png"
    )

    pred_path = os.path.join(
        PREDICTED,
        base_name + ".png"
    )

    image = Image.open(image_path).convert("RGB")
    true_mask = np.array(Image.open(true_path))
    pred_mask = np.array(Image.open(pred_path))

    plt.figure(figsize=(12, 4))

    plt.subplot(1, 3, 1)
    plt.imshow(image)
    plt.title("Original Fundus")
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.imshow(true_mask)
    plt.title("Ground Truth")
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.imshow(pred_mask)
    plt.title("Predicted Mask")
    plt.axis("off")

    plt.suptitle(base_name)

    plt.tight_layout()
    plt.show()