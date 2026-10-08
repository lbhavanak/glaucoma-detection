from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt


image_path = Path(
    r"C:\Users\HP\Downloads\glaucoma_project\processed_data\test_mask\g0001_image_256.jpg"
)

mask_path = Path(
    r"C:\Users\HP\Downloads\glaucoma_project\processed_data\test_mask\g0001_mask_256.png"
)


image = Image.open(image_path)
mask = Image.open(mask_path)


plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.imshow(image)
plt.title("Processed Fundus Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(mask, cmap="gray")
plt.title("Processed REFUGE2 Mask")
plt.axis("off")

plt.tight_layout()
plt.show()