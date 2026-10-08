from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt


REFUGE_PATH = Path(
    r"C:\Users\HP\Downloads\archive (2)\refuge\REFUGE2"
)

image_path = REFUGE_PATH / "train" / "images" / "g0001.jpg"
mask_path = REFUGE_PATH / "train" / "mask" / "g0001.bmp"


image = Image.open(image_path)
mask = Image.open(mask_path)


plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.imshow(image)
plt.title("Original Fundus Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(mask, cmap="gray")
plt.title("REFUGE2 Mask")
plt.axis("off")

plt.tight_layout()
plt.show()