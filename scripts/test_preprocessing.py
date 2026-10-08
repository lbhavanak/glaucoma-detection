from pathlib import Path
from PIL import Image, ImageEnhance
import matplotlib.pyplot as plt


image_path = Path(
    r"C:\Users\HP\Downloads\archive (2)\refuge\REFUGE2\train\images\g0001.jpg"
)

image = Image.open(image_path).convert("RGB")

# Resize
image = image.resize(
    (224, 224),
    Image.Resampling.LANCZOS
)

# Small rotation
rotated_image = image.rotate(
    10,
    resample=Image.Resampling.BILINEAR
)

# Horizontal flip
flipped_image = image.transpose(
    Image.Transpose.FLIP_LEFT_RIGHT
)


# Display
plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.imshow(image)
plt.title("Original")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(rotated_image)
plt.title("Rotated")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(flipped_image)
plt.title("Horizontal Flip")
plt.axis("off")

plt.tight_layout()
plt.show()